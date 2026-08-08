"""Allocation frontier over independently retrained models.

allocator_procedure.py reports one deterministic allocation per budget on ONE trained model
per dataset, so the headline budget-accuracy numbers carry no error bars over training seeds.
This script closes that gap: it retrains the deep VGG-16 from scratch with several seeds per
dataset, keeps each checkpoint, and re-runs the full allocation sweep on every one, so the
frontier can be reported as mean +- std across retrainings.

It also raises the accuracy sample: allocator_procedure.py scores on 2000 images (binomial
noise about +-0.7 points at p~0.9), which is coarser than some of the gaps discussed in the
manuscript. Here the default is the entire scoring half.

    python experiments/allocation_seeds.py --dataset cifar10 --seeds 0 1 2
    python experiments/allocation_seeds.py --dataset svhn    --seeds 0 1 2

Checkpoints are cached in checkpoints/alloc_seed_{dataset}_{seed}.pt, so an interrupted run
resumes without retraining. Writes results/allocation_seeds_{dataset}.csv (one row per
seed x budget) and prints the mean +- std frontier.

Needs a GPU. Training dominates the runtime (~40 epochs per seed).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import load_experiment_config, pic_from
from experiment_c import (best_under_budget, empirical_layer_weights, evaluate_allocation,
                          guided_frontier, layer_candidate_grid, uniform_candidates)
from knapsack_repair import best_under_budget_repaired
from src.bounds import calibrate_H, compute_sensitivities
from src.data import get_datasets, make_loaders, tensor_batch
from src.models import AnalysisModel, VGGConfig, build_vgg, evaluate_accuracy
from src.utils import get_device, results_dir, set_seed

ROOT = Path(__file__).resolve().parent.parent


def _num_classes(dataset: str) -> int:
    return 100 if dataset == "cifar100" else 10


def _deep_cfg(dataset: str) -> VGGConfig:
    cfg = VGGConfig.deep()
    cfg.num_classes = _num_classes(dataset)
    return cfg


def train_or_load(dataset: str, seed: int, epochs: int, device):
    """Train the deep VGG-16 from scratch, caching the checkpoint so reruns are cheap."""
    ckpt = ROOT / "checkpoints" / f"alloc_seed_{dataset}_{seed}.pt"
    train_set, test_set = get_datasets(root="./data", dataset=dataset, download=True)
    net = build_vgg(_deep_cfg(dataset)).to(device)

    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu")
        net.load_state_dict(state["model"] if "model" in state else state)
        net.eval()
        acc = float(state.get("test_acc", float("nan"))) if isinstance(state, dict) else float("nan")
        print(f"[SEED] {dataset} seed={seed}: loaded cached checkpoint (acc={acc:.4f})",
              flush=True)
        return net, acc, test_set

    set_seed(seed)
    train_loader, test_loader = make_loaders(train_set, test_set, batch_size=128, num_workers=2)
    opt = torch.optim.SGD(net.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss_fn(net(x), y).backward()
            opt.step()
        sched.step()
        if (ep + 1) % 10 == 0:
            print(f"[SEED] {dataset} seed={seed} epoch {ep + 1}/{epochs} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    net.eval()
    acc = evaluate_accuracy(net, test_loader, device)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": net.state_dict(), "test_acc": acc, "seed": seed,
                "dataset": dataset, "epochs": epochs}, ckpt)
    print(f"[SEED] {dataset} seed={seed}: trained acc={acc:.4f} in {time.time() - t0:.0f}s "
          f"-> {ckpt.name}", flush=True)
    return net, acc, test_set


def sweep_one(net, test_set, cfg, device, acc_size):
    """Full allocation sweep on one trained model; returns rows keyed by budget."""
    model = AnalysisModel.from_sequential(net, input_size=32, in_channels=3).to(device)
    pic = pic_from(cfg)
    pct = cfg["percentile"]
    ec = cfg.get("experiment_c", {})
    rank_fracs = ec.get("rank_fracs", [0.1, 0.2, 0.35, 0.5, 0.7, 1.0])
    b_choices = ec.get("b_choices", [2, 3, 4, 6, 8])
    n_budgets = int(ec.get("n_budgets", 8))

    n = len(test_set)
    half = max(1, n // 2)
    calib_pool = Subset(test_set, range(half))
    score_pool = Subset(test_set, range(half, n))
    calib_x, _ = tensor_batch(calib_pool, cfg["calibration_size"], seed=23)
    eval_x, _ = tensor_batch(score_pool, cfg["eval_size"], seed=11)
    eval_x = eval_x.to(device)
    n_score = len(score_pool) if acc_size <= 0 else min(acc_size, len(score_pool))
    acc_loader = DataLoader(Subset(score_pool, range(n_score)), batch_size=128)

    calib = calibrate_H(model, weights=None, data=calib_x, percentile=pct, device=device)
    S = np.array(compute_sensitivities(model, calib, pic=pic).S)
    emp = np.array(empirical_layer_weights(model, calib_x, 0.5, 4, device))
    flat = np.ones_like(S)

    schemes = {"uniform": None, "flat": flat, "empirical": emp}
    fronts, grids = {}, {}
    for name, w in schemes.items():
        if name == "uniform":
            fronts[name] = uniform_candidates(model, S, rank_fracs, b_choices)
        else:
            grids[name] = layer_candidate_grid(model, list(w), rank_fracs, b_choices)
            fronts[name] = guided_frontier(grids[name])

    cost_min = min(p[0] for p in fronts["uniform"])
    cost_max = max(p[0] for p in fronts["uniform"])
    budgets = np.linspace(cost_min, cost_max, n_budgets)

    out = []
    for B in budgets:
        # Uniform has no per-layer freedom, so repair does not apply to it; every guided
        # scheme gets the identical repair so the comparison stays controlled.
        picks = {k: (best_under_budget_repaired(fronts[k], grids[k], B) if k in grids
                     else best_under_budget(fronts[k], B))
                 for k in schemes}
        if any(v is None for v in picks.values()):
            continue
        row = {"budget": float(B), "budget_pct": 100.0 * B / cost_max, "n_score": n_score}
        for k, pk in picks.items():
            ev = evaluate_allocation(model, pk[2], eval_x, calib_x, acc_loader, device,
                                     pic, pct, "op_decomposed")
            row[f"{k}_acc"] = ev["acc"]
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--dataset", default="cifar10",
                    choices=["cifar10", "cifar100", "svhn"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--acc-size", type=int, default=0, dest="acc_size",
                    help="scoring images per allocation; 0 = the entire scoring half")
    args = ap.parse_args()

    cfg = load_experiment_config(args.config)
    cfg["model"] = {"arch": "deep"}
    device = get_device()
    print(f"[SEED] device={device}  dataset={args.dataset}  seeds={args.seeds}", flush=True)

    rows, accs = [], []
    for seed in args.seeds:
        net, test_acc, test_set = train_or_load(args.dataset, seed, args.epochs, device)
        accs.append(test_acc)
        t0 = time.time()
        for r in sweep_one(net, test_set, cfg, device, args.acc_size):
            r.update({"dataset": args.dataset, "seed": seed, "model_test_acc": test_acc})
            rows.append(r)
            print("[SEED] seed={} B={:>5.1f}%  uniform={:.4f} flat={:.4f} oracle={:.4f}".format(
                seed, r["budget_pct"], r["uniform_acc"], r["flat_acc"], r["empirical_acc"]),
                flush=True)
        print(f"[SEED] seed={seed} sweep done in {time.time() - t0:.0f}s", flush=True)

    import csv
    path = results_dir() / f"allocation_seeds_{args.dataset}.csv"
    fields = ["dataset", "seed", "model_test_acc", "budget", "budget_pct", "n_score",
              "uniform_acc", "flat_acc", "empirical_acc"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})

    print(f"\n[SEED] {args.dataset}: model test acc {np.mean(accs):.4f} +- {np.std(accs):.4f} "
          f"over {len(accs)} retrainings")
    print("[SEED] budget%   uniform            ours (flat)        oracle")
    by_budget = {}
    for r in rows:
        by_budget.setdefault(round(r["budget_pct"], 1), []).append(r)
    for pct in sorted(by_budget):
        g = by_budget[pct]
        cells = []
        for k in ("uniform_acc", "flat_acc", "empirical_acc"):
            v = np.array([x[k] for x in g])
            cells.append(f"{v.mean():.4f}+-{v.std():.4f}")
        print(f"[SEED]  {pct:5.1f}%   " + "  ".join(cells))
    print("[SEED] wrote", path)


if __name__ == "__main__":
    main()
