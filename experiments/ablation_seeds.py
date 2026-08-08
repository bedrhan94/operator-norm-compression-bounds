"""Weighting ablations over independently retrained models with seed error bars.

allocation_seeds.py puts error bars on {uniform, ours, oracle}. The weighting ablations
(raw / log / rank S_i) and the Hessian-aware objectives were still single-run per cell, so
their small differences could not be read. This runs every weighting on every cached seed
checkpoint, reusing the checkpoints that allocation_seeds.py already trained.

Weightings compared, all on the same grid, budgets and solver (greedy-repaired):
    uniform, flat (ours), raw S_i, log S_i, rank S_i, oracle,
    HAWQ-V2, raw Hessian trace, log trace, rank trace

    python experiments/ablation_seeds.py --dataset cifar10 --seeds 0 1 2
    python experiments/ablation_seeds.py --dataset svhn    --seeds 0 1 2

Writes results/ablation_seeds_{dataset}.csv (one row per seed x budget).
Requires checkpoints/alloc_seed_{dataset}_{seed}.pt from allocation_seeds.py.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import load_experiment_config, pic_from
from experiment_c import (best_under_budget, empirical_layer_weights, evaluate_allocation,
                          guided_frontier, layer_candidate_grid, uniform_candidates)
from hessian_baseline import hawq_v2_grid, hutchinson_traces
from knapsack_repair import best_under_budget_repaired
from src.bounds import calibrate_H, compute_sensitivities
from src.data import get_datasets, tensor_batch
from src.models import AnalysisModel, VGGConfig, build_vgg
from src.utils import get_device, results_dir

ROOT = Path(__file__).resolve().parent.parent
SCHEMES = ["uniform", "flat", "raw_S", "log_S", "rank_S", "empirical",
           "hawq_v2", "hess", "log_hess", "rank_hess"]


def positive_log(x: np.ndarray) -> np.ndarray:
    lg = np.log(np.maximum(x, 1e-30))
    return lg - lg.min() + 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--dataset", default="cifar10",
                    choices=["cifar10", "cifar100", "svhn"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--acc-size", type=int, default=0, dest="acc_size")
    args = ap.parse_args()

    cfg = load_experiment_config(args.config)
    cfg["model"] = {"arch": "deep"}
    device = get_device()
    pic = pic_from(cfg)
    pct = cfg["percentile"]
    ec = cfg.get("experiment_c", {})
    rank_fracs = ec.get("rank_fracs", [0.1, 0.2, 0.35, 0.5, 0.7, 1.0])
    b_choices = ec.get("b_choices", [2, 3, 4, 6, 8])
    n_budgets = int(ec.get("n_budgets", 8))

    _, test_set = get_datasets(root="./data", dataset=args.dataset, download=True)
    half = max(1, len(test_set) // 2)
    calib_pool = Subset(test_set, range(half))
    score_pool = Subset(test_set, range(half, len(test_set)))
    calib_x, _ = tensor_batch(calib_pool, cfg["calibration_size"], seed=23)
    eval_x, _ = tensor_batch(score_pool, cfg["eval_size"], seed=11)
    eval_x = eval_x.to(device)
    n_score = len(score_pool) if args.acc_size <= 0 else min(args.acc_size, len(score_pool))
    acc_loader = DataLoader(Subset(score_pool, range(n_score)), batch_size=128)
    hess_loader = DataLoader(Subset(calib_pool, range(min(1024, len(calib_pool)))),
                             batch_size=128, shuffle=False)

    rows = []
    for seed in args.seeds:
        ckpt = ROOT / "checkpoints" / f"alloc_seed_{args.dataset}_{seed}.pt"
        if not ckpt.exists():
            print(f"[ABL] missing {ckpt.name}; run allocation_seeds.py first", flush=True)
            continue
        t0 = time.time()
        vcfg = VGGConfig.deep()
        vcfg.num_classes = 100 if args.dataset == "cifar100" else 10
        net = build_vgg(vcfg)
        state = torch.load(ckpt, map_location="cpu")
        net.load_state_dict(state["model"] if "model" in state else state)
        net = net.to(device).eval()
        model = AnalysisModel.from_sequential(net, input_size=32, in_channels=3).to(device)

        traces = np.array(hutchinson_traces(net, hess_loader, device,
                                            n_samples=16, max_batches=8, seed=0))
        calib = calibrate_H(model, weights=None, data=calib_x, percentile=pct, device=device)
        S = np.array(compute_sensitivities(model, calib, pic=pic).S)
        emp = np.array(empirical_layer_weights(model, calib_x, 0.5, 4, device))

        weights = {"flat": np.ones_like(S), "raw_S": S, "log_S": positive_log(S),
                   "rank_S": rankdata(S), "empirical": emp,
                   "hess": traces, "log_hess": positive_log(traces),
                   "rank_hess": rankdata(traces)}

        fronts, grids = {}, {}
        fronts["uniform"] = uniform_candidates(model, S, rank_fracs, b_choices)
        grids["hawq_v2"] = hawq_v2_grid(model, traces, rank_fracs, b_choices)
        fronts["hawq_v2"] = guided_frontier(grids["hawq_v2"])
        for name, w in weights.items():
            grids[name] = layer_candidate_grid(model, list(w), rank_fracs, b_choices)
            fronts[name] = guided_frontier(grids[name])

        cost_min = min(p[0] for p in fronts["uniform"])
        cost_max = max(p[0] for p in fronts["uniform"])
        for B in np.linspace(cost_min, cost_max, n_budgets):
            picks = {k: (best_under_budget_repaired(fronts[k], grids[k], B) if k in grids
                         else best_under_budget(fronts[k], B))
                     for k in SCHEMES}
            if any(v is None for v in picks.values()):
                continue
            row = {"dataset": args.dataset, "seed": seed, "budget": float(B),
                   "budget_pct": 100.0 * B / cost_max, "n_score": n_score}
            for k, pk in picks.items():
                ev = evaluate_allocation(model, pk[2], eval_x, calib_x, acc_loader, device,
                                         pic, pct, "op_decomposed")
                row[f"{k}_acc"] = ev["acc"]
            rows.append(row)
            print("[ABL] seed={} B={:>5.1f}%  ".format(seed, row["budget_pct"])
                  + " ".join(f"{k}={row[f'{k}_acc']:.3f}" for k in SCHEMES), flush=True)
        print(f"[ABL] seed={seed} done in {time.time() - t0:.0f}s", flush=True)

    if not rows:
        return
    path = results_dir() / f"ablation_seeds_{args.dataset}.csv"
    fields = ["dataset", "seed", "budget", "budget_pct", "n_score"] + \
             [f"{k}_acc" for k in SCHEMES]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})

    print(f"\n[ABL] {args.dataset}: mean +- s.d. over {len(args.seeds)} retrainings")
    by = {}
    for r in rows:
        by.setdefault(round(r["budget_pct"], 1), []).append(r)
    for p in sorted(by):
        cells = []
        for k in SCHEMES:
            v = np.array([x[f"{k}_acc"] for x in by[p]])
            cells.append(f"{k}={v.mean():.3f}+-{v.std():.3f}")
        print(f"[ABL]  {p:5.1f}%  " + "  ".join(cells))
    print("[ABL] wrote", path)


if __name__ == "__main__":
    main()
