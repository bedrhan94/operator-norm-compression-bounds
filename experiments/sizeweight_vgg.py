"""Is the size-weighted objective better everywhere, or only on ResNet?

resnet_sizefix.py showed that weighting err_i by layer parameter count recovers much of the
ResNet-20 failure. That raises the obvious question: if it is better there and no worse on
VGG, the paper should be proposing THAT objective, not the unweighted one.

This runs the same comparison on the VGG settings where the unweighted objective is already
equivalent to the oracle -- CIFAR-10, SVHN, CIFAR-100 -- reusing the cached seed checkpoints.
Only w_i differs; grid, budgets, solver and evaluation are identical.

    python experiments/sizeweight_vgg.py --dataset cifar10 --seeds 0 1 2

Writes results/sizeweight_{dataset}.csv.
"""
from __future__ import annotations

import argparse
import collections
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import load_experiment_config, pic_from
from experiment_c import (best_under_budget, empirical_layer_weights, evaluate_allocation,
                          guided_frontier, layer_candidate_grid, uniform_candidates)
from knapsack_repair import best_under_budget_repaired
from src.bounds import calibrate_H, compute_sensitivities
from src.data import get_datasets, tensor_batch
from src.models import AnalysisModel, VGGConfig, build_vgg
from src.utils import get_device, results_dir

ROOT = Path(__file__).resolve().parent.parent
SCHEMES = ["uniform", "flat", "size", "sqrt", "empirical"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment_c_dense.yaml")
    ap.add_argument("--dataset", default="cifar10",
                    choices=["cifar10", "cifar100", "svhn"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    cfg = load_experiment_config(args.config)
    cfg["model"] = {"arch": "deep"}
    device = get_device()
    pic = pic_from(cfg)
    pct = cfg["percentile"]
    ec = cfg.get("experiment_c", {})
    rank_fracs = ec.get("rank_fracs", [0.1, 0.2, 0.35, 0.5, 0.7, 1.0])
    b_choices = ec.get("b_choices", [2, 3, 4, 6, 8])
    n_budgets = int(ec.get("n_budgets", 15))

    _, test_set = get_datasets(root="./data", dataset=args.dataset, download=True)
    half = max(1, len(test_set) // 2)
    calib_pool = Subset(test_set, range(half))
    score_pool = Subset(test_set, range(half, len(test_set)))
    calib_x, _ = tensor_batch(calib_pool, cfg["calibration_size"], seed=23)
    eval_x, _ = tensor_batch(score_pool, cfg["eval_size"], seed=11)
    eval_x = eval_x.to(device)
    acc_loader = DataLoader(score_pool, batch_size=128)

    rows = []
    for seed in args.seeds:
        ckpt = ROOT / "checkpoints" / f"alloc_seed_{args.dataset}_{seed}.pt"
        if not ckpt.exists():
            print(f"[SW] missing {ckpt.name}", flush=True)
            continue
        t0 = time.time()
        vcfg = VGGConfig.deep()
        vcfg.num_classes = 100 if args.dataset == "cifar100" else 10
        net = build_vgg(vcfg)
        st = torch.load(ckpt, map_location="cpu")
        net.load_state_dict(st["model"] if "model" in st else st)
        model = AnalysisModel.from_sequential(net.to(device).eval(), input_size=32,
                                              in_channels=3).to(device)

        specs = model.layer_specs()
        params = np.array([m * n for m, n in (s.matrix_shape for s in specs)], dtype=float)
        calib = calibrate_H(model, weights=None, data=calib_x, percentile=pct, device=device)
        S = np.array(compute_sensitivities(model, calib, pic=pic).S)
        emp = np.array(empirical_layer_weights(model, calib_x, 0.5, 4, device))

        weights = {"flat": np.ones_like(S),
                   "size": params / params.max(),
                   "sqrt": np.sqrt(params) / np.sqrt(params).max(),
                   "empirical": emp}
        fronts, grids = {}, {}
        fronts["uniform"] = uniform_candidates(model, S, rank_fracs, b_choices)
        for k, w in weights.items():
            grids[k] = layer_candidate_grid(model, list(w), rank_fracs, b_choices)
            fronts[k] = guided_frontier(grids[k])

        cost_max = max(p[0] for p in fronts["uniform"])
        cost_min = min(p[0] for p in fronts["uniform"])
        for B in np.linspace(cost_min, cost_max, n_budgets):
            picks = {k: (best_under_budget_repaired(fronts[k], grids[k], B) if k in grids
                         else best_under_budget(fronts[k], B))
                     for k in SCHEMES}
            if any(v is None for v in picks.values()):
                continue
            row = {"dataset": args.dataset, "seed": seed,
                   "budget_pct": 100.0 * B / cost_max}
            for k, pk in picks.items():
                ev = evaluate_allocation(model, pk[2], eval_x, calib_x, acc_loader, device,
                                         pic, pct, "op_decomposed")
                row[k] = ev["acc"]
            rows.append(row)
            print("[SW] seed={} B={:>5.1f}%  ".format(seed, row["budget_pct"])
                  + " ".join(f"{k}={row[k]:.4f}" for k in SCHEMES), flush=True)
        print(f"[SW] seed={seed} done in {time.time() - t0:.0f}s", flush=True)

    if not rows:
        return
    path = results_dir() / f"sizeweight_{args.dataset}.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    by = collections.defaultdict(list)
    for r in rows:
        by[round(r["budget_pct"], 1)].append(r)
    print(f"\n[SW] {args.dataset}: mean over {len(args.seeds)} retrainings")
    print("[SW] budget   " + "  ".join(f"{k:>16s}" for k in SCHEMES))
    for p in sorted(by):
        g = by[p]
        cells = []
        for k in SCHEMES:
            v = np.array([x[k] for x in g])
            cells.append(f"{v.mean():.4f}+-{v.std():.4f}")
        print(f"[SW]  {p:5.1f}%   " + "  ".join(cells))
    print("[SW] wrote", path)


if __name__ == "__main__":
    main()
