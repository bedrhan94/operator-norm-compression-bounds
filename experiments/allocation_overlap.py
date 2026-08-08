"""Do ours and the oracle actually choose different allocations?

The paper's central claim is a null one: the probing oracle does not beat the data-free
allocator. That claim is only interesting if the two select DIFFERENT allocations and still
land on the same accuracy. If the candidate grid forced a single solution, the null result
would be a statement about the grid, not about the weighting.

This measures, per seed and budget, how many of the L layers receive an identical (k, b)
under the two objectives.

    python experiments/allocation_overlap.py --dataset cifar10 --seeds 0 1 2 3 4 5

Writes results/allocation_overlap_{dataset}.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import load_experiment_config, pic_from, write_csv
from experiment_c import (empirical_layer_weights, guided_frontier, layer_candidate_grid,
                          uniform_candidates)
from knapsack_repair import best_under_budget_repaired
from src.bounds import calibrate_H, compute_sensitivities
from src.data import get_datasets, tensor_batch
from src.models import AnalysisModel, VGGConfig, build_vgg
from src.utils import get_device, results_dir

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "svhn"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    args = ap.parse_args()

    cfg = load_experiment_config(args.config)
    cfg["model"] = {"arch": "deep"}
    device = get_device()
    ec = cfg.get("experiment_c", {})
    rank_fracs = ec.get("rank_fracs", [0.1, 0.2, 0.35, 0.5, 0.7, 1.0])
    b_choices = ec.get("b_choices", [2, 3, 4, 6, 8])
    n_budgets = int(ec.get("n_budgets", 8))

    _, test_set = get_datasets(root="./data", dataset=args.dataset, download=True)
    half = max(1, len(test_set) // 2)
    calib_x, _ = tensor_batch(Subset(test_set, range(half)), cfg["calibration_size"], seed=23)

    rows = []
    for seed in args.seeds:
        ck = ROOT / "checkpoints" / f"alloc_seed_{args.dataset}_{seed}.pt"
        if not ck.exists():
            print(f"[OVL] missing {ck.name}")
            continue
        net = build_vgg(VGGConfig.deep())
        st = torch.load(ck, map_location="cpu")
        net.load_state_dict(st["model"] if "model" in st else st)
        model = AnalysisModel.from_sequential(net.to(device).eval(), input_size=32,
                                              in_channels=3).to(device)
        calib = calibrate_H(model, weights=None, data=calib_x,
                            percentile=cfg["percentile"], device=device)
        S = np.array(compute_sensitivities(model, calib, pic=pic_from(cfg)).S)
        emp = np.array(empirical_layer_weights(model, calib_x, 0.5, 4, device))

        g_f = layer_candidate_grid(model, list(np.ones_like(S)), rank_fracs, b_choices)
        g_o = layer_candidate_grid(model, list(emp), rank_fracs, b_choices)
        f_f, f_o = guided_frontier(g_f), guided_frontier(g_o)
        uni = uniform_candidates(model, S, rank_fracs, b_choices)
        cmin, cmax = min(p[0] for p in uni), max(p[0] for p in uni)

        for B in np.linspace(cmin, cmax, n_budgets):
            a = best_under_budget_repaired(f_f, g_f, B)
            o = best_under_budget_repaired(f_o, g_o, B)
            if a is None or o is None:
                continue
            ka = [(c["k"], c["b"]) for c in a[2]]
            ko = [(c["k"], c["b"]) for c in o[2]]
            same = sum(x == y for x, y in zip(ka, ko))
            rows.append({"dataset": args.dataset, "seed": seed,
                         "budget_pct": 100.0 * B / cmax,
                         "n_layers": len(ka), "identical": same,
                         "differing": len(ka) - same})
            print(f"[OVL] {args.dataset} seed={seed} B={100*B/cmax:>5.1f}%  "
                  f"identical {same}/{len(ka)}", flush=True)

    if rows:
        path = write_csv(results_dir() / f"allocation_overlap_{args.dataset}.csv", rows)
        binding = [r for r in rows if 10 < r["budget_pct"] < 40]
        if binding:
            d = np.array([r["differing"] for r in binding])
            print(f"\n[OVL] at binding budgets (10-40%): {d.mean():.1f} of "
                  f"{binding[0]['n_layers']} layers differ on average "
                  f"(min {d.min()}, max {d.max()})")
        print("[OVL] wrote", path)


if __name__ == "__main__":
    main()
