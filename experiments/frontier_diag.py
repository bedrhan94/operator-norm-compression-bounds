"""Is the tight-budget collapse a property of the weighting, or of the frontier construction?

allocation_seeds.py shows the probing oracle collapsing on one CIFAR-10 retraining at the
tightest budget, and oracle_spread.py rules out the magnitude-spread explanation (the oracle
weights span only ~1.2 orders). The remaining suspect is the solver: guided_frontier() sweeps
the Lagrange multiplier over a FIXED logspace grid, and best_under_budget() then takes the
feasible point of least objective. If the grid is coarse where the budget lands, the selected
allocation can sit far below the budget -- spending less than allowed and losing accuracy for
no reason. That would be an artefact of our frontier construction, not a property of the
weighting, and it would threaten the main result too.

This prints, for each weighting and each budget, how much of the budget the selected
allocation actually uses.

    python experiments/frontier_diag.py --dataset cifar10 --seeds 0 1 2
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

from common import load_experiment_config, pic_from
from experiment_c import (best_under_budget, empirical_layer_weights, guided_frontier,
                          layer_candidate_grid, uniform_candidates)
from src.bounds import calibrate_H, compute_sensitivities
from src.data import get_datasets, tensor_batch
from src.models import AnalysisModel, VGGConfig, build_vgg
from src.utils import get_device

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--dataset", default="cifar10")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    cfg = load_experiment_config(args.config)
    cfg["model"] = {"arch": "deep"}
    device = get_device()
    _, test_set = get_datasets(root="./data", dataset=args.dataset, download=True)
    half = max(1, len(test_set) // 2)
    calib_x, _ = tensor_batch(Subset(test_set, range(half)), cfg["calibration_size"], seed=23)
    pic = pic_from(cfg)
    pct = cfg["percentile"]
    ec = cfg.get("experiment_c", {})
    rank_fracs = ec.get("rank_fracs", [0.1, 0.2, 0.35, 0.5, 0.7, 1.0])
    b_choices = ec.get("b_choices", [2, 3, 4, 6, 8])

    for seed in args.seeds:
        ckpt = ROOT / "checkpoints" / f"alloc_seed_{args.dataset}_{seed}.pt"
        if not ckpt.exists():
            print(f"[FD] missing {ckpt.name}")
            continue
        net = build_vgg(VGGConfig.deep())
        state = torch.load(ckpt, map_location="cpu")
        net.load_state_dict(state["model"] if "model" in state else state)
        model = AnalysisModel.from_sequential(net.to(device).eval(), input_size=32,
                                              in_channels=3).to(device)
        calib = calibrate_H(model, weights=None, data=calib_x, percentile=pct, device=device)
        S = np.array(compute_sensitivities(model, calib, pic=pic).S)
        emp = np.array(empirical_layer_weights(model, calib_x, 0.5, 4, device))
        flat = np.ones_like(S)

        uni = uniform_candidates(model, S, rank_fracs, b_choices)
        cost_min = min(p[0] for p in uni)
        cost_max = max(p[0] for p in uni)
        budgets = np.linspace(cost_min, cost_max, int(ec.get("n_budgets", 8)))

        fronts = {"flat": guided_frontier(layer_candidate_grid(model, list(flat),
                                                               rank_fracs, b_choices)),
                  "oracle": guided_frontier(layer_candidate_grid(model, list(emp),
                                                                 rank_fracs, b_choices))}
        print(f"\n[FD] {args.dataset} seed={seed}: budget utilisation "
              f"(cost of chosen allocation / budget)")
        for B in budgets[:4]:
            line = f"[FD]   B={100 * B / cost_max:>5.1f}%  "
            for name, fr in fronts.items():
                pick = best_under_budget(fr, B)
                if pick is None:
                    line += f"{name}=infeasible  "
                else:
                    line += f"{name}={100 * pick[0] / B:>5.1f}%  "
            # how many distinct frontier costs fall under this budget?
            n_feas = {k: sum(1 for p in fr if p[0] <= B) for k, fr in fronts.items()}
            line += f"| feasible frontier pts: {n_feas}"
            print(line, flush=True)


if __name__ == "__main__":
    main()
