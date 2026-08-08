"""Convergence check for the Hutchinson Hessian-trace estimates (baseline fairness).

The Hessian baseline of hessian_baseline.py weights layers by tr(H_i)/n_i estimated from a
finite number of Rademacher probes. If those estimates have not converged, the baseline is
handicapped by estimator noise rather than by its objective, and the comparison is unfair.
This script recomputes the traces at increasing sample budgets and reports how much the
per-layer values and, more importantly, their ORDERING still move -- the ordering is what
the knapsack actually consumes.

    python experiments/trace_convergence.py --deep

Writes results/trace_convergence{suffix}.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (apply_variant, build_trainable, checkpoint_path, device_from,
                    get_datasets, load_experiment_config, variant_suffix, write_csv)
from hessian_baseline import hutchinson_traces
from src.utils import results_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--svhn", action="store_true")
    ap.add_argument("--schedule", type=int, nargs="+", default=[2, 4, 8, 16, 32],
                    help="probes per batch to test (batches fixed at 8)")
    args = ap.parse_args()

    cfg = load_experiment_config(args.config)
    if args.deep:
        apply_variant(cfg, deep=True)
    if args.svhn:
        cfg["checkpoint"] = "checkpoints/vgg_deep_svhn.pt"
        cfg["output_suffix"] = "_deep_svhn"
        cfg.setdefault("data", {})["dataset"] = "svhn"

    device = device_from(cfg)
    _, test_set = get_datasets(cfg)
    half = max(1, len(test_set) // 2)
    calib_pool = Subset(test_set, range(half))
    loader = DataLoader(Subset(calib_pool, range(min(1024, len(calib_pool)))),
                        batch_size=128, shuffle=False)

    net = build_trainable(cfg)
    state = torch.load(checkpoint_path(cfg), map_location="cpu")
    net.load_state_dict(state["model"] if "model" in state else state)
    net = net.to(device)

    ref = None
    rows = []
    for n_probes in args.schedule:
        t = np.array(hutchinson_traces(net, loader, device, n_samples=n_probes,
                                       max_batches=8, seed=0))
        row = {"probes": n_probes, "samples": n_probes * 8,
               "spread_orders": float(np.log10(t.max() / max(t.min(), 1e-30)))}
        if ref is not None:
            rel = np.abs(t - ref) / np.maximum(ref, 1e-30)
            row["max_rel_change"] = float(rel.max())
            row["median_rel_change"] = float(np.median(rel))
            row["spearman_vs_prev"] = float(spearmanr(t, ref).correlation)
        rows.append(row)
        print(f"[CONV] probes={n_probes:>3d} ({n_probes * 8} samples)  "
              + (f"max drift={row.get('max_rel_change', float('nan')):.3f}  "
                 f"median={row.get('median_rel_change', float('nan')):.3f}  "
                 f"rank corr vs prev={row.get('spearman_vs_prev', float('nan')):.4f}"
                 if ref is not None else "(reference)"), flush=True)
        ref = t

    path = write_csv(results_dir() / f"trace_convergence{variant_suffix(cfg)}.csv", rows)
    print("[CONV] wrote", path)
    print("[CONV] The knapsack consumes the ordering, so the rank correlation between "
          "successive budgets is the quantity that matters.")


if __name__ == "__main__":
    main()
