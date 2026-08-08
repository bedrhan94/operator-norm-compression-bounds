"""Wall-clock cost of allocating.

The paper sells the allocator on needing no data and no gradients. That claim deserves a
number: how long does building the candidate grid actually take, against the L forward-pass
probes the oracle needs and the double-backward the Hessian baseline needs?

    python experiments/allocation_cost.py --deep

Writes results/allocation_cost{suffix}.csv.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (apply_variant, build_trainable, checkpoint_path, device_from,
                    get_analysis_model, get_datasets, load_experiment_config,
                    variant_suffix, write_csv)
from experiment_c import empirical_layer_weights, layer_candidate_grid
from hessian_baseline import hutchinson_traces
from src.bounds import calibrate_H, compute_sensitivities
from src.data import tensor_batch
from src.utils import results_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    cfg = load_experiment_config(args.config)
    if args.deep:
        apply_variant(cfg, deep=True)
    device = device_from(cfg)
    model, _ = get_analysis_model(cfg, device, require_checkpoint=True)
    _, test_set = get_datasets(cfg)
    half = len(test_set) // 2
    calib_x, _ = tensor_batch(Subset(test_set, range(half)), cfg["calibration_size"], seed=23)

    ec = cfg.get("experiment_c", {})
    rank_fracs = ec.get("rank_fracs", [0.1, 0.2, 0.35, 0.5, 0.7, 1.0])
    b_choices = ec.get("b_choices", [2, 3, 4, 6, 8])
    L = model.num_layers
    flat = np.ones(L)

    def timeit(fn, n):
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            if device.type == "cuda":
                torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        return float(np.median(ts))

    # ours: build the candidate grid (one SVD per layer, reused across candidates)
    t_ours = timeit(lambda: layer_candidate_grid(model, list(flat), rank_fracs, b_choices),
                    args.repeats)

    # oracle: L single-layer probes over the calibration batch
    eval_x = calib_x.to(device)
    t_oracle = timeit(lambda: empirical_layer_weights(model, eval_x, 0.5, 4, device),
                      args.repeats)

    # S_i: activation radii + power-iterated operator norms
    from common import pic_from
    pic = pic_from(cfg)
    def s_cost():
        calib = calibrate_H(model, weights=None, data=calib_x,
                            percentile=cfg["percentile"], device=device)
        compute_sensitivities(model, calib, pic=pic)
    t_S = timeit(s_cost, 1)

    # Hessian traces
    net = build_trainable(cfg)
    st = torch.load(checkpoint_path(cfg), map_location="cpu")
    net.load_state_dict(st["model"] if "model" in st else st)
    net = net.to(device)
    hl = DataLoader(Subset(test_set, range(min(1024, half))), batch_size=128)
    t_hess = timeit(lambda: hutchinson_traces(net, hl, device, n_samples=16, max_batches=8), 1)

    rows = [{"method": "ours (candidate grid, weights only)", "seconds": t_ours,
             "needs_data": "no"},
            {"method": "oracle (L per-layer probes)", "seconds": t_oracle, "needs_data": "yes"},
            {"method": "S_i (radii + power iteration)", "seconds": t_S, "needs_data": "yes"},
            {"method": "Hessian traces (Hutchinson)", "seconds": t_hess, "needs_data": "yes"}]
    for r in rows:
        print(f"[COST] {r['method']:42s} {r['seconds']:8.2f} s   data={r['needs_data']}")
    print(f"[COST] oracle / ours = {t_oracle / t_ours:.2f}x   "
          f"hessian / ours = {t_hess / t_ours:.2f}x")
    print("[COST] wrote", write_csv(results_dir() / f"allocation_cost{variant_suffix(cfg)}.csv",
                                    rows))


if __name__ == "__main__":
    main()
