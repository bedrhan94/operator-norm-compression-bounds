"""HAWQ-V2-style Hessian-aware allocation baseline.

The manuscript compares the data-free knapsack against uniform allocation and against an
oracle built from measured per-layer sensitivity. Neither is a published method. This adds
one: a Hessian-aware weight in the sense of HAWQ-V2 (Dong et al., 2019), which weights each
layer by the average Hessian trace of the loss w.r.t. that layer's weights, estimated by
Hutchinson's method:

    tr(H_i) / n_i ~= E_v [ v^T H_i v ] ,   v ~ Rademacher,

computed with a double-backward through the loss on calibration data. The weight enters the
SAME knapsack, over the SAME candidate grid and the SAME budgets, so the comparison isolates
the weighting; only the objective weight w_i differs.

This is the like-for-like competitor the data-free allocator has to stand next to: it needs
labelled calibration data and backward passes, which the proposed allocator does not.

    python experiments/hessian_baseline.py --deep                 # CIFAR-10
    python experiments/hessian_baseline.py --deep --svhn          # SVHN

Writes results/hessian_baseline{suffix}.csv with accuracy per budget for
{uniform, flat (ours), hessian, oracle}, plus the estimated traces.

Needs a GPU for a sensible runtime (double-backward over the calibration set).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import rankdata
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (apply_variant, build_trainable, checkpoint_path, device_from,
                    get_analysis_model, get_datasets, load_experiment_config,
                    pic_from, variant_suffix, write_csv)
from experiment_c import (best_under_budget, empirical_layer_weights, evaluate_allocation,
                          guided_frontier, layer_candidate_grid, uniform_candidates)
from knapsack_repair import best_under_budget_repaired
from src.bounds import calibrate_H, compute_sensitivities
from src.data import tensor_batch
from src.utils import results_dir, set_seed


def hawq_v2_grid(model, traces, rank_fracs, b_choices):
    """Faithful HAWQ-V2 objective on the same (k, b) grid.

    HAWQ-V2 (Dong et al., 2019) scores a candidate by

        Omega_i = tr(H_i)/n_i * || W_i - W_hat_i ||_F^2 ,

    i.e. the average Hessian trace times the SQUARED FROBENIUS perturbation -- not the
    first-power operator-norm term this paper's allocator uses. Weighting our error term by
    the trace (the ``hessian`` scheme) is therefore a hybrid, not HAWQ-V2. This function
    builds the real thing so the comparison is against the published objective rather than
    against an adaptation of it. Cost and grid are identical, so only the objective differs.
    """
    from src.compress import QuantBits, compress_layer

    specs = model.layer_specs()
    grids = []
    for i, s in enumerate(specs):
        m, n = s.matrix_shape
        rmax = min(m, n)
        W = s.weight.detach()
        cands, seen = [], set()
        for rf in rank_fracs:
            k = max(1, min(round(rf * rmax), rmax))
            if k in seen:
                continue
            seen.add(k)
            for b in b_choices:
                cl = compress_layer(W, s.kind, k, QuantBits.uniform(b), index=i)
                fro2 = float(torch.linalg.norm((W - cl.quant_weight).reshape(-1)) ** 2)
                cands.append({"layer": i, "k": k, "b": b,
                              "cost": float(b * k * (m + n + 1)),
                              "value": float(traces[i]) * fro2})
        grids.append(cands)
    return grids


def weight_modules(net: nn.Sequential) -> List[nn.Module]:
    """Conv/Linear modules in forward order -- the same order as AnalysisModel.layer_specs()."""
    return [m for m in net.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def hutchinson_traces(net: nn.Sequential, loader, device, n_samples: int = 16,
                      max_batches: int = 8, seed: int = 0) -> List[float]:
    """Average Hessian trace per weight layer, tr(H_i)/n_i, by Hutchinson's estimator.

    For each batch we form the loss, take a create_graph gradient, then for each Rademacher
    probe v compute d(g . v)/dw = H v and accumulate v^T H v. Normalising by the parameter
    count gives the *average* trace, which is what HAWQ-V2 uses so that layers of different
    sizes are comparable.
    """
    set_seed(seed)
    mods = weight_modules(net)
    params = [m.weight for m in mods]
    loss_fn = nn.CrossEntropyLoss()
    acc = [0.0 for _ in params]
    n_batches = 0

    net.eval()
    for bi, (x, y) in enumerate(loader):
        if bi >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        net.zero_grad(set_to_none=True)
        loss = loss_fn(net(x), y)
        grads = torch.autograd.grad(loss, params, create_graph=True)
        for _ in range(n_samples):
            vs = [torch.randint_like(p, high=2, dtype=torch.float32).mul_(2).sub_(1)
                  for p in params]
            gv = sum((g * v).sum() for g, v in zip(grads, vs))
            Hvs = torch.autograd.grad(gv, params, retain_graph=True)
            for i, (Hv, v) in enumerate(zip(Hvs, vs)):
                acc[i] += float((Hv * v).sum().item())
        n_batches += 1
        print(f"[HESS] batch {bi + 1}/{max_batches} done", flush=True)

    denom = max(1, n_batches * n_samples)
    traces = [a / denom / p.numel() for a, p in zip(acc, params)]
    # Curvature is a magnitude; tiny negatives are estimator noise around zero.
    return [abs(t) for t in traces]


def run(cfg, args):
    set_seed(cfg["seed"])
    device = device_from(cfg)
    model, loaded = get_analysis_model(cfg, device, require_checkpoint=True)
    print(f"[HESS] model on {device}; loaded={loaded}; layers={model.num_layers}", flush=True)

    train_set, test_set = get_datasets(cfg)
    pic = pic_from(cfg)
    pct = cfg["percentile"]
    ec = cfg.get("experiment_c", {})
    rank_fracs = ec.get("rank_fracs", [0.1, 0.2, 0.35, 0.5, 0.7, 1.0])
    b_choices = ec.get("b_choices", [2, 3, 4, 6, 8])
    n_budgets = int(ec.get("n_budgets", 8))
    acc_size = int(args.acc_size or ec.get("accuracy_size", 2000))

    n = len(test_set)
    half = max(1, n // 2)
    calib_pool = Subset(test_set, range(half))
    score_pool = Subset(test_set, range(half, n))
    calib_x, _ = tensor_batch(calib_pool, cfg["calibration_size"], seed=23)
    eval_x, _ = tensor_batch(score_pool, cfg["eval_size"], seed=11)
    eval_x = eval_x.to(device)
    acc_loader = DataLoader(Subset(score_pool, range(min(acc_size, len(score_pool)))),
                            batch_size=128)

    # Hessian traces need labels: use the calibration half (never the scoring half).
    hess_loader = DataLoader(Subset(calib_pool, range(min(1024, len(calib_pool)))),
                             batch_size=128, shuffle=False)
    trainable = build_trainable(cfg)
    state = torch.load(checkpoint_path(cfg), map_location="cpu")
    trainable.load_state_dict(state["model"] if "model" in state else state)
    trainable = trainable.to(device)

    t0 = time.time()
    print("[HESS] estimating Hessian traces (Hutchinson) ...", flush=True)
    traces = hutchinson_traces(trainable, hess_loader, device,
                               n_samples=args.probes, max_batches=args.batches)
    print(f"[HESS] traces done in {time.time() - t0:.0f}s", flush=True)
    for i, t in enumerate(traces):
        print(f"[HESS]   layer {i:>2d}  avg tr(H)/n = {t:.6e}", flush=True)

    calib = calibrate_H(model, weights=None, data=calib_x, percentile=pct, device=device)
    S = np.array(compute_sensitivities(model, calib, pic=pic).S)
    emp = np.array(empirical_layer_weights(model, calib_x, 0.5, 4, device))
    hess = np.array(traces, dtype=float)
    if len(hess) != model.num_layers:
        raise RuntimeError(f"trace count {len(hess)} != layer count {model.num_layers}")
    flat = np.ones_like(S)

    # The raw traces span several orders of magnitude, which is exactly the regime where a
    # magnitude-weighted knapsack degenerates (the raw-S_i collapse of the ablation). Reporting
    # only the raw variant would set up a strawman, so the Hessian weighting gets the same
    # spread-compressing transforms the surrogate got, and we report the best of them.
    hess_log = np.log(np.maximum(hess, 1e-30))
    hess_log = hess_log - hess_log.min() + 1.0     # keep weights positive
    hess_rank = rankdata(hess)

    schemes = {"uniform": None, "flat": flat, "hawq_v2": "hawq", "hessian": hess,
               "hessian_log": hess_log, "hessian_rank": hess_rank, "empirical": emp}
    fronts, grids = {}, {}
    for name, w in schemes.items():
        if name == "uniform":
            fronts[name] = uniform_candidates(model, S, rank_fracs, b_choices)
        elif name == "hawq_v2":
            grids[name] = hawq_v2_grid(model, traces, rank_fracs, b_choices)
            fronts[name] = guided_frontier(grids[name])
        else:
            grids[name] = layer_candidate_grid(model, list(w), rank_fracs, b_choices)
            fronts[name] = guided_frontier(grids[name])

    cost_min = min(p[0] for p in fronts["uniform"])
    cost_max = max(p[0] for p in fronts["uniform"])
    budgets = np.linspace(cost_min, cost_max, n_budgets)

    rows = []
    for B in budgets:
        picks = {k: (best_under_budget_repaired(fronts[k], grids[k], B) if k in grids
                     else best_under_budget(fronts[k], B))
                 for k in schemes}
        if any(v is None for v in picks.values()):
            continue
        row = {"budget": float(B), "budget_pct": 100.0 * B / cost_max,
               "acc_size": acc_size}
        for k, pk in picks.items():
            ev = evaluate_allocation(model, pk[2], eval_x, calib_x, acc_loader, device,
                                     pic, pct, "op_decomposed")
            row[f"{k}_acc"] = ev["acc"]
        rows.append(row)
        print("[HESS] B={:>5.1f}%  ".format(row["budget_pct"])
              + "  ".join(f"{k}={row[f'{k}_acc']:.4f}" for k in schemes), flush=True)

    sfx = variant_suffix(cfg)
    path = write_csv(results_dir() / f"hessian_baseline{sfx}.csv", rows)
    tpath = write_csv(results_dir() / f"hessian_traces{sfx}.csv",
                      [{"layer": i, "avg_trace": t} for i, t in enumerate(traces)])
    print("[HESS] wrote", path, "and", tpath, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--svhn", action="store_true")
    ap.add_argument("--probes", type=int, default=16, help="Hutchinson probes per batch")
    ap.add_argument("--batches", type=int, default=8, help="calibration batches for the trace")
    ap.add_argument("--acc-size", type=int, default=None, dest="acc_size")
    args = ap.parse_args()

    cfg = load_experiment_config(args.config)
    if args.deep:
        apply_variant(cfg, deep=True)
    if args.svhn:
        cfg["checkpoint"] = "checkpoints/vgg_deep_svhn.pt"
        cfg["output_suffix"] = "_deep_svhn"
        cfg.setdefault("data", {})["dataset"] = "svhn"
    run(cfg, args)


if __name__ == "__main__":
    main()
