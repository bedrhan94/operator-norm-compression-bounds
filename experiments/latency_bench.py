"""Wall-clock latency of the allocated networks.

The manuscript budgets stored bits and counts multiply-accumulates analytically. Neither
tells you what the allocation does to inference time, and the MAC accounting already warns
that the factorized form can compute MORE than the dense one at high budgets. This script
measures it, by actually building the factorized network and timing it.

Each rank-k layer is realised as two real operators rather than a dense matrix:
  conv   W (out, in*kh*kw) ~= U_k (out,k) V_k^T (k, in*kh*kw)
         -> conv2d with V_k^T reshaped to (k, in, kh, kw), then 1x1 conv2d with U_k
  linear -> two nn.Linear
so the timing reflects the deployment the paper describes, not a simulation of it.

Weights are dequantized to FP32: the point is the cost of the FACTORIZED STRUCTURE. Sub-byte
integer kernels are not available on this hardware, which is itself part of the answer -- and
is why the paper claims a storage budget, not a speedup.

    python experiments/latency_bench.py --deep [--svhn] [--device cpu]

Writes results/latency{suffix}.csv.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (apply_variant, get_analysis_model, load_experiment_config,
                    variant_suffix, write_csv)
from knapsack_repair import repair
from memory_accounting import _svd_cache, best_under, build_grid, frontier, uniform_points
from src.utils import results_dir


def factorized_conv(spec, U_k, s_k, V_k) -> nn.Sequential:
    """(k,in,kh,kw) conv followed by a (out,k,1,1) pointwise conv."""
    out_ch, in_ch, kh, kw = spec.weight.shape
    k = U_k.shape[1]
    first = nn.Conv2d(in_ch, k, kernel_size=(kh, kw), stride=spec.stride,
                      padding=spec.padding, bias=False)
    second = nn.Conv2d(k, out_ch, kernel_size=1, bias=spec.bias is not None)
    with torch.no_grad():
        # rows of V_k^T scaled by sigma, reshaped back to a conv kernel
        first.weight.copy_((V_k * s_k.unsqueeze(0)).t().reshape(k, in_ch, kh, kw).float())
        second.weight.copy_(U_k.reshape(out_ch, k, 1, 1).float())
        if spec.bias is not None:
            second.bias.copy_(spec.bias.float())
    return nn.Sequential(first, second)


def factorized_linear(spec, U_k, s_k, V_k) -> nn.Sequential:
    out_f, in_f = spec.matrix_shape
    k = U_k.shape[1]
    first = nn.Linear(in_f, k, bias=False)
    second = nn.Linear(k, out_f, bias=spec.bias is not None)
    with torch.no_grad():
        first.weight.copy_((V_k * s_k.unsqueeze(0)).t().float())
        second.weight.copy_(U_k.float())
        if spec.bias is not None:
            second.bias.copy_(spec.bias.float())
    return nn.Sequential(first, second)


def build_network(model, cache, alloc, factorized: bool) -> nn.Sequential:
    """Rebuild the BN-folded chain as real nn.Modules, weight layers optionally factorized.

    AnalysisModel.ops are plain dataclasses (ConvOp / ReLUOp / ...), not nn.Modules, so the
    timed network is reconstructed here from them.
    """
    from src.models import ConvOp, FlattenOp, LinearOp, MaxPoolOp, ReLUOp

    mods: list[nn.Module] = []
    specs = model.layer_specs()
    wl = 0
    for op in model.ops:
        if isinstance(op, (ConvOp, LinearOp)):
            spec = specs[wl]
            entry = cache[wl]
            if factorized:
                k = alloc[wl]["k"]
                U_k = entry["U"][:, :k].contiguous()
                s_k = entry["S"][:k].contiguous()
                V_k = entry["V"][:, :k].contiguous()
                mods.append(factorized_conv(spec, U_k, s_k, V_k) if spec.kind == "conv"
                            else factorized_linear(spec, U_k, s_k, V_k))
            elif spec.kind == "conv":
                oc, ic, kh, kw = spec.weight.shape
                c = nn.Conv2d(ic, oc, (kh, kw), stride=spec.stride,
                              padding=spec.padding, bias=spec.bias is not None)
                with torch.no_grad():
                    c.weight.copy_(spec.weight.float())
                    if spec.bias is not None:
                        c.bias.copy_(spec.bias.float())
                mods.append(c)
            else:
                of, inf = spec.matrix_shape
                c = nn.Linear(inf, of, bias=spec.bias is not None)
                with torch.no_grad():
                    c.weight.copy_(spec.weight.reshape(of, inf).float())
                    if spec.bias is not None:
                        c.bias.copy_(spec.bias.float())
                mods.append(c)
            wl += 1
        elif isinstance(op, ReLUOp):
            mods.append(nn.ReLU(inplace=False))
        elif isinstance(op, MaxPoolOp):
            mods.append(nn.MaxPool2d(op.kernel, op.stride))
        elif isinstance(op, FlattenOp):
            mods.append(nn.Flatten())
        else:
            raise TypeError(f"unhandled op {type(op).__name__}")
    return nn.Sequential(*mods)


def time_net(net, x, device, warmup: int = 10, iters: int = 50) -> tuple:
    net = net.to(device).eval()
    x = x.to(device)
    cuda = device.type == "cuda"
    with torch.no_grad():
        for _ in range(warmup):
            net(x)
        if cuda:
            torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            net(x)
            if cuda:
                torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
    a = np.array(ts) * 1000.0
    return float(np.median(a)), float(a.std())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--svhn", action="store_true")
    ap.add_argument("--device", default=None, help="cuda | cpu (default: auto)")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    cfg = load_experiment_config(args.config)
    if args.deep:
        apply_variant(cfg, deep=True)
    if args.svhn:
        cfg["checkpoint"] = "checkpoints/vgg_deep_svhn.pt"
        cfg["output_suffix"] = "_deep_svhn"
        cfg.setdefault("data", {})["dataset"] = "svhn"

    device = torch.device(args.device) if args.device else \
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = get_analysis_model(cfg, torch.device("cpu"), require_checkpoint=True)
    print(f"[LAT] device={device} batch={args.batch} layers={model.num_layers}", flush=True)

    ec = cfg.get("experiment_c", {})
    rank_fracs = ec.get("rank_fracs", [0.1, 0.2, 0.35, 0.5, 0.7, 1.0])
    b_choices = ec.get("b_choices", [2, 3, 4, 6, 8])
    n_budgets = int(ec.get("n_budgets", 8))

    cache = _svd_cache(model)
    grids = build_grid(cache, rank_fracs, b_choices)
    front = frontier(grids)
    upts = uniform_points(grids, cache, rank_fracs, b_choices)
    budgets = np.linspace(min(upts), max(upts), n_budgets)

    x = torch.randn(args.batch, 3, 32, 32)
    dense = build_network(model, cache, None, factorized=False)
    d_med, d_sd = time_net(dense, x, device)
    print(f"[LAT] dense FP32: {d_med:.2f} ms (sd {d_sd:.2f})", flush=True)

    rows = []
    for B in budgets:
        pick = best_under(front, B)
        if pick is None:
            continue
        alloc = repair(pick[0], grids, B)
        net = build_network(model, cache, alloc, factorized=True)
        med, sd = time_net(net, x, device)
        mac_f = sum(a["k"] for a in alloc)  # placeholder, real ratio from memory_accounting
        rows.append({"budget_pct": 100.0 * B / max(budgets),
                     "device": str(device), "batch": args.batch,
                     "dense_ms": d_med, "factorized_ms": med, "sd_ms": sd,
                     "speedup": d_med / med})
        print("[LAT] B={:>5.1f}%  factorized {:>7.2f} ms (sd {:.2f})  speedup {:.2f}x".format(
            rows[-1]["budget_pct"], med, sd, rows[-1]["speedup"]), flush=True)

    path = write_csv(
        results_dir() / f"latency{variant_suffix(cfg)}_{device.type}.csv", rows)
    print("[LAT] wrote", path)


if __name__ == "__main__":
    main()
