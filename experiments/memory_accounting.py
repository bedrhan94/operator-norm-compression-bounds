"""Real storage and compute accounting for the data-free allocations.

The allocator's budget is the analytic bit count C_i = b_i k_i (m_i + n_i + 1). It is fair to ask
whether that proxy corresponds to bytes actually saved, and what the factorized
form costs in multiply-accumulates. This script answers both directly, on CPU, from the
weights alone -- no GPU, no training, no accuracy evaluation.

For each budget in the same sweep used by allocator_procedure.py it re-derives the flat
(data-free) allocation -- deterministic and weight-only, so it reproduces that run exactly
-- and then reports, per allocation:

  * analytic cost      sum_i b_i k_i (m_i + n_i + 1)          [what the knapsack optimises]
  * packed payload     the same count with the ACTUAL code width required, since the
                       symmetric quantizer's rounding edge can emit 2^b + 1 levels
  * scale overhead     3 FP32 scales per layer
  * dense FP32 bytes   the uncompressed baseline
  * MACs               factorized k(m+n)HW vs dense mnHW, per layer and total

    python experiments/memory_accounting.py --deep          # CIFAR-10 deep VGG-16
    python experiments/memory_accounting.py --deep --svhn   # SVHN deep VGG-16

Writes results/memory_accounting{suffix}.csv (per budget) and prints a per-layer
breakdown for the tightest budget.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (apply_variant, get_analysis_model, load_experiment_config,
                    variant_suffix, write_csv)
from knapsack_repair import repair
from src.compress import QuantBits, quantize_uniform
from src.utils import results_dir


def _svd_cache(model):
    """One SVD per layer, reused across every (k, b) candidate."""
    cache = []
    for s in model.layer_specs():
        M = s.weight.reshape(s.weight.shape[0], -1) if s.kind == "conv" else s.weight
        M = M.detach().to("cpu", torch.float64)
        U, S, Vh = torch.linalg.svd(M, full_matrices=False)
        cache.append({"U": U, "S": S, "V": Vh.t(), "m": M.shape[0], "n": M.shape[1],
                      "spec": s})
    return cache


def _code_width(A: torch.Tensor, bits: int) -> int:
    """Bits actually needed for the integer codes of the symmetric quantizer.

    quantize_uniform maps A -> round(A/s)*s with s = 2R/(2^b - 1) and R = max|A|, so the
    codes live in [-(2^b-1)/2, (2^b-1)/2] before rounding; round-half-away at the extreme
    can produce +-(2^b)/2, i.e. 2^b + 1 distinct levels, which does not fit in b bits.
    We measure the codes rather than assume.
    """
    R = float(A.abs().max())
    if bits <= 0 or R == 0.0:
        return bits
    s = 2.0 * R / (2 ** bits - 1)
    codes = torch.round(A / s)
    n_levels = int(codes.max().item() - codes.min().item()) + 1
    return max(1, math.ceil(math.log2(n_levels)))


def _eta_measured(entry, k: int, b: int) -> float:
    U_k = entry["U"][:, :k].contiguous()
    s_k = entry["S"][:k].contiguous()
    V_k = entry["V"][:, :k].contiguous()
    lowrank = (U_k * s_k.unsqueeze(0)) @ V_k.t()
    Qu, _ = quantize_uniform(U_k, b)
    Qs, _ = quantize_uniform(s_k, b)
    Qv, _ = quantize_uniform(V_k, b)
    quant = (Qu * Qs.unsqueeze(0)) @ Qv.t()
    return float(torch.linalg.matrix_norm(lowrank - quant, ord=2))


def _widths(entry, k: int, b: int) -> Dict[str, int]:
    U_k = entry["U"][:, :k].contiguous()
    s_k = entry["S"][:k].contiguous()
    V_k = entry["V"][:, :k].contiguous()
    return {"bU": _code_width(U_k, b), "bS": _code_width(s_k, b), "bV": _code_width(V_k, b)}


def build_grid(cache, rank_fracs, b_choices) -> List[List[Dict]]:
    """Per-layer (k, b) candidates: data-free value sigma_{k+1} + eta^fac, and cost."""
    grids = []
    for entry in cache:
        m, n = entry["m"], entry["n"]
        rmax = min(m, n)
        S = entry["S"]
        cands, seen = [], set()
        for rf in rank_fracs:
            k = max(1, min(round(rf * rmax), rmax))
            if k in seen:
                continue
            seen.add(k)
            for b in b_choices:
                sigma_k1 = float(S[k]) if k < S.numel() else 0.0
                value = sigma_k1 + _eta_measured(entry, k, b)
                cands.append({"k": k, "b": b, "cost": float(b * k * (m + n + 1)),
                              "value": value})
        grids.append(cands)
    return grids


def uniform_points(grids, cache, rank_fracs, b_choices):
    """Uniform (same rank fraction, same b) allocations -- fixes the budget sweep range."""
    rmax = [min(e["m"], e["n"]) for e in cache]
    pts = []
    for rf in rank_fracs:
        for b in b_choices:
            total, ok = 0.0, True
            for i, cands in enumerate(grids):
                k = max(1, min(round(rf * rmax[i]), rmax[i]))
                match = [c for c in cands if c["k"] == k and c["b"] == b]
                if not match:
                    ok = False
                    break
                total += match[0]["cost"]
            if ok:
                pts.append(total)
    return pts


def solve(grids, lam):
    alloc, cost, val = [], 0.0, 0.0
    for cands in grids:
        best = min(cands, key=lambda c: c["value"] + lam * c["cost"])
        alloc.append(best)
        cost += best["cost"]
        val += best["value"]
    return alloc, cost, val


def frontier(grids, n_lambda: int = 60):
    lams = np.concatenate([[0.0], np.logspace(-12, 6, n_lambda)])
    return [solve(grids, float(l)) for l in lams]


def best_under(front, B):
    feasible = [p for p in front if p[1] <= B]
    return min(feasible, key=lambda p: p[2]) if feasible else None


def account(alloc, cache) -> Dict[str, float]:
    """Bytes and MACs for one allocation."""
    analytic_bits = packed_bits = scale_bits = 0.0
    dense_fp32_bytes = 0.0
    mac_fac = mac_dense = 0.0
    per_layer = []
    for entry, pick in zip(cache, alloc):
        m, n, k, b = entry["m"], entry["n"], pick["k"], pick["b"]
        spec = entry["spec"]
        w = _widths(entry, k, b)
        a_bits = b * k * (m + n + 1)
        p_bits = w["bU"] * m * k + w["bV"] * n * k + w["bS"] * k
        analytic_bits += a_bits
        packed_bits += p_bits
        scale_bits += 3 * 32
        dense_fp32_bytes += m * n * 4

        # Output spatial size for the MAC count (conv only; FC is 1x1).
        if spec.kind == "conv":
            c_in, h_in, w_in = spec.input_shape
            st = spec.stride if isinstance(spec.stride, int) else spec.stride[0]
            pd = spec.padding if isinstance(spec.padding, int) else spec.padding[0]
            kh = spec.weight.shape[2]
            h_out = (h_in + 2 * pd - kh) // st + 1
            w_out = (w_in + 2 * pd - kh) // st + 1
            hw = h_out * w_out
        else:
            hw = 1
        mac_fac += k * (m + n) * hw
        mac_dense += m * n * hw
        per_layer.append({"kind": spec.kind, "m": m, "n": n, "k": k, "b": b,
                          "bU": w["bU"], "bS": w["bS"], "bV": w["bV"],
                          "rank_frac": k / min(m, n),
                          "mac_fac": k * (m + n) * hw, "mac_dense": m * n * hw})
    return {"analytic_bits": analytic_bits, "packed_bits": packed_bits,
            "scale_bits": scale_bits, "dense_fp32_bytes": dense_fp32_bytes,
            "mac_fac": mac_fac, "mac_dense": mac_dense, "per_layer": per_layer}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--svhn", action="store_true")
    args = ap.parse_args()

    cfg = load_experiment_config(args.config)
    if args.deep:
        apply_variant(cfg, deep=True)
    if args.svhn:
        cfg["checkpoint"] = "checkpoints/vgg_deep_svhn.pt"
        cfg["output_suffix"] = "_deep_svhn"
        cfg.setdefault("data", {})["dataset"] = "svhn"
    cfg["device"] = "cpu"          # weights-only accounting; keep the GPU free

    model, loaded = get_analysis_model(cfg, torch.device("cpu"), require_checkpoint=True)
    print(f"[MEM] checkpoint loaded={loaded}; layers={model.num_layers}; device=cpu")

    ec = cfg.get("experiment_c", {})
    rank_fracs = ec.get("rank_fracs", [0.1, 0.2, 0.35, 0.5, 0.7, 1.0])
    b_choices = ec.get("b_choices", [2, 3, 4, 6, 8])
    n_budgets = int(ec.get("n_budgets", 8))

    print("[MEM] computing per-layer SVDs ...", flush=True)
    cache = _svd_cache(model)
    print("[MEM] building candidate grid ...", flush=True)
    grids = build_grid(cache, rank_fracs, b_choices)
    front = frontier(grids)

    upts = uniform_points(grids, cache, rank_fracs, b_choices)
    budgets = np.linspace(min(upts), max(upts), n_budgets)

    rows, first_alloc = [], None
    for B in budgets:
        pick = best_under(front, B)
        if pick is None:
            continue
        # Same greedy repair the reported allocations use, so this accounting describes the
        # allocations of the results sections rather than the raw Lagrangian picks.
        alloc = repair(pick[0], grids, B)
        acc = account(alloc, cache)
        if first_alloc is None:
            first_alloc = (B, acc)
        analytic_mb = acc["analytic_bits"] / 8 / 1e6
        packed_mb = (acc["packed_bits"] + acc["scale_bits"]) / 8 / 1e6
        dense_mb = acc["dense_fp32_bytes"] / 1e6
        rows.append({
            "budget": float(B),
            "budget_pct": 100.0 * B / max(budgets),
            "analytic_MB": analytic_mb,
            "packed_MB": packed_mb,
            "packed_over_analytic": packed_mb / analytic_mb,
            "dense_fp32_MB": dense_mb,
            "compression_x": dense_mb / packed_mb,
            "mac_factorized_M": acc["mac_fac"] / 1e6,
            "mac_dense_M": acc["mac_dense"] / 1e6,
            "mac_ratio": acc["mac_fac"] / acc["mac_dense"],
        })

    sfx = variant_suffix(cfg)
    path = write_csv(results_dir() / f"memory_accounting{sfx}.csv", rows)

    print("\n[MEM] budget%   analytic_MB  packed_MB  x-vs-FP32   MAC ratio (fac/dense)")
    for r in rows:
        print("[MEM]  {:5.1f}%   {:9.3f}  {:9.3f}   {:7.2f}x   {:8.3f}".format(
            r["budget_pct"], r["analytic_MB"], r["packed_MB"], r["compression_x"],
            r["mac_ratio"]))

    B0, acc0 = first_alloc
    print(f"\n[MEM] per-layer breakdown at the tightest budget ({rows[0]['budget_pct']:.1f}%):")
    print("[MEM] layer kind    m     n     k  rank%  b  (bU,bS,bV)   MAC fac/dense")
    for i, L in enumerate(acc0["per_layer"]):
        print("[MEM]  {:>3d} {:>6s} {:>5d} {:>5d} {:>5d} {:5.0f}% {:>2d}  ({},{},{})  {:>10.3f}".format(
            i, L["kind"], L["m"], L["n"], L["k"], 100 * L["rank_frac"], L["b"],
            L["bU"], L["bS"], L["bV"], L["mac_fac"] / max(L["mac_dense"], 1)))
    n_wider = sum(1 for L in acc0["per_layer"]
                  if max(L["bU"], L["bS"], L["bV"]) > L["b"])
    print(f"[MEM] layers whose codes need more than b bits: {n_wider}/{len(acc0['per_layer'])}")
    print("[MEM] wrote", path)


if __name__ == "__main__":
    main()
