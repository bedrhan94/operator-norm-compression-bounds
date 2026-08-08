"""Paired analysis of the allocator-vs-oracle null claim.

The manuscript's central claim is a NULL one: a probing oracle does not beat the data-free
allocator. Comparing two independent means understates the evidence, because both allocators
are evaluated on the SAME retrained models and the same scoring images -- the run-to-run
variation is shared. The paired difference removes it.

For each (seed, budget) we take d = oracle - ours and report the mean paired difference with
its standard error and a two-sided paired t-test, plus the equivalence bound: the largest
true difference consistent with the data at 95% confidence.

    python experiments/paired_analysis.py

Reads results/allocation_seeds_{cifar10,svhn}.csv; writes results/paired_analysis.csv.
"""
from __future__ import annotations

import collections
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.utils import results_dir

RES = Path(results_dir())


def main():
    rows_out = []
    for ds in ("cifar10", "cifar100", "svhn"):
        path = RES / f"allocation_seeds_{ds}.csv"
        if not path.exists():
            print(f"[PAIR] missing {path.name}")
            continue
        rows = list(csv.DictReader(open(path)))
        n_seeds = len({r["seed"] for r in rows})
        by = collections.defaultdict(list)
        for r in rows:
            by[round(float(r["budget_pct"]), 1)].append(r)

        print(f"\n=== {ds}: paired oracle - ours, over {n_seeds} retrainings ===")
        print("  budget    mean diff (pts)   95% CI            p (paired t)")
        pooled = []
        for pct in sorted(by):
            g = by[pct]
            ours = np.array([float(x["flat_acc"]) for x in g])
            orac = np.array([float(x["empirical_acc"]) for x in g])
            d = 100.0 * (orac - ours)
            if np.allclose(d, 0):
                lo = hi = 0.0
                p = 1.0
            else:
                t, p = stats.ttest_rel(orac, ours)
                se = d.std(ddof=1) / np.sqrt(len(d))
                crit = stats.t.ppf(0.975, len(d) - 1)
                lo, hi = d.mean() - crit * se, d.mean() + crit * se
            pooled.append(d)
            print(f"   {pct:>5.1f}%   {d.mean():+7.3f}          "
                  f"[{lo:+.3f}, {hi:+.3f}]   {p:.3f}")
            rows_out.append({"dataset": ds, "budget_pct": pct, "n_seeds": n_seeds,
                             "mean_diff_pts": d.mean(), "ci_lo": lo, "ci_hi": hi,
                             "p_paired_t": p})

        # The tightest usable budget (9.5%) has a bimodal failure on CIFAR-10, so a mean over
        # it is not a meaningful summary; the equivalence claim is pooled over the budgets at
        # which both allocators are viable, and the 9.5% point is reported on its own.
        viable = [d for pct, d in zip(sorted(by), pooled) if pct >= 16.0]
        vd = np.concatenate(viable)
        se_v = vd.std(ddof=1) / np.sqrt(len(vd))
        cv = stats.t.ppf(0.975, len(vd) - 1)
        print(f"  pooled over budgets >= 16%: {vd.mean():+.3f} pts "
              f"[{vd.mean() - cv * se_v:+.3f}, {vd.mean() + cv * se_v:+.3f}], n={len(vd)}")
        print(f"  -> excludes any oracle advantage above "
              f"{max(abs(vd.mean() - cv * se_v), abs(vd.mean() + cv * se_v)):.2f} points")

        alld = np.concatenate(pooled)
        se = alld.std(ddof=1) / np.sqrt(len(alld))
        crit = stats.t.ppf(0.975, len(alld) - 1)
        print(f"  pooled over all budgets: {alld.mean():+.3f} pts "
              f"[{alld.mean() - crit * se:+.3f}, {alld.mean() + crit * se:+.3f}], "
              f"n={len(alld)}")
        print(f"  -> the data exclude any oracle advantage larger than "
              f"{max(abs(alld.mean() - crit * se), abs(alld.mean() + crit * se)):.2f} points")

    with open(RES / "paired_analysis.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print("\n[PAIR] wrote", RES / "paired_analysis.csv")


if __name__ == "__main__":
    main()
