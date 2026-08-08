"""Greedy repair for the Lagrangian multiple-choice-knapsack solution.

guided_frontier() traces the knapsack by sweeping the Lagrange multiplier over a fixed grid.
That is standard, but the reachable points are discrete: for a given budget the best feasible
point on the sweep can sit well below it, so the allocation under-spends. Measured on the
CIFAR-10 retrainings, the selected allocation used as little as 54% of the budget at the
tightest budget, which is enough to turn an otherwise fine weighting into an apparent
collapse -- an artefact of the frontier construction rather than of the objective.

The standard remedy for the multiple-choice knapsack is a greedy repair: after the Lagrangian
pick, spend the remaining budget on whichever single-layer upgrade buys the most objective
reduction per unit cost, and repeat until nothing fits. It is cheap (the grids are small),
it never worsens the objective, and it never exceeds the budget.

Applied identically to every weighting so the comparison stays controlled.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple


def repair(alloc: Sequence[Dict], grids: List[List[Dict]], budget: float) -> List[Dict]:
    """Greedily spend leftover budget. Returns a new allocation, never over budget.

    ``alloc[i]`` and ``grids[i]`` are the chosen candidate and the candidate list of layer
    ``i``; each candidate is a dict with ``cost`` and ``value`` (lower value is better).
    """
    cur = list(alloc)
    used = sum(c["cost"] for c in cur)
    while True:
        slack = budget - used
        best: Optional[Tuple[float, int, Dict]] = None
        for i, cands in enumerate(grids):
            ci = cur[i]
            for cand in cands:
                d_cost = cand["cost"] - ci["cost"]
                d_val = ci["value"] - cand["value"]      # positive = improvement
                if d_cost <= 0 or d_cost > slack or d_val <= 0:
                    continue
                ratio = d_val / d_cost
                if best is None or ratio > best[0]:
                    best = (ratio, i, cand)
        if best is None:
            return cur
        _, i, cand = best
        used += cand["cost"] - cur[i]["cost"]
        cur[i] = cand


def best_under_budget_repaired(front, grids: List[List[Dict]], budget: float):
    """``best_under_budget`` followed by the greedy repair.

    ``front`` is the list of ``(cost, value, allocation)`` triples from guided_frontier.
    Returns ``(cost, value, allocation)`` for the repaired allocation, or None if no point
    on the frontier fits the budget.
    """
    feasible = [p for p in front if p[0] <= budget]
    if not feasible:
        return None
    _, _, alloc = min(feasible, key=lambda p: p[1])
    fixed = repair(alloc, grids, budget)
    return (sum(c["cost"] for c in fixed), sum(c["value"] for c in fixed), fixed)
