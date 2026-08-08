"""Does size-weighting the per-layer error term repair the ResNet-20 failure?

Size-weighting is the natural repair for the ResNet-20 failure mode (an unweighted sum
of per-layer errors is blind to parameter mass). The change is one line, so it is worth
measuring rather than assuming.
So: measure it. Same grid, budgets, solver, checkpoints; only w_i changes.

  flat      w_i = 1                      (the paper's objective)
  size      w_i = m_i * n_i              (parameter count of the layer)
  sqrt      w_i = sqrt(m_i * n_i)        (a softer version)
  oracle    w_i = measured sensitivity   (upper baseline)
"""
import collections
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path("c:/Users/bedrhan94/Desktop/Kuantize sinir ağlarında katman-bazlı hata yayılımının operatör-normu sınırları")
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

from common import load_experiment_config
from resnet_allocation import (ResNet20, apply_and_eval, build_grid, frontier,
                               oracle_weights, pick, uniform_front, weight_layers)
from src.data import get_datasets, tensor_batch
from src.utils import get_device

cfg = load_experiment_config(str(ROOT / "configs/experiment_c_dense.yaml"))
ec = cfg["experiment_c"]
rf, bc, nb = ec["rank_fracs"], ec["b_choices"], ec["n_budgets"]
device = get_device()
_, test_set = get_datasets(root=str(ROOT / "data"), dataset="cifar10", download=False)
half = len(test_set) // 2
eval_x, _ = tensor_batch(Subset(test_set, range(half)), cfg["eval_size"], seed=11)
eval_x = eval_x.to(device)
loader = DataLoader(Subset(test_set, range(half, len(test_set))), batch_size=256)

rows = []
for seed in (0, 1, 2):
    net = ResNet20().to(device)
    st = torch.load(ROOT / f"checkpoints/resnet20_cifar10_{seed}.pt", map_location="cpu")
    net.load_state_dict(st["model"])
    net.eval()
    L = weight_layers(net)
    params = np.array([m * n for m, n in (l["shape"] for l in L)], dtype=float)

    schemes = {
        "flat": np.ones(len(L)),
        "size": params / params.max(),
        "sqrt": np.sqrt(params) / np.sqrt(params).max(),
        "oracle": oracle_weights(net, L, eval_x, device),
    }
    grids = {k: build_grid(L, rf, bc, w) for k, w in schemes.items()}
    fronts = {k: frontier(g) for k, g in grids.items()}
    u = uniform_front(L, rf, bc)
    cmin, cmax = min(c for _, c in u), max(c for _, c in u)

    for B in np.linspace(cmin, cmax, nb):
        uf = [a for a, c in sorted(u, key=lambda p: -p[1]) if c <= B]
        if not uf:
            continue
        row = {"seed": seed, "budget_pct": 100.0 * B / cmax,
               "uniform": apply_and_eval(net, L, uf[0], loader, device)}
        ok = True
        for k in schemes:
            a = pick(fronts[k], grids[k], B)
            if a is None:
                ok = False
                break
            row[k] = apply_and_eval(net, L, a, loader, device)
        if ok:
            rows.append(row)
            print("seed={} B={:>5.1f}%  uniform={:.4f} flat={:.4f} size={:.4f} "
                  "sqrt={:.4f} oracle={:.4f}".format(
                      seed, row["budget_pct"], row["uniform"], row["flat"],
                      row["size"], row["sqrt"], row["oracle"]), flush=True)

by = collections.defaultdict(list)
for r in rows:
    by[round(r["budget_pct"], 1)].append(r)
print("\nResNet-20, mean over 3 retrainings")
print(" budget   uniform   flat(ours)  size-weighted  sqrt      oracle")
for p in sorted(by):
    g = by[p]
    cells = [f"{np.mean([x[k] for x in g]):.4f}"
             for k in ("uniform", "flat", "size", "sqrt", "oracle")]
    print(f"  {p:5.1f}%   " + "    ".join(cells))

with open(ROOT / "results/resnet_sizefix.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("\nwrote results/resnet_sizefix.csv")
