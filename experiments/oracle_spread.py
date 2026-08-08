"""Why the probing oracle collapses on some retrainings (diagnostic).

allocation_seeds.py finds that on CIFAR-10 at the tightest budget the measured-sensitivity
oracle collapses on one retraining out of three while the data-free allocator does not. The
magnitude-spread account of sec:ablate-weight predicts exactly this: an allocation weight
whose dynamic range is large drives near-zero-weight layers to the cheapest grid candidate,
and if those layers hold most of the parameters the network is destroyed.

This script tests that prediction directly. For every cached seed checkpoint it recomputes
the oracle weights, reports their dynamic range, and reports how much of the network's
parameter mass sits in the layers the weighting effectively ignores.

    python experiments/oracle_spread.py --dataset cifar10 --seeds 0 1 2

Writes results/oracle_spread_{dataset}.csv.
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

from common import load_experiment_config, write_csv
from experiment_c import empirical_layer_weights
from src.data import get_datasets, tensor_batch
from src.models import AnalysisModel, VGGConfig, build_vgg
from src.utils import get_device, results_dir

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "svhn"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    cfg = load_experiment_config(args.config)
    device = get_device()
    _, test_set = get_datasets(root="./data", dataset=args.dataset, download=True)
    half = max(1, len(test_set) // 2)
    calib_x, _ = tensor_batch(Subset(test_set, range(half)), cfg["calibration_size"], seed=23)

    rows = []
    for seed in args.seeds:
        ckpt = ROOT / "checkpoints" / f"alloc_seed_{args.dataset}_{seed}.pt"
        if not ckpt.exists():
            print(f"[ORC] missing {ckpt.name}; run allocation_seeds.py first")
            continue
        net = build_vgg(VGGConfig.deep())
        state = torch.load(ckpt, map_location="cpu")
        net.load_state_dict(state["model"] if "model" in state else state)
        net = net.to(device).eval()
        model = AnalysisModel.from_sequential(net, input_size=32, in_channels=3).to(device)

        w = np.array(empirical_layer_weights(model, calib_x, 0.5, 4, device), dtype=float)
        params = np.array([a * b for a, b in (s.matrix_shape for s in model.layer_specs())],
                          dtype=float)
        spread = w.max() / max(w.min(), 1e-30)
        # "Ignored" layers: weight at least 1000x below the maximum -- these are the ones the
        # Lagrangian per-layer argmin pushes to the cheapest candidate.
        ignored = w < (w.max() / 1000.0)
        frac = params[ignored].sum() / params.sum()
        rows.append({"dataset": args.dataset, "seed": seed,
                     "spread_orders": float(np.log10(spread)),
                     "n_ignored_layers": int(ignored.sum()),
                     "param_frac_ignored": float(frac),
                     "argmax_layer": int(w.argmax())})
        print(f"[ORC] {args.dataset} seed={seed}: weight spread {np.log10(spread):.1f} orders; "
              f"{int(ignored.sum())}/{len(w)} layers >1000x below max, holding "
              f"{100 * frac:.1f}% of parameters (argmax layer {int(w.argmax())})", flush=True)
        for i, (wi, pi) in enumerate(zip(w, params)):
            print(f"[ORC]    layer {i:>2d}  w={wi:.4e}  params={int(pi):>9d}"
                  + ("   <-- ignored" if ignored[i] else ""), flush=True)

    if rows:
        print("[ORC] wrote", write_csv(results_dir() / f"oracle_spread_{args.dataset}.csv", rows))


if __name__ == "__main__":
    main()
