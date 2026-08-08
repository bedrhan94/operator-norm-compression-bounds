"""Does the equivalence survive skip connections?

Every result so far is on skip-free VGG, which is what the operator-norm bound of Section 2
requires. Nothing deployed today looks like that. The allocator, however, does NOT depend on
the bound holding: it consumes only per-layer truncation and factor-quantization error, both
computed from a weight matrix in isolation. Topology never enters. So it can be run on a
residual network even where Lemma 1 does not apply -- and that is exactly the test of whether
the data-free-vs-oracle equivalence is a property of the method or of the VGG setting.

This script therefore avoids AnalysisModel (which assumes a flat chain) and drives the
allocation directly off the nn.Module tree:
  * weight layers  = every Conv2d / Linear, in forward order
  * per-candidate  = sigma_{k+1} + eta^fac from compress_layer on that layer's weight
  * ours (flat)    = min sum_i err_i           s.t. sum_i cost_i <= B      [no data]
  * oracle         = same, weighted by measured per-layer logit error      [L probes]
  * uniform        = same (rank fraction, bit-width) for every layer

BatchNorm is NOT folded here (the VGG experiments fold it so the theory applies; on a
residual net the theory does not apply anyway). BN parameters stay in FP32 and are not
counted in the budget -- they are ~0.5% of ResNet-20's parameters.

    python experiments/resnet_allocation.py --seeds 0 1 2

Writes results/resnet_allocation_cifar10.csv.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import load_experiment_config
from knapsack_repair import repair
from src.compress import QuantBits, compress_layer
from src.data import get_datasets, make_loaders, tensor_batch
from src.utils import get_device, results_dir, set_seed

ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- ResNet-20
class BasicBlock(nn.Module):
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.short = None
        if stride != 1 or c_in != c_out:
            self.short = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(c_out))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + (x if self.short is None else self.short(x))   # the skip
        return F.relu(out)


class ResNet20(nn.Module):
    """He et al. CIFAR ResNet: 3 stages x 3 basic blocks, 16/32/64 channels."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        blocks, c_in = [], 16
        for c_out, stride in [(16, 1), (32, 2), (64, 2)]:
            for b in range(3):
                blocks.append(BasicBlock(c_in, c_out, stride if b == 0 else 1))
                c_in = c_out
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.blocks(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


# --------------------------------------------------------------- topology-free harness
def weight_layers(net):
    """Every Conv2d / Linear in forward order, with the metadata compress_layer needs."""
    out = []
    for mod in net.modules():
        if isinstance(mod, nn.Conv2d):
            oc, ic, kh, kw = mod.weight.shape
            out.append({"mod": mod, "kind": "conv", "shape": (oc, ic * kh * kw)})
        elif isinstance(mod, nn.Linear):
            out.append({"mod": mod, "kind": "linear",
                        "shape": tuple(mod.weight.shape)})
    return out


def build_grid(layers, rank_fracs, b_choices, weights):
    grids = []
    for i, L in enumerate(layers):
        m, n = L["shape"]
        rmax = min(m, n)
        W = L["mod"].weight.detach()
        cands, seen = [], set()
        for rf in rank_fracs:
            k = max(1, min(round(rf * rmax), rmax))
            if k in seen:
                continue
            seen.add(k)
            for b in b_choices:
                cl = compress_layer(W, L["kind"], k, QuantBits.uniform(b), index=i)
                cands.append({"layer": i, "k": k, "b": b,
                              "cost": float(b * k * (m + n + 1)),
                              "value": float(weights[i]) * (cl.sigma_k1 + cl.eta_measured)})
        grids.append(cands)
    return grids


def solve(grids, lam):
    alloc = [min(c, key=lambda x: x["value"] + lam * x["cost"]) for c in grids]
    return alloc, sum(a["cost"] for a in alloc), sum(a["value"] for a in alloc)


def frontier(grids, n_lambda=60):
    lams = np.concatenate([[0.0], np.logspace(-12, 6, n_lambda)])
    return [solve(grids, float(l)) for l in lams]


def pick(front, grids, B):
    feas = [p for p in front if p[1] <= B]
    if not feas:
        return None
    alloc = min(feas, key=lambda p: p[2])[0]
    fixed = repair(alloc, grids, B)
    return fixed


@torch.no_grad()
def apply_and_eval(net, layers, alloc, loader, device):
    """Write compressed weights, evaluate, restore."""
    backup = [L["mod"].weight.detach().clone() for L in layers]
    for i, (L, a) in enumerate(zip(layers, alloc)):
        cl = compress_layer(backup[i], L["kind"], a["k"], QuantBits.uniform(a["b"]), index=i)
        L["mod"].weight.copy_(cl.quant_weight.to(L["mod"].weight.dtype))
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (net(x).argmax(1) == y).sum().item()
        total += y.numel()
    for L, w in zip(layers, backup):
        L["mod"].weight.copy_(w)
    return correct / max(total, 1)


@torch.no_grad()
def oracle_weights(net, layers, eval_x, device):
    """Measured per-layer sensitivity: compress layer i alone, record mean logit error."""
    base = net(eval_x)
    out = []
    for i, L in enumerate(layers):
        w0 = L["mod"].weight.detach().clone()
        m, n = L["shape"]
        k = max(1, round(0.5 * min(m, n)))
        cl = compress_layer(w0, L["kind"], k, QuantBits.uniform(4), index=i)
        L["mod"].weight.copy_(cl.quant_weight.to(L["mod"].weight.dtype))
        out.append(float((net(eval_x) - base).norm(dim=1).mean()))
        L["mod"].weight.copy_(w0)
    return np.array(out)


def uniform_front(layers, rank_fracs, b_choices):
    pts = []
    for rf in rank_fracs:
        for b in b_choices:
            alloc, cost = [], 0.0
            for i, L in enumerate(layers):
                m, n = L["shape"]
                rmax = min(m, n)
                k = max(1, min(round(rf * rmax), rmax))
                alloc.append({"layer": i, "k": k, "b": b})
                cost += b * k * (m + n + 1)
            pts.append((alloc, cost))
    return pts


def train_or_load(seed, epochs, device):
    ckpt = ROOT / "checkpoints" / f"resnet20_cifar10_{seed}.pt"
    train_set, test_set = get_datasets(root="./data", dataset="cifar10", download=True)
    net = ResNet20().to(device)
    if ckpt.exists():
        st = torch.load(ckpt, map_location="cpu")
        net.load_state_dict(st["model"])
        net.eval()
        print(f"[RES] seed={seed}: cached checkpoint (acc={st['test_acc']:.4f})", flush=True)
        return net, st["test_acc"], test_set

    set_seed(seed)
    tl, vl = make_loaders(train_set, test_set, batch_size=128, num_workers=2)
    opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lf = nn.CrossEntropyLoss()
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            lf(net(x), y).backward()
            opt.step()
        sched.step()
        if (ep + 1) % 20 == 0:
            print(f"[RES] seed={seed} epoch {ep+1}/{epochs} ({time.time()-t0:.0f}s)", flush=True)
    net.eval()
    c = t = 0
    with torch.no_grad():
        for x, y in vl:
            x, y = x.to(device), y.to(device)
            c += (net(x).argmax(1) == y).sum().item()
            t += y.numel()
    acc = c / t
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": net.state_dict(), "test_acc": acc, "seed": seed}, ckpt)
    print(f"[RES] seed={seed}: trained acc={acc:.4f} in {time.time()-t0:.0f}s", flush=True)
    return net, acc, test_set


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment_c_dense.yaml")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()

    cfg = load_experiment_config(args.config)
    ec = cfg.get("experiment_c", {})
    rank_fracs = ec.get("rank_fracs", [0.1, 0.2, 0.35, 0.5, 0.7, 1.0])
    b_choices = ec.get("b_choices", [2, 3, 4, 6, 8])
    n_budgets = int(ec.get("n_budgets", 15))
    device = get_device()

    rows = []
    for seed in args.seeds:
        net, acc, test_set = train_or_load(seed, args.epochs, device)
        layers = weight_layers(net)
        n_params = sum(L["shape"][0] * L["shape"][1] for L in layers)
        print(f"[RES] seed={seed}: {len(layers)} weight layers, {n_params/1e6:.2f}M params",
              flush=True)

        half = len(test_set) // 2
        calib_pool = Subset(test_set, range(half))
        score_pool = Subset(test_set, range(half, len(test_set)))
        eval_x, _ = tensor_batch(calib_pool, cfg["eval_size"], seed=11)
        eval_x = eval_x.to(device)
        loader = DataLoader(score_pool, batch_size=256)

        emp = oracle_weights(net, layers, eval_x, device)
        flat = np.ones(len(layers))

        g_flat = build_grid(layers, rank_fracs, b_choices, flat)
        g_orac = build_grid(layers, rank_fracs, b_choices, emp)
        f_flat, f_orac = frontier(g_flat), frontier(g_orac)
        upts = uniform_front(layers, rank_fracs, b_choices)
        cmin, cmax = min(c for _, c in upts), max(c for _, c in upts)

        for B in np.linspace(cmin, cmax, n_budgets):
            a_f, a_o = pick(f_flat, g_flat, B), pick(f_orac, g_orac, B)
            u = [a for a, c in sorted(upts, key=lambda p: -p[1]) if c <= B]
            if a_f is None or a_o is None or not u:
                continue
            row = {"seed": seed, "model_acc": acc, "budget": float(B),
                   "budget_pct": 100.0 * B / cmax,
                   "uniform_acc": apply_and_eval(net, layers, u[0], loader, device),
                   "flat_acc": apply_and_eval(net, layers, a_f, loader, device),
                   "empirical_acc": apply_and_eval(net, layers, a_o, loader, device)}
            rows.append(row)
            print("[RES] seed={} B={:>5.1f}%  uniform={:.4f} ours={:.4f} oracle={:.4f}".format(
                seed, row["budget_pct"], row["uniform_acc"], row["flat_acc"],
                row["empirical_acc"]), flush=True)

    path = results_dir() / "resnet_allocation_cifar10.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    import collections
    by = collections.defaultdict(list)
    for r in rows:
        by[round(r["budget_pct"], 1)].append(r)
    print(f"\n[RES] ResNet-20 / CIFAR-10, {len(args.seeds)} retrainings")
    print("[RES] budget%   uniform            ours               oracle")
    for p in sorted(by):
        g = by[p]
        cells = []
        for k in ("uniform_acc", "flat_acc", "empirical_acc"):
            v = np.array([x[k] for x in g])
            cells.append(f"{v.mean():.4f}+-{v.std():.4f}")
        print(f"[RES]  {p:5.1f}%   " + "  ".join(cells))
    print("[RES] wrote", path)


if __name__ == "__main__":
    main()
