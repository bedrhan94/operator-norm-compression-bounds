# Data-Free Layer-Wise Budget Allocation for Low-Rank + Quantized Compression

**Choosing per-layer rank and bit-width from the weights alone — and measuring where it fails**

![Python](https://img.shields.io/badge/python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU%2FCUDA-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)
![tests](https://img.shields.io/badge/tests-12%20passing-brightgreen)

Compressing a network under a memory budget means picking a truncation rank `k_i` and a factor
bit-width `b_i` for **every** layer. Standard practice ranks layers by measured sensitivity (one
probe per layer over calibration data) or by Hessian curvature (backward passes). This repository
implements and evaluates an allocator that needs **neither**.

For layer `i`, the compression error splits in the operator norm into a truncation term
`σ_{k_i+1}(W_i)` and a factor-quantization term `η_i(k_i, b_i)` — both computable from the weight
matrix alone. Minimizing `Σ_i (σ_{k_i+1} + η_i)` under the memory cost is a separable
multiple-choice knapsack, solved by Lagrangian relaxation plus a greedy repair.

📊 **Result tables:** [`results/`](results/) — every number below regenerates from these CSVs.

## Findings

**1. A probing oracle buys essentially nothing.** An allocator weighted by *measured* per-layer
sensitivity — the ground-truth signal Hessian- and measurement-based methods estimate — matches the
data-free objective. Over six independent retrainings per dataset, with the seed as the unit of
analysis, the mean paired difference (oracle minus data-free) is **+0.015 points on CIFAR-10**
(95% CI [−0.001, +0.031]) and **−0.007 on SVHN** ([−0.014, −0.000]). The result repeats on
CIFAR-100 at a looser bound (n = 3 retrainings).

| 16% memory budget | uniform | **data-free (ours)** | oracle (needs probing) |
|---|---|---|---|
| CIFAR-10 (VGG-16, 6 seeds) | 16.34 ± 1.73 | **92.47 ± 0.26** | 92.54 ± 0.24 |
| SVHN (VGG-16, 6 seeds) | 46.16 ± 9.40 | **95.78 ± 0.12** | 95.73 ± 0.13 |
| CIFAR-100 (VGG-16, 3 seeds) | 4.81 ± 1.68 | **63.05 ± 1.07** | 63.64 ± 0.83 |

Uniform allocation needs ~4.4× more budget to reach the same accuracy.

**2. Magnitude-weighted objectives are fragile.** A faithful HAWQ-V2 objective on the same grid
collapses at the tightest budget (10.06% on CIFAR-10 against 92.57% for the unweighted sum). The
Hessian traces span 4.2 orders of magnitude and are *anti-correlated with layer size*, so the
weighted knapsack starves the layers holding the parameters. Compressing the spread by a log or
rank transform helps but does not repair it reliably across retrainings.

**3. It fails on channel-pyramid architectures.** On ResNet-20, where one stage holds three
quarters of the parameters, the unweighted sum cannot see the imbalance: at the 37% budget uniform
allocation reaches 55.2% against 15.3% for the data-free objective. Above 51% it beats uniform by
up to 17.9 points, so the failure is confined to tight budgets — but that is the regime that
matters. Size-weighting repairs ResNet-20 and *damages* all three VGG settings, so no single
weighting dominated in these experiments.

**4. It buys size, not speed.** The 16%-budget allocation stores 2.80 MB against 59.9 MB of dense
FP32 weights (21.4×), and the analytic bit count matches the packed payload to within 0.04%. But
measured wall-clock inference runs at **exactly dense speed** (1.00× on GPU) at that budget and
slower above it: two factored operators of `k(m+n)` work replace one of `mn`, and the arithmetic
saved is cancelled by launching more kernels on smaller tensors. This is a storage allocator.

**5. Building the grid is not cheap.** The candidate grid costs 29.4 s for the deep VGG, against
1.8 s for the oracle's probes and 10.4 s for Hessian traces. The advantage claimed here is
*availability* — no calibration set is needed — not speed.

## Install

```bash
python -m pip install -r requirements.txt
```

**Windows note.** PyTorch's CPU wheel needs the Microsoft VC++ runtime (`vcruntime140_1.dll`). If
`import torch` fails with `WinError 1114`, install the
[VC++ 2015–2022 Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe), or for a no-admin fix
`python -m pip install msvc-runtime`. For GPU on RTX 50-series (Blackwell, sm_120) use the CUDA 12.8
wheel: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`.

## Quick check (CPU, seconds — no download, no training)

```bash
python -m pytest tests/ -q                  # 12 tests
python experiments/train.py        --smoke  # tiny net + synthetic data
python experiments/experiment_a.py --smoke  # bound validity
python experiments/experiment_c.py --smoke  # allocation
```

`--smoke` exercises every code path on a tiny net; the numbers are not meaningful.

## Reproducing the findings

```bash
# 1. Allocation frontier with seed error bars (trains and caches its own checkpoints)
python experiments/allocation_seeds.py --config configs/experiment_c_dense.yaml \
       --dataset cifar10 --seeds 0 1 2 3 4 5
python experiments/allocation_seeds.py --config configs/experiment_c_dense.yaml \
       --dataset svhn --seeds 0 1 2 3 4 5
python experiments/paired_analysis.py            # seed-level equivalence test

# 2. Published baseline and weighting ablations
python experiments/hessian_baseline.py --deep    # HAWQ-V2 objective on the same grid
python experiments/ablation_seeds.py --dataset cifar10 --seeds 0 1 2
python experiments/trace_convergence.py --deep   # is the Hutchinson estimate converged?

# 3. Residual architecture
python experiments/resnet_allocation.py --seeds 0 1 2
python experiments/resnet_sizefix.py             # does size-weighting repair it?
python experiments/sizeweight_vgg.py --dataset cifar10 --seeds 0 1 2

# 4. What the budget actually buys
python experiments/memory_accounting.py --deep   # packed bytes and MAC counts (CPU only)
python experiments/latency_bench.py --deep --device cuda
python experiments/allocation_cost.py --deep     # wall-clock cost of allocating
```

## Experiments

| Script | Studies |
|---|---|
| `allocation_seeds.py` | Allocation frontier over independently retrained models; the headline comparison. |
| `paired_analysis.py` | Seed-level paired test of the oracle-vs-data-free null claim. |
| `ablation_seeds.py` | Every weighting (raw / log / rank `S_i`, Hessian variants, oracle) on the same seeds. |
| `hessian_baseline.py` | Faithful HAWQ-V2 objective plus trace weightings on the same grid and solver. |
| `trace_convergence.py` | Whether the Hutchinson trace estimate has converged enough to be a fair baseline. |
| `resnet_allocation.py` | Runs the allocator on ResNet-20, driving it off the module tree (no chain assumption). |
| `resnet_sizefix.py`, `sizeweight_vgg.py` | Size- and sqrt-weighted variants on ResNet and on all three VGG settings. |
| `memory_accounting.py` | Packed payload vs analytic bit count, and factorized vs dense MAC counts. |
| `latency_bench.py` | Wall-clock latency of the real factorized network (GPU and CPU). |
| `allocation_cost.py` | Wall-clock cost of building the candidate grid vs the data-driven alternatives. |
| `allocation_overlap.py` | How many layers the two objectives actually assign differently. |
| `knapsack_repair.py` | Greedy repair for the Lagrangian solution (see below). |
| `experiment_a/b/c.py`, `validate.py`, `seed_robustness.py` | The underlying bound: validity, tightness, ranking. |

## Two implementation details that changed conclusions

**Greedy repair.** Sweeping the Lagrange multiplier over a fixed grid reaches only a discrete set of
allocations, and the best one below a budget can spend as little as **54%** of it. Under-spending
produced erratic, weighting-dependent collapses that looked like properties of the weighting and
were not. `knapsack_repair.py` adds the standard repair — spend leftover budget on the best
objective-reduction per unit cost — applied identically to every weighting. All reported numbers
use it; results produced before it are not comparable.

**Norms.** A k×k convolution's operator norm is not the 2-norm of its reshaped weight matrix. The
bound-characterisation experiments power-iterate the difference *operators* (adjoint via an autograd
vector–Jacobian product). The allocator uses the cheaper reshaped-matrix norm; on these models both
select the same allocation at every budget tested, which is an empirical justification, not a
theoretical one.

## Key modelling choices

* **VGG-style, no skip connections** for the bound experiments — keeps the network a strict
  feed-forward chain. The allocator itself has no such requirement and runs on ResNet-20.
* **BatchNorm folded into the preceding conv**, so every `φ_i` is 1-Lipschitz (`L_i = 1`); the folded
  bias is shared between both networks and never quantized.
* **Weight-only quantization** (W2–W8/A32). Activations stay FP32; every weight layer is compressed,
  none held out at higher precision.
* **Exact radius** = empirical max of `‖ĥ_{i-1}(x)‖₂` over the evaluated set, not an analytic
  supremum. Under it, non-violation follows from the theorem by construction — the zero-violation
  result is an implementation check, not evidence for the bound.

## Repository layout

```
src/          models, spectral, compress, bounds, data, utils, viz   (the library)
experiments/  allocation + ablation + accounting scripts (see table above)
configs/      model*.yaml, experiment_*.yaml, svhn.yaml, experiment_c_dense.yaml
tests/        test_spectral.py, test_compress.py, test_bounds.py   (12 passing)
results/      *.csv + RESULTS.md
paper/        figure generation from the result CSVs
```

Model checkpoints (`checkpoints/`) and dataset downloads (`data/`) are git-ignored — CIFAR-10,
CIFAR-100 and SVHN are fetched by `torchvision` on first run, and checkpoints regenerate from
`experiments/train.py` and `experiments/allocation_seeds.py`.

## Citing

See [`CITATION.cff`](CITATION.cff). Released under the [MIT License](LICENSE).
