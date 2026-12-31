# MACE-ICTC-HPX

HPX stands for **High Performance Extreme**.

**Release 0.2.0.** New HPX implementations are available under the
[PolyForm Noncommercial 1.0.0 license](LICENSE). Earlier MIT-licensed code and
third-party components retain their original licenses, as described in
[LICENSE_SCOPE.md](LICENSE_SCOPE.md).

High-performance Cartesian tensor operators and whole-network runtimes for
MACE-compatible atomistic models. The library provides tensor products,
graph-message aggregation, direction harmonics, symmetric contractions,
channel operations, energy/force/stress training, dynamic LAMMPS deployment, and AOTInductor
export.

**[English user manual](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/README.md)** · **[详细中文说明书](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/README.md)**

The manual covers installation, Python training
and inference, model conversion, every native LAMMPS option, MPI/GPU binding,
restart, and troubleshooting. Start with the
[LAMMPS dedicated interface](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/lammps.md) and
[runnable LAMMPS examples](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/README.en.md) for MD deployment.

**MACE-MH-1: [English guide](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/mh1.md) · [中文专章](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/mh1.md)**
covers model/head inspection, dynamic inference, force/stress fine-tuning, recovery,
complete native model packaging and single/multiple GPU LAMMPS deployment.

**MACE-OMat-0: [English guide](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/omat0.md) · [中文专章](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/omat0.md)**
covers HPX half-bond fine-tuning of canonical parameters, frozen inference, weight recovery,
complete model saving and LAMMPS deployment, with the training/inference
boundaries stated explicitly.

This repository contains the library, API documentation, usage examples and public
correctness tests. Benchmarks, raw results, cluster task scripts and historical
source snapshots are maintained separately. It has no dependency on `chorus_o2u1`.

The distribution name is **`ictc-o3-hp`**. The Python namespace **`mace_ictc`**
is retained for compatibility with existing imports, model classes, and
checkpoints. The main entry point is `mace_ictc.hp`.

## Performance at a glance

**HPX accelerates both force-loss training and energy-and-force inference.**
Among the current same-size cuEq comparisons below, measured throughput reaches
**5.47× for training** and **8.41× for inference**.
Peak allocated GPU memory falls by up to **90.0% for training**
and **95.2% for inference** in these same-size comparisons.
Host-assisted paging also enables confirmed **45.2 million-atom energy-and-force
evaluations on one 40 GB GPU** for complete pretrained models.

The tables combine current main cuEq measurements, recorded XL comparisons,
confirmed capacity endpoints and the manuscript distributed study. Single-GPU
results use an **NVIDIA A100-SXM4-40GB**. Neural features
are FP32 and energy accumulation, including atomic baselines and ZBL, is FP64.
Execution is dynamic, without CUDA Graph, TF32 or BF16 compensation.
Throughput is **atoms/s** for training and model evaluation, and
**atom-steps/s** for complete LAMMPS timesteps. A throughput ratio is HPX divided
by the baseline. Memory saved is `100 × (1 − HPX / baseline)`.

### cuEq: current main training and inference

These comparisons use the [current main runtime](https://github.com/Parity-LRX/MACE-ICTC-HPX/commit/3513191041de1218a649805333851180f2ab0bd9),
based on v0.2.0 with its latest default training and frozen-inference
optimizations. Each row compares the same model, atom count, input graphs and
element assignment on one A100. Both backends are
measured in two trials, in reversed HPX/cuEq order within the same single-GPU
allocation. Ordinary trials use fresh processes. Pretrained trials use one fresh
process per model/backend/trial and share compiled kernels across configurations,
with weights reloaded and the optimizer reset for each condition.
Eight warmups precede a parameter/optimizer reset for
training. Throughput uses the mean of all 40 subsequent calls or updates,
including the first. Model preparation and compilation are outside timing.

Ordinary C64/C128 models have two interactions, hidden and edge angular degrees
`Lh=Le=3`, full Clebsch–Gordan couplings, correlation order 3, four active
elements, a 5 Å cutoff and 50 directed edges per atom. Their inputs and graphs are GPU
resident. Training uses the current `ForceTrainer` defaults and inference uses
the public `prepare_inference` defaults.

OMat-0 uses the complete Medium checkpoint (9.06 million parameters), and MH-1
uses the complete checkpoint (6.44 million parameters) with the `omat_pbe`
head. All pretrained element and head banks are retained.
Both pretrained models use a 6 Å cutoff.
Inference uses three active elements (Li/P/S); training covers three and 89
active elements, with every element bank retained in both cases.
The two saved input graphs and element labels are identical across backends.
Pretrained training includes input transfer, graph preparation, energy and
force losses, parameter backward and AdamW. OMat-0 reuses preprocessed half-bond
topology. Pretrained inference includes coordinate upload and energy/force
download and alternates coordinates on a retained neighbor topology.

The cuEq baseline uses cuEquivariance 0.10.0, its official fused CUDA kernels,
the checkpoint's actual coupling banks and direct-edge force derivatives.
Neither backend uses an outer `torch.compile` wrapper. GPU memory columns
distinguish **PID-specific NVML process peaks**, including preparation and
warmup, from **PyTorch allocated peaks**.

#### Complete energy + force-loss training steps

| Model | Active elements | Atoms | HPX / cuEq atoms/s | Speedup | HPX / cuEq process peak (GiB) | Process memory saved | Allocated memory saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| C64, `Lh=Le=3` | 4 | 16,384 | **158,598 / 36,649** | **4.33×** | **3.45 / 38.29** | **91.0%** | **90.0%** |
| C128, `Lh=Le=3` | 4 | 8,192 | **63,216 / 19,946** | **3.17×** | **3.52 / 35.12** | **90.0%** | **89.5%** |
| OMat-0 Medium | 3 | 16,384 | **190,852 / 34,881** | **5.47×** | **3.85 / 33.59** | **88.5%** | **88.5%** |
| OMat-0 Medium | 89 | 16,384 | **141,680 / 34,773** | **4.07×** | **6.22 / 33.59** | **81.5%** | **82.5%** |
| MH-1 | 3 | 8,788 | **51,672 / 12,232** | **4.22×** | **6.70 / 38.59** | **82.6%** | **82.9%** |
| MH-1 | 89 | 8,788 | **33,491 / 12,202** | **2.74×** | **18.53 / 38.59** | **52.0%** | **58.4%** |

Both backends update parameters using the same objective and optimizer within
each row. Ordinary-model steps use MSE(E/N) + 10 MSE(F), AdamW with learning
rate `1e-3` and weight decay `0.01`. Pretrained steps use the same loss with
learning rate `3e-5` and zero weight decay. AdamW foreach/fused options are
disabled on both sides. Ratios compare the same atom count within each row.

Additional recorded large-graph HPX training points use the same full-step
timing scope. They are separate from the matched cuEq rows above.

| Model | Active elements | Atoms | HPX atoms/s | Process peak (GiB) |
|---|---:|---:|---:|---:|
| C64, `Lh=1, Le=3`, two interactions | 89 | 94,080 | **470,019** | **8.64** |
| MH-1 | 3 | 16,384 | **53,832** | **11.97** |
| MH-1 | 89 | 32,000 | **42,587** | **37.17** |

#### Complete energy + force inference

| Model | Active elements | Atoms | HPX / cuEq atoms/s | Speedup | HPX / cuEq process peak (GiB) | Process memory saved | Allocated memory saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| C64, `Lh=Le=3` | 4 | 32,768 | **660,467 / 112,515** | **5.87×** | **2.30 / 26.74** | **91.4%** | **93.2%** |
| C128, `Lh=Le=3` | 4 | 16,384 | **294,927 / 60,506** | **4.87×** | **1.88 / 26.53** | **92.9%** | **94.8%** |
| OMat-0 Medium | 3 | 16,384 | **930,985 / 110,726** | **8.41×** | **1.33 / 13.96** | **90.4%** | **95.2%** |
| MH-1 | 3 | 16,384 | **215,418 / 42,788** | **5.03×** | **3.67 / 26.88** | **86.4%** | **86.5%** |

These model-evaluation rates exclude neighbor construction and complete
LAMMPS integration. GPU-resident ordinary-model calls and host-to-host
pretrained-model calls retain their respective timing scopes above.

#### Recorded training capacity

The manuscript's independent fixed-composition training-size scan, using reciprocal graphs with
50 directed edges per atom, gives the following completed-size/OOM brackets.
Memory is peak **allocated** GPU memory at each backend's own largest completed
size. These archived capacity records are separate from the current throughput
measurements above.

| Model | HPX largest completed / first tested OOM | cuEq largest completed / first tested OOM | Completed-size ratio | HPX / cuEq allocated peak at own largest size (GiB) |
|---|---:|---:|---:|---:|
| OMat-0 Medium | **131,072 / 262,144** | **16,384 / 32,768** | **8.0×** | **28.09 / 29.71** |
| MH-1 | **32,768 / 65,536** | **8,192 / 16,384** | **4.0×** | **27.26 / 37.60** |

### Inference: large-graph throughput and Symmetrix-XL 0.3.0

The following large-graph examples use the default HPX single-block paths at
**94,080 atoms and 2,699,340 half bonds**. Inputs and outputs reside on the GPU;
timing covers the public energy-and-force call after preparation. `C` is the
channel count, `Lh` the hidden angular degree, and `Le` the edge angular degree.
The ordinary models have two interactions. Eight-element assignments retain
the complete checkpoint element bank while activating eight elements on the
same geometry; Li/P/S uses the physical LiPS composition.

| Model | Active elements | HPX energy + force throughput (atoms/s) |
|---|---:|---:|
| C64, `Lh=1, Le=3` | 8 | **1,864,514** |
| C128, `Lh=1, Le=3` | 8 | **847,676** |
| OMat-0 Medium | 3, Li/P/S | **947,984** |
| MH-1 | 3, Li/P/S | **189,638** |

**Same-size comparison with Symmetrix-XL 0.3.0.** The next table uses complete
**host-to-host energy-and-force calls**, including coordinate upload and
energy/force download, with changing coordinates and retained neighbor
topology. Both libraries use identical frozen weights and physical structures.
The selected XL paths include the fastest recorded applicable profiles at
these sizes and OMat-0's lower-memory tiled configuration. Pretrained-model
comparisons use the official staged pipeline. Runs use independent allocations
on the same GPU model. GPU memory is the PID-specific NVML process peak for the
listed configuration.

| Model | Atoms | XL 0.3.0 path | HPX / XL atoms/s | HPX / XL throughput | HPX / XL process peak (GiB) | Process memory saved |
|---|---:|---|---:|---:|---:|---:|
| C64, `Lh=Le=3`, two interactions | 110,592 | Whole-module capacity | **319,403 / 245,206** | **1.30×** | **7.07 / 8.08** | **12.5%** |
| C128, `Lh=Le=3`, two interactions | 110,592 | Whole-module capacity | **151,453 / 114,269** | **1.33×** | **10.04 / 14.22** | **29.4%** |
| OMat-0 Medium | 94,080 | Staged capacity | **946,321 / 1,038,145** | **0.91×** | **4.34 / 6.21** | **30.2%** |
| OMat-0 Medium | 94,080 | Staged capacity, tiled | **946,321 / 739,710** | **1.28×** | **4.34 / 4.55** | **4.8%** |
| MH-1 | 21,504 | Staged speed | **210,512 / 184,855** | **1.14×** | **4.59 / 17.50** | **73.8%** |

The MH-1 row is its recorded optimized host-to-host peak at 21,504 atoms.
OMat-0's fastest XL profile is faster than HPX at this point, while HPX uses
less process memory. Against XL's lower-memory tiled path, HPX has both higher
throughput and lower process memory at the same size. These XL 0.3.0
measurements are throughput comparisons at sampled sizes, rather than an OOM
capacity search. XL comparisons here cover inference; training comparisons
use cuEq.

### Single-GPU capacity: physical graphs and synthetic scans

HPX keeps the full graph topology on the host and evaluates bounded GPU pages
when a graph exceeds its single-block budget. All message-passing dependencies
are included in each page's computation. The following **confirmed physical
cutoff-graph endpoints** use MgO replicas for C64/C128 and LiPS replicas for
OMat-0/MH-1, with a 6 Å cutoff and complete energy-and-force evaluations.
Capacity counts apply to these fixed compositions and graph densities. Peak
throughput and throughput at the largest size are separate measurements.

| Model | Confirmed atoms on one GPU | Throughput at this size (atoms/s) | Process GPU peak (GiB) | Host RSS peak (GiB) |
|---|---:|---:|---:|---:|
| C64, `Lh=Le=3`, two interactions | **28,672,000** | **338,880** | **38.55** | **135.5** |
| C128, `Lh=Le=3`, two interactions | **29,503,488** | **173,347** | **39.35** | **139.4** |
| OMat-0 Medium | **45,158,400** | **270,726** | **38.63** | **133.0** |
| MH-1 | **45,158,400** | **71,977** | **38.68** | **133.0** |

These are GPU-input model calls, excluding neighbor construction and complete
LAMMPS integration. C64/C128 endpoint timings include the later paged-message
optimization; pretrained endpoints retain the completed capacity-scan timings.
Paging uses the host RAM shown above in addition to GPU memory.

The manuscript also contains a **synthetic reciprocal-graph capacity scan**
with 50 directed edges per atom for the pretrained models. Here the compared
implementations are HPX with host-assisted paging and cuEq with a GPU-resident
full graph. The ratios describe these execution paths and memory budgets.

| Pretrained model | Largest completed HPX size | Largest completed cuEq size | Capacity ratio |
|---|---:|---:|---:|
| OMat-0 Medium | **52,428,800** | **41,984** | **1,249×** |
| MH-1 | **52,428,800** | **24,576** | **2,133×** |

Synthetic-graph counts and physical-cutoff counts are reported separately.
These capacity ratios compare the implementations used in the measurements;
they do not represent a comparison with a separately paged cuEq implementation.

### LAMMPS and multi-GPU results from the manuscript

On matched-size periodic MgO workloads, HPX's dedicated LAMMPS interface
records **2.64–4.43× complete-timestep throughput** and **84.0–94.0% lower
process GPU memory** than MACE-cuEq through ML-IAP/Kokkos. These C64/C128
models use `Lh=1, Le=3`, two interactions and a 6 Å cutoff. Complete timesteps
include neighbor handling, communication, force evaluation and NVE integration.
An additional single-A100 C64 LiPS measurement at 94,080 atoms records
**1,685,772 atom-steps/s**, with a **3.54 GiB** process peak.

The four-model manuscript study reports the following **2→8 GPU efficiencies**
on A100 40GB GPUs. Strong scaling fixes total atoms; weak scaling fixes atoms
per GPU. With `T_P` denoting complete timestep time on `P` GPUs, the efficiencies
are `T_2 / (4 × T_8)` and `T_2 / T_8`, respectively.
Strong-scaling total atom counts are 1,124,864 (C64), 512,000 (C128), 681,472
(OMat-0) and 262,144 (MH-1). GPU process peaks include initialization and warmup.

| Model | Strong efficiency, 2→8 GPUs | Weak efficiency, 2→8 GPUs | 8-GPU strong throughput (million atom-steps/s) | 8-GPU weak throughput (million atom-steps/s) | Weak-scaling atoms at 8 GPUs | Weak-scaling largest per-GPU process peak (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| C64 | **101.5%** | **91.0%** | **4.091** | **3.694** | **8,489,664** | **15.53** |
| C128 | **93.1%** | **95.4%** | **1.982** | **2.063** | **4,096,000** | **15.72** |
| OMat-0 Medium | **87.7%** | **93.1%** | **1.564** | **1.548** | **5,088,448** | **26.23** |
| MH-1 | **89.1%** | **97.9%** | **0.516** | **0.564** | **2,097,152** | **30.73** |

Each strong/weak curve uses its selected reference load. Distributed execution
can retain and exchange intermediate features that standalone paged execution
recomputes. C64's local strong-scaling workload also fits the direct single-block
path at eight GPUs. These schedule changes can produce superlinear scaling.
The efficiency percentages above use two GPUs as their reference.
The same-size cuEq speedups are given separately above; the four-model curves
use backend-specific loads. The application study also completes **100 ps with
1.16 million atoms using the complete fine-tuned MH-1 checkpoint on four
40 GB GPUs**.

## Installation

Use an isolated environment with a compatible CUDA-enabled PyTorch build:

```bash
git clone https://github.com/Parity-LRX/MACE-ICTC-HPX.git
cd MACE-ICTC-HPX
python -m pip install -e '.[hp,train,conversion]'
```

The `conversion` extra installs `mace-torch` for native MACE checkpoints.
For ordinary ICTC models alone, `.[hp,train]` is sufficient.

The validated runtime includes PyTorch 2.7.1 with CUDA, Triton 3.3.1, and e3nn
0.5.9. CUDA tensor-product JIT compilation also requires a compatible CUDA
toolkit, C++ compiler, and Ninja. Avoid installing different `mace_ictc`
checkouts into the same environment.

GPU operations, compilation, and examples should run on an allocated compute
device. On Slurm clusters, submit them through `sbatch` rather than running
them on a login node.

## Quick start

```python
from mace_ictc.hp import (
    EdgeTensorProduct, GraphMessage, direction_harmonics,
    create_symmetric_contraction, configure_symmetric_contraction,
    channel_linear, normalized_silu,
    create_model, check_model, configure_model, energy_and_forces,
    prepare_for_export,
)

model = create_model(
    channels=96, lmax=2, num_interactions=4, correlation=2,
)
configure_model(model, training=True, policy="generated")
```

Runnable examples demonstrate operator calls and whole-network force training:

```bash
python examples/operators.py --lmax 3 --edges 257
python examples/model.py --lmax 3 --layers 3 --layout packed
python examples/periodic_model.py --channels 65 --layers 2 --steps 2
```

- [Full operator and whole-network API](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/HP_API.en.md)
- [Operator example](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/operators.py)
- [Whole-network example](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/model.py)
- [Periodic force-training and inference example](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/periodic_model.py)
- [MH-1 inference, fine-tuning and deployment](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/mh1.md)
- [OMat-0 training, inference and deployment](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/omat0.md)
- [LAMMPS installation and build](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/installation.md)
- [LAMMPS native interface and all options](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/lammps.md)
- [MPI, multi-GPU and large systems](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/multi_gpu.md)
- [Validation scope](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/validation.md)

## Dynamic LAMMPS deployment

Frozen checkpoint inference defaults to automatic full-graph or capacity scheduling
in Python and LAMMPS. A complete single tile uses the original fast kernels.
Compatible deeper ordinary backbones use GPU rolling when paged. Select
`execution_profile="speed"` for full-graph execution or
`multilayer_schedule="prefix", state_storage="host"` for the original prefix
schedule. See the **[default inference guide](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/inference.md)**
([中文](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/inference.md)) for Python, CLI and native pair-style controls.

On NVIDIA GPUs with compute capability 8.0 or later, HPX selects message
kernels and channel tiles from the model, graph and device capabilities.
Keep the default `auto` profile to use these kernels within the available
memory budget. Build CUDA extensions and Kokkos for the target GPU.

The primary HPX MD route is `mff/torch/kk native_periodic`. It loads supported
ordinary ICTC, MH-1 and OMat checkpoints directly, using Kokkos data preparation
and an embedded Python HPX evaluator. It does not require a `.pt2` export.
Build with `MFF_ENABLE_PERIODIC_HP=ON` and keep the matching Python environment
available at runtime.

```lammps
units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data system.data
pair_style mff/torch/kk 6.0 cuda native_periodic
pair_coeff * * model.pth O Mg
```

Use the checkpoint's exact cutoff and the element order of the LAMMPS atom
types. Launch with the supplied [rank wrapper](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/run_rank.sh)
after following the [complete example](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/README.en.md). The native
route uses dynamic execution, FP32 learned features and FP64 energy
accumulation, including E0 and supported ZBL terms. It provides forces,
per-atom energy and global virial. Native multi-rank execution exchanges
features and adjoints between message layers with one MPI rank per GPU.
CUDA Graphs, TF32 and BF16 compensation are not used by these examples.

The `.pt2`/TorchScript core route remains available as a separate deployment
mode; its build and export details are retained in the
[package reference](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/lammps_user_mfftorch/README.md).

## Layout compatibility and derivatives

Standalone tensor products expose both `ir_mul` and `mul_ir` buffer layouts.
Use `execution="legacy"` to select the compatible execution route that
performs `mul_ir` layout conversions inside the tensor-product autograd boundary:

```python
op = EdgeTensorProduct.create(
    channels=64, input_lmax=3, edge_lmax=3,
    layout="mul_ir", execution="legacy",
)
```

Both routes use the current Cartesian coefficients and derivative
implementations. The default `execution="direct"` retains the specialized
adjoint schedule. This option applies to standalone tensor products;
whole-network execution is configured through `configure_model`.

Standalone tensor products support ordinary and mixed autograd in eager CUDA
execution. Geometry and higher derivatives retain differentiable reference
fallbacks. `GraphMessage` accepts feature blocks, while `PackedGraphMessage`
provides a native two-dimensional buffer interface. See the API guide for
path ordering, gate shapes, fixed base coefficients, and derivative coverage.

## Runtime policies

The default whole-network policy is qualified `auto` HPX with `packed` layout;
`fused_pack` is an explicit alternative. Configuration preserves model
parameters, checkpoint keys, and existing trainability. It does not freeze
trainable tensor-product coefficients to enable a faster route.

GPU HP uses IEEE arithmetic for its FP32 paths. Configuration sets PyTorch matrix precision to
`highest` and disables matmul and cuDNN TF32 for the process; these settings
are not automatically restored. Supported execution requires compatible
tensor dtypes and devices.

Architecture settings include `channels`, `lmax`, `edge_lmax`,
`num_interactions`, and `correlation`. Positive channel counts need not be
multiples of 32; interaction depth is not fixed to two layers. Whole-network
configuration requires `0 <= lmax <= edge_lmax`. Qualified coverage includes
correlation orders 2 and 3, with order 1 supported for compatibility.
Structural support does not imply that every architecture has been validated
or that every schedule improves both speed and memory.

Current policies include shared element/channel GEMMs, destination-node
aggregation, native geometry schedules, bounded high-angular-order
contractions, and optional gate or radial rematerialization. High-L schedules
use device- and workload-dependent channel tiling. Optional CSR, indexed
species, message-chunk, and gradient-role schedules are documented in the API
guide. Performance should be measured for the actual workload.

For qualified single-device L4/L5 correlation-order-three plans, dense
reference U constants may reside on CPU while factorized GPU constants,
features, learning weights, and derivatives remain on the FP32 GPU path.
Use `reference_buffer_policy="device"` when conventional device residency is
required. Distributed wrappers retain device buffers. `high_l_policy="off"`
restores the preceding high-L schedule, and `policy="reference"` selects the
reference implementation.

## Force-training adjoints

Generated SC training adjoints share live packed inputs within each call.
Wide coefficient banks use compact weight-adjoint sums selected from circuit
metadata. These optimizations are enabled with the existing generated plan;
they do not require fixed channel, atom or species counts.

For fixed TP coefficients, generated mixed message adjoints also return
harmonic-coordinate cotangents directly, including the coordinate gradients
used by force-loss training. Higher derivative graphs retain the
differentiable reference expression. Learned weights, trainability and
checkpoint keys are preserved.

## Frozen inference

Generated eager inference with `species_schedule="indexed"` enables
`inference_sc_fusion=True` by default. Frozen CUDA FP32 SC kernels fuse the
immutable basis transforms and channel packing into their input/output code.
Frozen SC projections and TP path-scale folding are reused until ordinary
weight updates, checkpoint loading, storage replacement or dtype/device
changes invalidate them. Coordinates, features and topology remain live.

Frozen inference selects 32- or 64-bit element offsets from each buffer's
address span, including padded kernel lanes. Large fields use 64-bit address
arithmetic while features remain FP32 and energy accumulation remains FP64.
This selection imposes no atom-count or channel-count divisibility rule.
Dynamic launch packets also retain byte offsets beyond 4 GiB. Device memory,
CUDA launch dimensions, and the LAMMPS per-packet MPI count ABI still apply.

The kernels derive their dimensions from the circuit plan and accept arbitrary
positive channel and species counts within the existing supported SC plans.
Trainable banks and higher derivatives keep the differentiable route.
`inference_sc_fusion=False` restores separate SC transforms. Performance and
capacity inference both use this optimization; `gate_cache_bytes` controls
their gate-memory tradeoff independently. Configuration never freezes weights.

HPX uses a default radial interpolation lower bound of **0.05 Å** for
ordinary, MH-1 and OMat-0 models in training and inference, including native
`mff/torch/kk` inference. Set `lower`, `min_bond_A`, `--min-bond-distance`
or LAMMPS `radial_lower` to override it. Shorter bonds trigger direct
radial evaluation.

[OMat-0 training](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/omat0.md)
rebuilds differentiable quintic tables from the current parameters on each
forward pass. Set `OMatTrainingConfig(tabulate_radial=False)` to evaluate
the radial network directly.

## Frozen OMat inference

`mace_ictc.hp.prepare_omat_inference(checkpoint, graph)` converts a supported
two-layer OMat checkpoint in memory, retaining Agnesi, density normalization,
ZBL, E0 and every element bank. The default schedule uses native FP32 features
and radial functions, with FP64 energy accumulation including ZBL and FP64
force assembly. It executes dynamically without CUDA Graph capture.

The default 1-GiB coefficient budget first considers expanded radial gate
tables, then narrow radial hidden-state tables; it evaluates the original
networks when neither fits. Expanded tables reserve half of this budget for
their temporary packed copy. The interpolation has 256 intervals and degree
seven, with a default lower bound of 0.05 Angstrom. Shorter bonds evaluate the
original radial functions. Frozen messages and node intermediates use bounded
workspaces; the coefficient budget does not bound total GPU memory.

Paged first-message force adjoints cache the half bonds incident to each node
page, visiting each bond at most once per endpoint page. This keeps the existing
page accumulation order and avoids scanning the entire graph for every page.
The graph-dependent index is rebuilt by `with_graph`. Python's
`moment_edge_schedule="scan"` or CLI `--hpx-moment-edge-schedule scan` restores
the original full-edge scans; the default is `indexed`.

Use `plan.with_graph(new_graph)` after topology or element changes. It rebuilds
graph-dependent buffers and shares immutable radial coefficients when the
active elements and interpolation settings match. Coordinates remain live;
neither this reuse nor the workspace schedule fixes the neighbor topology.

The `mff-omat-infer` CLI exposes `--hpx-frozen-mode auto|table|hidden|live`,
`--hpx-message-page-edges`, `--hpx-node-page`,
`--hpx-interpolation-intervals` and `--min-bond-distance`. Explicit table modes
override the coefficient budget. `--no-hpx-bounded-workspace` (Python:
`bounded_workspace=False`) restores the preceding schedule and its 512-MiB
coefficient budget. These entry points require frozen weights and support
first-derivative force inference. For live canonical OMat HPX training and FP64
energy reductions, follow the [OMat-0 chapter](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/omat0.md).

## Deployment

Whole-model AOTInductor preparation uses bounded contractions and partitioned
tensor products where supported. Prepared packages contain the constants and
frozen weights needed for energy-and-force inference while preserving the
checkpoint schema. Keep each `.pt2` package with its metadata sidecar.

Updating Python source does not update an existing compiled package: re-export
the model to adopt a new execution plan. Eager qualification does not establish
AOTI or LAMMPS performance for every architecture. Deployment currently
supports energy and force; follow the LAMMPS guide for build requirements,
element mapping, ownership masks, and distributed halos.

## License

New HP implementations are licensed under
[PolyForm Noncommercial 1.0.0](LICENSE). Separate
[commercial licensing](COMMERCIAL_LICENSE.md) is available. Previously
MIT-licensed code and third-party components retain their original rights;
see [LICENSE_SCOPE.md](LICENSE_SCOPE.md) and [NOTICE](NOTICE).

The complete PolyForm permitted-use terms apply, including its educational
and public-research-organization provisions. Commercial uses outside those
permissions require separate written authorization. This is a
source-available, noncommercially licensed distribution, not an OSI-approved
open-source license.

The software license does not grant licenses to third-party model weights,
patents, or trademarks. Distribution of LAMMPS/GPL interfaces and combined
binaries must respect their applicable licenses.
