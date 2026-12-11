# MACE-ICTC-HPX

HPX stands for **High Performance Extreme**.

**Public release 0.1.0.** New HPX implementations are available under the
[PolyForm Noncommercial 1.0.0 license](LICENSE). Earlier MIT-licensed code and
third-party components retain their original licenses, as described in
[LICENSE_SCOPE.md](LICENSE_SCOPE.md).

High-performance Cartesian tensor operators and whole-network runtimes for
MACE-compatible atomistic models. The library provides tensor products,
graph-message aggregation, direction harmonics, symmetric contractions,
channel operations, energy/force/stress training, dynamic LAMMPS deployment, and AOTInductor
export.

**[English user manual](docs/manual/en/README.md)** · **[详细中文说明书](docs/manual/README.md)**

The manual covers installation, Python training
and inference, model conversion, every native LAMMPS option, MPI/GPU binding,
restart, and troubleshooting. Start with the
[LAMMPS dedicated interface](docs/manual/en/lammps.md) and
[runnable LAMMPS examples](examples/lammps/README.en.md) for MD deployment.

**MACE-MH-1: [English guide](docs/manual/en/mh1.md) · [中文专章](docs/manual/mh1.md)**
covers model/head inspection, dynamic inference, force/stress fine-tuning, recovery,
complete native model packaging and single/multiple GPU LAMMPS deployment.

**MACE-OMat-0: [English guide](docs/manual/en/omat0.md) · [中文专章](docs/manual/omat0.md)**
covers HPX half-bond fine-tuning of canonical parameters, frozen inference, weight recovery,
complete model saving and LAMMPS deployment, with the training/inference
boundaries stated explicitly.

This repository contains the library, API documentation, usage examples and public
correctness tests. Benchmarks, raw results, cluster task scripts and historical
source snapshots are maintained separately. It has no dependency on `chorus_o2u1`.

The distribution name is **`ictc-o3-hp`**. The Python namespace **`mace_ictc`**
is retained for compatibility with existing imports, model classes, and
checkpoints. The main entry point is `mace_ictc.hp`.

## Installation

Use an isolated environment with a compatible CUDA-enabled PyTorch build:

```bash
git clone https://github.com/Parity-LRX/MACE-ICTC-HPX.git
cd MACE-ICTC-HPX
python -m pip install -e '.[hp,train]'
```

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

- [Full operator and whole-network API](docs/HP_API.en.md)
- [Operator example](examples/operators.py)
- [Whole-network example](examples/model.py)
- [Periodic force-training and inference example](examples/periodic_model.py)
- [MH-1 inference, fine-tuning and deployment](docs/manual/en/mh1.md)
- [OMat-0 training, inference and deployment](docs/manual/en/omat0.md)
- [LAMMPS installation and build](docs/manual/en/installation.md)
- [LAMMPS native interface and all options](docs/manual/en/lammps.md)
- [MPI, multi-GPU and large systems](docs/manual/en/multi_gpu.md)
- [Validation scope](docs/manual/en/validation.md)

## Dynamic LAMMPS deployment

Frozen checkpoint inference defaults to automatic full-graph or capacity scheduling
in Python and LAMMPS. A complete single tile uses the original fast kernels.
Compatible deeper ordinary backbones use GPU rolling when paged. Select
`execution_profile="speed"` for full-graph execution or
`multilayer_schedule="prefix", state_storage="host"` for the original prefix
schedule. See the **[default inference guide](docs/manual/en/inference.md)**
([中文](docs/manual/inference.md)) for Python, CLI and native pair-style controls.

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
types. Launch with the supplied [rank wrapper](examples/lammps/run_rank.sh)
after following the [complete example](examples/lammps/README.en.md). The native
route uses dynamic execution, FP32 learned features and FP64 energy
accumulation, including E0 and supported ZBL terms. It provides forces,
per-atom energy and global virial. Native multi-rank execution exchanges
features and adjoints between message layers with one MPI rank per GPU.
CUDA Graphs, TF32 and BF16 compensation are not used by these examples.

The `.pt2`/TorchScript core route remains available as a separate deployment
mode; its build and export details are retained in the
[package reference](lammps_user_mfftorch/README.md).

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

HPX radial-table preparation defaults to **0.05 Angstrom** for ordinary models,
MH-1 and OMat-0, including native `mff/torch/kk` deployment and table-based
training. Explicit `lower`, `min_bond_A`, `--min-bond-distance` and LAMMPS
`radial_lower` values override this bound. OMat-0 training defaults to live
radial compression: each forward rebuilds differentiable coefficients from the
current canonical weights in FP64, then supplies FP32 coefficients and features
to the projected-message kernels. Energy accumulation, including E0 and ZBL,
uses FP64. Bonds below the selected lower bound use the original direct radial
formulas. Set `tabulate_radial=False` to select direct OMat-0 training explicitly.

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
energy reductions, follow the [OMat-0 chapter](docs/manual/en/omat0.md).

## Deployment

Whole-model AOTInductor preparation uses bounded contractions and partitioned
tensor products where supported. Prepared packages contain the constants and
frozen weights needed for energy-and-force inference while preserving the
checkpoint schema. Keep each `.pt2` package with its metadata sidecar.

Re-export an existing `.pt2` package to adopt a new execution plan. The
AOTInductor exported-core route described here returns energy and forces.
The dedicated native LAMMPS route also supports global stress and virial for
pressure and NPT dynamics. Follow the [LAMMPS guide](docs/manual/en/lammps.md)
for build requirements, element mapping, ownership masks and distributed halos.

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
