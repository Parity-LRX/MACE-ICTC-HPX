# MACE-ICTC-HPX User Manual

English · [简体中文](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/README.md)

HPX stands for **High Performance Extreme**. This manual covers installation, model preparation, Python training and inference, and the dedicated LAMMPS GPU interface for atomistic simulation.

The repository is named `MACE-ICTC-HPX`. The pip distribution remains `ictc-o3-hp`, and the Python package remains `mace_ictc` for compatibility with existing imports and checkpoints.

## Reading guide

| Document | Contents |
|---|---|
| [Installation and build](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/installation.md) | Python, CUDA/SM targets, the LAMMPS installer, Kokkos/LibTorch and embedded Python |
| [Python, training and model preparation](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/python.md) | Operators, periodic graphs, force-loss double backpropagation, training CLI, MACE conversion and OMat inputs |
| [Default dynamic inference and capacity scheduling](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/inference.md) | Unified ordinary/OMat-0/MH-1 entry point, full-graph/rolling execution and speed/prefix overrides |
| **[MACE-MH-1: inference, fine-tuning and deployment](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/mh1.md)** | Inspecting heads/elements, dedicated Python APIs, training recovery, complete model packaging and LAMMPS |
| **[MACE-OMat-0: training, inference and deployment](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/omat0.md)** | HPX half-bond parameter training, frozen inference, recovery, complete weights and LAMMPS |
| [Dedicated LAMMPS interface](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/lammps.md) | Complete `native_periodic` usage and options, model families, energy/forces/pressure, MD and restart |
| [MPI, multiple GPUs and large systems](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/multi_gpu.md) | One rank per GPU, binding, Slurm, halos, communication, memory and load balance |
| [Troubleshooting](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/troubleshooting.md) | Build, model, input, communication and numerical errors |
| [Validation and reproduction](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/validation.md) | Tested examples, dynamic neighbors, energy accumulation and restart checks |
| [Complete Python API reference](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/HP_API.en.md) | Parameters, layouts, derivative coverage and advanced schedules |

For a first deployment, read the installation chapter and run the [complete LAMMPS example](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/README.en.md). With an existing model and LAMMPS binary, start with the [dedicated interface](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/lammps.md). MH-1 users can go directly to its [model-specific chapter](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/mh1.md).
OMat-0 users can go directly to the [OMat-0 chapter](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/omat0.md), which distinguishes native training from frozen HPX inference.

## Terminology

| Term | Meaning in HPX |
|---|---|
| `C` / channels | Multiplicity of each angular block; buffer widths also include `2l+1` and path multiplicities |
| `lmax` / `edge_lmax` | Maximum angular degree of hidden features / edge direction features |
| `correlation` / ν | Order of the symmetric product; distinct from the number of message layers |
| TP / SC | Tensor-product coupling / symmetric contraction |
| Half-bond | A paired directed-edge representation organized around one physical bond, retaining both endpoint contributions and periodic images |
| Explicit force evaluation | A dedicated force adjoint for the corresponding forward plan; the interface returns forces directly |
| E0 | Element-dependent atomic reference energy defining the total-energy baseline |
| Owned / ghost | Atoms owned by the rank / neighborhood copies; global energy counts owned atoms |
| MPI rank | A process participating in domain decomposition; GPU deployment recommends one rank per GPU |
| Kokkos / LibTorch | LAMMPS device data and execution components / the PyTorch C++ library |
| AOTI | The AOTInductor exported-core route, configured separately from native checkpoint inference |
| SM / CC | GPU architecture / compute capability, determining CUDA and Kokkos compilation targets |

## Choosing an entry point

| Task | Entry point | Model and outputs |
|---|---|---|
| Standalone Cartesian operators | `mace_ictc.hp` | TP, graph messages, direction harmonics, SC and channel maps |
| Ordinary ICTC training/fine-tuning | `mff-train` or periodic training APIs | ICTC checkpoints and energy/force training |
| Ordinary MACE conversion | `mff-convert-mace` | ICTC `.pth` with architecture and E0 metadata |
| Dynamic ordinary-model energy/forces | `prepare_periodic` | Current positions, cells and reciprocal neighbor graphs |
| MH-1 inference/fine-tuning | `prepare_mh1_inference` / `FoundationTrainHP` | Native MH-1 checkpoints; see the [MH-1 chapter](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/mh1.md) |
| OMat `.model` inference in Python | `load_omat`, `prepare_omat_inference`, or `mff-omat-infer` | Total energy, interaction energy and forces |
| HPX fine-tuning of native OMat weights | `OMatTrainHP` / `prepare_omat_training` | Canonical parameters, explicit half bonds and mixed second backward; see [OMat-0](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/omat0.md) |
| Native HPX GPU inference in LAMMPS | `mff/torch/kk ... native_periodic` | Supported checkpoints loaded directly, without a `.pt2` export |
| Existing `.pt2` / TorchScript deployment | Exported-core mode of `mff/torch` or `mff/torch/kk` | The existing export workflow and metadata |

**The primary LAMMPS workflow in this manual is `mff/torch/kk native_periodic`.** C++/Kokkos connects LAMMPS to an embedded Python HPX evaluator, which reads current coordinates and neighbor relations and evaluates half-bond messages and explicit force adjoints. Python, CUDA PyTorch and HPX remain runtime dependencies.

Native inference and exported-core inference are different modes of the same pair style. Their model preparation differs. The `.pth`, `.model` or `.pt2` extension alone does not identify an architecture; loaders inspect the contents.

## First commands after installation

Run these commands in a GPU compute environment. On Slurm clusters, use an allocated compute job.

```bash
# Install CUDA PyTorch first; run from the repository root.
python -m pip install -e '.[hp,train,conversion]'

# Exercise the operator entry points.
python examples/operators.py --lmax 3 --edges 257

# Periodic energy/forces, force-loss gradients and a replacement graph.
python examples/periodic_model.py --channels 65 --layers 2 --steps 2

# Inspect the actual installed CLI options.
mff-train --help
mff-convert-mace --help
mff-omat-infer --help
```

The initialized weights in these examples test interface connectivity. Production MD requires trained models validated for the target chemistry.

## Minimal native LAMMPS input

Build LAMMPS with `MFF_ENABLE_PERIODIC_HP` as described in [installation](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/installation.md), then use:

```lammps
units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data system.data

# 6.0 must equal the checkpoint cutoff.
pair_style mff/torch/kk 6.0 cuda native_periodic
# Here type 1=O and type 2=Mg; use your data-file type order.
pair_coeff * * model.pth O Mg

neighbor 0.5 bin
neigh_modify every 1 delay 0 check yes
fix integrate all nve
timestep 0.001
thermo 100
thermo_style custom step atoms temp pe ke etotal
run 1000
```

Launch on one GPU:

```bash
export CUDA_VISIBLE_DEVICES=0
bash /path/to/MACE-ICTC-HPX/examples/lammps/run_rank.sh \
  /path/to/lmp -in in.lmp
```

Define masses and the required velocities in the data or input. Initialize velocities when starting from a static structure. In `metal` units, time is measured in ps: `0.001` is 1 fs. Check integration error for the chosen model and system.

## Numerical and execution conventions

- The native LAMMPS route retains FP64 coordinates/cells, uses native FP32 learned features, and accumulates energy in FP64, including E0 and the adapter's ZBL terms.
- Execution is dynamic. Atom counts need not be multiples of 128, and channels need not be multiples of 32. The corresponding adapter must support the architecture.
- HPX disables PyTorch matmul/cuDNN TF32 and sets matrix precision to `highest`. These process-wide settings are not automatically restored.
- These examples enable neither CUDA Graphs, TF32, AMP nor BF16 compensation.
- Positions, topology and weights are separate state. Rebuild graphs after neighbor/species changes and rebuild frozen plans after weight updates.
- Ordinary periodic Python `energy` is interaction energy; add E0 in FP64 at the caller. The LAMMPS adapter adds checkpoint E0 itself. Avoid adding it twice. MH-1's dedicated inference API returns total energy, as explained in its chapter.
- Standalone operators and generic reference helpers have interface-specific output dtypes. The periodic/native examples explicitly check FP64 energy.

## Files and distribution

Public documentation and examples exclude model weights, internal comparison scripts and raw benchmark results. Third-party checkpoints retain their own licenses. See [LICENSE_SCOPE](../../../LICENSE_SCOPE.md) for the code.

LAMMPS binaries and generated-kernel caches depend on their build environments. Reinstall and rebuild after changing the C++ pair style. Updating Python source does not update an existing `.pt2` export.
