# LAMMPS USER-MFFTORCH

`USER-MFFTORCH` connects LAMMPS to MACE-ICTC-HPX (**High Performance Extreme**).
The primary HPX route is `mff/torch/kk native_periodic`: it directly loads
supported ordinary ICTC, MH-1 and OMat checkpoints using an embedded Python HPX
runtime and Kokkos/CUDA data preparation. A separate LibTorch/AOTInductor route
loads exported `.pt2` or legacy TorchScript cores.

The [English manual](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/README.md) and
[中文说明书](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/README.md) cover
[installation and build](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/installation.md),
[all native interface options](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/lammps.md),
[MPI and multi-GPU execution](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/multi_gpu.md),
[troubleshooting](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/troubleshooting.md) and
[validated scope](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/validation.md).
MH-1 has a dedicated [inference/fine-tuning/deployment chapter](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/mh1.md).
OMat-0 has a dedicated [training/inference/weights/deployment chapter](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/omat0.md).
Start with the [runnable examples](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/README.en.md).
The [older build reference](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/lammps_user_mfftorch/docs/BUILD_AND_RUN.md) retains exported-core details.

## What It Provides

Pair styles:

- `pair_style mff/torch/kk ... native_periodic`: dynamic half-bond HPX inference,
  including layer-wise MPI feature/adjoint exchange. Use this for native HPX MD.
- `pair_style mff/torch`: C++ + LibTorch/AOTI exported-core inference.
- `pair_style mff/torch/kk` without `native_periodic`: Kokkos/CUDA data preparation
  for the exported-core route.

Native HPX accepts supported `.pth`/`.model` checkpoint contents without an
export step and needs its Python environment at runtime. The exported route
uses an AOTInductor `.pt2` core prepared by `mff-export-aoti`, or a compatible
legacy TorchScript `core.pt`, together with its metadata.

## Native periodic half-bond inference

Build with Kokkos CUDA and `-D MFF_ENABLE_PERIODIC_HP=ON`. Set
`Python3_EXECUTABLE` to the interpreter for the CUDA PyTorch installation used
by `CMAKE_PREFIX_PATH`. The interpreter needs the corresponding `mace_ictc`
source or installation on its import path.

```lammps
units metal
atom_modify map array
# Read or create the periodic system before setting the pair coefficients.
pair_style mff/torch/kk 6.0 cuda native_periodic
pair_coeff * * ictc.pth Al
```

Use one MPI rank per NVIDIA GPU with compute capability 8.0 or newer. Compile
Kokkos for the target architecture and bind each rank to its assigned GPU.
With one visible GPU per rank, launch with `-k on g 1 -sf kk -pk kokkos neigh full
newton off gpu/aware off comm no comm/forward device` and supply a supported
short-range FP32 checkpoint and its model cutoff. The adapter accepts converted
MACE-ICTC checkpoints and the supported MH-1 and OMat foundation checkpoints;
`model_kind auto` selects the adapter from the checkpoint architecture.
One rank folds periodic images. Multiple ranks use owned atoms and a one-hop
halo, exchange hidden features and their adjoints between message layers, and
return ghost force contributions to their owners. Network depth comes from the
checkpoint. Ordinary models can use more than two message layers.
The force evaluator reads live FP64 coordinates and cells, accumulates energies
in FP64 including ZBL, and submits ordinary CUDA launches. Features stay in
native FP32 with TF32 disabled. The route provides forces, global virial and
per-atom energy. Ordinary models use a 768-interval cubic radial table from
0.5 Å to the model cutoff; foundation adapters retain their HPX radial schedules.
Shorter bonds use the original radial evaluator on the same half bonds.

`mpi_mode layer` is the default distributed route. `mpi_mode halo` retains a
depth-expanded halo and owned-energy differentiation for checking an overlapping
domain route. Both use the checkpoint's physical cutoff. Feature/adjoint
communication in `layer` uses LAMMPS MPI packets staged through the host; it does
not require CUDA-aware MPI. Native inference does not use CUDA Graphs.

`mpi_staging gpu` is the default packet implementation. It packs and imports
forward features on the GPU and groups reverse updates by destination row on
the GPU. Each scalar retains the original host implementation's FP64 addition
order, including repeated periodic images and relay packets; it is cast to FP32
once at its owner. Only relay rows and owners touched by multiple packets retain
FP64 partial sums between packets. The input gradient is preserved separately.
Packets use the ordinary LAMMPS double ABI; model features remain native FP32.

With GPU packet staging, `mpi_forward_pack yes` is the default: two unchanged
FP32 bit patterns occupy each 64-bit forward packet word. Odd feature widths
pad only the unused final slot. The carrier undergoes no floating-point
arithmetic.
`mpi_forward_pack no` selects the original widened forward packets.
`mpi_staging host` retains its original packet format. Packing works with both
`gpu` and `kokkos` staging in multi-rank layer exchange and uses the same
host-staged MPI transport.

`mpi_reverse_pack auto` requests reverse feature packing by default; `yes`
also requests it while retaining every eligibility check, and `no` selects the
original flat-double protocol. When this CLI option is omitted,
`MFF_NATIVE_REVERSE_PACK=0|1` overrides the default request. Explicit CLI values,
including `auto`, take precedence over the environment.
Pristine FP32 source rows without FP64 partials use two unchanged bit patterns
per 64-bit carrier. FP64 partial rows remain complete doubles, with the original
addition order and final cast points. This introduces no compensated arithmetic
or model-tensor dtype change; energy accumulation remains FP64.
Packing requires native `layer` + `gpu` staging, a compatible CommBrick
communicator, a valid index plan and valid per-packet counts on every rank.
`host`, `kokkos`, or a CommKokkos build without a recognized Pair-dispatch macro
use a uniform flat fallback. CONFIG and active records under `MFF_DEBUG_BUNDLE=1`
distinguish the request from actual activation.

The default retains classic LAMMPS packet scheduling with host-staged MPI.
`mpi_staging kokkos` selects Kokkos device Pair callbacks for the same operations,
also supporting host-staged MPI; it does not require CUDA-aware MPI. Its relative
performance depends on the system. This optional mode requires compatible
Kokkos Pair callback and dispatch APIs, detected at build time. Standard
22 Jul 2025 Update 5 uses the default `gpu` or `host` staging; requesting the
unavailable optional mode is rejected explicitly.
`mpi_staging host` selects the original CPU
implementation with the same fields and ordered adjoint sums. These options
apply only to multi-rank `mpi_mode layer` execution. Packet plans are checked
against the current send lists and ownership, so atom migration and changing
neighbor graphs invalidate stale plans.

Frozen node stages skip ghost updates; the full topology remains available for
force collection. Channel maps use owner prefixes where applicable. Later linear
maps run before feature exchange, so only their required output degrees are
sent; local residuals retain their original node features. Replacing a neighbor
graph keeps immutable radial coefficients and releases the dead graph before
rebuilding.

Ordinary-model `FrozenInference` also releases dead dynamic-MPI adjoint scratch
after its final reads are queued, making allocator-cache blocks available to
reverse exchange. `ICTC_HP_RELEASE_ADJOINT_SCRATCH=0` restores the previous
lifetimes. Calls without feature exchange and recorded execution keep their
existing behavior; stream synchronization, arithmetic and dtypes are unchanged.

Ordinary models default to `receiver_workspace auto`: with layer exchange and
ghost atoms, first messages, node states and projected message workspaces retain
only owned rows. Exchanged features and their adjoints still include ghost rows.
This applies to two-layer and deeper checkpoints and supports degree workspaces.
`receiver_workspace compact` explicitly requests this ownership-based layout;
`receiver_workspace full` selects the previous full-node workspace. Single-rank
folded graphs retain their existing layout. Foundation adapters retain their
own workspace schedules.
Completed communication scratch buffers return to PyTorch's allocator cache
between model stages; index plans remain cached. No device-wide cache flush is
required.
The paged OMat first message and its transpose process only pages containing
owned nodes. First-stage messages and features retain only owner rows; the
projected field is expanded for halo exchange. The last active first-message
page keeps the original GEMM dimensions and addition order. The second-stage
degree projections and node adjoints also retain only owner rows. Edge adjoints
keep the full-node path layout with zero ghost cotangents, so ghost force
collection uses the complete topology.

For dynamic MPI runs, the optional launcher setting
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` can reduce allocation
fragmentation when supported by the installed PyTorch. Set it before starting
LAMMPS. This is a process-wide allocator setting; the launcher owns its choice.
Rebuild the Kokkos pair style after updating its C++ implementation.

```lammps
pair_style mff/torch/kk 6.0 cuda native_periodic mpi_mode layer mpi_staging gpu
pair_coeff * * model.pth O Mg
```

The foundation options are `head NAME` for MH-1, `radial_bank auto|full|compact`
for MH-1, and `radial_mode auto|table|hidden|live` for OMat. The default MH-1 head
is `omat_pbe`; all checkpoint elements and heads remain available. Set
`model_kind ordinary|mh1|omat` to require a particular adapter. These options
apply to frozen force inference; they do not enable distributed training.

Use the optional `radial_lower` argument after `native_periodic` to set the
table's lower bound in Å. The default is 0.05 Å; explicitly select 0.5 Å to retain the previous range. The value must be positive and below the model cutoff.
Use an index variable in the input deck to allow a command-line override.

```lammps
variable radial_lower index 0.05
pair_style mff/torch/kk 6.0 cuda native_periodic radial_lower ${radial_lower}
```

Add `-var radial_lower 0.6` to the `lmp` command to use 0.6 Å for that run.

The updated C++ interface defaults to `degree_workspace auto`. It enables
two-group message workspace reuse for ordinary models with hidden Lh >= 2,
C >= 128 and C divisible by 64. Auto disables this workspace when
`channel_projection` is `legacy` or `triton`. The choice reads only model
structure when loading the checkpoint, independently of atom count or rank.
MH-1 and OMat retain their existing workspace behavior.

```lammps
variable degree_workspace index auto
pair_style mff/torch/kk 6.0 cuda native_periodic degree_workspace ${degree_workspace}
```

Use `-var degree_workspace no` to disable it or `-var degree_workspace yes`
to request the previous manual schedule. Explicit yes retains its original
C >= 128 and multiple-of-64 eligibility rule, including at lower hidden L.
`radial_lower` and `degree_workspace` can appear in either order after
`native_periodic`.

The dedicated Python `KokkosPeriodicHP` constructor still defaults to
`degree_workspace=False`; pass `None` explicitly for auto. An old C++ bridge
omits the false keyword, so this Python default preserves its default off
and explicit no. The generic `prepare_periodic` default also stays False.
The new C++ bridge passes None/False/True explicitly for auto/no/yes.

`channel_projection auto|legacy|triton|cublas` controls ordinary-model channel
linear maps. The default `auto` uses strict FP32 cuBLAS for hidden Lh >= 2
and C >= 64, independently of local atom counts after domain decomposition.
Lh denotes the hidden-feature degree, not the edge-geometric degree. Other
configurations retain the previous schedule. Odd channel counts are supported;
there is no multiple-of-32 requirement for this selection. `legacy` reproduces
the previous projection schedule and disables an auto workspace. Explicit
`degree_workspace yes channel_projection legacy` retains the manual schedule.
`triton` and `cublas` select an implementation explicitly. An active workspace
rejects `triton`; auto avoids that conflict by disabling the workspace.
Other channel configurations ignore a yes workspace request.
MH-1 and OMat accept only `auto` because they use their own projection plans.

```lammps
pair_style mff/torch/kk 6.0 cuda native_periodic channel_projection auto
```

Reinstall the updated `USER-MFFTORCH` package and matching CMake modules, rebuild
the complete LAMMPS binary and start fresh processes to expose these CLI options,
the auto workspace default and reverse-packing default. Updating Python alone
does not add new CLI values or defaults to an older executable. The
[English manual](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/lammps.md#channel-projection-for-ordinary-models)
and [Chinese manual](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/lammps.md#普通模型的通道投影) describe the
configuration and fallback controls.

## Generated operators for exported cores

For the separate exported-core route, export defaults to `--operator-plan auto`.
Qualified frozen FP32 MACE-ICTC models with positive channels, L<=5,
correlation=1/2/3 and full-CG
bridge-U products automatically use generated operators. Unsupported models
keep their existing route and print a fallback reason. Export using:

```bash
python -m mace_ictc.cli.export_aoti_core --checkpoint model.pth --elements H,C,O \
  --angular-basis ictd --embed-e0 \
  --atoms 128 --degree 50 --device cuda --out core_generated.pt2
```

Use `--operator-plan generated` to require generated coverage, or
`--operator-plan checkpoint` to retain the legacy export route. The package
sidecar records the selected plan. This policy does not limit interaction depth
to two layers; two/three-layer LAMMPS execution is qualified below.

Use the trained species, dtype and neighbor normalization. `generated` requires
a FP32 checkpoint, no interaction attention and no cuEq modules. TP and angular
harmonics retain the Cartesian ICTC basis; symmetric contraction retains its
existing internal basis bridge. Torch 2.7.1/cu128 was tested with a standalone
C++ LibTorch/AOTI runtime; Python and Triton are needed during export only.

Generated export enables the owned-energy input automatically and writes the
interaction depth into `core_generated.pt2.meta`. Keep the sidecar with the
package. Export `.pt2` using the CUDA architecture of the deployment GPU so its
compiled kernels can load there. Dynamic N/E export is the default, avoiding a maximum-node padding
allocation when the ghost count varies.

High-L generated export uses bounded sparse cor3 contractions and input-degree
TP partitions with channel tiles. Canonical high-L/cor3 reference U remains on
CPU after preparation; the package captures only its required factorized GPU
constants. `--reference-buffer-policy device` retains the original U on GPU
during preparation for tooling or memory controls. Checkpoint keys and weights
are retained. Keep the newly exported `.pt2` together with its `.pt2.meta`;
updating Python does not update an existing deployment binary. This selection
does not establish performance or MD qualification for every architecture.

Python checkpoint inference also defaults to auto selection through
`LAMMPS_MLIAP_MFF.from_checkpoint`; pass `operator_plan="checkpoint"` to opt out.
TorchScript keeps the original path. Training auto selection preserves all
original trainable weights and only chooses the full generated training route
when TP base coefficients are already fixed; it never freezes them to obtain
a speedup.

Run the CUDA/Kokkos executable with `-k on g 1 -sf kk -pk kokkos neigh full
newton off comm no`. In the input, use `atom_modify map array` before reading the
data, `pair_style mff/torch/kk <trained-cutoff> cuda`, and the usual element
mapping in `pair_coeff * * core_generated.pt2 ...`. A100 export, builds and
numerical runs on Slurm clusters should be submitted through `sbatch`.

Single-rank periodic graphs fold ghosts into their local owners. MPI uses the
exported depth for its halo, selects only the required graph centers, computes
forces from local energies and reverses ghost derivatives even with Newton off.
Older AOTI packages without an ownership input are rejected on an unfolded MPI
graph; re-export them with `--owned-energy-mask` or `--operator-plan generated`.
For older artifacts without depth metadata, set `depth <layers>` in pair_style.

LibTorch follows the actual Kokkos CUDA device. Bind GPUs per rank with the scheduler/MPI launcher;
an inherited `SLURM_LOCALID=0` in every Intel-Hydra child is not a valid two-GPU
binding. Energy/force, virial/stress and trained-potential trajectory accuracy
require their own validation for the user's model and deployment.

Performance scans and internal validation records are maintained separately by
the developers and are not included in the distributed source or packages.

Current supported deployment output is energy and force. Physical tensor outputs
are not a supported public LAMMPS interface in the current `.pt2` deployment
path; do not rely on `compute mff/torch/phys` for production runs.

## Install Into LAMMPS

Use the installer from the HPX repository root. The default previews changes;
`--apply` saves backups and installs the package and CMake registrations:

```bash
python lammps_user_mfftorch/install.py /path/to/lammps
python lammps_user_mfftorch/install.py /path/to/lammps --apply
```

For manual installation, copy the current package files into the LAMMPS source tree:

- `lammps_user_mfftorch/src/USER-MFFTORCH/` to `LAMMPS/src/USER-MFFTORCH/`
- `lammps_user_mfftorch/cmake/Modules/Packages/USER-MFFTORCH.cmake` to
  `LAMMPS/cmake/Modules/Packages/USER-MFFTORCH.cmake`

Some LAMMPS versions also require adding `USER-MFFTORCH` to package lists in
`LAMMPS/cmake/CMakeLists.txt`. The full guide covers the exact edits.

## Build

Set `KOKKOS_ARCH` to the option for the deployment GPU. See the [build guide](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/lammps_user_mfftorch/docs/BUILD_AND_RUN.md#52-选择-gpu-架构).

```bash
cd /path/to/lammps
export LIBTORCH_PREFIX="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
KOKKOS_ARCH=AMPERE80  # A100 and A30

cmake -S cmake -B build-mfftorch-kk \
  -D CMAKE_PREFIX_PATH="$LIBTORCH_PREFIX" \
  -D BUILD_MPI=ON \
  -D PKG_USER-MFFTORCH=ON \
  -D PKG_KOKKOS=ON \
  -D Kokkos_ENABLE_CUDA=ON \
  -D "Kokkos_ARCH_${KOKKOS_ARCH}=ON"

cmake --build build-mfftorch-kk -j
```

For a non-Kokkos validation build, drop the Kokkos options and use a separate
build directory, for example `build-mfftorch`.

At runtime, make sure the PyTorch shared libraries are visible:

```bash
export LD_LIBRARY_PATH="$(python -c 'import os, torch; print(os.path.join(os.path.dirname(torch.__file__), "lib"))'):${LD_LIBRARY_PATH:-}"
```

## Export a Model

Basic `.pt2` export from a MACE-ICTC checkpoint:

```bash
mff-export-aoti \
  --checkpoint model.pth \
  --elements H,C,N,O \
  --out model.pt2 \
  --dynamic \
  --dtype float32 \
  --device cuda \
  --embed-e0
```

For fixed-size MD systems, a static-N export is often the most conservative
LAMMPS smoke-test target:

```bash
mff-export-aoti \
  --checkpoint model.pth \
  --elements H,C,N,O \
  --atoms 256 \
  --degree 32 \
  --static-n \
  --dtype float32 \
  --device cuda \
  --embed-e0 \
  --out model_static256.pt2
```

Rules that matter:

- `--elements` must match the element order passed to LAMMPS `pair_coeff`.
- `--embed-e0` makes LAMMPS `pe` include atomic reference energies.
- Static export capacity is controlled by `--atoms` and `--degree`; a LAMMPS
  run that exceeds the exported capacity is invalid.
- Always check the exporter's eager-vs-compiled energy/force comparison before
  running LAMMPS.

## LAMMPS Input

Minimal example:

```lammps
units metal
atom_style atomic
boundary p p p

read_data system.data
neighbor 1.0 bin

pair_style mff/torch/kk 5.0 cuda
pair_coeff * * /path/to/model.pt2 H C N O

velocity all create 300 42
fix 1 all nve
run 100
```

Notes:

- `5.0` is the cutoff in Angstrom.
- The `pair_coeff` element list maps LAMMPS atom types to element symbols. Use
  `NULL` for atom types that should be skipped.
- Both `mff/torch` and `mff/torch/kk` can load `.pt2`; the `/kk` variant uses
  Kokkos for the GPU data path.

## Multi-GPU MPI Runs

LAMMPS multi-GPU execution uses MPI decomposition: run one MPI rank per GPU.
Do not expect one LAMMPS rank to drive all GPUs.

Plain LibTorch/AOTI path:

```bash
export MFF_DEBUG_BUNDLE=1
mpirun -np 2 /path/to/lmp -in in.mfftorch
```

with:

```lammps
pair_style mff/torch 5.0 cuda
pair_coeff * * /path/to/model.pt2 H C N O
```

Kokkos GPU data path:

```bash
export MFF_DEBUG_BUNDLE=1
mpirun -np 2 /path/to/lmp -k on g 2 -sf kk -pk kokkos newton off neigh full -in in.mfftorch
```

with either:

```lammps
pair_style mff/torch/kk 5.0 cuda
pair_coeff * * /path/to/model.pt2 H C N O
```

or `pair_style mff/torch` when `-sf kk` mapping is available in the build.

The plain `mff/torch` engine selects the local CUDA device from local-rank
environment variables such as `SLURM_LOCALID`, `LOCAL_RANK`,
`OMPI_COMM_WORLD_LOCAL_RANK`, or `MPI_LOCALRANKID`. The Kokkos variant maps
ranks to Kokkos GPUs correctly for the common single-node, one-rank-per-GPU
case. Validate multi-node Kokkos runs before production.

With `MFF_DEBUG_BUNDLE=1`, initialization prints the requested and selected
device. Check that different local ranks select different GPUs. Before a long
MD run, compare `run 0` energy and forces for `-np 1` and `-np N`. Small fp32
roundoff differences are possible; large differences usually mean a domain
decomposition, cutoff, ghost, or static `.pt2` capacity issue.

## OFF23 Smoke Test

On an RTX 4090 validation host, `MACE-OFF23_small.model` was converted to
bridge-U MACE-ICTC, exported as a float32 static-6 `.pt2`, and loaded by both
`build-mfftorch` and `build-mfftorch-kk`.

Fresh LAMMPS `run 0` result:

| Quantity | LAMMPS `mff/torch` | Python checkpoint |
|---|---:|---:|
| Energy (eV) | `-6633.036` | `-6633.03613281` |
| Max absolute force component (eV/A) | `11.767612` | `11.76760674` |

The corresponding float64 conversion bridge check against native `mace-torch`
on a benzene same-frame trajectory gave:

- max energy difference: `2.73e-12 eV`
- max force-component difference: `4.44e-15 eV/A`

LAMMPS thermo `fmax` is the maximum absolute force component. Compare it against
`max(abs(forces))` from Python, not against the maximum per-atom force-vector
norm.

Older public OFF23 pickle files may require a matching historical
`mace-torch`/`e3nn` environment for the initial load/conversion step. Once
converted, the MACE-ICTC checkpoint can be exported by the current runtime.
