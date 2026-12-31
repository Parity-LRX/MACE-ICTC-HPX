# MPI, Multiple GPUs and Large Systems

The native entry point defaults to automatic full-tile or capacity execution. Compatible deeper ordinary models use layer-wise rolling with budgeted GPU or CPU workspaces when paged; other families retain their established capacity algorithms. Use the same profile, schedule and checkpoint storage on all ranks while allowing different page counts. Empty owner ranks still participate in the ordered layer exchanges. See [default inference scheduling](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/inference.md) for full-graph and original-prefix overrides.

Two-layer ordinary owner pages with device checkpoints retain the scalar block of the first node output. The last-stage sweep reads this block and the exchanged projections, then defers the local readout cotangent until the global projection adjoint returns. The three page sweeps evaluate the first node adjoint once. Pages without a message-cache hit evaluate the first message twice. The FP32 scalar bank is reused in place for the readout cotangent and released after every energy-and-force call. Set `HPX_MPI_DEFER_FIRST_READOUT=0` to retain auto paging with the original first-stage replay order.

MH-1's fused spline path allocates message workspaces for owned receivers. The paging schedule below manages projected states, while returned forces retain their full owned/ghost domains. OMat-0 uses its established radial-table and bounded-workspace schedule. The forward/reverse exchange order is preserved. Geometry is recomputed from the live coordinates and cell on every call, and neighbor rebuilds rebind the graph. Set `MFF_DEBUG_BUNDLE=1` to inspect routing. For ordinary bilayer pages, `first_readout_schedule="deferred"` and `first_state_cache_width` report scalar-cache activation and channel width.

### Bounded caches for two-layer device pages

Ordinary two-layer and OMat-0 device pages execute on the same PyTorch CUDA stream. Page energies accumulate in FP64 in their original traversal order, and the host scalar is read at the end of the evaluation. Rank-wide forward and reverse communication retain their existing synchronization. Before returning to native LAMMPS, the final FP32 force conversion completes on the producing CUDA stream and that stream is synchronized, making the outputs ready for the independent Kokkos execution stream. Default paging enables this behavior automatically.

Ordinary two-layer models and OMat-0 select bounded caches by default and can retain the complete set of GPU page topologies for the lifetime of a neighbor list. Admission checks actual path widths, the active compute page, rank outputs and native communication workspaces, with additional device and library headroom. Unknown layouts, insufficient budgets, host checkpoints and other model families retain streamed execution. Retained caches use at most one fifth of device memory, independently of GPU names and SM versions.

After topology admission, the remaining allowance can retain complete pages of first-layer messages for the current energy-and-force evaluation. Each page is saved at most once during projection in FP32 and can be read during the last-layer and first-layer-adjoint sweeps. Pages that do not fit keep their original recomputation. Each cache read produces independent writable storage. Messages retire at the end of the evaluation. Coordinates, cells, angular values, radial values and differentiation records are recomputed for every call. OMat-0 keeps its original transpose using the current geometry when a primal is cached.

Within the same allowance, OMat-0 can retain first-layer node features and their FP64 readout. The last sweep reads these outputs and overwrites the private bank with the local readout and residual cotangents. After rank reverse communication, these seeds are added to the returned projection cotangent and passed to the original first-node and message transposes. This first-layer-adjoint sweep replays only the required node backward, omitting the unused forward node evaluation. Node checkpoints require `4*owners*state_width + 8*owners` bytes per page, reserved before message caching. Pages without a checkpoint retain the original algorithm. Set `HPX_MPI_OMAT_FIRST_NODE_CACHE=0` to disable only this optimization.

Set `HPX_MPI_PAGE_CACHE=0` before MPI launch to disable both topology and dependent message caching, or `HPX_MPI_FIRST_MESSAGE_CACHE=0` to disable only message caching. Values `1` and `auto` both require the same memory and structural checks. The `immutable_page_cache` diagnostic reports admission, working payloads, topology allowance and message bytes/page counts from the last evaluation. Neighbor rebuilds discard old pages. Short-bond exact/live fallbacks retire optional caches before allocating their original workspaces and keep caching disabled until the next topology rebuild.

Set `HPX_CAPACITY_PARTITION=balanced` to divide spatial cores according to the target page count and avoid extra small pages near binary-tree boundaries. The default remains `dyadic`. This setting changes page partitioning while preserving complete one-hop dependencies, original half-bond order and the same forward/reverse communication sequence.

### Boundary paging for two-layer models

Native two-layer paging with `mpi_mode layer` supports ordinary models, OMat-0 and MH-1. The default `capacity_state_storage auto` negotiates device or host checkpoints and common page bounds from the available memory on every rank. The budget accounts for live Kokkos allocations, reusable PyTorch cache, model outputs, communication state and later native integration scratch. It uses device byte counts rather than GPU names or a fixed SM list.

For two-layer ordinary models with a matching compact, scalar-cache and equal-width structure, the budget estimates separate projection, last-layer adjoint, first-layer adjoint and communication peaks. Actual channel/path widths, a neighbor-degree bound and native packet sizes determine page bounds. Device pages shrink before host storage is selected when even a minimum complete one-hop page cannot fit. Other structures retain their existing budget. All ranks agree on structural eligibility and the maximum neighbor degree before entering the corresponding controls.

The device route retains rank-wide projected features. The host route stores only boundary rows actually sent, received or relayed by LAMMPS in a compact CPU bank. It recomputes interior first-layer states within each GPU page and imports ghost projections for the last layer. Local cotangents return within the page. One ordered reverse exchange returns ghost cotangents to their owners, followed by the remaining boundary first-layer force contributions. Each call still has one forward and one reverse feature exchange. Page callbacks do not enter MPI, and only owned atomic energies contribute to the total.

For B boundary rows and exchange width W, cross-page feature storage scales with B×W. GPU neural workspaces scale with the active page. Complete force outputs, native atom and neighbor arrays still grow with the local system, and the host topology requires memory. Atom migration, changed owner counts and neighbor rebuilds refresh boundary rows and budgets. Empty owner ranks participate in the same collective sequence.

In host boundary mode, the existing short-bond or empty-edge-page fallback selects complete-graph evaluation uniformly across ranks before feature communication. That evaluation uses full-graph workspaces.

Explicit `capacity_state_storage device` retains rank checkpoints, while `host` requests boundary paging. Set `capacity_tile_atoms` and `capacity_max_tile_atoms` to fix page bounds, or select `execution_profile speed` for the complete graph. Older Python feature callbacks without the native boundary-row protocol retain the original complete host checkpoint schedule. Update both the Python package and the compiled LAMMPS binary for the new native route.

`MFF_DEBUG_BUNDLE=1` prints `[HPX_DOMAIN_CAPACITY_BUDGET]` and records `interlayer_state_storage`, `boundary_state_rows` and `interior_state_schedule` in the execution plan. `MFF_CHECK_BOUNDARY_TRANSPORT=1` additionally checks CPU boundary transport against the original GPU transport bit for bit. Keep this and the other transport audit flags off for timing and memory measurements.

### Multilayer boundary exchange and host rolling

For ordinary models with three or more interactions, a matched Python package and native interface negotiate the actual projected width at every layer boundary. The checkpoint/rolling optimization currently covers C64/C128 hidden-L3 models passing the native structural checks; automatic scheduling retains prefix for other structures. `capacity_state_storage auto` combines the per-rank memory budgets before selecting device rolling or host checkpoints. The device estimate includes saved layer messages and projections, current states and adjoints, optional page geometry caches, and native communication packets and indices. In host mode, ranks agree on short-bond and other existing fallbacks before the first feature exchange.

With host storage, the CPU holds the required earlier-layer checkpoints. After page construction, host rolling uses actual page sizes, independently sized projection/skip chunks and current available CUDA bytes to select a GPU rank rolling window, a GPU owner window, or a CPU rolling window. The first tier retains current projections, projection cotangents and current/next owner states on the GPU. The second retains only owner states, and the third uploads CPU rows by page or chunk. Ranks may select different tiers. This choice does not shrink existing page bounds and preserves page and layer arithmetic order.

Checkpoint storage, the local rolling tier and the rank-wide feature callback carrier are separate choices. If every rank admits its complete CUDA feature fields, page/model workspace, communication packets, FP64 reverse partials and indices, paged host rolling retains the original full-CUDA-field callback while keeping earlier checkpoints on the CPU. Otherwise all ranks use compact CPU boundary rows for actual sends, receives and relays. The callback retains the selected `mpi_staging`. Host prefix, layer checkpoint, additional communication audits, `HPX_NATIVE_RETIRE_ADJACENCY=1` and private Kokkos Device Pair routes retain the compact CPU carrier; a negotiated path without the new packet-budget metadata also keeps that carrier. A model with D interactions performs D−1 forward exchanges followed by D−1 adjoint exchanges in reverse layer order. Reverse communication already includes the original owner seed, so compact returned boundary owner rows replace that seed while interior owner contributions remain intact.

A single block reuses full-graph evaluation and its workspaces rather than the paged checkpoint tiers above. A qualified model fitting both its nominal single-block bounds and complete-model byte budget retains that rank's nominal bounds, without an additional charge for paged rolling state and the page reference. Other automatic page bounds use the common available-memory budget. Explicit `capacity_state_storage device` retains the established device schedule without the new host-checkpoint/carrier negotiation. Use `capacity_multilayer_schedule prefix capacity_state_storage host` for host prefix replay. Explicit per-rank page bounds may differ, and empty owner ranks complete the same ordered layer exchanges. Older binaries without this optional handshake retain the preceding multilayer route.

Multilayer domains satisfying exclusive native adjacency ownership and the necessary host conditions can also use the adjacency-memory lease below and retire the coordinate copy after all native consumers finish. Multilayer compact CPU exchanges retain shared communication buffers. The independent Host Pair switch and its two-layer scope are unchanged. These storage and transport choices do not depend on a fixed SM number.

### Temporary CPU incidence index

Native two-layer MPI paging can use a temporary compressed sparse row (CSR) incidence index to extract page dependencies locally. One index serves the main pages, boundary-projection pages and oversized-page refinement within one topology construction. It is released when construction finishes or exits with an error. Refinement rebuilds only oversized child pages and preserves completed pages in their original order. Subsequent MD steps reuse the constructed pages while the neighbor list remains valid.

Set `HPX_CAPACITY_HOST_INDEX` before launching MPI:

| Value | Construction route |
|---|---|
| `auto` (default) | Select temporary CSR using page count and known host budgets; use streamed construction when resources are unknown, compilation is unavailable or memory pressure intervenes |
| `stream` | Require streamed-endpoint construction without a temporary CSR |
| `csr` | Require CSR; insufficient budgets, an unavailable index or later memory exhaustion raise an explicit error without silently switching routes |

Admission uses MPI/Slurm rank counts, the `SLURM_MEM_PER_NODE` job grant, current rank RSS and host `MemAvailable`. Each rank receives a conservative share. Page scratch and outputs share a byte quota checked before allocation, and CPU parallelism stays within the process's CPU affinity. Automatic fallback releases the index and partial page outputs first. Node and edge ordering, including periodic images and parallel edges, is preserved. GPU page bounds, FP32 neural and force kernels, and FP64 energy accumulation retain their existing behavior. The execution plan's `host_topology_construction` records selection, fallback reasons and index release.

Set `HPX_CAPACITY_BUILD_TRACE=1` to log partitioning, index construction and page extraction times, the selected route and the negotiated GPU byte budget. This trace is off by default.

CPU spatial partitioning uses up to eight workers within the process affinity by default, preserving the original bisections and complete page order. Temporary bytes for owners, tree nodes and workers must fit the actual Slurm grant, RSS and available host memory. Unknown or insufficient resources select the original serial path. Set `HPX_CAPACITY_PARTITION_WORKERS=1` to force serial execution; other positive integers remain bounded by eight and the affinity.

### Sharing streamed endpoints across page packs

Streamed construction encodes every 64 owner pages in an integer-label pack. Several packs share each half-edge endpoint upload and combine membership counts and compacted-index transfers. Each hop reads the labels from the start of that hop and completes the entire edge traversal before advancing. Node, edge, periodic-image and page ordering is preserved. The added integer kernels take graph sizes at runtime so their compiled variants can be reused as neighbor counts change. Temporary labels retire before model-page evaluation, and subsequent MD steps continue to reuse pages for the actual lifetime of the neighbor list.

The complete host graph retains int64 endpoints. For fewer than `2^31` atoms, the shared flow uploads endpoints through int32 staging buffers and promotes them to int64 before address arithmetic. Larger graphs retain int64 transfers. Construction retains selected edge offsets for concurrent packs on the host, so pack concurrency also affects peak host memory.

Set `HPX_CAPACITY_STREAM_PACKS` before launching MPI. The default `auto` admits up to four concurrent packs using the current device's available memory. Set `1` for the original single-pack flow, or `2` through `8` for an upper bound on concurrency that remains subject to the memory budget. Admission for multiple packs leaves 512 MiB of headroom and limits this phase's labels and scratch to one third of total device memory. Single-pack construction keeps its existing admission behavior. This setting controls construction workspace, leaving atom-page bounds, model depth, FP32 calculations and FP64 energy accumulation unchanged. With `HPX_CAPACITY_BUILD_TRACE=1`, `[HPX_HOST_STREAM_PAGE_BUILD]` records the actual concurrency and transient byte budget.

### Sharing GPU memory between native adjacency and neural pages

Eligible large native MPI domains, either two-layer or negotiated deeper ordinary models, share GPU memory between exclusive Kokkos adjacency arrays and neural pages by default. Adjacency retires after exporting the complete CPU topology. After the neural evaluation, native force/stress consumers complete before the active page and inactive allocator cache retire. An actual-byte check reserves space for adjacency restoration. The native integrator continues to rebuild adjacency under its original neighbor-update rules.

With `HPX_NATIVE_RETIRE_ADJACENCY` unset, the current rank must own atoms and one complete FP32 projected field, `4*N*W` bytes, must exceed its entire GPU. This rule applies to both explicit host and automatic state; the original collective policy continues to choose storage. Small host/automatic domains, explicit device state, empty owners and incompatible configurations retain their original route. A previous graph cannot qualify a currently empty rank.

Set `HPX_NATIVE_RETIRE_ADJACENCY=0` to retain adjacency. Explicit `1` also permits small and empty explicit-host diagnostics; automatic state still requires the strict byte proof. This mechanism requires a native two-layer route or a negotiated deeper ordinary model, an exclusive full neighbor list and an atomic Verlet/Kokkos setup without additional force or neighbor consumers. Qualification failure keeps adjacency intact. Once adjacency has retired, insufficient restoration reserve remains a fatal phase-admission error, not a CUDA allocation OOM; execution cannot silently resume with the cleared list. Handoff receipts record `activation_mode`. Rebuild the native interface from this source version.

After consuming energy, stress and local/ghost forces, the adjacency-retirement route also releases the current force call's rank-wide FP64 coordinate copy. The next force call recreates it from native coordinates. The retained element buffer supplies the row-count check for topology changes, so releasing coordinates does not cause another neighbor export. Restoration reserves and numerical operations remain unchanged.

### Independent host Pair buffers (experimental switch)

`HPX_NATIVE_HOST_PAIR_CHANNEL` is off by default. For a two-layer native MPI Pair using `CommKokkos`, it places CPU features and adjoints in independent FP64 host buffers. Generic GPU buffers follow the actual atom, velocity, bond, fix, compute, dump and dynamic-array requirements. The model still declares its full `W/W+1` communication widths. Forward FP32 bit patterns, ordered FP64 reverse sums and the Device Pair forward/reverse transport remain unchanged.

This switch requires the matched native core patch. The current recipe supports the `30 Sep 2026 Update 1` communication source layout. Select it explicitly during installation and rebuild the interface:

```bash
python lammps_user_mfftorch/install.py /path/to/lammps --apply --kokkos-host-pair-channel
cmake --build /path/to/build -j4
export HPX_NATIVE_HOST_PAIR_CHANNEL=1
```

Set `HPX_NATIVE_HOST_PAIR_CHANNEL=0` to restore the original communication layout. This control is independent of adjacency retirement. Deeper models, a non-current Pair and other communication classes retain their existing transport. An explicit `1` on an unpatched core requests a patch and rebuild. Host/device transitions retire obsolete GPU packet plans; the next device exchange allocates from its actual rows and width.

For the native two-layer route on the matched core, the `mpi_staging kokkos` device budget includes the actual private-buffer capacities and their growth peak. When a buffer must grow, the interface checks CUDA driver space and returns inactive PyTorch cache only if more driver space is needed, then checks again. A sufficient existing capacity skips this step. The default `mpi_staging gpu` and host communication add no such check or reservation for absent Kokkos device buffers. An unpatched core retains its existing transport and conservative budget.

`MFF_DEBUG_BUNDLE=1` reports actual shared/private GPU view bytes, host capacities and logical widths. Independent transport audits retain the original buffers and admit the complete `N×W` reference across all ranks before allocating it. Use these audits for validation and disable them for throughput measurements.

### GPU incidence preparation for active pages

Native two-layer MH-1 paging omits unused generic incidence arrays by default. MH-1 retains its own blocked directed adjacency and reduction order. Set `HPX_NATIVE_PAGE_CSR=torch` before launching MPI to restore the original preparation route. OMat-0 retains the original stable sort by default. Explicit `HPX_NATIVE_PAGE_CSR=stable` selects integer row sorting with the same output order, falling back to the original sort for unsupported devices or row sizes. This setting applies only to the native paging adapter.

English · [简体中文](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/multi_gpu.md) · [Manual](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/README.md) · [Native interface](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/lammps.md)

## 1. One MPI rank per GPU

Each native HPX rank prepares its model on the rank's current CUDA device. Use one rank per GPU, expose only its assigned GPU to each rank, and launch with `-k on g 1`.

The supplied [run_rank.sh](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/run_rank.sh) selects a GPU and native Kokkos launch options. Resource allocation, model preparation and downloads remain the caller's responsibility.

### A shared visible-device list inside an allocation

```bash
# Example only: these GPUs must already belong to the allocation.
export CUDA_VISIBLE_DEVICES=0,1,2,3
export HPX_GPU_BINDING=shared
mpiexec -np 4 bash "$HPX_ROOT/examples/lammps/run_rank.sh" "$HPX_LMP" \
  -in /runs/input/in.lmp
```

The wrapper selects the list entry for the node-local rank, preserving the supplied device IDs/UUIDs. It uses OpenMPI, Intel MPI, Slurm or PMI local-rank variables rather than the global rank.

If the node-local rank exceeds the shared list length, the wrapper rejects the launch instead of unintentionally sharing a GPU.

### A scheduler-assigned GPU mask for each rank

When each process already receives a different single-device `CUDA_VISIBLE_DEVICES`:

```bash
export HPX_GPU_BINDING=rank-local
# Launch run_rank.sh inside the allocation using the cluster's per-task GPU binding.
```

`rank-local` requires one visible entry and preserves that assignment. Confirm that different ranks actually receive different GPUs. Process-local `cuda:0` denotes its first visible GPU, not necessarily physical GPU0.

`[HPX_RANK]` log lines report local rank, visible mask and binding mode. Compare these with the scheduler allocation.

## 2. Slurm example

Fill in partition, node, account and GPU-request syntax for the cluster. Build, first-use JIT and simulation execute inside the allocation.

```bash
#!/bin/bash
#SBATCH --job-name=hpx-md
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=6
#SBATCH --time=04:00:00
#SBATCH --output=hpx-md-%j.log
set -euo pipefail

export HPX_ROOT=/path/to/MACE-ICTC-HPX
export HPX_LMP=/path/to/build-hpx/lmp
source /path/to/hpx-env/bin/activate
export PYTHONPATH="$HPX_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export NVIDIA_TF32_OVERRIDE=0
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
export MFF_CUDA_GRAPH=0
export TORCHINDUCTOR_CUDAGRAPHS=0
export HPX_GPU_BINDING=shared

mkdir -p /runs/hpx-md/"$SLURM_JOB_ID"
cd /runs/hpx-md/"$SLURM_JOB_ID"
# Set matching CUDA/LibTorch/Python library paths and task-local caches.
mpiexec -np "$SLURM_NTASKS" \
  bash "$HPX_ROOT/examples/lammps/run_rank.sh" "$HPX_LMP" \
  -in /runs/inputs/in.lmp
```

Submit through `sbatch` using an approved MPI launcher. If the cluster uses `srun`, invoke it within the allocated batch job and select `rank-local` when it supplies a per-task GPU mask.

Every node must access the Python environment, HPX sources, model and input data. Local ranks restart at 0 on each node; use each node's local GPU list.

## 3. Default `mpi_mode layer`

```lammps
pair_style mff/torch/kk 6.0 cuda native_periodic mpi_mode layer mpi_staging gpu
pair_coeff * * model.pth O Mg
```

Each rank retains owned atoms and a one-hop neighborhood. Message layers exchange features needed by the next layer. The adjoint exchanges corresponding reverse contributions, and ghost forces return to owners. Depth comes from the checkpoint; two-layer and deeper ordinary models use the same interface.

The one-hop communication radius remains tied to model cutoff and candidate skin. Additional layers obtain their dependencies through layer exchange while retaining the physical cutoff.

Global energy sums only owned atomic energies. Ghost nodes complete message/force dependencies and must not be counted again as independent energy contributions.

## 4. `mpi_mode halo`

```lammps
pair_style mff/torch/kk 6.0 cuda native_periodic mpi_mode halo
```

This route expands a halo to cover multilayer dependencies and differentiates owned energies to obtain forces. The required halo grows with depth K. It can check decomposed results, compare routes or serve a particular deployment; `layer` remains the default.

In small subdomains an expanded halo can contain many more ghost than owned atoms. Global atom count alone does not determine per-GPU memory, and a layer/halo memory difference does not measure model-weight size.

## 5. Three staging implementations

| Value | Work | MPI transport |
|---|---|---|
| `gpu` (default) | GPU packet packing/import and grouped reverse updates through classic LAMMPS Pair callbacks | Host-staged MPI |
| `host` | Original CPU packet packing/updates | Host-staged MPI |
| `kokkos` | Compatible Kokkos device Pair callbacks | Also supports host-staged MPI; requires build-time qualification |

`gpu` locates packing/import work on the GPU; it does not imply that MPI receives CUDA pointers. The default route requires no CUDA-aware MPI and launches with `gpu/aware off`.

The table describes complete CUDA feature carriers. Two-layer host boundary paging and multilayer host schedules selecting a CPU carrier use compact CPU rows, while `mpi_staging` still selects native callback compatibility and wire-format eligibility. Multilayer host checkpoints can separately negotiate a CUDA carrier, which then uses the corresponding staging implementation above. FP32 bit patterns, the original FP64 reverse partials and their addition order are preserved.

If the LAMMPS core lacks the supported Pair ABI, `mpi_staging kokkos` is rejected explicitly. Use `gpu` or `host`; default native layer exchange remains available.

See [LAMMPS Kokkos documentation](https://docs.lammps.org/Speed_kokkos.html) for general `gpu/aware off` behavior. This manual and the current C++ implementation define HPX packet semantics.

## 6. Forward packing and reverse precision

`mpi_forward_pack yes` places two unchanged FP32 bit patterns in one 64-bit forward packet word for supported `layer` + GPU/Kokkos staging. Odd widths pad only the final unused slot.

The carrier performs no floating-point arithmetic, quantization or BF16 conversion. Unpacking restores the original FP32 bits. Disable packing with:

```lammps
pair_style mff/torch/kk 6.0 cuda native_periodic mpi_forward_pack no
```

Reverse exchange defaults to `mpi_reverse_pack auto`:

| Value | Request and fallback |
|---|---|
| `auto` (default) | Request packing; enable only when every rank is eligible, otherwise use the original flat-double protocol uniformly |
| `yes` | Also request packing, retaining every eligibility check and the uniform fallback |
| `no` | Select the original flat-double protocol |

When this CLI option is omitted, `MFF_NATIVE_REVERSE_PACK=0|1` overrides the default request. Explicit `auto`, `yes` or `no` takes precedence over the environment, so explicit `auto` also overrides an environment value of `0`. A caller-defined `index` variable can expose the pair option to `-var` overrides.

Packing applies only to native `layer` + `gpu` staging with a compatible CommBrick communicator, a valid current communication plan and valid per-packet MPI int counts. `host` and `kokkos` staging use flat wire. A CommKokkos build without either supported dispatcher macro, `MFF_KOKKOS_COMM_LEGACY` or `MFF_KOKKOS_COMM_CLASSIC`, also falls back uniformly. If any rank is ineligible, every rank uses the same flat protocol.

Pristine FP32 source rows without FP64 partials use bit-pair carriers; FP64 partial rows transmit complete doubles. Repeated images, relays, multiple sources and cross-packet contributions retain the original addition order, FP64 partials and final cast points. Carriers perform no floating-point arithmetic and introduce no BF16 or compensated summation. Model-tensor dtypes and FP64 energy accumulation remain unchanged.

The new CLI, default request and dispatcher detection require a matching native binary. Reinstall the current `USER-MFFTORCH` package and CMake modules and rebuild the complete LAMMPS binary; updating Python alone does not enable them. `MFF_DEBUG_BUNDLE=1` prints per-rank records: `requested` in `[HPX_REVERSE_WIRE_CONFIG]` records the request, and `active` in `[HPX_REVERSE_WIRE]` records activation. `MFF_CHECK_NATIVE_REVERSE_PACK=1` is an off-by-default bitwise diagnostic that executes additional exchanges; keep it off for timing and memory measurements.

These controls affect their applicable communication stages. Single-rank and non-layer routes do not perform the same exchange.

## 7. Owned-row workspaces

Ordinary models default to `receiver_workspace auto`. With multi-rank layer exchange and ghost atoms, first messages, node states and projected path workspaces retain owned rows where possible. Communicated features/adjoints retain required ghost rows.

```lammps
# Require the ownership-based layout.
pair_style mff/torch/kk 6.0 cuda native_periodic receiver_workspace compact

# Compare with the previous full-node workspace.
pair_style mff/torch/kk 6.0 cuda native_periodic receiver_workspace full
```

This option targets ordinary models. MH-1 and OMat retain their own paging/workspace plans, so it does not define a shared capacity mode for every family.

For ordinary models with hidden `Lh ≥ 2` and `C ≥ 64`, `channel_projection auto` keeps channel maps on strict FP32 cuBLAS as local row counts change under domain decomposition. This rule does not require C to be a multiple of 32 and applies to two-layer and deeper models. Select `channel_projection legacy` to restore the previous projection schedule, or `cublas/triton` to choose an implementation explicitly.

The new C++ interface defaults to `degree_workspace auto`, activating only for ordinary models with hidden `Lh ≥ 2`, `C ≥ 128` and C divisible by 64. `channel_projection legacy` or `triton` disables an auto workspace. Explicit `degree_workspace yes/no` retain their previous selection; an active yes workspace cannot use Triton. The dedicated Python constructor still defaults to False, and explicit None requests auto, preserving an old executable's omitted false keyword. See the [dedicated LAMMPS chapter](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/lammps.md#channel-projection-for-ordinary-models) for options and binary update requirements.

Ordinary-model `FrozenInference` releases dead MPI explicit-adjoint scratch after its final reads are queued, allowing reverse communication to reuse allocator-cache blocks. Set `ICTC_HP_RELEASE_ADJOINT_SCRATCH=0` to restore the previous lifetimes. Single-GPU calls without feature exchange and recorded execution retain their existing behavior, as do stream synchronization, arithmetic and tensor dtypes.

## 8. Migration and plan invalidation

Atom migration, send lists, ownership and neighbor changes invalidate old communication indices. The interface checks actual send lists/ownership and refreshes graph-dependent plans.

Caches retain immutable model coefficients and reusable indices while coordinates, images and ownership remain dynamic. Keep ordinary neighbor updates and atom migration enabled.

For long MD, retain timestep, atom count, temperature, energy, pressure, neighbor rebuild records and binary restarts. Recover from a checked binary state after a node/model-loading failure, preserving velocities and continuity.

## 9. Large systems and indexing

FP32 features and address width are separate concerns. Frozen kernels select 32/64-bit element offsets from buffer address ranges; dynamic launch packets retain byte offsets beyond 4 GiB.

N need not be divisible by 128 and C need not be divisible by 32. Optional schedules can have narrower tile conditions; `degree_workspace` is one example.

Account for:

- Owned + ghost atoms, edges, feature widths and temporary storage on each rank.
- Available GPU memory and allocator fragmentation.
- CUDA launch-dimension limits.
- The LAMMPS/MPI packet `int` count ABI. Oversized packets are rejected; wider tensor addresses do not remove that limit.

## 10. Inspect each GPU

One rank can OOM because of density, ghost ratio or decomposition imbalance even when other GPUs have free memory. Record peaks per GPU/process with rank identity.

An initial inspection is:

```bash
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv
```

Device-wide usage can include the desktop and other processes. For reports, sample confirmed LAMMPS PIDs using NVML and state whether peaks include initialization or only steady execution. `torch.cuda.max_memory_allocated` covers the PyTorch allocator, not the entire LAMMPS process.

Where supported by PyTorch, optional `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` can reduce dynamic-shape fragmentation. It changes allocation rather than arithmetic and cannot fit a working set larger than available memory.

## 11. Throughput and scaling efficiency

Use full LAMMPS loop time, including integration, neighbors, communication and the potential:

```text
step time = loop seconds / simulated steps
throughput = global atoms / step time     # atom-steps/s
strong efficiency(p) = t(1) / (p*t(p))   # fixed global atom count
weak efficiency(p) = t(1) / t(p)         # fixed atom count per rank
```

Match weights, elements/head, cutoff, skin, timestep, outputs, precision, timing boundaries and GPU model. If each implementation uses its own single-GPU capacity limit, report the differing atom counts; the time ratio then compares different physical loads.

Two ranks on one 4090 can check MPI decomposition/reductions. Scaling efficiency requires distinct GPUs for the corresponding rank counts.

## 12. Multi-rank troubleshooting order

Establish a single-rank energy/force reference, then compare multiple ranks with identical weights and configuration. Inspect GPU masks, owned/ghost counts, communication mode, energy counting and reverse force collection before increasing size or tuning performance.

If energy roughly doubles, check duplicated ghost energy. If boundary forces differ, inspect halos, layer features and reverse contributions before changing cutoffs or tolerances.
