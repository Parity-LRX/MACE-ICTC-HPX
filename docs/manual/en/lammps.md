# Dedicated LAMMPS Interface: Dynamic Half-Bond Forces

English · [简体中文](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/lammps.md) · [Manual](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/README.md) · [Build](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/installation.md) · [MPI / large systems](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/multi_gpu.md)

## 1. Execution route

```lammps
pair_style mff/torch/kk CUTOFF cuda native_periodic [options values ...]
pair_coeff * * CHECKPOINT ELEMENT_1 ELEMENT_2 ...
```

This is the native periodic HPX interface. LAMMPS/Kokkos supplies device atom data, neighbors, decomposition and integration. Embedded Python prepares the HPX model; CUDA kernels evaluate half-bond messages and explicit force adjoints.

The default `execution_profile auto` selects a complete block or pages based on the model, topology and memory budget. Deeper ordinary models that need pages use GPU rolling or prefix according to the architecture. `execution_profile speed` forces the full local graph on each rank. `execution_profile capacity capacity_multilayer_schedule prefix capacity_state_storage host` selects the original multilayer prefix schedule. Explicit pair-style options require rebuilding the current C++ interface. See the [default inference guide](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/inference.md).

It directly loads supported ordinary ICTC, MH-1 and OMat checkpoints without a `.pt2` export. Weights are frozen while coordinates, cells, species and neighbors follow the current simulation state. Execution uses ordinary CUDA launches.

```mermaid
flowchart TD
    A["LAMMPS: integration, domains, neighbor updates"] --> B["Kokkos: FP64 positions/cells and current neighbors"]
    B --> C["Native adapter: half-bonds, species and owned/ghost rows"]
    C --> D["HPX: half-bond messages and layer feature exchange"]
    D --> E["FP64 energy sums, force adjoints and global virial"]
    E --> F["Ghost-force return and LAMMPS outputs"]
    F --> A
```

Graph state, model constants and current workspaces are managed separately. Neighbor rebuilds refresh graph-dependent plans while frozen weights retain their reusable conversion.

When using host topology, native two-layer capacity schedules export half-bonds in chunks and retain the complete topology on the host for both single-rank and native multi-rank layer exchange. The streamed builder uses bounded GPU endpoint staging and local row labels. Native two-layer MPI paging can also use a [temporary CPU incidence index](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/multi_gpu.md#temporary-cpu-incidence-index), avoiding another complete GPU half-bond array beside the Kokkos neighbor list. Before a rebuild allocates the replacement topology, the interface synchronizes its producers and releases the previous graph, pages and graph-dependent workspaces while retaining frozen weights and reusable radial coefficients. This route covers ordinary, OMat-0 and MH-1 models and requires matching Python and rebuilt C++ interfaces.

Set `HPX_LAMMPS_TOPOLOGY=device` before launch to restore native complete GPU half-bond export. The default is `auto`. The policy is fixed when the model loads, so changing it requires a fresh process. Speed, deeper schedules and standalone PyTorch retain their respective topology routes. Host topology, neighbor rebuilds and LAMMPS/Kokkos atom and neighbor arrays still require memory. Bounded GPU staging does not make total simulation storage constant.

Native single-rank two-layer OMat-0 and MH-1 with host half-bonds, the CUDA topology builder and default radial settings choose a complete graph or pages on each neighbor rebuild. The estimate uses converted tensor dimensions and current half-bond counts. OMat-0 charges the widest single angular degree of its path projection. MH-1 accounts for hidden and convolution widths separately. Checkpoint names and head names do not enter the decision. The budget includes reusable PyTorch cache and reserves headroom for workspace, native sorting and neighbor growth. Paged execution also reserves assembled outputs and checks the actual owner, first-layer receiver, two-hop node and half-bond counts on every page. Oversized regions are bisected without changing the physical cutoff or receptive field.

An estimate cannot guarantee allocation success. After a synchronized whole-graph call the allocator releases inactive PyTorch cache only when driver space is low and sufficient cache can be reclaimed. Setting either `capacity_tile_atoms` or `capacity_max_tile_atoms` explicitly preserves fixed bounds and the original cache policy. Custom radial schedules keep the previous page policy. Set `MFF_DEBUG_BUNDLE=1` to inspect `native_capacity_budget`, including the full-graph estimate, actual page count and route, and to see allocator handoffs. The loader requirements for [OMat-0](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/omat0.md) and [MH-1](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/mh1.md) still apply.

Two-layer multi-rank calls also negotiate common device/host feature checkpoints and page bounds. Host checkpoints retain actual communication boundary rows while GPU pages recompute interior states. Reverse communication preserves the original FP64 partials and addition order. At the full-call boundary, allocator handoff occurs only when CUDA free memory cannot cover later native scratch and reusable PyTorch cache exists. Explicit page bounds fix page sizes, and `capacity_state_storage host/device` overrides checkpoint placement. See [MPI boundary paging](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/multi_gpu.md#boundary-paging-for-two-layer-models).

An ordinary single-rank two-layer model (Le=3, Lh=1 or 3, C≥64) with native host half-bonds, the CUDA topology builder and supported frozen maps selects a full block or pages from available memory starting at 4096 atoms. Each rebuild estimates the full-graph phase peaks and reserves space for outputs, sorting and neighbor growth. Each page is checked against its actual two-hop node, first-layer receiver and half-bond counts. When all static topologies fit alongside the largest workspace, page indices and CSR data persist until the next neighbor update. Positions, cells and geometry remain live every step. Other paged calls stream the topology.

For these ordinary models, the default `execution_profile auto` can admit a device-resident full graph before exporting topology. After retiring the preceding graph, the rebuilt native bridge counts every half-bond in the complete neighbor skin list and applies the same workspace and native-growth budget. An admitted graph runs the full-graph backend directly while retaining the `auto` workspace budget. This avoids CPU topology export, page construction and re-upload. Every neighbor rebuild repeats this decision. A graph that does not fit retains the host/page route. Explicit page bounds, the explicit `capacity` profile, MPI and unsupported models retain their existing routes. Set `HPX_NATIVE_SINGLE_DIRECT=0` before launch to disable this two-layer pre-export check and keep the host topology budget. This capability requires rebuilding USER-MFFTORCH. `MFF_DEBUG_BUNDLE=1` reports an admitted graph with `topology_backend=cuda_native_direct`.

After synchronization of the full call, this ordinary schedule returns inactive PyTorch cache only when driver free memory falls below the reserve and enough cache is available to reclaim. The budget cannot guarantee subsequent Kokkos allocations. The host export route still requires memory for the entire topology. Setting either explicit page bound retains the previous policy. Use `MFF_DEBUG_BUNDLE=1` to inspect `native_capacity_budget`, including the selected `route` (`direct`, `resident` or `streamed`), estimated peak and separate allocator handoff records.

Native single-rank ordinary models with three or more layers (Lh=Le=3, C64 or C128) retain device half-bonds and the existing layer schedule. With automatic rolling checkpoints, a graph above the nominal owner bound gets a full-block check using actual half-bond counts, per-layer widths, complete adjoint workspace and available memory. If the block fits after output and native reserves, it runs directly. Otherwise the previous one-hop page bounds apply. Explicit page bounds, layer schedules, state storage or the explicit `capacity` profile retain their original policy.

With the same fully automatic single-GPU configuration, ordinary models with three or more layers, Lh=Le=3 and C>128 keep the layer prefix schedule. For supported frozen layouts each rebuild estimates full-graph memory from the actual channel widths, path workspace and half-bond count. When the graph exceeds the available budget, each one-hop page is checked against its actual node, owner and half-bond counts and bisected if necessary. Interlayer fields and their adjoints stay on the host. Only the rows required by a page move to the GPU. Host memory still grows with model width, depth and atom count. Explicit settings and multi-rank runs retain their existing policy.

### Full-graph checks and message kernels for ordinary models

The native budgets above take precedence. If they have made no decision, ordinary models with three or more interactions can receive an additional full-graph check on a single rank. This requires CUDA topology, `execution_profile auto`, automatic layer scheduling and state storage, and no explicit page bounds. The check runs only above the nominal page limit with sufficient model metadata. It accounts for the actual half-bond count, model widths, full adjoint workspace, outputs and native headroom. If the graph fits, the existing controller retains identity exchanges between layers and uses full-graph kernels. Otherwise it keeps the existing pages and cache policy. With `MFF_DEBUG_BUNDLE=1`, the execution plan reports the extra check and effective limits in `auto_complete_admission` whenever the check runs.

Both `auto` and `speed` can use frozen message kernels on eligible complete local graphs. On complete graphs, `auto` allocates first-moment workspace only from memory left after the full-model budget. On pages, eligible two-layer receiver prefixes on one device and multilayer checkpoints on one device or under MPI can compute first moments within their existing temporary storage allowance. If the space is insufficient, the original first message runs. Two-layer MPI retains its original first message and cache. Later layers can use compact receiver kernels on eligible single-device or MPI pages. Input adjoints still cover all halo rows. Ownership, communication counts and exchange order stay unchanged.

Each kernel checks the GPU architecture and model independently. See the [frozen inference guide](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/inference.md) for SM80 defaults and the basis fusion and readout available on other GPUs. Set `HPX_AUTO_MESSAGES=0` on every rank before launch to restore the preceding `auto` message schedule and disable the additional full-graph check. Native topology budgets and `HPX_NATIVE_SINGLE_DIRECT` remain independent.

Native model preparation initializes the FP64 cell-determinant resources on each rank before page-budget negotiation.

`mff/torch` or `mff/torch/kk` without `native_periodic` uses the separate exported-core route. See the [package reference](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/lammps_user_mfftorch/README.md#generated-operators-for-exported-cores) for `.pt2`/TorchScript workflows.

## 2. Model and build requirements

| Item | Native convention |
|---|---|
| LAMMPS build | `PKG_KOKKOS=ON`, Kokkos CUDA, `PKG_USER-MFFTORCH=ON`, `MFF_ENABLE_PERIODIC_HP=ON` |
| Device | `cuda`, CC≥8.0; compile the binary for the deployment SM |
| Python | The selected interpreter imports HPX, CUDA PyTorch and required model classes |
| Units | `units metal` |
| Model | A supported frozen FP32 short-range architecture without external fields |
| Neighbors | Kokkos full list, converted internally to half-bonds |
| Newton | `newton pair off` |
| Single-rank atom map | `atom_modify map array` or an appropriate `hash` map |
| Outputs | Global energy, forces, global virial and per-atom energy |

This workflow uses the dedicated `USER-MFFTORCH` pair style and does not require `PKG_ML-IAP`. Historical Python loader names containing `MLIAP` do not change the active `mff/torch/kk native_periodic` entry point.

Exported cores involving long-range solvers, external fields or fidelity inputs use their corresponding deployment workflows. Native mode rejects unsupported combinations rather than dropping physical terms.

## 3. Model files

### Ordinary ICTC `.pth`

Train with this library or convert from MACE, retaining architecture, parameters and E0 metadata:

```lammps
pair_style mff/torch/kk 6.0 cuda native_periodic model_kind ordinary
pair_coeff * * /models/ordinary-ictc.pth O Mg
```

Cutoff, depth, channels and angular degrees come from the checkpoint. Deeper networks use the same pair style. Convert ordinary native MACE `ScaleShiftMACE` using `mff-convert-mace`; renaming an extension does not convert the model. See [model preparation](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/python.md).

### MH-1

```lammps
pair_style mff/torch/kk 6.0 cuda native_periodic model_kind mh1 head omat_pbe
pair_coeff * * /models/mh1.model Li P S
```

`head` selects an existing energy head, defaulting to `omat_pbe`. Inspect actual checkpoint metadata:

```bash
python -c 'from mace_ictc.interfaces.foundation_hp import load_foundation_checkpoint; m=load_foundation_checkpoint("/models/mh1.model"); print(m.heads); print(m.atomic_numbers.tolist()); print(float(m.r_max))'
```

`radial_bank auto|full|compact` controls MH-1 frozen radial storage. `auto` uses the adapter's schedule and retains the checkpoint's full element library. The [MH-1 chapter](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/mh1.md) covers Python inference, fine-tuning, recovery and model packaging.

### OMat

See the **[OMat-0 chapter](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/omat0.md)** for inspection, native fine-tuning, model packaging and Python inference.

```lammps
pair_style mff/torch/kk 6.0 cuda native_periodic model_kind omat radial_mode auto
pair_coeff * * /models/omat.model Li P S
```

The OMat adapter retains radial functions, density normalization, ZBL, E0 and the element library. `radial_mode auto` selects table, narrow hidden-state or original-network evaluation under the default budget. `table`, `hidden` and `live` explicitly select those routes.

### Automatic detection

Omitted `model_kind` defaults to `auto`. Detection inspects checkpoint architecture; a conflicting explicit type is rejected. Filenames alone do not determine the adapter.

## 4. `pair_coeff`: atom-type mapping

List elements in **LAMMPS atom-type order**:

```lammps
# data: type1=Li, type2=P, type3=S
pair_coeff * * /models/mh1.model Li P S
```

This order is independent of the checkpoint's internal element order. Distinguish:

- LAMMPS type IDs1,2,3… defined by the data file.
- Chemical elements mapped to atomic numbers and checkpoint species.
- MH-1 heads selecting readouts/reference energies.
- E0 atomic baselines added by the adapter.

Type count, mapping and supported elements must agree. These examples provide a complete mapping and do not exclude types through `NULL` or split the many-body model using `pair_style hybrid`.

## 5. Complete native option reference

Place these key/value pairs **after** `native_periodic`. Their order is interchangeable.

| Option | Default | Values and purpose |
|---|---|---|
| `execution_profile` | `auto` | `auto` selects one block or pages, `speed` forces the full local graph, and `capacity` keeps the existing capacity schedule |
| `capacity_multilayer_schedule` | `auto` | `auto/prefix/layer_rolling/layer_checkpoint`; deeper ordinary models |
| `capacity_state_storage` | `auto` | `auto/host/device`; memory negotiation for two-layer MPI, device for rolling, host for prefix |
| `capacity_tile_atoms` | Model/device dependent | Positive core-atom limit per page |
| `capacity_max_tile_atoms` | Model/device dependent | Page atom limit including dependencies; at least the core limit |
| `model_kind` | `auto` | `auto/ordinary/mh1/omat`: detect or require the adapter |
| `head` | `omat_pbe` | Existing MH-1 head |
| `radial_lower` | `0.05` Å | Positive and below cutoff; radial interpolation lower bound |
| `radial_mode` | `auto` | OMat `auto/table/hidden/live` |
| `radial_bank` | `auto` | MH-1 `auto/full/compact` |
| `degree_workspace` | `auto` | `auto/yes/no`: ordinary degree-workspace reuse under the model conditions below |
| `receiver_workspace` | `auto` | Ordinary multi-rank layer-exchange workspace: `auto/compact/full` |
| `channel_projection` | `auto` | Ordinary-model channel maps: `auto/legacy/triton/cublas`, described below |
| `mpi_mode` | `layer` | `layer/halo`: feature exchange or depth-expanded halo |
| `mpi_staging` | `gpu` | `gpu/host/kokkos`: packet packing/import implementation |
| `mpi_forward_pack` | `yes` | `yes/no`: pack forward FP32 bits for supported GPU/Kokkos layer exchange |
| `mpi_reverse_pack` | `auto` | `auto/yes/no`: request reverse feature packing or select the original flat-double protocol |

`head`, `radial_mode` and `radial_bank` apply to their corresponding families. `receiver_workspace` and `degree_workspace` are not universal family-independent memory controls.

`mpi_staging kokkos` additionally requires a matching device Pair ABI and dispatch fields. Build-time detection qualifies it; default `gpu` staging does not depend on these optional callbacks.

### Reverse feature packing and MPI scratch lifetimes

`mpi_reverse_pack auto` requests reverse feature packing by default. `yes` also requests packing while retaining every eligibility check; `no` selects the original flat-double protocol. If this CLI option is omitted, compatibility environment variable `MFF_NATIVE_REVERSE_PACK=0|1` disables or requests packing. Explicit CLI values take precedence over the environment, including `mpi_reverse_pack auto` overriding an environment value of `0`.

Packing requires native `mpi_mode layer`, `mpi_staging gpu`, a compatible CommBrick communicator, a valid index plan, valid per-packet counts and agreement on every rank. `host`, `kokkos`, or CommKokkos builds without a recognized Pair dispatcher use a uniform flat fallback. Single-rank folding and `halo` do not perform this layer-packing exchange.

Pristine FP32 source rows without FP64 partials place two original bit patterns in each 64-bit carrier. Rows holding FP64 partials transmit their original double values. The receiver retains the established addition order, FP64 partials and final cast points. Model-tensor dtypes and FP64 energy remain unchanged, with no compensated arithmetic. See [MPI details](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/multi_gpu.md#6-forward-packing-and-reverse-precision) for the format and eligibility rules.

Ordinary-model `FrozenInference` releases dead dynamic-MPI adjoint scratch after its final reads are queued. Set `ICTC_HP_RELEASE_ADJOINT_SCRATCH=0` to restore the previous tensor lifetimes. Single-GPU calls without feature exchange and recorded execution retain their existing behavior. This lifetime control preserves stream synchronization and arithmetic precision.

### Channel projection for ordinary models

`channel_projection auto` selects channel linear maps from the model's hidden angular degree and channel count. For hidden `Lh ≥ 2` and `C ≥ 64`, forward and adjoint maps use strict FP32 cuBLAS regardless of each rank's local atom count. Here `Lh` is the highest hidden-feature degree, rather than the highest edge-geometric degree. Other configurations retain the previous schedule.

| Value | Behavior |
|---|---|
| `auto` | Use the model-configuration policy above; the default |
| `legacy` | Restore the previous channel-map schedule and disable an auto degree workspace; explicit `degree_workspace yes` retains manual behavior |
| `triton` | Explicitly use Triton channel maps |
| `cublas` | Explicitly use strict FP32 cuBLAS channel maps |

```lammps
variable channel_projection index auto
pair_style mff/torch/kk 6.0 cuda native_periodic model_kind ordinary &
  channel_projection ${channel_projection}
```

Add `-var channel_projection legacy` to the launch command to compare the previous projection schedule. Channel counts need not be multiples of 32, and odd counts are supported. `degree_workspace yes` activates only for `C ≥ 128` divisible by 64, and an active degree workspace cannot use `channel_projection triton`. Other channel configurations ignore the workspace request, so this combination does not cause a workspace error for C65. MH-1 and OMat-0 use their own projection implementations and accept only `channel_projection auto`.

The new C++ interface defaults to `degree_workspace auto`. It enables output-degree workspace reuse only for ordinary models with hidden `Lh ≥ 2`, `C ≥ 128` and C divisible by 64. Selecting `channel_projection legacy` or `triton` disables the auto workspace. Hidden-L1/edge-L3 models remain disabled, while MH-1 and OMat-0 retain their own workspace behavior. This choice reads only model structure and does not change with atom count or domain decomposition.

```lammps
variable degree_workspace index auto
pair_style mff/torch/kk 6.0 cuda native_periodic degree_workspace ${degree_workspace}
```

Use `-var degree_workspace no` to disable it or `-var degree_workspace yes` to request the existing workspace explicitly. The dedicated Python `KokkosPeriodicHP` constructor still defaults to `degree_workspace=False`; explicitly pass `None` to request auto. This preserves an old C++ bridge's omitted false keyword, including its default off and explicit no. The generic `prepare_periodic` default also remains False. The execution-plan field `degree_workspace_requested` records null/false/true for auto/no/yes, while `degree_workspace` records actual activation.

`degree_workspace auto`, `mpi_reverse_pack` and their defaults require matching Python and native C++ versions. Reinstall `USER-MFFTORCH`, use the matching CMake detection, rebuild the complete LAMMPS binary and start fresh processes. Updating Python alone does not add new options or defaults to an old executable; its previous workspace option retains its yes/no behavior.

The base style also accepts `depth K`. If specified, put it before `native_periodic` and match the checkpoint depth. Normally omit it:

```lammps
pair_style mff/torch/kk 6.0 cuda depth 3 native_periodic model_kind ordinary
```

### LAMMPS options versus Python CLI options

`--hpx-node-page`, `--hpx-message-page-edges` and `--hpx-radial-cache-bytes` are OMat Python CLI/API settings, not current native pair keys. Likewise, `mff-train --periodic-first-message` and `--periodic-species-linear` configure training, not frozen LAMMPS inference.

## 6. Cutoff, skin and short bonds

The model cutoff is part of the learned physical definition. Match the checkpoint exactly.

```lammps
neighbor 0.5 bin
neigh_modify every 1 delay 0 check yes
```

Here0.5 is neighbor skin. Candidates may extend beyond the physical cutoff, which the model still applies. LAMMPS refreshes the candidate graph when rebuilding neighbors.

`radial_lower` defines the interpolation range. It does not delete bonds/structures or clamp forces. If an ordinary native graph contains a shorter bond, the graph uses original radial-network half-bond evaluation. Foundation adapters use their corresponding original-radial fallback. Record relevant bond-length ranges when evaluating deployment performance.

```lammps
variable radial_lower index 0.05
pair_style mff/torch/kk 6.0 cuda native_periodic radial_lower ${radial_lower}
```

```bash
lmp ... -var radial_lower 0.6 -in in.lmp
```

`-var` changes the option only when the input defines/uses that variable. The templates use paths without spaces, for example `read_data ${data}`. Quoting it as `read_data "${data}"` prevents the required substitution under LAMMPS parsing rules. Shell arguments such as `-var data "$PATH_TO_DATA"` still use shell quoting. See [input parsing](https://docs.lammps.org/Commands_parse.html).

## 7. Runnable examples

The repository provides:

- [Demo weights and MgO data generation](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/prepare_demo.py).
- [Native input](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/in.native).
- [Restart input](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/in.restart_native).
- [One-GPU-per-rank launcher](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/run_rank.sh).
- [Complete commands](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/README.en.md).

Reuse the template with your own model:

```bash
mkdir -p /runs/mh1-smoke
cd /runs/mh1-smoke
export CUDA_VISIBLE_DEVICES=0
bash "$HPX_ROOT/examples/lammps/run_rank.sh" "$HPX_LMP" \
  -in "$HPX_ROOT/examples/lammps/in.native" \
  -var data /data/system.data \
  -var model /models/mh1.model \
  -var elements 'Li P S' -var model_kind mh1 -var head omat_pbe \
  -var cutoff 6.0 -var steps 20 -var dt 0.0001 -var temperature 300
```

The default 0.1 fs timestep demonstrates interface connectivity. The template initializes velocities and NVE and writes fixed output names; give each run a separate directory.

## 8. First `run 0`

```lammps
run 0
print "ENERGY $(pe:%.17g)"
write_dump all custom initial.dump id type x y z fx fy fz modify sort id format float %.17g
```

This actually loads the model, neighbors/plans and computes forces. Check:

1. Successful model, cutoff, element, Python and CUDA loading.
2. Finite energy and forces.
3. Agreement with a reference at identical positions/cell.
4. Correct type mapping and E0; an average per-atom energy alone can conceal mapping mistakes.

Temporarily enable `MFF_DEBUG_BUNDLE` for model family, depth, half-bond counts, force route and energy-accumulation details:

```bash
export MFF_DEBUG_BUNDLE=1
# After inspection:
unset MFF_DEBUG_BUNDLE
```

The flag is presence-based: setting it to 0 still enables it. Use `unset` to disable it for normal execution.

## 9. Energy, atomic energy and units

| Quantity | Units/meaning |
|---|---|
| `pe` | eV, including checkpoint E0 and retained additional energy terms |
| `fx,fy,fz` | eV/Å |
| `c_pe_atom` | Atomic energy contributions, eV/atom |
| LAMMPS `press/pxx/...` | bar in `metal`, generally including kinetic pressure |
| Native Python `stress` | Strain-energy derivative divided by volume, eV/Å³ |
| Time/timestep | ps;1 fs =0.001 ps |
| Mass | g/mol in `metal` |

```lammps
compute pe_atom all pe/atom
compute pe_sum all reduce sum c_pe_atom
thermo_style custom step atoms pe c_pe_sum temp
```

For a system containing only this potential, owned atomic energies sum to global potential energy. Multi-rank ownership excludes duplicate ghost energy.

FP32 features do not imply an FP32 total-energy sum. Relevant atomic terms are retained/promoted to FP64 before reductions, including ZBL accumulation. Returned forces are assembled into LAMMPS arrays at the evaluator's FP32 feature precision.

## 10. Global pressure and per-atom stress

Native mode provides **global virial** for pressure output and integrators requiring it:

```lammps
thermo_style custom step temp pe pxx pyy pzz pxy pxz pyz vol
```

Exclude kinetic terms when comparing the potential's virial pressure:

```lammps
compute pvir all pressure NULL virial
thermo_style custom step pe c_pvir[1] c_pvir[2] c_pvir[3] c_pvir[4] c_pvir[5] c_pvir[6]
```

Convert signs and units between Python stress and LAMMPS pressure. Native mode currently provides neither per-atom virial for `compute stress/atom` nor exported-core physical caches for `compute mff/torch/phys`; requests are rejected. Per-atom energy is supported.

The ordinary, MH-1 and OMat-0 `native_periodic` routes compute global strain derivatives within HPX force evaluation. Pressure requests reuse bond derivatives and FP64 reductions, then convert them to LAMMPS virials. They do not invoke a separate strain-autograd pass through the model. Each MPI rank returns the strain derivative of its owned energy, and LAMMPS sums the rank virials. Periodic shifts, volume and reduction plans are updated with cell and neighbor changes.

For ordinary models, a global virial request retains the original message paths for full graphs and for the energy and adjoint sweeps on `prefix` pages. The separate projection sweep on `prefix` pages runs first without a virial calculation and can use compact receiver kernels for later-layer forward messages. Multilayer checkpoint pages can still use the `auto` page kernels. `layer_rolling` pages use the same first angular basis in forward, recomputation and adjoint calls. Geometry reduction precision and the MPI exchange protocol stay unchanged.

## 11. NVE / NVT / NPT

Choose one integrator and appropriate timestep, temperatures and damping:

```lammps
# NVE
fix integrate all nve

# Alternatively NVT; temperature in K, damping in ps.
fix sample all nvt temp 800 800 0.1

# Alternatively NPT using global pressure, for a suitable model/system.
fix sample all npt temp 300 300 0.1 iso 0 0 1.0
```

These are alternatives, not simultaneous fixes. The interface updates changing cells under pressure control, and LAMMPS maintains candidate neighbors. Validate physical NPT conditions for the actual material.

Minimization likewise requests energy and forces at current positions. Start with bounded small-system `minimize` checks before choosing convergence criteria.

## 12. Dynamic neighbors and atom migration

Neighbor rebuilds and changing atom/owned-row counts refresh native graph state: half-bond indices, species groups, pages and MPI exchange plans. Immutable constants are reused where applicable.

Keep necessary neighbor rebuilding enabled. In the demonstration system, force a coordinate/graph update with:

```lammps
group move_one id 1
displace_atoms move_one move 0.7 0.03 0.01 units box
run 0
write_dump all custom graphB.dump id type x y z fx fy fz modify sort id format float %.17g
```

Compare references at this moved configuration using the same weights/cutoff. Python callers constructing `PeriodicGraph` manage graph refresh themselves; see [Python](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/python.md).

## 13. Binary restart

The native pair has `restartinfo=0`. A restart does not embed its model weights or pair settings. Provide the model again and redeclare pair style/coefficients.

```lammps
# In the original run:
restart 50000 restart.*.bin
write_restart restart.final.bin
```

Continue with:

```lammps
units metal
atom_style atomic
atom_modify map array
read_restart restart.final.bin
pair_style mff/torch/kk 6.0 cuda native_periodic model_kind mh1 head omat_pbe
pair_coeff * * /models/mh1.model Li P S
neighbor 0.5 bin
neigh_modify every 1 delay 0 check yes
# Restore persistent state with the same fix ID/style as the original run.
fix sample all nvt temp 800 800 0.1
run 0
run 100000
```

Preserve coordinates, velocities, images and timestep without reinitializing velocities. To preserve compute state such as an MSD origin, redeclare the same compute/group IDs and definitions and inspect restart-state assignment logs.

`run 100000` advances another 100000 steps; `run 100000 upto` advances to absolute step 100000. Compare the first restarted `run 0` with the previous final state, accounting for equivalent periodic images, before continuing a long segment.

## 14. Memory tuning order

1. Confirm native mode, the intended adapter and `mpi_mode layer`.
2. Retain ordinary multi-rank `receiver_workspace auto`; use `full` for controlled comparisons.
3. Use MH-1 `radial_bank auto` or OMat `radial_mode auto`, recording the actual selection.
4. Retain `degree_workspace auto` on eligible ordinary high-hidden-degree models; use `no` for comparison or `yes` to select the existing workspace explicitly.
5. Where supported, set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before launch for dynamic-allocation fragmentation.
6. Inspect peaks on each rank/GPU.

These controls retain physical cutoff, species and energy terms. Direct radial evaluation can cost time, and a `full` cache need not use less memory. Measure the actual workload.

## 15. Updates and troubleshooting

Synchronize Python updates across nodes. Reinstall/rebuild C++ updates, and start fresh processes from an identified version. Existing processes retain loaded modules/plans.

See [MPI deployment](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/multi_gpu.md) for launch commands. Retain complete commands, `lmp -h`, model metadata, binding and logs, then use the [error guide](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/troubleshooting.md).
