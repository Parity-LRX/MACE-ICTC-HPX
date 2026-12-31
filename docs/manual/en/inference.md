# Default Dynamic Inference and Capacity Scheduling

English · [简体中文](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/inference.md) · [Manual](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/README.md) · [LAMMPS](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/lammps.md)

## Python entry point

`prepare_inference` loads a frozen ordinary ICTC, OMat-0 or MH-1 checkpoint and selects full-graph or paged energy, force and global stress evaluation. The lower-level `prepare_periodic`, `prepare_omat_inference` and training APIs retain their existing contracts.

```python
import torch
from mace_ictc.hp import PeriodicGraph, prepare_inference

# Complete reciprocal candidate graph; keep topology on the host.
graph = PeriodicGraph.from_directed(numbers, batch, source, receiver, units, device="cpu")
positions = torch.as_tensor(xyz, device="cuda", dtype=torch.float64)
cell = torch.as_tensor(box, device="cuda", dtype=torch.float64).reshape(1, 3, 3)
plan = prepare_inference("model.pth", graph, positions)  # execution_profile="auto"
result = plan(positions, cell, stress=True)
print(plan.diagnostics())
```

This entry point takes one complete periodic cell with an all-zero `batch`. `model_kind="auto"` detects the checkpoint structure. MH-1 defaults to `head="omat_pbe"`. Results contain `energy[1]`, `interaction_energy[1]`, `atomic_energy[N]` and `forces[N,3]`, plus `stress[1,3,3]` in eV/Å³ when requested. Total energy includes checkpoint E0. `interaction_energy` subtracts E0 and retains interactions such as supported ZBL. Energy accumulation is FP64 and neural arithmetic is native FP32.

Supply live coordinates and cell on every call. Replace the graph explicitly after neighbor or species changes:

```python
plan.with_graph(new_graph, new_positions)  # in-place; returns this plan
result = plan(new_positions, new_cell)
```

A plan is a serialized single-device object. Recreate it after changing frozen weights. Force evaluation accepts `torch.no_grad()` and requires inference mode and autocast disabled. Execution uses no CUDA Graph, TF32 or BF16 compensation.

## Defaults and explicit overrides

| Setting | Behavior |
|---|---|
| `execution_profile="auto"` (default) | Use one block within the nominal limits or after a successful full-graph memory check. Otherwise use pages. Ordinary models can use the message optimizations below |
| `execution_profile="speed"` | Force full-graph execution with applicable full-graph optimizations |
| `execution_profile="capacity"` | Keep the existing capacity schedule and skip the message optimizations and additional full-graph check specific to `auto` |
| `multilayer_schedule="auto"` | When deeper ordinary models need pages, use GPU rolling for compatible architectures and prefix for the rest |
| `multilayer_schedule="prefix", state_storage="host"` | Original multi-layer prefix route |
| `multilayer_schedule="layer_rolling"` | Require rolling and reject unsupported schemas |

GPU rolling currently covers compatible ordinary C64/C128 backbones with hidden and edge angular degree 3 and at least three interaction layers. Preparation also checks every product, projection, skip, readout and energy term. Automatic selection retains prefix when these checks fail and records the reason in `automatic_schedule_reason`. Two-layer ordinary models use complete receptive-field tiles.

Single-device pages for two-layer ordinary models, OMat-0 and MH-1 retain the complete two-hop neighbor geometry and evaluate only the nodes needed at each layer. The first layer updates owners and their one-hop neighbors, and the second updates owners. Force and stress adjoints retain every dependency edge, including halo contributions to owner energies. Page features are recomputed from the live coordinates and cell on every call. The original spatial bisection and page bounds control the workspace, and one complete tile takes the full-graph fast path. For ordinary models, `receiver_workspace="full"` retains full-node workspaces. MPI ownership and feature exchanges retain their separate schedules.

For receptive-field pages, `evaluated_atoms` counts all page nodes, including halos. `plan.diagnostics().get("layer_evaluated_atoms")` gives the actual node-update totals for the two layers, or `None` on routes without per-layer node ranges. Rebind neighbors or species through `with_graph` to rebuild dependency ranges and recount E0.

Rolling defaults to device-resident early messages and projection checkpoints, with page geometry cached only within the current evaluation. Explicit `state_storage="host"` selects host checkpoints. Prefix defaults to host storage. `tile_atoms` bounds core atoms per page. `max_tile_atoms` bounds all atoms including its dependency halo. Defaults scale with architecture, depth and total device memory. These are node limits. Actual bytes also depend on neighbor density, model state, output and communication fields. The full-graph check reads model and graph dimensions and memory counters without a trial run. An allocation failure does not trigger an automatic retry.

```python
speed = prepare_inference(path, graph, positions, execution_profile="speed")
prefix = prepare_inference(path, graph, positions, execution_profile="capacity",
    multilayer_schedule="prefix", state_storage="host")
```

Explicit arguments are per plan and override environment variables. Omitted arguments read `HPX_EXECUTION_PROFILE`, `HPX_CAPACITY_MULTILAYER_SCHEDULE`, `HPX_CAPACITY_STATE_STORAGE`, `HPX_CAPACITY_TILE_ATOMS` and `HPX_CAPACITY_MAX_TILE_ATOMS`. For standalone single-device plans, automatic storage selects device for rolling/two-layer owner pages and host for prefix. The existing `prepare_capacity_inference` retains its complete receptive-field tiling contract. New callers should start with `prepare_inference`.

## Frozen ordinary models and ZBL

On complete local graphs without stress requests, ordinary models fold the first angular map into the symmetric contraction by default, together with applicable vectorized angular stores and a fused readout. Hidden projection and SiLU use FP32. The energy tail and weighted readout input-adjoint reductions retain FP64. `HPX_ORDINARY_FIRST_BASIS_FUSION`, `HPX_ORDINARY_VECTOR_HARMONICS` and `HPX_ORDINARY_FP32_HIDDEN_READOUT` independently control these options and default to `1`. Set an option to `0` before preparing the plan to disable it. Unsupported angular layouts keep the original route. These options are independent of the SM80 kernel defaults below. Eligible complete graphs on other GPUs can still use the existing basis fusion and readout. Explicit `ICTC_HP_BATCHED_FP64_READOUT=1` takes priority over the new readout on eligible two-layer, single-element batched calls.

On SM80, ordinary networks with frozen FP32 weights, cubic radial tables and at least two interactions default to grouped first-layer moments and receiver-precontracted adjoints for later layers on eligible complete graphs. Both require at least 4,096 input atoms and 16,384 half-bonds. The kernels use the actual channel count, depth and coupling paths. They support edge degrees 1–3, valid hidden degrees and channel counts that need not be multiples of 32. Messages use FP32. Energy, E0 and ZBL accumulation use FP64. Each kernel checks its own device and layout requirements. Other SM versions retain their defaults and can explicitly request supported generic kernels. Recorded execution and unsupported layouts retain their existing paths.

Set `HPX_ORDINARY_FIRST_MOMENTS=0` to disable first moments or `HPX_ORDINARY_RECEIVER_MESSAGE=0` to disable receiver precontraction. The first-layer optimization requires a separable scalar embedding, a foldable angular basis and `HPX_ORDINARY_FIRST_BASIS_FUSION=1`. It accepts arbitrary combinations from the checkpoint's element vocabulary. One to three active species retain their specialized kernels. Eligible complete blocks with more species and C≤128 share one radial table by default, with separate sender factors and receiver linear maps. The adjoint reuses radial values for both ends of each half bond and consumes its private first-layer cotangent at its final use, avoiding an additional graph-wide field. Set `HPX_ORDINARY_FIRST_FACTORED=0` to disable this route. Other widths use a sender-indexed coefficient table when the budget permits and apply receiver selection once per node. Otherwise, sender and receiver windows bound computation without materializing an exhaustive element-pair coefficient bank.

`HPX_ORDINARY_FIRST_MOMENTS_TILE` sets the moment-window row limit from 1 to 32,768, with a default of 32,768. The original small-species path and window path have a 512 MiB temporary limit. Under `speed`, the sender table and its temporaries share a 1 GiB limit; `auto` uses only the allowance left after reserving the full-model workspace. Vocabularies exceeding the fallback-table allowance use bounded first-layer workspace. Frozen constants are prepared in FP64 and cast to FP32, and messages use FP32.

Both the default `auto` and explicit `speed` can use these kernels on eligible complete blocks. `auto` allocates first-moment workspace only from memory left after reserving the full-model workspace, outputs and native runtime headroom. If space is insufficient, the original first message runs and later layers remain eligible for optimization. `auto` retains the original radial coefficient bank.

Eligible two-layer C64 models retain their specialized kernels. `HPX_ORDINARY_C64_FIRST_MOMENTS`, `HPX_ORDINARY_C64_FIRST_TILE` and `HPX_ORDINARY_C64_MESSAGE` remain available. The common switches take precedence. Set a switch to `0` to disable its optimization or `1` to permit eligible generic or C64 kernels. Legacy C64 opt-outs still apply when the corresponding common switch is unset.

On `auto` pages, later messages can use separate input and receiver row counts. Input adjoints still cover every halo row. First moments are also available on eligible two-layer pages with compact receiver prefixes on one device, and on eligible multilayer checkpoint pages, including rolling pages, on one device or under MPI. Small-species page-local moments require SM80, edge degree 3, a cubic radial table and 64 radial components. Pages with more species select windows according to their actual angular degree, radial width and existing temporary allowance. Insufficient space keeps the original first message and leaves page limits unchanged. Two-layer MPI retains its first message and cache schedule. Later layers can use compact receiver kernels. Ownership, halo coverage and communication counts stay unchanged.

Stress retains the original angular transform, its transpose and FP64 geometry reductions. Eligible complete local graphs with more species and C≤128 use the original first-layer reservation for a shared radial table, sender factors and receiver maps. Both receiver species and node rows are windowed under that budget without adding a graph-wide cache. `HPX_ORDINARY_FIRST_FACTORED=0` also disables this stress route. Energy and adjoint sweeps on `prefix` pages retain their original message paths. Their separate projection sweep runs first without stress and can use compact receiver kernels for later-layer forward messages. Multilayer checkpoint pages can still use page-local optimizations for stress. On `layer_rolling` pages, forward, recomputation and adjoint calls use the same first angular basis.

Frozen ordinary inference retains an original pair table of at most 1 GiB when first moments are disabled or a two-layer model uses domain exchange. The table is accounted for before capacity planning. Larger vocabularies use bounded windows on known native exchange plans, borrowing only the original first-layer node-state allowance. Input adjoints, angular coordinates and cache ordering are preserved. `HPX_ORDINARY_FIRST_MOMENTS=0` disables this temporary window expansion. `HPX_AUTO_MESSAGES=0` controls the original auto message schedule and full-graph admission, not workspace selection in the multielement fallback.

Eligible complete-local plans with more than three active species enable the C64/C128 first-message CUDA kernels for edge angular degrees 1–3 and 64-channel cubic radial tables, accepting arbitrary elements from the checkpoint vocabulary. Forward visits all angular degrees together; the adjoint combines both half-bond endpoints while reusing the original workspace and private first cotangent. Set `HPX_ORDINARY_FIRST_FACTORED_CUDA=0` to restore both generic edge evaluation and receiver mapping. One to three species, other widths, radial layouts, stress and ineligible owner pages retain their existing schedules. Automatic first-moment selection still requires SM80; the inner CUDA operators support SM80 and later devices when that enclosing route is enabled.

On the same qualified route, the receiver-species linear maps also use an in-place CUDA block and cover every angular degree in one launch. Each block stages its complete input in shared memory before writing results, avoiding overwrite of live inputs. `HPX_ORDINARY_FIRST_SELECTOR_CUDA=0` disables this step independently while retaining CUDA edge evaluation. Neither optimization adds a global workspace.

### Frozen OMat-0 and MH-1 fusion

Eligible complete-local architectures enable the same node, interlayer-projection and readout fusion in `auto` and `speed`. Element combinations use the checkpoint's real species indices while retaining the full vocabulary and heads. MH-1 prepares radial tables for occupied directed pairs in the current graph. OMat prepares tables for active element combinations and merges Agnesi pairs only when their FP64 fitted means are exactly equal. Both retain their original memory budgets. OMat sender windows change shape within their original byte allowance; optional MH-1 caches are admitted after the original model workspace. Actual pages, ownership prefixes and MPI halos retain their budgets. These frozen defaults do not apply to training.

`HPX_PRETRAINED_FUSION=0` disables the automatic defaults while respecting explicit low-level switches. Each graph preparation captures its own settings without changing the process environment. `diagnostics()['frozen_fusion']` reports installed node VJPs, the interlayer bridge, OMat window folding and receiver ordering, vector-packed coefficient bytes and activation-cache allowance. `with_graph` selects again after neighbor or element changes; a pending plan does not report the previous graph's fusion state.

### Full-graph memory check

Ordinary models with at least three interactions and single-device CUDA topology can receive an additional full-graph memory check above the nominal page limit. This requires `auto` for the execution profile, layer schedule and state storage, with both page limits left implicit. An existing native budget decision takes precedence. The estimate uses the actual half-bond count, model widths, full adjoint workspace, outputs and native headroom. If the graph fits, its controller uses full-graph kernels and retains the identity exchanges between layers. An unsuccessful check or missing model metadata leaves the original pages and cache policy in place. Two-layer models, MPI, OMat-0 and MH-1 retain their existing full-graph selection rules.

After the first evaluation, inspect `plan.diagnostics()["schedule"]` for the actual route. Under `auto`, `direct` indicates one complete block even if `capacity_multilayer_schedule` reports `layer_rolling`. `plan.diagnostics().get("auto_complete_admission")` returns a budget and decision only when the additional check ran. Rebinding with `with_graph` starts a fresh decision. Set `HPX_AUTO_MESSAGES=0` before preparing the plan to restore the preceding `auto` message schedule and disable the additional check. Native topology budgets remain active. Training is unchanged.

### ZBL repulsion

Ordinary checkpoints with ZBL can also use half-bond inference with explicit forces. `prepare_inference` and the LAMMPS interface read the checkpoint's ZBL configuration and preserve its smooth cutoff, coefficients and edge counting. Repulsion is added after the neural energy scale and shift. Its energy and geometric derivatives use FP64. The ZBL outer cutoff must not exceed the backbone cutoff.

The low-level API accepts the library's `ZBLRepulsionWrapper`, or the same configuration through `ordinary_zbl`. Choose one configuration source:

```python
from mace_ictc.hp import configure_model, prepare_periodic
from mace_ictc.models.zbl import ZBLConfig, ZBLRepulsionWrapper

wrapped = ZBLRepulsionWrapper(model, ZBLConfig(enabled=True))
wrapped.eval().requires_grad_(False)
configure_model(wrapped, policy="generated")
plan = prepare_periodic(wrapped, native_inference=True, intervals=768, degree=3)
# Equivalent configuration: prepare_periodic(model, ordinary_zbl=ZBLConfig(enabled=True), ...)
```

ZBL contributes to stress, short-bond evaluation, and paged physical energies and forces. Neural prefix-adjoint recomputation does not add repulsion again. `prepare_periodic(wrapped, training=True)` retains differentiable FP64 ZBL for parameter gradients of energy, force and stress losses. These frozen neural fusions do not change training kernels.

For training, load a separate training model and retain its original parameter trainability, including frozen TP path weights. Call `training_model.train()`, configure it with `configure_model(training_model, training=True, policy="generated")`, then call `prepare_periodic(training_model, training=True)`. The `eval().requires_grad_(False)` example above is for frozen inference.

## Later-interaction message schedules

Both options apply to eligible complete `speed` calls and ordinary `auto` blocks or pages. The complete graph or current page must have at least 4,096 input atoms including halos and 16,384 half-bonds. Set `HPX_ORDINARY_SHARED_FORWARD=0` and `HPX_ORDINARY_RECEIVER_GROUPS=original` to restore the preceding frozen-message schedules while retaining first moments and receiver precontraction. Input grouping affects generic receiver adjoints. The specialized C64 receiver48 kernel is unchanged.

Qualified SM80 frozen models with cubic tables, edge degree 3 and at least 64 channels share later interactions' angular coupling values across channel lanes by default on eligible complete graphs and pages. Set `HPX_ORDINARY_SHARED_FORWARD=0` to retain the original forward, or explicitly set it to `1` on other configurations. The path allocates no graph-wide edge-projection array. `HPX_ORDINARY_SHARED_FORWARD_TILE` accepts 32/64/128 (default 64 for C≤64 and 128 otherwise), `HPX_ORDINARY_SHARED_FORWARD_FIELDS` accepts 32/48/56/64 (default 56), and `HPX_ORDINARY_SHARED_FORWARD_WINDOW` accepts 8/16 (default 16). Shared storage is bounded to 24 KiB per block. Disabled plans ignore these tuning parameters. Each sparse coupling retains its original summation order. Complete output writes remove the preceding clear. Explicit legacy C64 message selections disable shared forward by default. An explicit common forward flag of `1` allows shared forward on compatible standard coefficient layouts. In `speed`, development modes with repacked coefficients retain their specialized forward. In `auto`, complete C64 blocks can select only `single`, `receiver0` or `receiver48` specializations using the original bank. A request for repacking falls back to `single`.

`HPX_ORDINARY_RECEIVER_GROUPS=input` groups adjoint paths that reuse source components, preserving gate IDs and path order within each group. It changes groups only when input reads or the group count decrease and neither increases. Otherwise it reuses the original kernel. When generic receiver adjoints are enabled, qualified SM80 frozen models default to `input` and other devices default to `original`. Set these options before model preparation. Python and LAMMPS apply the same kernel selection criteria.

## CLI

`mff-infer` reads a single-cell NPZ containing `positions, numbers, batch, source, receiver, units, cell`. Candidate edges and lattice shifts follow the [Python graph contract](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/python.md). The CLI loads FP32 geometry; Python and LAMMPS also accept FP64 geometry.

```bash
mff-infer model.pth graph.npz result.npz --stress
mff-infer model.pth graph.npz result-speed.npz --hpx-execution-profile speed
mff-infer model.pth graph.npz result-prefix.npz --hpx-execution-profile capacity \
  --hpx-capacity-schedule prefix --hpx-capacity-state-storage host
mff-infer mh1.model graph.npz result.npz --model-kind mh1 --head omat_pbe
```

`mff-omat-infer` shares these scheduling options and retains its OMat radial cache, interpolation and inner workspace controls. Its existing multi-cell batched inputs keep the full-graph path; explicit capacity requires one cell. Output NPZ includes energies, forces, optional stress and a JSON string `hpx_diagnostics`.

## LAMMPS

`mff/torch/kk native_periodic` also defaults to auto, preserving owned/ghost semantics and layer feature exchange under `mpi_mode layer`. Rebuild the interface with current C++ sources for these pair-style options:

```lammps
# Automatic default
pair_style mff/torch/kk 6.0 cuda native_periodic
# Original full-graph route
pair_style mff/torch/kk 6.0 cuda native_periodic execution_profile speed
# Original prefix route
pair_style mff/torch/kk 6.0 cuda native_periodic execution_profile capacity &
  capacity_multilayer_schedule prefix capacity_state_storage host
```

The interface also accepts `capacity_tile_atoms N` and `capacity_max_tile_atoms N`. Omitted options inherit the corresponding HPX environment variables, allowing older executables to select the runtime profile through their environment. Use the same profile, schedule and storage on every MPI rank; page counts may differ. Neighbor rebuilds, empty owner ranks, original-radial short-bond fallback, global stress and ghost force returns retain their interface protocols. See [LAMMPS](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/lammps.md) and [multiple GPUs](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/multi_gpu.md) for deployment.

With a matching current native binary, two-layer MPI schedules negotiate checkpoint placement and page bounds from available device memory. Host mode retains actual communication boundary rows while GPU pages recompute interior features. This native budget is separate from the full-graph check and nominal page limits on a standalone device. See [boundary paging](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/multi_gpu.md#boundary-paging-for-two-layer-models).
