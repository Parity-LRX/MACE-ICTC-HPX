# Default Dynamic Inference and Capacity Scheduling

English · [简体中文](../inference.md) · [Manual](README.md) · [LAMMPS](lammps.md)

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
| `execution_profile="auto"` (default) | Use original full-graph kernels for one complete tile; page beyond the tile limits |
| `execution_profile="speed"` | Force the original full-graph route |
| `execution_profile="capacity"` | Explicitly select the same capacity scheduling as auto |
| `multilayer_schedule="auto"` | GPU rolling for compatible deeper ordinary models; prefix for other schemas |
| `multilayer_schedule="prefix", state_storage="host"` | Original multi-layer prefix route |
| `multilayer_schedule="layer_rolling"` | Require rolling and reject unsupported schemas |

GPU rolling currently covers compatible ordinary C64/C128 backbones with hidden and edge angular degree 3 and at least three interaction layers. Preparation also checks every product, projection, skip, readout and energy term. Automatic selection retains prefix when these checks fail and records the reason in `automatic_schedule_reason`. Two-layer ordinary models use complete receptive-field tiles.

Single-device pages for two-layer ordinary models, OMat-0 and MH-1 retain the complete two-hop neighbor geometry and evaluate only the nodes needed at each layer. The first layer updates owners and their one-hop neighbors, and the second updates owners. Force and stress adjoints retain every dependency edge, including halo contributions to owner energies. Page features are recomputed from the live coordinates and cell on every call. The original spatial bisection and page bounds control the workspace, and one complete tile takes the full-graph fast path. For ordinary models, `receiver_workspace="full"` retains full-node workspaces. MPI ownership and feature exchanges retain their separate schedules.

For receptive-field pages, `evaluated_atoms` counts all page nodes, including halos. `plan.diagnostics().get("layer_evaluated_atoms")` gives the actual node-update totals for the two layers, or `None` on routes without per-layer node ranges. Rebind neighbors or species through `with_graph` to rebuild dependency ranges and recount E0.

Rolling defaults to device-resident early messages and projection checkpoints, with page geometry cached only within the current evaluation. Explicit `state_storage="host"` selects host checkpoints. Prefix defaults to host storage. `tile_atoms` bounds core atoms per page; `max_tile_atoms` bounds all atoms including its dependency halo. Defaults scale with architecture, depth and total device memory. These are node limits. Actual bytes also depend on neighbor density, model state, output and communication fields. They do not probe free VRAM or retry an OOM automatically.

```python
speed = prepare_inference(path, graph, positions, execution_profile="speed")
prefix = prepare_inference(path, graph, positions, execution_profile="capacity",
    multilayer_schedule="prefix", state_storage="host")
```

Explicit arguments are per plan and override environment variables. Omitted arguments read `HPX_EXECUTION_PROFILE`, `HPX_CAPACITY_MULTILAYER_SCHEDULE`, `HPX_CAPACITY_STATE_STORAGE`, `HPX_CAPACITY_TILE_ATOMS` and `HPX_CAPACITY_MAX_TILE_ATOMS`. For standalone single-device plans, automatic storage selects device for rolling/two-layer owner pages and host for prefix. The existing `prepare_capacity_inference` retains its complete receptive-field tiling contract. New callers should start with `prepare_inference`.

## CLI

`mff-infer` reads a single-cell NPZ containing `positions, numbers, batch, source, receiver, units, cell`. Candidate edges and lattice shifts follow the [Python graph contract](python.md). The CLI loads FP32 geometry; Python and LAMMPS also accept FP64 geometry.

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

The interface also accepts `capacity_tile_atoms N` and `capacity_max_tile_atoms N`. Omitted options inherit the corresponding HPX environment variables, allowing older executables to select the runtime profile through their environment. Use the same profile, schedule and storage on every MPI rank; page counts may differ. Neighbor rebuilds, empty owner ranks, original-radial short-bond fallback, global stress and ghost force returns retain their interface protocols. See [LAMMPS](lammps.md) and [multiple GPUs](multi_gpu.md) for deployment.

With a matching current native binary, two-layer MPI schedules negotiate checkpoint placement and page bounds from available device memory. Host mode retains actual communication boundary rows while GPU pages recompute interior features. This native budget is separate from standalone single-device default page bounds. See [boundary paging](multi_gpu.md#boundary-paging-for-two-layer-models).
