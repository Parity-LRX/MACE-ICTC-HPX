# MACE-OMat-0: Training, Inference, Weights and LAMMPS

English · [简体中文](../omat0.md) · [Manual](README.md) · [LAMMPS options](lammps.md)

This chapter covers the complete **MACE-OMat-0** workflow: inspect a native model, fine-tune its original parameters with HPX half bonds and live radial tables, save the updated weights, prepare frozen HPX inference, and deploy through `mff/torch/kk native_periodic`.

For a complete single cell, start frozen inference with [`prepare_inference` / `mff-infer`](inference.md) and `model_kind="omat"`. One tile reuses the original OMat fast path. For two-layer models, larger pages retain complete two-hop geometry while updating owners and one-hop neighbors in layer one, then owners in layer two. `mff-omat-infer` also defaults to auto and retains its dedicated radial and inner workspace controls. The model-level `load_omat` / `prepare_omat_inference` interfaces below remain available.

## 1. Execution paths

| Task | Current public entry point | Parameters and energy |
|---|---|---|
| HPX energy/force fine-tuning | `OMatTrainHP` + `prepare_training_graph` | Canonical parameters, live radial compression, half bonds, joint mixed adjoints and FP64 energy |
| Native reference | `foundation_forward_fp64` | Native MACE autograd and FP64 energy reductions |
| Frozen Python inference | `load_omat` + `prepare_omat_inference` | Dedicated HPX half-bonds retaining E0, Agnesi, both density functions and ZBL |
| NPZ graph inference | `mff-omat-infer` | Fixed weights and a supplied dynamic graph; the CLI loads FP32 geometry |
| LAMMPS MD | `mff/torch/kk ... native_periodic model_kind omat` | Complete native `.model`, with FP64 positions/cells |

**Train with `OMatTrainHP` and run frozen inference with `FrozenOMat`.** The training adapter owns original parameters and binds differentiable transformed values on every forward for HPX force-loss double backward. Frozen tables, projections and first-force adjoints remain inference-only.

The ordinary `mff-train --resume-checkpoint` expects an ICTC dictionary checkpoint, not a native OMat `.model`. This chapter uses the public Python training API; MH-1's `FoundationTrainHP` does not implement the OMat density architecture.

## 2. Supported models and environment

Use the [installation guide](installation.md), including caches and `.[hp,train,conversion]`. The frozen OMat adapter covers:

- Single-head, two-density-interaction `ScaleShiftMACE`.
- `RealAgnosticDensityInteractionBlock` followed by `RealAgnosticDensityResidualInteractionBlock`.
- Original Agnesi transform, Bessel basis, input cutoff and ZBL.
- The complete element bank and both learned density normalizations.

Explicit-radial training currently requires channels divisible by 32, complete 32/64-channel tiles and edge lmax 1–3. `check_training()` reports actual support. Other ordinary-model HPX schedules have their own coverage.

Inspect actual architecture rather than relying on the filename:

```python
import torch
from mace_ictc.interfaces.foundation_hp import load_foundation_checkpoint
from mace_ictc.interfaces.foundation_energy import foundation_forward_fp64
from mace_ictc.models.fp32_policy import strict_fp32

strict_fp32()
torch.set_default_dtype(torch.float32)
native = load_foundation_checkpoint('/models/mace-omat-0-medium.model')
print(type(native).__name__)
print([type(layer).__name__ for layer in native.interactions])
print(list(native.heads))
print(native.atomic_numbers.tolist())
print(float(native.r_max))
assert len(native.heads) == 1
head = native.heads[0]
```

Read OMat's actual single head; MH-1's `omat_pbe` is not a universal head name. Custom architectures need separate adapter qualification.

## 3. Full-element MACE training batches

The example structure contains `REF_energy` in eV and `REF_forces` in eV/Å. Positions and cells are in Å.

```python
from ase.io import read
from mace.data import AtomicData, config_from_atoms
from mace.tools import AtomicNumberTable, torch_geometric

atoms = read('/data/structure.extxyz')
table = AtomicNumberTable(native.atomic_numbers.tolist())
assert set(atoms.numbers).issubset(set(native.atomic_numbers.tolist()))
configuration = config_from_atoms(atoms, head_name=head)
data = AtomicData.from_config(
    configuration, z_table=table, cutoff=float(native.r_max), heads=list(native.heads),
)
mace_batch = torch_geometric.batch.Batch.from_data_list([data]).to('cuda').to_dict()
```

`node_attrs` columns follow the complete checkpoint element table. Keep those indices even when a structure uses only a subset. `edge_index` contains reciprocal directed neighbors; `shifts` are Cartesian translations and `unit_shifts` are integer lattice translations. Training uses FP32 features and matching FP32 geometry.

Construct one `AtomicData` per structure for minibatches and combine them with `Batch.from_data_list`. Keep element/head conventions and `batch/ptr` consistent, normalizing energy by each structure's atom count.

## 4. HPX energy/force fine-tuning

The adapter constructs the ICTC core and validates its parameter permutation/scales in memory, then binds the original canonical parameters into HPX autograd. It needs no private runtime, preconverted model or external parameter-map file. Basis conversion, mapping probes and initial JIT are preparation work.

```python
from dataclasses import asdict
from mace_ictc.hp import OMatTrainHP, OMatTrainingConfig

training_model = OMatTrainHP(native, config=OMatTrainingConfig()).cuda().float().train()
print(training_model.check_training())
native = training_model.native
prepared = training_model.prepare_training_graph(mace_batch)
trainable_names = [name for name, p in native.named_parameters() if p.requires_grad]
parameters = [p for p in native.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(parameters, lr=1e-5, foreach=False, fused=False)
target_energy = torch.tensor([atoms.info['REF_energy']], dtype=torch.float64, device='cuda')
target_forces = torch.as_tensor(atoms.arrays['REF_forces'], dtype=torch.float32, device='cuda')
for step in range(2):
    optimizer.zero_grad(set_to_none=True)
    prediction = prepared(training=True, compute_force=True)
    assert prediction['energy'].dtype == torch.float64
    loss_e = ((prediction['energy'] - target_energy) / len(atoms)).square().mean()
    loss_f = (prediction['forces'] - target_forces).square().mean()
    loss = loss_e + 10.0 * loss_f
    prepared.backward_loss(loss)
    gradients = [p.grad for p in parameters if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    optimizer.step()
```

`training=True` retains force-loss mixed derivatives; keep forces attached. Periodic displacements are subtracted in FP64 before conversion to FP32 features. Stored neural parameters, node features and message contractions are FP32. The default live radial/density path constructs differentiable coefficients in FP64 from the current weights on every forward, then stores the projected coefficients in FP32 for the message kernels. Energy readouts and layer/atom/graph reductions use FP64, including E0 and ZBL. A bond below the configured `min_bond_A` sends the complete call through the original direct radial formulas. Execution remains dynamic with inference mode, autocast, TF32 and BF16 compensation disabled.

The optimizer updates only `training_model.native` canonical parameters. Total-energy targets include checkpoint E0, scale/shift and ZBL; do not add E0 twice. Freeze selected canonical parameters as needed and retain the actual `trainable_names`. Two steps, the learning rate and loss weights demonstrate the interface; production training needs splits, appropriate batches and independent accuracy evaluation.

### Adding a stress loss

Both `OMatTrainHP` and its prepared plans accept `compute_stress=True`. The additional FP64 `stress[B,3,3]` is the symmetric strain-energy derivative divided by volume, in eV/Å³. Stress reuses the direct half-bond adjoint, includes ZBL, and propagates the loss through differentiable tiled FP64 reductions to canonical parameters. Each edge tile stores six partial sums.

```python
target_stress = torch.as_tensor(atoms.info['REF_stress'],
    device='cuda', dtype=torch.float64).reshape(1, 3, 3)
optimizer.zero_grad(set_to_none=True)
prediction = prepared(training=True, compute_force=True, compute_stress=True)
loss_e = ((prediction['energy'] - target_energy) / len(atoms)).square().mean()
loss_f = (prediction['forces'] - target_forces).square().mean()
loss_s = (prediction['stress'] - target_stress).square().mean()
prepared.backward_loss(loss_e + 10.0 * loss_f + loss_s)
optimizer.step()
```

Stress is off by default. `compute_force=False, compute_stress=True` evaluates the required bond derivatives without assembling atomic forces. Labels have shape `[B,3,3]`, and each graph needs a finite, nonsingular cell. With fixed topology, pass `prepared(positions=new_positions, cell=new_cells, ...)`. Rebuild the plan after neighbor changes. Frozen inference uses the same tiled reduction with `stress=True`. Prepare frozen inference and training plans separately.

### Dataset topology preparation

For a fixed dataset, validate each structure's reciprocal neighbors during CPU data preparation and retain host half-bond snapshots containing no weights or coordinates. Training still builds the current batch's device CSR, without repeating full directed-edge CPU pairing on every step.

```python
from mace_ictc.hp import OMatTrainingTopology

topology = OMatTrainingTopology.from_mace(mace_batch, native.atomic_numbers)
prepared = training_model.prepare_training_graph(mace_batch, topology=topology)
```

Store individual `AtomicData` records with their topology snapshots and combine them in collation. This collator keeps CPU data; `prepare_training_graph` performs device transfers.

```python
def collate_omat(records):
    data_list, topologies = zip(*records)
    batch = torch_geometric.batch.Batch.from_data_list(list(data_list)).to_dict()
    topology = OMatTrainingTopology.batch(topologies)
    return batch, topology
```

Build single-structure snapshots with `OMatTrainingTopology.from_mace(atomic_data.to_dict(), atomic_numbers_cpu)`. Rebuild when neighbors, atom order or species change. The explicit `topology=` snapshot is authoritative, so the batch's directed edges are not paired again. Radial values and gates still use current coordinates and current weights on every forward.

### Default schedules and overrides

| `OMatTrainingConfig` | Default | Purpose |
|---|---|---|
| `edge_chunk_size` | `65536` | Half bonds per edge page; no atom-count switch |
| `cache_gates` | `True` | Gates retained only in the current autograd graph |
| `joint_mixed` | `True` | Joint mixed adjoint when applicable; complete adjoints for other derivatives |
| `species_linear_schedule` | `batched` | Bounded species GEMM packing, with grouped fallback for imbalance |
| `adjoint_tile` | `None` | 64 for divisible channels, otherwise 32; explicit 32/64 accepted |
| `tabulate_radial` | `True` | Live quintic radial/density compression; `False` restores direct evaluation |
| `min_bond_A` | `0.05` | Interpolation lower bound (r_min), in Å |
| `intervals` | `384` | Uniform radial intervals below the checkpoint cutoff |
| `radial_table_layout` | `occupied` | Build coefficients for occupied pair/interval cells, or all cells with `full` |
| `radial_linear_schedule` | `split` | Propagate FP64 knot jets with separate or `stacked` linear calls |
| `radial_pair_sharing` | `True` | Share exactly equal fixed Agnesi means in FP64; keep distinct pairs for learnable radii |
| `radial_basis_cache_bytes` | `64<<20` | Retained fixed basis value/first/second derivative budget, including indices; `0` disables it |
| `radial_message_schedule` | `projected` | With `tabulate_radial` enabled, select projected-coefficient messages or `hidden` polynomial messages |
| `radial_projection_schedule` | `bounded` | Only for `projected`: paged FP64 coefficient projection and analytic pullback; `full` retains the full FP64 projection control |
| `radial_projection_chunk_bytes` | `256<<20` | Paged wide FP64 scratch budget for `projected` only, excluding output coefficients and narrow hidden state |

Every layer defaults to projected radial/density compression, occupied-cell storage, bounded projection and the fixed-basis cache. Learned coefficients are rebuilt each forward. Reprepare the graph after switching to direct half-bond messages:

```python
training_model.configure_training(
    tabulate_radial=False,
    cache_gates=False, joint_mixed=False, species_linear_schedule='grouped',
    edge_chunk_size=65536,
)
prepared = training_model.prepare_training_graph(mace_batch)
```

`prepared.with_graph(new_batch)` shares operator plans and rebuilds topology/species grouping for another valid MACE batch. With valid neighbors, evaluate changed coordinates/cells using `prepared(new_positions, new_cells, training=True)`. Reprepare after moving/retyping or reconfiguring the model.

The default live compression uses the current original Agnesi/Bessel module and both original density networks. Fixed FP64 basis values and first/second derivatives can be cached within the byte budget and reused through `with_graph`. A trainable basis keeps its current computation graph. Every forward rebuilds C2 quintic Hermite coefficients from the current MLP and density parameters and uses the current canonical final projection weight. Local polynomial coordinates are formed in FP64 from the native FP32 bond radius, then cast to FP32. All learned-parameter coefficient gradients reach the canonical radial/density parameters. The occupied layout resolves interval occupancy on every forward, including calls with changed coordinates.

`radial_message_schedule='projected'` is the default compressed-message schedule: coefficients are projected with the final weight in FP64, then cast to an FP32 bank for the shared HPX polynomial messages and mixed adjoints. Its `radial_projection_schedule='bounded'` retains FP64 construction and pullbacks. It projects one page at a time directly into the FP32 coefficient bank, avoiding a complete wide FP64 output. Backward contracts the projection in FP64 before gathering contributions from the six polynomial degrees to their knots. The final weight gradient is cast to its original dtype after all FP64 page reductions.

`radial_message_schedule='hidden'` retains narrow FP64 hidden-polynomial coefficients `[cells,6,H]`. It evaluates them per half bond with FP64 Horner, casts the resulting hidden values to FP32 `[E,H]`, then passes them and the current canonical FP32 final projection weight to the existing paired `Message`. This route builds no wide projected-coefficient bank; ordinary and mixed coefficient gradients remain FP64. `radial_projection_schedule` and `radial_projection_chunk_bytes` apply only to `projected`. Both message schedules rebuild live coefficients on every forward, without retaining learned activations or coefficients across optimizer steps.

The fixed basis cache detects parameter, buffer, atomic-number, device, dtype and grid-setting changes. Trainable parameters and differentiable buffers bypass this cache.

```python
prepared = training_model.prepare_training_graph(
    mace_batch, tabulate_radial=True, min_bond_A=0.5,
    intervals=384, radial_table_layout='occupied',
    radial_message_schedule='projected',  # Or explicitly select 'hidden'.
)
```

These per-graph options also exist in `OMatTrainingConfig` and survive `prepared.with_graph(new_batch)`. The default is `tabulate_radial=True`; explicitly set `tabulate_radial=False` in the config or graph preparation call to restore direct evaluation. A bond shorter than `min_bond_A` sends the complete call through the original direct radial path. There is no runtime error-comparison gate. `cache_gates` and edge paging control paired messages in the direct and hidden routes; projected messages consume the current-forward projected-coefficient bank. Interpolation remains approximate, and the two compressed schedules round at different points. Choose intervals and the lower bound for the intended data and verify energy, force and canonical force-loss gradients against the original model.

OMat's Agnesi transform depends on species only through the mean covalent radius. When those radii are fixed, exactly equal FP64 means share graph/knot metadata; there is no rounding or tolerance grouping. Learned coefficients are still rebuilt every forward. Native/execution parameter registration and gradient flags disable mean aliasing for learnable radii, whose individual canonical derivatives differ. Fixed-buffer version changes rebuild the layout. Set `radial_pair_sharing=False` in the config or graph preparation call for an ordered-pair control. ZBL, node features and canonical element weights retain their original species indices.

The `reciprocal_shift_atol_A=1e-6` check compares Cartesian shifts against integer images/cells within rounding tolerance; it does not filter structures. Use `foundation_forward_fp64(native, dict(mace_batch), training=True, compute_force=True)` for a native reference.

## 5. Save and resume training state

Retain architecture source, all parameters, trainability, optimizer and progress:

```python
torch.save({
    'base_checkpoint': '/models/mace-omat-0-medium.model',
    'training_config': asdict(training_model.training_config),
    'head': head, 'step': step + 1,
    'atomic_numbers': native.atomic_numbers.tolist(),
    'trainable_names': trainable_names,
    'native_state_dict': {k: v.detach().cpu() for k, v in native.state_dict().items()},
    'optimizer_state_dict': optimizer.state_dict(),
}, '/models/omat0-training-state.pth')
```

```python
saved = torch.load('/models/omat0-training-state.pth', map_location='cpu', weights_only=False)
restored_training = OMatTrainHP(
    saved['base_checkpoint'], config=OMatTrainingConfig(**saved['training_config']),
).cuda().float().train()
restored = restored_training.native
restored.load_state_dict(saved['native_state_dict'], strict=True)
assert list(restored.heads) == [saved['head']]
assert restored.atomic_numbers.tolist() == saved['atomic_numbers']
selected = set(saved['trainable_names'])
for name, parameter in restored.named_parameters():
    parameter.requires_grad_(name in selected)
restored_parameters = [p for p in restored.parameters() if p.requires_grad]
restored_optimizer = torch.optim.AdamW(restored_parameters, lr=1e-5)
restored_optimizer.load_state_dict(saved['optimizer_state_dict'])
restored_prepared = restored_training.prepare_training_graph(mace_batch)
```

Resume HPX with `restored_prepared`; the parameter map is reconstructed from the base architecture. Save scheduler, EMA, sampling and gradient-accumulation state when used. Keep the base `.model` with recovery files; the recovery dictionary is not a LAMMPS potential.

## 6. Save complete native deployment weights

Save the native density model, retaining Agnesi, both density functions, ZBL, E0, elements and readouts. `FrozenOMat.core` alone omits auxiliary operations required to reproduce the model.

```python
import copy

deployment = copy.deepcopy(native).cpu().eval()
for module in deployment.modules():
    if module.__class__.__name__ == 'SphericalHarmonics':
        module.__dict__.pop('sph_func', None)
torch.save(deployment, '/models/omat0-finetuned.model')
reloaded = load_foundation_checkpoint('/models/omat0-finetuned.model')
assert reloaded.atomic_numbers.tolist() == native.atomic_numbers.tolist()
assert list(reloaded.heads) == list(native.heads)
```

`sph_func` is a reconstructible field added for old e3nn compatibility; the loader restores it. Original parameters and physical modules remain. Scoped energy hooks are absent from the saved model. Compare matched-state energy/forces before LAMMPS `run 0`.

## 7. Frozen HPX Python inference

Prepare from the complete `.model`. ASE supplies reciprocal neighbors and integer lattice shifts:

```python
import numpy as np
from ase.neighborlist import neighbor_list
from mace_ictc.hp import PeriodicGraph, load_omat, prepare_omat_inference

source, receiver, units = neighbor_list('ijS', atoms, float(reloaded.r_max), self_interaction=False)
graph = PeriodicGraph.from_directed(
    atoms.numbers, np.zeros(len(atoms), dtype=np.int64), source, receiver, units, device='cuda',
)
positions = torch.tensor(atoms.positions, dtype=torch.float64, device='cuda')
cells = torch.tensor(atoms.cell.array[None], dtype=torch.float64, device='cuda')
frozen = load_omat(reloaded, device='cuda')
plan = prepare_omat_inference(frozen, graph, mode='auto', lower=0.05)
prediction = plan(positions, cells, stress=True)
assert prediction['energy'].dtype == torch.float64
print(plan.diagnostics())
```

Outputs are `energy[B]`, `interaction_energy[B]`, `atomic_energy[N]` and `forces[N,3]`, plus requested `stress[B,3,3]`. Total energy includes E0. Stress is the symmetric strain-energy derivative divided by volume, in eV/Å³. These first coordinate derivatives are for inference, not force-loss training.

Positions/cells may be matching CUDA FP32 or FP64. FP64 coordinates are subtracted before narrowing to FP32 features. Use `plan = plan.with_graph(new_graph)` after topology/species/batch changes. Current positions/cells can reuse valid candidates; weight updates require reloading/repreparing the frozen model.

## 8. Inference schedules and memory settings

| Python option | Default | Purpose |
|---|---|---|
| `mode` | `auto` | Select `table`, `hidden` or `live` under a coefficient budget |
| `radial_cache_bytes` | `None` | 1 GiB with bounded workspaces, 512 MiB for the previous unbounded route; selection is also capped at 1/8 of device memory |
| `lower` | `0.05` Å | Lower fit bound; shorter bonds use original radial evaluation |
| `intervals` | `256` | Radial intervals |
| `degree` | `7` | Radial polynomial degree |
| `page_edges` | `None` | Chosen from message widths/device budget, without a fixed atom-count switch |
| `node_page` | `8192` | Node-stage page size |
| `bounded_workspace` | `True` | Bound frozen force message/node intermediates |
| `moment_edge_schedule` | `indexed` | Incident half-bond indices or full scans per node page |

Auto considers expanded gate tables, then narrow radial-hidden tables, then original networks. Explicit `table/hidden` override automatic selection, not total-process memory. The budget covers coefficients, not all allocations. Agnesi pairs share tables only under exact FP64 fitted-mean equality; other element weights and ZBL remain distinct.

```python
plan = prepare_omat_inference(
    frozen, graph, mode='auto', lower=0.05,
    radial_cache_bytes=1024 << 20, node_page=8192,
    bounded_workspace=True, moment_edge_schedule='indexed',
)
```

`diagnostics()` reports route, coefficient bytes, retained elements, workspaces and arithmetic. `mode='live'` selects original radial evaluation. Short-bond fallback retains structures and physical cutoff.

## 9. NPZ inference CLI

```python
np.savez('/data/omat0-graph.npz', positions=atoms.positions, numbers=atoms.numbers,
    batch=np.zeros(len(atoms), dtype=np.int64), source=source, receiver=receiver,
    units=units, cell=atoms.cell.array[None])
```

```bash
mff-omat-infer /models/omat0-finetuned.model /data/omat0-graph.npz /runs/omat0-prediction.npz \
  --device cuda --hpx-frozen-mode auto --min-bond-distance 0.05 \
  --hpx-node-page 8192 --hpx-bounded-workspace
```

The CLI loads FP32 positions/cells. Match that geometry when comparing Python output. Results include total/interaction/atomic energy, forces and `hpx_diagnostics`. Pass `--stress` to add FP64 `stress[B,3,3]` in eV/Å³. The default is `--no-stress`.

## 10. Single/multiple GPU LAMMPS

Build the [dedicated interface](installation.md); no `.pt2` export is required. Save the following as `in.omat0`, using a `system.data` whose type order is O, Mg:

```lammps
units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data system.data
pair_style mff/torch/kk 6.0 cuda native_periodic model_kind omat &
 radial_lower 0.05 radial_mode auto mpi_mode layer mpi_staging gpu mpi_forward_pack yes
pair_coeff * * /models/omat0-finetuned.model O Mg
neighbor 0.5 bin
neigh_modify every 1 delay 0 check yes
thermo 10
thermo_style custom step atoms pe temp press
thermo_modify format float %.17g flush yes
run 0
velocity all create 300.0 1701 mom yes rot no dist gaussian
fix integrator all nve
timestep 0.0001
run 20
write_restart omat0.restart
```

Replace `6.0` with the model's `r_max` from section 2 and follow the data-file type order. For LiPS with Li/P/S types, use `Li P S`. The `neighbor 0.5` value is extra skin, not the model cutoff. The `0.0001 ps` timestep is 0.1 fs, for a short NVE deployment demonstration. OMat uses `radial_mode`; MH-1's `radial_bank` does not control OMat. Python `node_page` and `radial_cache_bytes` are not current pair-style keys.

```bash
export CUDA_VISIBLE_DEVICES=0
bash "$HPX_ROOT/examples/lammps/run_rank.sh" "$HPX_LMP" -in in.omat0
```

For multiple GPUs, use one rank per GPU and default `mpi_mode layer`; see [binding](multi_gpu.md). Native outputs include FP64 energy with E0/ZBL, forces, atomic energy and global virial. LAMMPS pressure is in bar. Per-atom `stress/atom` is unsupported. Two ranks sharing one GPU test functionality rather than multi-GPU scaling.

See [examples](../../../examples/lammps/README.en.md) and [the interface chapter](lammps.md) for NVE/NVT/NPT, neighbors and binary restart. Continue with the same `.model`/pair settings and original velocities.

## 11. Validation and troubleshooting

Compare identical weights, coordinates, cells, head, species, cutoff, E0 and ZBL before increasing size or steps. Training additionally checks force-loss gradients. Check parameters/optimizer/outputs after recovery and complete-model values after deployment.

- Training a frozen model: use `OMatTrainHP` instead of unfreezing `FrozenOMat`.
- Wrong head/one-hot columns: inspect the actual head and complete element library.
- Constant energy offsets: inspect E0, scale/shift and duplicate baselines.
- CLI/API pointwise differences: match geometry dtypes.
- High memory: inspect diagnostics and budgets; coefficient limits are not process limits.
- Incorrect values after updates: refresh graphs or frozen plans.
- ScriptFunction serialization: copy/package the native model with the compatibility-field treatment above.

HPX training, topology batching, recovery, complete model saving and updated-weight frozen inference/LAMMPS workflows are validated on the 4090; see [validation](validation.md) for criteria and coverage. The earlier inference `live` rounding observation remains separate. Demonstration losses are not material-accuracy or convergence results and do not replace stability checks on real systems.
