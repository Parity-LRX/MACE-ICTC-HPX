# MACE-OMat-0: Training, Inference, Weights and LAMMPS

English · [简体中文](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/omat0.md) · [Manual](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/README.md) · [LAMMPS options](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/lammps.md)

This chapter covers the complete **MACE-OMat-0** workflow: inspect a native model, fine-tune its original parameters through HPX half bonds and save them, prepare frozen HPX inference, and deploy through `mff/torch/kk native_periodic`.

For a complete single cell, start frozen inference with [`prepare_inference` / `mff-infer`](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/inference.md) and `model_kind="omat"`. One tile reuses the original OMat fast path. For two-layer models, larger pages retain complete two-hop geometry while updating owners and one-hop neighbors in layer one, then owners in layer two. `mff-omat-infer` also defaults to auto and retains its dedicated radial and inner workspace controls. The model-level `load_omat` / `prepare_omat_inference` interfaces below remain available.

## 1. Two execution paths

| Task | Current public entry point | Parameters and energy |
|---|---|---|
| HPX energy/force fine-tuning | `OMatTrainHP` + `prepare_training_graph` | Canonical parameters, direct half bonds, joint mixed adjoints and FP64 energy |
| Native reference | `foundation_forward_fp64` | Native MACE autograd and FP64 energy reductions |
| Frozen Python inference | `load_omat` + `prepare_omat_inference` | Dedicated HPX half-bonds retaining E0, Agnesi, both density functions and ZBL |
| NPZ graph inference | `mff-omat-infer` | Fixed weights and a supplied dynamic graph; the CLI loads FP32 geometry |
| LAMMPS MD | `mff/torch/kk ... native_periodic model_kind omat` | Complete native `.model`, with FP64 positions/cells |

**Train with `OMatTrainHP` and run frozen inference with `FrozenOMat`.** The training adapter owns original parameters and binds differentiable transformed values on every forward for HPX force-loss double backward. Frozen tables, projections and first-force adjoints remain inference-only.

The ordinary `mff-train --resume-checkpoint` expects an ICTC dictionary checkpoint, not a native OMat `.model`. This chapter uses the public Python training API; MH-1's `FoundationTrainHP` does not implement the OMat density architecture.

## 2. Supported models and environment

Use the [installation guide](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/installation.md), including caches and `.[hp,train,conversion]`. The frozen OMat adapter covers:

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
mace_batch = torch_geometric.batch.Batch.from_data_list([data]).to_dict()
```

`node_attrs` columns follow the complete checkpoint element table. Keep those indices even when a structure uses only a subset. `edge_index` contains reciprocal directed neighbors; `shifts` are Cartesian translations and `unit_shifts` are integer lattice translations. Training uses FP32 features and matching FP32 geometry.

Construct one `AtomicData` per structure for minibatches and combine them with `Batch.from_data_list`. Keep element/head conventions and `batch/ptr` consistent, normalizing energy by each structure's atom count.

## 4. HPX energy/force fine-tuning

The adapter constructs the ICTC core and validates its parameter permutation/scales in memory, then binds the original canonical parameters into HPX autograd. It needs no private runtime, preconverted model or external parameter-map file. Basis conversion, mapping probes and initial JIT are preparation work.

```python
from dataclasses import asdict
from torch.utils.data import DataLoader
from mace_ictc.hp import OMatTrainHP, OMatTrainingConfig

energy_buffers = {name: value.detach().double().clone() for name, value in {
    'atomic_energies': native.atomic_energies_fn.atomic_energies,
    'scale': native.scale_shift.scale, 'shift': native.scale_shift.shift}.items()}
training_model = OMatTrainHP(native, config=OMatTrainingConfig()).cuda().float().train()
print(training_model.check_training())
native = training_model.native
native.atomic_energies_fn.atomic_energies = energy_buffers['atomic_energies'].cuda()
native.scale_shift.scale = energy_buffers['scale'].cuda()
native.scale_shift.shift = energy_buffers['shift'].cuda()
dataset = training_model.prepare_dataset([data])  # Pair each CPU AtomicData record once.
loader = DataLoader(dataset, batch_size=1, collate_fn=dataset.collate_fn)
mace_batch = next(iter(loader))  # CPU geometry/labels plus preprocessed half bonds.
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

`training=True` retains force-loss mixed derivatives; keep forces attached. Periodic displacements are subtracted in FP64 before conversion to FP32 features. Node, message, radial and density operations use FP32. Energy readouts and layer/atom/graph reductions use FP64; ZBL half-bond values are promoted before endpoint sums. Execution remains dynamic with inference mode, autocast, TF32 and BF16 compensation disabled.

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

`prepare_dataset` defaults to `topology_schedule='preprocessed'`. It snapshots fixed structures and labels on the CPU, validates reciprocal neighbors once per structure, and retains half bonds. Collation combines these snapshots without assembling or uploading complete directed edges and without repeating the GPU-to-CPU pairing and sorting on every microbatch. Device CSR and species rows are still built for the current microbatch.

```python
dataset = training_model.prepare_dataset(atomic_data_records)  # CPU AtomicData objects or dictionaries.
loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0,
                    collate_fn=dataset.collate_fn)
prepared = None
for mace_batch in loader:
    prepared = (training_model.prepare_training_graph(mace_batch) if prepared is None
                else prepared.with_graph(mace_batch))
    prediction = prepared(training=True, compute_force=True)
    target_energy = mace_batch['energy'].to(prediction['energy'])
    target_forces = mace_batch['forces'].to(prediction['forces'])
    # Form the loss using the existing training recipe, then prepared.backward_loss(loss).
```

Use `torch.utils.data.DataLoader` to preserve this `collate_fn`. The batch's `omat_topology` is consumed automatically by `prepare_training_graph`, `with_graph` and `training_model(mace_batch)`; no per-batch `topology=` argument is needed. Geometry and labels remain on the CPU until the plan and loss code transfer their respective tensors. Do not call `.to('cuda')` on the entire batch dictionary. Energies, forces, stresses and weights follow MACE's batching conventions, with no E0 subtraction from total energies. `prepared.diagnostics()['topology_route']` reports the actual route.

To retain the preceding complete-directed-graph route:

```python
training_model.configure_training(topology_schedule='directed')
dataset = training_model.prepare_dataset(atomic_data_records)
loader = DataLoader(dataset, batch_size=16, collate_fn=dataset.collate_fn)
```

`OMatTrainingDataset` and the top-level `collate_omat_training` are also exported by `mace_ictc.hp`. The dataset keeps independent CPU snapshots: modifying source data or tensors returned by indexing does not alter its stored samples. Rebuild the dataset and loader after changing structures, neighbors, periodic images, species, atom order, cutoff or labels. The cache uses host memory; `num_workers=0` avoids worker-copy overhead. Existing workers do not automatically receive a dataset rebuilt in the parent process.

Existing custom raw directed batches remain supported and report `directed`. Switch their data preparation to the default dataset entry above to remove the directed-edge collation and transfer cost. Manual `OMatTrainingTopology.from_mace` and explicit `topology=` remain available; conflicting explicit and embedded snapshots are rejected. Radial values and gates still use current coordinates and current weights on every forward.

The command-line training example is [`examples/omat_training.py`](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/omat_training.py):

```sh
python examples/omat_training.py --checkpoint /models/mace-omat-0-medium.model \
    --data /data/train.extxyz --output /models/omat-training.pt --batch-size 16
```

It defaults to preprocessed half bonds; `--topology-schedule directed` restores the preceding input route. It demonstrates complete energy/force loss updates and training-state saving, reading `REF_energy` and `REF_forces` from extxyz, with CLI overrides for both keys. Production scripts retain their own E0, splits, microbatch accumulation, optimizer and learning-rate recipe.

### Default schedules and overrides

| `OMatTrainingConfig` | Default | Purpose |
|---|---|---|
| `topology_schedule` | `preprocessed` | `prepare_dataset` validates half bonds once per structure; `directed` retains complete reciprocal input edges |
| `training_execution` | `auto` | Current training fusions and schedules; `legacy` restores the preceding node, species-reduction and radial-cache implementation |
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

Every layer defaults to projected radial/density compression, occupied-cell storage, bounded projection and the fixed-basis cache. Learned coefficients are rebuilt each forward.

Automatic training uses a contiguous component layout for compatible two-layer networks and fuses the first and mixed pullbacks of density scaling. The first layer can compose live linear maps on occupied, ordered species-pair/interval rows within a 64 MiB table bound; other cases retain the generic messages. Devices with supported native FP64 matrix instructions can write the FP64 projection directly to FP32 output and retain FP64 parameter-gradient accumulation. Other devices and smaller scratch budgets use the preceding bounded FP64 projection. Original radial functions, quintic interpolation, the full element bank and canonical parameters are retained.

Fixed-basis data can be reused across training graphs. When all fixed Agnesi means and radial knots, including address metadata, fit within `radial_basis_cache_bytes`, direct indexing covers arbitrary combinations from the checkpoint's complete element vocabulary. Smaller budgets retain the occupied-knot LRU cache. Learnable radial parameters and changed basis state invalidate the affected cache. Radial-network, channel and SC weights remain live at each step. Set `training_execution='legacy'` to restore the preceding training implementation without changing inference or paging options.

Reprepare the graph after switching to direct half-bond messages:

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

With `training_execution='auto'`, the bounded projection can use a specialized FP64 kernel if the matrix shape and chunk budget allow it and the CUDA driver reports a positive FP32-to-FP64 throughput ratio of 4 or lower. If the ratio is higher or unavailable, HPX uses the paged FP64 implementation. Both paths retain FP64 accumulation.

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

The `reciprocal_shift_atol_A=1e-6` check compares Cartesian shifts against integer images/cells within rounding tolerance; it does not filter structures. A native reference needs complete directed edges: construct `directed_reference = torch_geometric.batch.Batch.from_data_list([data]).to('cuda').to_dict()` separately, then call `foundation_forward_fp64(native, directed_reference, training=True, compute_force=True)`.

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
for module_name, field in [('atomic_energies_fn', 'atomic_energies'),
                           ('scale_shift', 'scale'), ('scale_shift', 'shift')]:
    setattr(getattr(restored, module_name), field,
            saved['native_state_dict'][f'{module_name}.{field}'].to(device='cuda'))
restored.load_state_dict(saved['native_state_dict'], strict=True)
assert list(restored.heads) == [saved['head']]
assert restored.atomic_numbers.tolist() == saved['atomic_numbers']
selected = set(saved['trainable_names'])
for name, parameter in restored.named_parameters():
    parameter.requires_grad_(name in selected)
restored_parameters = [p for p in restored.parameters() if p.requires_grad]
optimizer_type = {'torch.optim.Adam': torch.optim.Adam, 'torch.optim.AdamW': torch.optim.AdamW}[
    saved.get('optimizer_class', 'torch.optim.AdamW')]
restored_optimizer = optimizer_type(restored_parameters, **saved.get('optimizer_kwargs', {'lr': 1e-5}))
restored_optimizer.load_state_dict(saved['optimizer_state_dict'])
restored_prepared = restored_training.prepare_training_graph(mace_batch)
```

Resume HPX with `restored_prepared`; the parameter map is reconstructed from the base architecture. Rebuild the dataset and loader using the saved `topology_schedule`, particularly when restoring a `directed` configuration after a preprocessed example. Save scheduler, EMA, sampling and gradient-accumulation state when used. Keep the base `.model` with recovery files; the recovery dictionary is not a LAMMPS potential.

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
| `node_page` | `None` | 32,768 rows for eligible complete-local plans; 8,192 for owner pages and original schedules; explicit positive integers override |
| `bounded_workspace` | `True` | Bound frozen force message/node intermediates |
| `moment_edge_schedule` | `indexed` | Incident half-bond indices or full scans per node page |

Auto considers expanded gate tables, then narrow radial-hidden tables, then original networks. Explicit `table/hidden` override automatic selection, not total-process memory. The budget covers coefficients, not all allocations. Agnesi pairs share tables only under exact FP64 fitted-mean equality; other element weights and ZBL remain distinct.

The first message accepts arbitrary combinations from the checkpoint's element vocabulary. One to three active species retain their specialized path. Larger combinations select bounded sender windows or the original message using actual receiver rows, half bonds, channel widths and gate caching, without a species-count threshold. Agnesi retains its dependence on both endpoint species, and receiver selection stays before the learned density normalization. Temporary pages borrow the original moment or gate allocation instead of expanding into graph-wide workspace as species counts grow. Set `HPX_OMAT_FIRST_WINDOWS=0` to restore the original first-layer schedule; `HPX_OMAT_FIRST_WORKSPACE_BYTES` can reduce the new workspace. `HPX_OMAT_FIRST_BOND_PAGES=1` explicitly requests half-bond pages that reuse gate storage and is disabled by default. The `first_message` diagnostic reports `window`, `legacy`, `moments` or `bond_pages`; `first_moment_window` and `first_bond_page` provide their workspace and budget.

```python
plan = prepare_omat_inference(
    frozen, graph, mode='auto', lower=0.05,
    radial_cache_bytes=1024 << 20, node_page=8192,
    bounded_workspace=True, moment_edge_schedule='indexed',
)
```

`diagnostics()` reports route, coefficient bytes, retained elements, workspaces and arithmetic. `mode='live'` selects original radial evaluation. Short-bond fallback retains structures and physical cutoff.

Eligible complete-local plans enable frozen node, first-projection, second-message, interlayer-bridge and readout fusion by default. `auto` and `speed` share these kernels. Narrow-table and original-radial paths can also use frozen node fusion. Within the existing temporary-byte allowance, multi-element windows group a preferred eight sender species and reduce receiver rows accordingly. Set `HPX_OMAT_FIRST_SENDER_SPAN=0` to restore the original window shape. Real ownership pages, halos and communications keep their original node pages, budgets and execution order.

Complete-local C128 plans using projected radial tables fold receiver-species maps into first-layer windows when one window covers every sender species and degree-wise nodes and terminal fusion are available. On NVIDIA GPUs with compute capability 8.0 or later, compatible seeded terminal fusion with retained forward fields also visits receivers in stable species order, writing outputs at their original node indices. The folded constants and row indices count against both the original first-window and terminal-residency budgets. `HPX_OMAT_WINDOW_FOLD=0` and `HPX_OMAT_RECEIVER_ORDER=0` disable these independently; restoring the original sender span alone does not necessarily disable either. Larger combinations outside these conditions retain bounded windows, narrow tables or direct radial evaluation. The `window_fold` and `receiver_order` diagnostics report installed behavior, and `first_moment_window` describes the currently installed window. A temporary short-bond fallback does not rewrite this plan information.

Set `HPX_PRETRAINED_FUSION=0` to disable automatic fusion defaults while retaining explicit low-level settings. `HPX_OMAT_NODE_PAGE` affects only complete-local default rows; an explicit Python `node_page` takes precedence. Rebind after neighbor or element changes. Automatically selected complete-local rows do not carry over to later owner pages. Preparation snapshots settings per plan, without changing the process environment or training paths. The unified Python entry point reports installed node operators and the bridge in `diagnostics()['frozen_fusion']`.

Requesting stress, `owned_mask` or `feature_exchange` on a prepared plan restores its original schedule. Rebinding a qualified complete-local graph with `with_graph` allows automatic fusion again.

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

Build the [dedicated interface](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/installation.md); no `.pt2` export is required. Save the following as `in.omat0`, using a `system.data` whose type order is O, Mg:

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

For multiple GPUs, use one rank per GPU and default `mpi_mode layer`; see [binding](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/multi_gpu.md). Native outputs include FP64 energy with E0/ZBL, forces, atomic energy and global virial. LAMMPS pressure is in bar. Per-atom `stress/atom` is unsupported. Two ranks sharing one GPU test functionality rather than multi-GPU scaling.

See [examples](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/README.en.md) and [the interface chapter](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/lammps.md) for NVE/NVT/NPT, neighbors and binary restart. Continue with the same `.model`/pair settings and original velocities.

## 11. Validation and troubleshooting

Compare identical weights, coordinates, cells, head, species, cutoff, E0 and ZBL before increasing size or steps. Training additionally checks force-loss gradients. Check parameters/optimizer/outputs after recovery and complete-model values after deployment.

- Training a frozen model: use `OMatTrainHP` instead of unfreezing `FrozenOMat`.
- Wrong head/one-hot columns: inspect the actual head and complete element library.
- Constant energy offsets: inspect E0, scale/shift and duplicate baselines.
- CLI/API pointwise differences: match geometry dtypes.
- High memory: inspect diagnostics and budgets; coefficient limits are not process limits.
- Incorrect values after updates: refresh graphs or frozen plans.
- ScriptFunction serialization: copy/package the native model with the compatibility-field treatment above.

HPX training, topology batching, recovery, complete model saving and updated-weight frozen inference/LAMMPS workflows are validated on the 4090; see [validation](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/validation.md) for criteria and coverage. The earlier inference `live` rounding observation remains separate. Demonstration losses are not material-accuracy or convergence results and do not replace stability checks on real systems.
