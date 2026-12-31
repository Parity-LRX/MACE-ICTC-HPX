# MACE-MH-1: Inference, Fine-Tuning and LAMMPS Deployment

English · [简体中文](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/mh1.md) · [Manual](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/README.md) · [LAMMPS options](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/lammps.md)

This chapter covers the dedicated **MACE-MH-1** workflow in HPX. The foundation adapter retains MH-1's nonlinearities, element embeddings, radial functions, normalization, ZBL and readout heads. Load the original `.model` or a complete fine-tuned native model.

For a complete single cell, start frozen inference with [`prepare_inference` / `mff-infer`](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/inference.md), selecting `model_kind="mh1", head="omat_pbe"`. One tile reuses the original MH-1 fast path. For two-layer models, larger pages retain complete two-hop geometry while updating owners and one-hop neighbors in layer one, then owners in layer two. The dedicated `prepare_mh1_inference` dictionary API below and the training workflow retain their existing contracts.

## 1. Choose an entry point

| Task | Entry point |
|---|---|
| Inspect weights, elements, cutoff and heads | `load_foundation_checkpoint` |
| Dynamic frozen inference in Python | `prepare_mh1_inference` |
| Energy/force fine-tuning in Python | `FoundationTrainHP.prepare_training_graph` |
| Single/multiple GPU MD in LAMMPS | `mff/torch/kk ... native_periodic model_kind mh1` |
| Save/resume training | Native state dict, optimizer, architecture source and head metadata |
| Deploy fine-tuned weights in LAMMPS | Package a complete native `.model`, then compare `run 0` at matching coordinates |

The ordinary ICTC `mff-train --resume-checkpoint` accepts a different checkpoint format. Current MH-1 post-training uses the Python workflow below. `mff-omat-infer` is an OMat entry point.

## 2. Install and inspect a checkpoint

Use the environment and caches from [installation](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/installation.md). Run in an allocated GPU environment with `.[hp,train,conversion]` installed, and obtain MH-1 weights under the provider's terms.

```python
import torch
from mace_ictc.interfaces.foundation_hp import load_foundation_checkpoint
from mace_ictc.models.fp32_policy import strict_fp32

strict_fp32()
torch.set_default_dtype(torch.float32)
native = load_foundation_checkpoint('/models/mh1.model')
print(type(native).__name__)
print(list(native.heads))
print(native.atomic_numbers.tolist())
print(float(native.r_max))
head = 'omat_pbe'
assert head in native.heads
```

Choose an existing head; the adapter default is `omat_pbe`. A head selects readouts and atomic reference energies. Selection does not create a new head. Fine-tuning shared layers can also change predictions from other heads.

## 3. Build a MACE graph with the full element table

The example prepares one periodic structure. The `node_attrs` columns must cover the checkpoint's complete element table, even when the current structure contains only Li/P/S or another subset.

```python
from ase.io import read
from mace.data import AtomicData, config_from_atoms
from mace.tools import AtomicNumberTable, torch_geometric

atoms = read('/data/structure.extxyz')
table = AtomicNumberTable(native.atomic_numbers.tolist())
assert set(atoms.numbers).issubset(set(native.atomic_numbers.tolist()))
configuration = config_from_atoms(atoms, head_name=head)
previous_dtype = torch.get_default_dtype()
try:
    torch.set_default_dtype(torch.float64)
    data = AtomicData.from_config(
        configuration, z_table=table, cutoff=float(native.r_max), heads=list(native.heads),
    )
finally:
    torch.set_default_dtype(previous_dtype)
mace_batch = torch_geometric.batch.Batch.from_data_list([data]).to('cuda').to_dict()
```

The input contains `positions,node_attrs,edge_index,shifts,unit_shifts,batch,ptr`. `shifts` are Cartesian translations; `unit_shifts` are integer lattice translations. Directed endpoints and integer images must pair reciprocally. The frozen example retains FP64 geometry; training preparation converts geometry to match its FP32 model inputs.

Keep the process default dtype at FP32 while executing FP32 feature models. The example temporarily selects FP64 only for graph construction and restores the default immediately, preventing native multi-head readout masks from being allocated in FP64.

The frozen entry point evaluates one complete structure graph. Training accepts a valid MACE batch with consistent `batch/ptr`, selected head and element-column order.

## 4. Dynamic Python inference

```python
from mace_ictc.interfaces.mh1_inference import prepare_mh1_inference

inference = prepare_mh1_inference(
    native, mace_batch, head=head, device='cuda',
    min_bond_A=0.05, radial_bank='auto', intervals=192,
)
energy, forces = inference()
details = inference.energy_and_forces(stress=True)
assert energy.dtype == torch.float64
print(energy.item(), tuple(forces.shape))
```

`energy` already includes the selected head's E0 and retained ZBL terms. Do not add E0 again. Detailed outputs include `energy`, `atomic_energy` and `forces`; requesting strain derivatives adds the unnormalized `virial_derivative`.

Preparation calibrates the native model on CPU before moving the adapter to the selected GPU. The loader leaves `native` on CPU. After fine-tuning, use a CPU model copy or reload the deployment file instead of passing the CUDA training backbone directly.

```python
volume = mace_batch['cell'].reshape(-1, 3, 3)[0].double().det().abs()
stress = details['virial_derivative'] / volume
```

This stress is in eV/Å³. LAMMPS pressure requires the corresponding sign and bar conversion. While the graph and periodic shifts remain valid, supply current positions with `inference(new_positions)`. Prepare a new plan after changes to neighbors, species, cell or weights.

| Inference option | Default | Meaning |
|---|---|---|
| `head` | `omat_pbe` | Existing head |
| `min_bond_A` | `0.05` | Lower radial-fit bound; short bonds are retained |
| `radial_bank` | `auto` | `auto/full/compact` radial cache organization |
| `intervals` | `192` | Positive number of frozen radial intervals |
| `node_page` | `None` | Optional positive limit for node-stage page size |

Frozen inference uses FP32 node matrices, FP64 energy accumulation and ordinary dynamic CUDA launches. The default route uses no CUDA Graphs, TF32 or BF16 compensation. Training uses live-weight plans rather than frozen inference tables.

`radial_bank='auto'` accepts arbitrary combinations from the full element vocabulary and prepares coefficients for occupied directed element pairs. Per-layer edge counts, pairs present in receiver prefixes and available device memory select full projected tables, projection blocks or the original compact edge calculation. Blocks borrow the original gate workspace. Compact coefficients move to the host only when their device allowance is insufficient. `HPX_MH1_PAIR_CACHE_BYTES` explicitly sets the compact-cache limit, initially 512 MiB; without an explicit limit, larger compact banks may remain on the GPU according to available memory. `HPX_MH1_PAIR_BLOCK_BYTES` limits projection blocks, normally to 128 MiB. Compatible complete-local two-layer MH-1 plans may borrow the original gate-and-adjoint scratch allowance to retain fused node execution with larger element-pair banks. The enlarged blocks serve occupied central-species rows and never exceed that original scratch allowance. Explicit block limits, real ownership pages and halos retain their preceding rules. The internal field `inference._plan.radial_storage` of the low-level plan records the route, occupied pair count and host, device and projection-workspace bytes. Prepare a new graph after species or neighbor changes; equal species counts do not justify reusing old topology.

Eligible complete-local device-blocked plans project only the element-pair and radial-interval combinations occupied by the current frame. Indices, compact coefficients and projection results share the original temporary arena. Each sweep rebuilds its workset and reads a small interval prefix back to the host. Dense occupancy or insufficient workspace selects the original full-interval projection. `HPX_MH1_OCCUPIED_CELLS=0` independently disables interval compaction while retaining node fusion and receiver-adjoint optimizations. `radial_storage.occupied_projection_eligible` reports plan eligibility; the actual layout is still selected from live coordinates on each evaluation.

Compatible complete-local MH-1 plans enable frozen node, interlayer projection and readout fusion by default. Python `auto` and `speed` use the same kernels. Complete-local compact radial tables also use frozen node VJPs; real ownership pages, halos and exchanges retain their existing schedules. Training models and training graphs remain separate.

Full projected tables use 10,752-row node pages by default; blocked projection keeps its original 1,024-row pages. The optional activation cache is capped at 1,792 MiB and is reduced after reserving the original whole-model workspace and return buffers. Vector-packed coefficient copies are capped at 768 MiB and available device memory; otherwise the original layout remains active. `radial_storage.vector_pack_bytes` reports the actual additional coefficient storage.

Eligible complete-local two-layer graphs above the original 64 MiB packed-edge allowance can assemble edge records within each CUDA block and share geometry in the original receiver-neighbor order, without adding a graph-wide edge cache. This route reuses vector-packed radial tables and the existing node fusion. Ownership pages, MPI and graphs outside its index or layout guards retain their original operators. `HPX_MH1_SPLINE_ARCS=0` disables both the original packed layout and this block-local sharing.

Set `HPX_PRETRAINED_FUSION=0` to disable automatic fusion defaults while retaining explicit low-level settings. `HPX_MH1_NODE_PAGE`, `HPX_MH1_NODE_CACHE_BYTES` and `HPX_MH1_SPLINE_PACK_BYTES` override complete-local node rows, activation-cache bytes and vector-pack allowance. Preparation snapshots settings per plan without changing the process environment. `prepare_inference(...).diagnostics()['frozen_fusion']` reports installed node operators, the interlayer bridge and coefficient layout; `schedule='direct'` alone does not establish fusion.

## 5. Energy/force fine-tuning

The following example uses one structure carrying `REF_energy` and `REF_forces`. Units are eV and eV/Å. Total-energy targets must use a baseline consistent with the checkpoint's E0, head and scale/shift.

```python
from mace_ictc.interfaces.foundation_training import FoundationTrainHP

training_model = FoundationTrainHP(native, head=head).cuda().float()
status = training_model.check_training()
assert status['supported'], status['reasons']
prepared = training_model.prepare_training_graph(mace_batch)
parameters = [p for p in training_model.native.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(parameters, lr=1e-4)
target_energy = torch.tensor([atoms.info['REF_energy']], device='cuda', dtype=torch.float64)
target_forces = torch.as_tensor(atoms.arrays['REF_forces'], device='cuda', dtype=torch.float32)
for step in range(2):
    optimizer.zero_grad(set_to_none=True)
    prediction = prepared(training=True, compute_force=True)
    loss_e = ((prediction['energy'] - target_energy) / len(atoms)).square().mean()
    loss_f = (prediction['forces'] - target_forces).square().mean()
    loss = loss_e + 10.0 * loss_f
    prepared.backward_loss(loss)
    gradients = [p.grad for p in parameters if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    optimizer.step()
```

The two steps and loss weights demonstrate the API. Choose splits, epochs, batch size, learning rate and accuracy evaluation for the actual task. `prepared.backward_loss` propagates force-loss mixed derivatives to the **canonical `training_model.native.parameters()`**.

Use `prepared = prepared.with_graph(next_mace_batch)` when topology/species change between batches. Prepare a new training plan after restoring a checkpoint or changing model device/dtype. Real minibatch targets have energy shape `[B]` and force shape `[N,3]`; normalize energy per graph using `ptr.diff()`.

### Adding a stress loss

Pass `compute_stress=True` to receive FP64 `stress[B,3,3]` in eV/Å³. Stress reuses the half-bond force derivatives and evaluates the symmetric strain-energy derivative divided by cell volume. Six independent components use tiled FP64 reductions. Parameter gradients continue through the HPX mixed adjoints without storing an edge-by-3-by-3 tensor.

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

Stress is off by default. Use `compute_force=False, compute_stress=True` for energy/stress training without assembling atomic forces. Supply one finite, nonsingular `cell` per graph. Use `prepared.with_graph(updated_mace_batch)` after cell, periodic-shift or neighbor changes to update both geometry and volume. Stress labels use the strain-energy derivative sign. LAMMPS potential pressure has the opposite sign. Saving and restoring use the same canonical parameters.

## 6. Training memory and radial settings

| `prepare_training_graph` option | Default | Purpose |
|---|---|---|
| `min_bond_A` | `0.05` Å | Fit lower bound; short bonds use original geometry/radial evaluation |
| `intervals` | `384` | Training radial intervals; frozen inference defaults to 192 |
| `radial_table_layout` | `occupied` | Build only visited pair/interval cells; `full` retains the complete-grid route |
| `radial_basis_cache_bytes` | `64 << 20` | Fixed basis-jet cache budget; 0 disables this cache |
| `radial_table_fusion` | `None` | Fusion defaults on for occupied layout and off for full layout |
| `reciprocal_shift_atol_A` | `1e-6` Å | Per-component FP32 rounding tolerance for opposite Cartesian shifts; 0 requests strict comparison |

```python
prepared = training_model.prepare_training_graph(
    mace_batch, intervals=384, radial_table_layout='occupied',
    radial_basis_cache_bytes=64 << 20, reciprocal_shift_atol_A=1e-6,
)
```

The cache retains fixed basis information; learned network values are evaluated from current parameters. The shift tolerance retains exact endpoint/integer-image pairing and does not filter structures. Full-element training keeps the complete element library; occupied layout organizes temporary work for the current graph.

The lower-level `prepare_mh1_training` function also exposes `tabulate_radial=False` for direct radial-basis evaluation. This keyword belongs to that function, not to `FoundationTrainHP.prepare_training_graph`.

Inference and table-based training default to `min_bond_A=0.05` Angstrom. Pass `min_bond_A=0.5` explicitly when preparing a plan to retain the previous lower bound. Bonds below the selected bound retain original-radial fallback.

MH-1 training fuses density normalization, residual addition and their first/mixed second pullbacks by default. Radial-network FP64 value, slope and curvature maps use separate GEMMs sharing one promoted live weight, avoiding a retained concatenated input copy. These defaults apply independently of element and atom counts. The complete element library, canonical parameters and checkpoint format are retained; learned radial coefficients are rebuilt from current parameters every step.

The schedules can be selected independently with `FoundationTrainingConfig`. To restore the earlier normalization and stacked linear implementation for diagnostics or an existing workflow:

```python
from mace_ictc.interfaces.foundation_training import FoundationTrainingConfig

training_model.configure_training(FoundationTrainingConfig(
    density_normalization='native', radial_linear_schedule='stacked',
))
prepared = training_model.prepare_training_graph(mace_batch)
```

The defaults are `density_normalization='fused'` and `radial_linear_schedule='split'`. These are training-model configuration fields, not `prepare_training_graph` keywords. The denominator remains a live function of density, alpha and beta, including their parameter gradients. Energy, including ZBL, still accumulates in FP64. Kernels compile for the current CUDA device without an A100-specific SM selection.

`FoundationTrainingConfig(training_execution='auto')` selects compatible degree-major node fusions and training adjoint schedules by default, retaining the complete element bank and all heads. Set `training_execution='legacy'` to restore the preceding node, radial-coordinate and adjoint implementation. Node ordering and reduction metadata are rebuilt for the current training graph. Linear weights, radial coefficients and SC weights remain live functions of the current canonical parameters, including complete energy-and-force-loss parameter gradients.

The automatic training path also composes adjacent live linear maps in compatible two-layer structures, rebuilding the effective matrices on every forward. Large radial tables can share the central value, slope and curvature of adjacent quintic polynomials to reduce projected rows and resident coefficients. All quintic terms and the interpolation lower bound are retained. A generated SC kernel can jointly reduce energy- and force-loss parameter contributions. Canonical parameters, heads and checkpoint formats are unchanged; `training_execution='legacy'` remains available.

## 7. Save and resume fine-tuning

Preserve the architecture source, all native parameters, optimizer and progress. This chapter defines its own recovery dictionary; it is separate from the ordinary ICTC CLI format:

```python
torch.save({
    'base_checkpoint': '/models/mh1.model', 'head': head, 'step': step + 1,
    'atomic_numbers': training_model.atomic_numbers.tolist(),
    'native_state_dict': {k: v.detach().cpu() for k, v in training_model.native.state_dict().items()},
    'optimizer_state_dict': optimizer.state_dict(),
}, '/models/mh1-training-state.pth')
```

```python
saved = torch.load('/models/mh1-training-state.pth', map_location='cpu', weights_only=False)
base = load_foundation_checkpoint(saved['base_checkpoint'])
restored = FoundationTrainHP(base, head=saved['head']).cuda().float()
restored.native.load_state_dict(saved['native_state_dict'], strict=True)
restored_optimizer = torch.optim.AdamW(
    [p for p in restored.native.parameters() if p.requires_grad], lr=1e-4,
)
restored_optimizer.load_state_dict(saved['optimizer_state_dict'])
restored_plan = restored.prepare_training_graph(mace_batch)
```

Schedulers, scalers, EMA, stochastic sampling and gradient accumulation require their own states and split/sampling metadata when used. These HPX examples disable AMP. Keep the base `.model` together with recovery files; a state dict alone does not reconstruct the complete MH-1 architecture for LAMMPS.

## 8. Package fine-tuned weights as a native `.model`

Package the canonical native model, retaining its layers, elements, heads, ZBL and reference energies. The compatibility loader may add a reconstructible `SphericalHarmonics.sph_func` for old e3nn checkpoints. Remove that field from the deployment copy before serialization; the HPX loader restores it when loading:

```python
import copy

deployment = copy.deepcopy(training_model.native).cpu().eval()
for module in deployment.modules():
    if module.__class__.__name__ == 'SphericalHarmonics':
        module.__dict__.pop('sph_func', None)
torch.save(deployment, '/models/mh1-finetuned.model')
reloaded = load_foundation_checkpoint('/models/mh1-finetuned.model')
assert list(reloaded.heads) == list(training_model.heads)
```

Prepare a new frozen plan from the reloaded model and compare energy/forces on the same structure before the LAMMPS `run 0` check. The recovery dictionary itself is not a deployable model; changing its extension does not convert its format.

## 9. Single/multiple GPU LAMMPS

```lammps
units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data lips.data
pair_style mff/torch/kk 6.0 cuda native_periodic model_kind mh1 head omat_pbe &
 radial_lower 0.05 radial_bank auto mpi_mode layer mpi_staging gpu mpi_forward_pack yes
pair_coeff * * /models/mh1-finetuned.model Li P S
```

Use the actual checkpoint cutoff and LAMMPS atom-type element order. See the [complete example](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/README.en.md) for integration, per-atom energy, global pressure and restart. Launch on one GPU:

```bash
export CUDA_VISIBLE_DEVICES=0
bash "$HPX_ROOT/examples/lammps/run_rank.sh" "$HPX_LMP" -in in.mh1
```

Use one MPI rank per GPU and `mpi_mode layer` for layer-wise feature/adjoint exchange. See [MPI deployment](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/multi_gpu.md) for allocation and binding. `radial_bank auto/full/compact` is an MH-1 pair option; ordinary-model `degree_workspace` is not an MH-1 memory control.

## 10. Validation and common issues

- Wrong head/element columns: inspect native metadata and retain the complete element numbering.
- Energy offset with similar forces: check duplicated E0, head and scale/shift.
- Missing force-loss parameter gradients: use the training plan and `prepared.backward_loss`, retaining the force-loss graph.
- Incorrect values after a graph/weight update: rebuild the appropriate graph or frozen plan.
- `ScriptFunction cannot be pickled`: handle the compatibility field on a native model copy as above, retaining the source checkpoint.
- Multi-rank boundary forces differ: compare the same structure and inspect owned energy, feature exchange and ghost-force return.

The existing 4090 checks cover MH-1 native single/two-rank inference and dynamic graphs; see [validation](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/validation.md). This chapter's additional workflow also passed on the 4090: FP64 reference comparison, two synthetic-target force-loss steps, parameter/optimizer recovery, complete `.model` serialization/reloading, and a LAMMPS run with the fine-tuned model. These interface checks do not establish physical accuracy or training convergence.
