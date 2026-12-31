# Python, Training and Model Preparation

English · [简体中文](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/python.md) · [Manual](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/README.md) · [API reference](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/HP_API.en.md) · [LAMMPS](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/lammps.md)

## 1. Names and entry points

```python
from mace_ictc.hp import (
    EdgeTensorProduct, GraphMessage, PackedGraphMessage,
    direction_harmonics, create_symmetric_contraction,
    channel_linear, normalized_silu,
    create_model, check_model, configure_model,
    PeriodicGraph, prepare_periodic, prepare_inference,
    load_omat, prepare_omat_inference,
)
```

Importing the namespace does not compile CUDA. First preparation/execution can generate constants and compile/cache extensions.

Installation supplies seven console entry points: `mff-train`, `mff-preprocess`, `mff-convert-mace`, `mff-export-aoti`, `mff-export-core`, `mff-infer` and `mff-omat-infer`. Their `--help` reports the installed version's options.

Start frozen checkpoint inference with **[`prepare_inference` / `mff-infer`](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/inference.md)** for ordinary, OMat-0 and MH-1 models. One complete tile uses the original fast route; paged deeper ordinary models select GPU rolling or prefix from their structure. The CLI retains speed and original-prefix overrides. The model-object `prepare_periodic` interface below keeps its existing training/inference semantics.

For **MH-1**, use the [dedicated inference/fine-tuning chapter](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/mh1.md).

## 2. Standalone operators

| Interface | Input | Output/semantics |
|---|---|---|
| `direction_harmonics(direction, L)` | Unit directions `[E,3]` | Compact Cartesian blocks for degrees 0…L |
| `EdgeTensorProduct.create(...)` | Packed features, harmonics and per-path gates | Path blocks for each output degree |
| `GraphMessage(...)` | Node/edge blocks, `src/dst` and gates | Gather/TP/gate/scatter node messages |
| `PackedGraphMessage(...)` | Native 2-D buffers and dynamic indices | Packed graph messages |
| `create_symmetric_contraction(...)` | Channels, L, correlation and element conditions | SC with an applicable high-performance plan |
| `channel_linear` | `[...,Cin,m]`, `[Cout,Cin]` | `[...,Cout,m]` |
| `normalized_silu` | Features and explicit normalization scale | SiLU values and derivatives |

Use `op.paths`, `op.gate_width` and `op.output_width` for path order and widths. Do not infer path counts from C alone.

`ir_mul` and `mul_ir` are memory layouts, not angular bases. Layout conversions belong to the relevant call's cost. See [the API reference](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/HP_API.en.md) for shapes, fixed base coefficients and ordinary/mixed autograd.

```bash
python examples/operators.py --lmax 3 --edges 257
```

## 3. Create an ordinary model

```python
import torch
from mace_ictc.hp import create_model, check_model, configure_model

model = create_model(
    channels=65, lmax=1, edge_lmax=3,
    num_interactions=3, correlation=3,
    atomic_numbers=(8, 12), cutoff=6.0,
    device='cuda', dtype=torch.float32,
)
print(check_model(model, training=True))
info = configure_model(model, training=True, policy='generated', layout='fused_pack')
print(info)
```

`create_model` initializes new weights. `lmax` is hidden-feature degree, `edge_lmax` is edge-direction degree, and `edge_lmax >= lmax` is required. `num_interactions` sets message depth; `correlation` sets product structure.

`check_model` reads support/reasons without modifying the model. `configure_model` selects schedules while preserving architecture, parameter trainability and checkpoint keys.

- `policy='auto'` selects covered generated routes and reports reasons for retaining an existing route.
- `policy='generated'` requires coverage and raises on unsupported models.
- `policy='reference'` selects the reference implementation.

Channels may be any positive integer; divisibility by 32 is not required. Individual plans still check architecture, dtype, device and derivative requirements.

## 4. Periodic graph conventions

| Data | Shape | Meaning |
|---|---|---|
| `numbers` | `[N]`, integers | Atomic numbers, not LAMMPS type IDs |
| `batch` | `[N]`, integers | Graph index for each atom |
| `source/receiver` | `[E]`, integers | Complete directed candidate edges |
| `units` | `[E,3]`, integer-valued | Lattice translations, not Cartesian displacements |
| `positions` | `[N,3]` | Å |
| `cell` | `[B,3,3]` | Lattice vectors in rows, Å |

The edge-vector convention is:

```text
vector = positions[receiver] - positions[source] + units @ cell
```

Each `(source, receiver, units)` needs `(receiver, source, -units)`. Different images may share endpoint indices and must remain distinct.

Construct with ASE:

```python
import numpy as np
from ase.neighborlist import neighbor_list
from mace_ictc.hp import PeriodicGraph

src, dst, shift = neighbor_list('ijS', atoms, cutoff, self_interaction=False)
graph = PeriodicGraph.from_directed(
    atoms.numbers, np.zeros(len(atoms), dtype=np.int64),
    src, dst, shift, device='cuda',
)
```

`PeriodicGraph` snapshots topology, species and batch. Coordinates/cells can evolve while candidates remain valid. Rebuild after edges, elements or batch change; mutating an old NumPy input does not update the graph.

## 5. Periodic energy and explicit forces

This snippet continues from the factory model. `native_inference='auto'` selects a qualified frozen plan; generated-operator coverage and native explicit-adjoint coverage are separate checks.

```python
model.eval().requires_grad_(False)
configure_model(model, policy='generated', layout='fused_pack', species_schedule='indexed')
plan = prepare_periodic(
    model, lower=0.05, intervals=768, degree=3,
    native_inference='auto',
)
prediction = plan.energy_and_forces(graph, positions, cell, stress=True)
assert prediction['energy'].dtype == torch.float64
```

Outputs include `energy[B]`, `atomic_energy[N]`, `forces[N,3]`, and requested `stress[B,3,3]`. This ordinary periodic energy is interaction energy; external E0 is not added here.

Without `intervals/degree`, `prepare_periodic(model)` directly evaluates the original radial network. Explicit interpolation settings enable tables; this example matches the ordinary native LAMMPS768-interval cubic table. Shorter bonds retain original-radial fallback.

`native_inference=True` requires explicit native coverage. The ordinary LAMMPS adapter requires that route. Factory examples use `auto` to retain an available periodic route. Reprepare frozen plans after weight updates.

```bash
python examples/periodic_model.py --channels 65 --layers 2 --steps 2
```

The example trains a force loss, freezes the model, evaluates forces and replaces the neighbor graph, checking FP64 energy.

## 6. E0 and dtypes

Ordinary periodic backbones leave E0 to the caller:

```python
# e0_per_atom is [N], mapped from the checkpoint element table.
offset = torch.zeros(cell.shape[0], device=positions.device, dtype=torch.float64)
offset = offset.index_add(0, batch, e0_per_atom.to(torch.float64))
total_energy = prediction['energy'] + offset
```

Coordinate-independent E0 leaves forces unchanged but defines energy targets and losses. Fine-tuning should retain the pretrained baseline/scale/shift or apply a consistent, explicitly defined baseline transformation.

The generic `energy_and_forces` helper follows the model's atomic-output dtype. It does not universally enforce FP64 sums for arbitrary models. Use the periodic interface and check dtype when requiring the FP64 convention here.

Force evaluation may need autograd. Use supported grad/no-grad forms; `torch.inference_mode()` is rejected by the corresponding autograd-based force interfaces.

## 7. Basic force-loss training loop

```python
model.train()
configure_model(model, training=True, policy='generated', layout='fused_pack')
training_plan = prepare_periodic(model, training=True)
parameters = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(parameters, lr=1e-4)

optimizer.zero_grad(set_to_none=True)
prediction = training_plan.energy_and_forces(graph, positions, cell)
loss_e = (prediction['energy'] - target_interaction_energy).square().mean()
loss_f = (prediction['forces'] - target_force).square().mean()
loss = loss_e + 10.0 * loss_f
loss.backward(inputs=parameters)
optimizer.step()
```

Force-loss parameter gradients require double backpropagation. Retain the training graph; detaching forces or using frozen inference tables breaks that training path.

Training positions/cells must be matching CUDA FP32 tensors; FP64 geometry/radial preparation occurs inside the qualified plan. Frozen direct/native inference additionally accepts its supported FP64 geometry. Preserve fixed base TP coefficients instead of enabling gradients on every parameter indiscriminately.

Ordinary periodic training defaults to:

```python
training_plan = prepare_periodic(
    model, training=True,
    first_message_schedule='direct',
    species_linear_schedule='batched',
)
```

Select `first_message_schedule='moments', species_linear_schedule='grouped'` to restore the previous training schedule. The switches are independent and specific to training.

`training_workspace='bounded'` bounds later-layer cotangent workspaces. Each forward computes radial coefficients from current parameters. Fixed metadata/basis caches do not preserve stale learned values.

## 8. Data preprocessing and ordinary training CLI

```bash
mff-preprocess \
  --input-file /data/train.extxyz \
  --output-dir /data/hpx-processed \
  --elements O Mg --atomic-energy-keys 8 12 \
  --energy-key REF_energy --force-key REF_forces \
  --max-radius 6.0 --num-workers 4 --train-ratio 0.95 --seed 1701
```

Use actual dataset energy/force keys. Outputs include `processed_train.h5`, `processed_val.h5`, split indices and E0 files. With `--shards`, retain externally linked shards when moving the top-level HDF5.

An ordinary training command:

```bash
mff-train \
  --data-dir /data/hpx-processed \
  --channels 65 --lmax 1 --max-ell 3 \
  --num-interaction 2 --correlation 3 --max-radius 6.0 \
  --dtype float32 --device cuda \
  --product-backend ictd-bridge-u --angular-basis ictd \
  --freeze-conv-tp-weight --operator-plan generated --generated-layout fused_pack \
  --periodic-bonds --periodic-training-workspace bounded \
  --epochs 100 --batch-size 4 --lr 1e-3 \
  --atomic-energy-keys '8,12' --atomic-energy-values '0.0,0.0' \
  --checkpoint /models/trained-ictc.pth
```

The zero E0 values demonstrate syntax. Replace them with a baseline consistent with the dataset/model. Select batch size, learning rate, epochs and loss weights for the task.

`--freeze-conv-tp-weight` fixes angular TP base-path coefficients while retaining training of radial networks, channel maps and SC weights. Use it only when consistent with the intended original parameterization.

| Option | Meaning |
|---|---|
| `--dtype float32` | Explicit FP32 features; CLI default dtype differs from this recipe |
| `--periodic-bonds` | Periodic half-bond training and FP64 energy reduction |
| `--periodic-training-execution auto/legacy` | Default auto selects compatible training fusions, segmented species reductions and bounded packing; legacy restores the preceding implementation |
| `--periodic-first-message direct/moments` | First-layer schedule, default direct |
| `--periodic-species-linear batched/grouped` | Element-conditioned linear maps, default batched |
| `--periodic-training-workspace default/bounded` | Cotangent workspaces |
| `--periodic-training-degree 3/5` | Radial polynomial degree; quintic by default. An explicit cubic selection uses 1536 intervals when the trainer receives no interval count |
| `--periodic-training-intervals` | Radial interval count; 128 for the default quintic schedule |
| `--gradient-accumulation-steps` | Microbatch accumulation, not a larger resident batch |
| `--checkpoint-interval-steps` | Recovery checkpoints with training state |
| `--checkpoint-state-source auto/raw/ema/swa` | Metadata selecting deployment weights |

Periodic training requires unpadded reciprocal edge tables. Do not simultaneously pad samples to fixed node/edge lengths.

The corresponding Python override is `prepare_periodic(model, training=True, training_execution='legacy')`. Scheduling changes preserve canonical learned parameters, the complete element bank, energy baselines and the loss. Species packing retains its padding bound and uses the grouped path for imbalanced labels. This training option does not control inference or capacity paging.

Compatible ordinary training calls filter inactive candidate edges and spatially order nodes for the current frame, then restore forces and atomic energies to the input order. Filtering and ordering are rebuilt for each frame without modifying reusable `PeriodicGraph` objects. Stress, atom masks and position-input gradients retain the preceding path. `ForceTrainer` still defaults to quintic interpolation. For cubic interpolation through the lower-level Python API, pass `prepare_periodic(model, training=True, degree=3, intervals=1536)` explicitly; that function does not inherit the trainer's interval default.

## 9. Ordinary checkpoint fine-tuning and recovery

```bash
# Warm-start ICTC weights with a new optimizer run.
mff-train --data-dir /data/new-set --resume-checkpoint /models/source.pth \
  --finetune --dtype float32 --device cuda --periodic-bonds \
  --operator-plan generated --checkpoint /models/finetuned.pth

# Restore optimizer/global_step/epoch state.
mff-train --data-dir /data/hpx-processed --resume-checkpoint /models/model.recovery.pth \
  --resume-training-state --dtype float32 --device cuda --periodic-bonds \
  --checkpoint /models/continued.pth
```

`--finetune` is a warm start and cannot be combined with `--resume-training-state`. Compatible checkpoint architecture metadata is aligned during loading; inspect missing/unexpected keys when explicitly changing architecture.

New recovery checkpoints retain the cosine schedule, including the original step budget. For a mid-epoch restart, keep the same dataset, sampler seed, batch size, accumulation and number of ranks. The loader reads past the completed batches to restore the order. Only the remaining batches run through the model. Older checkpoints lack the batch position and resume at the next epoch.

## 10. MH-1 post-training APIs

See the **[dedicated MH-1 chapter](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/mh1.md)** for a complete workflow, full-element graph construction, frozen inference, saving, recovery and LAMMPS packaging.

Native MH-1 `.model` files are not ordinary ICTC dictionary checkpoints. Post-training uses [`FoundationTrainHP`](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/mace_ictc/interfaces/foundation_training.py):

```python
import torch
from mace_ictc.interfaces.foundation_hp import load_foundation_checkpoint
from mace_ictc.interfaces.foundation_training import FoundationTrainHP

native = load_foundation_checkpoint('/models/mh1.model')
training_model = FoundationTrainHP(native, head='omat_pbe').cuda().float()
print(training_model.check_training())
# mace_batch is to_dict() from a MACE AtomicData batch with the full element table.
prepared = training_model.prepare_training_graph(mace_batch)
prediction = prepared(training=True, compute_force=True)
assert prediction['energy'].dtype == torch.float64
# Targets use this batch and the model's total-energy baseline.
atoms_per_graph = (mace_batch['ptr'][1:] - mace_batch['ptr'][:-1]).to(prediction['energy'])
loss_e = ((prediction['energy'] - mace_batch['energy']) / atoms_per_graph).square().mean()
loss_f = (prediction['forces'] - mace_batch['forces']).square().mean()
loss = loss_e + 10.0 * loss_f
optimizer = torch.optim.AdamW(training_model.native.parameters(), lr=1e-4)
optimizer.zero_grad(set_to_none=True)
prepared.backward_loss(loss)
optimizer.step()
```

Inputs include positions, one-hot attributes, directed edges, Cartesian/integer shifts and, for batches, `batch/ptr`. Defaults for the supported MH-1/Agnesi/ZBL route are occupied radial tables,384 intervals,64 MiB fixed-basis cache and1e-6Å per-component reciprocal Cartesian-shift tolerance. Endpoint/integer-image pairing remains exact.

Use `prepared.with_graph(new_mace_batch)` for changed graphs. Optimize canonical native parameters and retain architecture/head/element metadata with state dicts. A state dict alone is not a complete deployable MACE model.

See the **[OMat-0 chapter](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/omat0.md)** for `OMatTrainHP`: canonical parameters trained through HPX half-bond messages/mixed adjoints, followed by complete-model recovery and frozen deployment. The ordinary training CLI does not automatically recognize this density architecture.

## 11. Convert ordinary MACE to ICTC

```bash
mff-convert-mace \
  --mace-model /models/ordinary-mace.model \
  --out /models/ordinary-ictc.pth \
  --dtype float32 --device cpu \
  --product-backend ictd-bridge-u
```

Conversion saves architecture, E0, Bessel constants and conversion metadata, retaining applicable high-precision readout information. Explicit `--dtype float32` matters: the CLI default is float64.

Compare energies/forces at identical configurations and baselines before training/MD. Changes in units, normalization or element order are separate from basis-conversion error.

## 12. OMat Python inference

See the **[dedicated OMat-0 chapter](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/omat0.md)** for the complete training/inference/deployment workflow.

```python
from mace_ictc.hp import prepare_omat_inference

plan = prepare_omat_inference('/models/omat.model', graph, mode='auto', lower=0.05)
prediction = plan(positions, cell)
print(plan.diagnostics())
# After changing edges/species:
plan = plan.with_graph(new_graph)
```

NPZ CLI:

```bash
mff-omat-infer /models/omat.model graph.npz result.npz \
  --device cuda --hpx-frozen-mode auto --min-bond-distance 0.05
```

`graph.npz` contains `positions,numbers,batch,source,receiver,units,cell`. This CLI loads positions/cells as FP32; the native LAMMPS adapter retains FP64 geometry. Compare the actual geometry used by each route.

Additional controls include `--hpx-radial-cache-bytes`, `--hpx-node-page`, `--hpx-message-page-edges`, `--hpx-interpolation-intervals`, `--hpx-moment-edge-schedule indexed/scan` and bounded-workspace switches. Their scope differs from native pair settings.

## 13. `.pt2` export and native deployment

`mff-export-aoti` / `mff-export-core` prepare exported deployments. Keep artifacts and sidecars with compatible Torch/operators/GPU targets. Updating sources does not update old exports.

The primary LAMMPS workflow here reads checkpoints directly. Choose a route and follow its corresponding model format, build and validation procedure.
