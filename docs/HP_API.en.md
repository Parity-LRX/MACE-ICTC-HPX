# MACE-ICTC-HPX API and Usage

English · [简体中文](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/HP_API.md)
· **[OMat-0 chapter](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/omat0.md)**

See the [user manual](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/README.md), especially the [native LAMMPS interface](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/lammps.md), [multi-GPU deployment](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/multi_gpu.md), [MH-1 workflow](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/mh1.md) and [runnable examples](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/README.en.md). HPX stands for **High Performance Extreme**.

This is the detailed operator/whole-network reference. Public entry points live in `mace_ictc.hp`; callers do not need internal `_source`, `_plan` or raw CUDA launch functions. Internal performance comparisons and validation artifacts remain outside the distributed library/package.

Start frozen checkpoint evaluation with [`prepare_inference`](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/inference.md), the default full-tile/capacity entry point shared by ordinary, OMat-0 and MH-1 models. Training and the lower-level model-object APIs retain their existing semantics.

## API overview

| API | Purpose | Input/output requirements |
|---|---|---|
| `prepare_inference(checkpoint, graph, positions, ...)` | Default frozen inference; auto/speed/capacity | One complete periodic cell, FP64 total energy, forces, optional stress and explicit graph replacement |
| `EdgeTensorProduct.create(...)` | New standalone edge TP | Positive C, CUDA FP32, nonnegative degrees, natural parity, unit fixed base coefficients |
| `EdgeTensorProduct(tp, ...)` | Wrap an existing TP | Retains fixed coefficients, paths and external gates |
| `GraphMessage(tp, ...)` | Gather/TP/gate/scatter | Degree dictionaries, gates and repeated src/dst; returns node path blocks |
| `PackedGraphMessage(tp, ...)` / `.create(...)` | Native packed graph TP | Same layout as `EdgeTensorProduct(ir_mul)`,2-D buffers and current src/dst |
| `direction_harmonics(n, L, policy=...)` | Cartesian direction harmonics | Unit `[E,3]` to degree blocks `[E,2l+1]` |
| `configure_symmetric_contraction(sc, ...)` | Prepare existing SC | Selects execution in place, retaining the forward interface |
| `create_symmetric_contraction(...)` | New high-performance SC | C/L/correlation, native full-CG bridge-U |
| `channel_linear(x, W, bias=None)` | Shared channel GEMM | `[*,Cin,m]`, `[Cout,Cin]` to `[*,Cout,m]` |
| `normalized_silu(x, scale=1.0)` | Scalar activation/derivatives | `SiLU(x)*scale` with explicit normalization |
| `create_model(...)` | Initialized ordinary ICTC model | Channels, angular degrees, depth and correlation |
| `check_model(model, ...)` | Read-only coverage | `supported/reasons`, without compilation/model changes |
| `configure_model(model, ...)` | Whole-network eager schedules | Selection, reasons, counts and layout |
| `energy_and_forces(model, ...)` | Energy/forces on an existing graph | `energy[B]`, `forces[N,3]`, `atomic_energy[N]` |
| `PeriodicGraph.from_directed(...)` / `prepare_periodic(model, ...)` | Periodic half-bond execution | Reciprocal neighbors, energy/forces/stress/parameter derivatives |
| `load_omat(...)` / `prepare_omat_inference(...)` | Official OMat dynamic inference | Full element library, budgeted radial tables/original networks |
| `prepare_mh1_inference(...)` | Native MH-1 frozen inference | Import from `interfaces.mh1_inference`; see the [MH-1 chapter](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/mh1.md) |
| `FoundationTrainHP` | Canonical MH-1 force training | Import from `interfaces.foundation_training`; live-weight mixed derivatives |
| `foundation_forward_fp64(...)` | FP64 energy wrapper for native MACE/OMat training | Import from `interfaces.foundation_energy`; frozen OMat inference remains inference-only |
| `OMatTrainHP` / `prepare_omat_training(...)` | HPX force training of canonical OMat parameters | Projected radial compression by default, joint mixed adjoints, local canonical binding and FP64 energy; direct half bonds remain selectable |
| `OMatTrainingConfig` / `OMatTrainingTopology` | OMat schedules and reusable topology | Current-forward gates, species GEMMs and validated host half bonds; see the [OMat-0 chapter](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/omat0.md) |
| `prepare_for_export(model, ...)` | Prepare FX/AOTI export | Registers/prepares exportable standalone Triton operators; does not write an export |

Importing APIs does not compile CUDA. First use may generate plans and JIT kernels; separate cold start from steady throughput and place generated sources/caches in the compute task directory.

GPU FP32 paths use IEEE FP32. Whole-model, TP/message, channel-GEMM and SC configuration set `torch.set_float32_matmul_precision("highest")` and matmul/cuDNN `allow_tf32=False` process-wide, without restoring previous values. This changes neither tensor dtype nor trainability. Custom/export/library calls should retain those settings; old compiled artifacts require re-export to change compiled arithmetic choices.

### Reusable explicit radial training

`mace_ictc.models.paired_training.prepare_layer(layer, ...)` retains live radial-hidden-layer parameter gradients and force-loss double backpropagation. `cache_gates=True` reuses gates within the current autograd graph; `joint_mixed=True` combines both endpoints' mixed adjoints. The initial explicit radial adjoint requires full 32/64-channel tiles; arbitrary tails use the generic periodic polynomial schedule. Preparation preserves trainability and requires already-fixed TP base coefficients. Kernels compile for the current device.

`models.packed_species.PackedSpeciesRows` and `packed_species_linear` use bounded padded element GEMMs while retaining PyTorch higher derivatives; caches hold grouping metadata. `interfaces.canonical_binding.LocalBinding` constructs transformed tensors from original parameters per call, avoiding repeated scattering into a complete parameter vector. `interfaces.half_bond_repulsion` promotes ZBL bond energies to FP64 before endpoint accumulation. Importing these helpers does not alter a model.

Ordinary periodic training defaults to `first_message_schedule="direct", species_linear_schedule="batched"`. Select `"moments"/"grouped"` together to restore the previous recipe, or change each independently. Frozen inference retains its `moments/grouped` defaults; the new training combination is not an inference switch.

Direct first messages retain live radial coefficients and double backpropagation, with independent later-layer plans. Element grouping falls back when padded rows exceed twice the atom count. `fp64_training=True` selects FP64 geometry/radial coefficients/first moments while messages remain FP32. Direct training defaults to FP64 geometry/radial preparation and a 0.05 Å lower bound. Omitted precision flags under `moments` retain architecture-dependent choices. `fp64_first_projection=False` keeps geometry/radial FP64 but first channel projection FP32; otherwise it follows `fp64_training`.

## 1. Standalone edge tensor products

Create a native ICTC operator:

```python
import torch
from mace_ictc.hp import EdgeTensorProduct, direction_harmonics

op = EdgeTensorProduct.create(
    channels=96, input_lmax=3, edge_lmax=3, output_lmax=3,
    layout="ir_mul", device="cuda",
)
E = 257
C = op.tp.channels
blocks = {
    l: torch.randn(E, C, 2*l+1, device="cuda", requires_grad=True)
    for l in range(4)
}
direction = torch.nn.functional.normalize(torch.randn(E, 3, device="cuda"), dim=-1)
harmonics = torch.cat(direction_harmonics(direction, 3, policy="generated"), dim=-1)
gates = torch.randn(E, op.gate_width, device="cuda", requires_grad=True)

features = op.pack_input(blocks)
output = op(features, harmonics, gates)
output_blocks = op.unpack_output(output)
loss = output.square().mean()
loss.backward()
```

All floating inputs must be FP32. If the process default is float64, explicitly specify `dtype=torch.float32`. Production gates are live radial-network outputs.

- `features`: `[E,C*(input_lmax+1)^2]`, degrees 0…L.
- `harmonics`: `[E,(edge_lmax+1)^2]`, Cartesian degree blocks.
- `gates`: `[E,P*C]` or `[E,P,C]`; path order is `op.paths`.
- `output`: `[E,op.output_width]`, output degree followed by original TP path slots.
- `unpack_output`: `{l:[E,path_count_l*C,2*l+1]}`, retaining multiplicities.

Within each degree/path, `ir_mul` orders `[magnetic,channel]`, flattening `[E,path_count_l,2l+1,C]`; `mul_ir` flattens `[E,path_count_l,C,2l+1]`. Required conversions belong to the call. Packing/unpacking changes layout, not angular basis.

Select the preceding generated execution route explicitly:

```python
op = EdgeTensorProduct.create(
    channels=64, input_lmax=3, edge_lmax=3,
    layout="mul_ir", execution="legacy",
)
```

`legacy` uses the joint adjoint and recomputes `mul_ir` input/output-gradient layout conversions inside the TP autograd boundary; `ir_mul` writes native buffers directly. It uses current Cartesian coefficients and derivative implementations with the same inputs/paths/fixed coefficients. Default `direct` retains gradient-role specialization. Existing-TP wrappers also accept the switch; whole networks use `configure_model`.

Factory coefficients use native ICTC normalization, without implicit e3nn/cuEq path rescaling. Wrap a trained layer's TP to retain its convention:

```python
op = EdgeTensorProduct(
    model.interactions[1].tp,
    input_lmax=model.lmax,
    edge_lmax=model.ictd_fix_edge_lmax,
    layout="ir_mul",
)
```

Use the layer's actual input degree; first layers can be scalar-only. Base coefficients must already be fixed. Nonunit fixed coefficients retain their values; gates remain differentiable. The wrapper has its own call signature and `tp.*` state prefix. Use whole-model configuration to preserve original module/state-key structure.

Standalone edges write directly without node aggregation. Ordinary, mixed and existing higher-order autograd routes remain available. Direct CUDA JIT wrappers are not make_fx/torch.compile/functorch/autocast entry points; use the prepared export workflow in section6.

Use standard PyTorch VJPs:

```python
vectors = torch.randn(E, 3, device="cuda", dtype=torch.float32, requires_grad=True)
Y = torch.cat(direction_harmonics(torch.nn.functional.normalize(vectors, dim=-1), 3), -1)
y = op(features, Y, gates)
dx, dr, dg = torch.autograd.grad(
    y, (features, vectors, gates), grad_outputs=torch.randn_like(y), create_graph=True,
)
```

`create_graph=True` retains the graph needed for force/geometry-loss parameter gradients. Position/cell chain rules come from the caller's graph or whole-model helper.

## 2. Graph messages

Use `GraphMessage` for actual node aggregation:

```python
from mace_ictc.hp import GraphMessage

message = GraphMessage(
    tp, input_lmax=3, edge_lmax=3,
    layout="packed", edge_chunk_size=65536, reduction="auto",
)
# node_blocks[l]: [N,C,2l+1], C=tp.channels
# edge_blocks[l]: [E,1,2l+1]
# radial_gates: [E,tp.num_paths*C], live radial MLP output
# src/dst: [E] int64 CUDA, valid indices into the same N-node buffer
node_paths = message(node_blocks, edge_blocks, radial_gates, src, dst, mask=None)
```

Repeated sources/destinations reduce to the appropriate nodes while retaining path blocks for subsequent equivariant mixing. This API neither builds neighbors nor evaluates the radial MLP. Optional masks are fixed FP32 `[E]` or `[E,1]`; differentiable masks require the reference route. Wrapper settings do not mutate the shared TP's execution/parameters.

`reduction="auto"` selects CUDA CSR forward for C≥96, all degrees≤3, E≥4096 and average incoming degree≥16; otherwise it retains atomic forward. `atomic` forces the preceding schedule; `csr` requires CSR for L≤3. Device topology preparation retains edge order and avoids copying the full gate bank. Warps accumulate neighbors before writing nodes. Existing analytic first/mixed adjoints remain in use; FP32 reduction order may change.

Standalone `ir_mul/mul_ir` and graph/network `packed/fused_pack` are different configuration levels. `fused_pack` merges degree-copy boundaries while retaining real gathers/scatters, initialization and reduction. Default remains `packed`.

## 3. Other operators

```python
from mace_ictc.hp import (
    direction_harmonics, create_symmetric_contraction, configure_symmetric_contraction,
    channel_linear, normalized_silu,
)

Y = direction_harmonics(unit_directions, 3, policy="generated")

sc = create_symmetric_contraction(num_elements=3, channels=32, lmax=2,
                                  target_lmax=2, correlation=2)
# Or keep an existing trained SC: sc = model.products[layer_index]
info = configure_symmetric_contraction(sc, policy="generated")
# sc: ICTDBridgeUSymmetricContractionSO3, CUDA FP32/native full CG
# x: [N, C*(L+1)^2], ICTC mul_ir degree blocks
# node_attrs: [N,num_elements] fixed one-hot, species_idx: [N] int64
value = sc(x, node_attrs, node_type_idx=species_idx)

mapped = channel_linear(block, W)  # block [N,Cin,2l+1], W [Cout,Cin]
activated_scalar = normalized_silu(scalar_features, scale=model_activation_scale)
```

SC retains weights, parameter identities and state keys. Discrete `node_type_idx` enables factorization; attributes alone retain the original differentiable-species semantics. Plans retain U reconstruction checks and the validated internal e3nn bridge rather than claiming newly generated pure-Cartesian high-order U.

Channel GEMM supports ordinary autograd including matrix gradients; bias is scalar-block-only (`m=1`). Apply SiLU to scalar/invariant inputs allowed by the model: arbitrary componentwise activation of non-scalar angular blocks generally breaks equivariance. `scale` is explicit. Harmonics/SC `auto` retain reference fallbacks, `generated` requires coverage, and `reference` selects the reference. Differentiable CPU GEMM/SiLU remain available.

## 4. Whole-network models and forces

The factory creates initialized weights without loading a trained potential or automatically selecting HPX:

```python
from mace_ictc.hp import create_model, check_model, configure_model, energy_and_forces

model = create_model(
    channels=96, lmax=2, edge_lmax=2, num_interactions=4, correlation=2,
    atomic_numbers=(1,6,8), cutoff=5.0,
    avg_num_neighbors=50.0, device="cuda", dtype=torch.float32,
)
print(check_model(model, training=True))
```

Defaults are C64/L3/two layers/correlation 3. Base TP coefficients are architecturally fixed; radial, linear and SC parameters remain trainable. Channels/depth are positive integers; L is nonnegative and `edge_lmax` defaults to L and must be≥L. Generated kernels mask actual channel tails. Supported correlation orders are 2/3, with 1 for compatibility;4/5 experiments remain separate.

Native full-CG bridge-U is retained. `use_reduced_cg=True` raises rather than selecting cuEq-generated bases. The factory preserves process default dtype. For dynamic AOTI it builds e3nn submodules as FX and restores previous e3nn optimization defaults. Structural depth/angular support is broader than the separately qualified schedules.

Force inference:

```python
model.eval().requires_grad_(False)  # Explicit inference choice, not training.
info = configure_model(model, training=False, policy="generated", layout="packed")
with torch.no_grad():
    result = energy_and_forces(model, pos, Z, batch, src, dst, shifts, cell)
energy = result["energy"]          # [B]
forces = result["forces"]          # [N,3]
```

Integer arrays use matching-device int64; positions/shifts/cells use FP32. `shifts[E,3]` are lattice translations and `cell[B,3,3]` contains cells. The caller supplies geometry/neighbors. The helper does not add fitted E0, rebuild graphs or perform MPI/MD. Energy sums the model's atomic outputs, including only interaction energy when that is what the core returns. Use the checkpoint wrapper/E0 consistently.

The helper enables autograd inside `no_grad`, detaches inference outputs and rejects `torch.inference_mode()`. Optional fixed `owned_mask[N]` differentiates owned energies while returning all local/ghost force derivatives; the LAMMPS interface handles reverse communication.

Load a checkpoint:

```python
from mace_ictc.interfaces.lammps_mliap import LAMMPS_MLIAP_MFF

potential = LAMMPS_MLIAP_MFF.from_checkpoint(
    "trained_model.pth", element_types=["H","C","O"], device="cuda",
    avg_num_neighbors=training_average_neighbors,
    operator_plan="generated", generated_layout="packed",
)
model = potential.wrapper.model
```

Use actual checkpoint species, average neighbors, cutoff, dtype and E0. Configuration does not silently narrow FP64 weights or freeze trainable TP coefficients.

### CUDA periodic half-bond schedules

`PeriodicGraph.from_directed` pairs reciprocal edges with integer lattice shifts. Rebuild for neighbor/species/batch changes. Positions/cells can vary while candidates remain valid.

```python
from mace_ictc.hp import PeriodicGraph, configure_model, prepare_periodic

graph = PeriodicGraph.from_directed(Z, batch, src, dst, shifts, device=pos.device)
model.eval().requires_grad_(False)
configure_model(model, policy="generated", layout="fused_pack", species_schedule="indexed")
periodic = prepare_periodic(model)
result = periodic.energy_and_forces(graph, pos, cell, stress=True)
```

Both directions share radial/angular work. The first layer accumulates narrow radial features by receiver and sender species. Later layers evaluate the original radial network in physical-bond pages and accumulate receiver messages. Direct inference defaults to FP64 bond geometry, Bessel basis, first radial hidden states/projection, readouts and layer/cell energy sums. Later direct radial hidden layers use IEEE FP32 on SM89 and FP64 on other SMs. Energy/atomic energy are FP64 and forces are FP32. Half-bond stress uses tiled FP64 reductions with FP64 output `[B,3,3]`, while native frozen inference returns FP32 stress. Stress is a symmetric-strain derivative divided by volume. Add caller E0 in FP64.

`page_edges` controls physical bonds per radial/TP page. Pages recompute Bessel/hidden values and share larger later-layer workspaces by output degree. `bessel_basis=(bessel_weights,prefactor)` retains source constants for matched comparisons; `fp64_scalar_product=True` also computes the final scalar contraction in FP64. `auxiliary(graph,distance)` can replace radial bases and supply two-layer receiver factors and atomic additions. Factors multiply fixed neighbor normalization; additions include their own scaling and use FP64.

Explicit `degree/intervals` enables interpolation. Radial fits use source Bessel constants and IEEE FP32 polynomial evaluation; geometry, first channel projection, readout and energy sums remain FP64. Degrees 3/5/7 are supported, default 5. Explicit cubic inference defaults to 768 intervals; quintic/septic to 128. Non-explicit frozen interpolation defaults to 72. The first layer merges frozen receiver-species channel projections with angular projection/layout conversion. Bonds below `lower` trigger direct half-bond evaluation; the explicit default lower bound is 0.05 Å.

Native ordinary LAMMPS uses 768 cubic intervals. Configure `radial_lower` after `native_periodic` and bind an input `index` variable for `-var` overrides. The updated C++ interface defaults to `degree_workspace auto`, enabling output-degree workspace reuse for ordinary hidden L≥2, C≥128 and C divisible by64. Projection `legacy` or `triton` disables an auto workspace; explicit yes/no retain their previous behavior. The dedicated Python `KokkosPeriodicHP` default remains False, with explicit None requesting auto, so an old bridge's omitted false keyword preserves its default off and explicit no. The new CLI auto default requires the matching rebuilt C++ binary. Generic `prepare_periodic` still defaults to False. See the [dedicated LAMMPS chapter](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/lammps.md#channel-projection-for-ordinary-models).

Multi-rank ordinary `receiver_workspace auto/compact` keeps first messages, node states and projected paths on owned rows while exchanged features/adjoints retain ghost rows. `full` restores full-node workspaces; folded single-rank and foundation adapters keep their own schedules.

GPU layer exchange defaults to `mpi_forward_pack yes`, preserving two FP32 bit patterns per 64-bit carrier without arithmetic. Odd widths pad the last unused slot. `mpi_forward_pack no` restores widened forward packets; this control supports `gpu` and `kokkos` staging.

Reverse exchange defaults to `mpi_reverse_pack auto`, requesting packing; `yes` also requests it, while `no` selects the original flat-double protocol. When the CLI option is omitted, `MFF_NATIVE_REVERSE_PACK=0|1` overrides the default request. Any explicit CLI value, including `auto`, takes precedence over the environment. Packing requires native `layer` + `gpu` staging and all-rank eligibility. `host`, `kokkos`, and older CommKokkos builds with no recognized dispatcher select a uniform flat fallback. Pristine FP32 source rows without FP64 partials use bit-pair carriers; FP64 partial rows remain complete doubles with the same addition order and final cast points. Packing introduces no compensated summation or model-tensor dtype change. Reinstall matching `USER-MFFTORCH` sources and rebuild the native LAMMPS binary for the new option/default. See [LAMMPS options](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/lammps.md#reverse-feature-packing-and-mpi-scratch-lifetimes) and [MPI details](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/multi_gpu.md#6-forward-packing-and-reverse-precision).

Ordinary-model `FrozenInference` releases dead dynamic-MPI adjoint scratch after its final reads are queued, allowing reverse exchange to reuse allocator-cache blocks. Set `ICTC_HP_RELEASE_ADJOINT_SCRATCH=0` to restore the preceding tensor lifetimes. Single-GPU calls without feature exchange and recorded execution retain their existing behavior. The change preserves stream synchronization, arithmetic precision and FP64 energy accumulation.

Pass replacement `PeriodicGraph` objects to the same ordinary inference plan after topology updates. Training rebuilds radial coefficients from current parameters each step and retains force/stress mixed derivatives.

Qualified frozen converted models support `native_inference=True`. `energy_and_forces_host` combines host scheduling and transfer with current coordinates/cell/graph, ordinary CUDA launches and FP64 energies. Two-layer plans retain folded readout/residual scheduling; suitable Triton 3.3 launch sequences are submitted in one host call. Wide/multilayer plans launch operators individually. Use `no_grad` or normal grad mode. The 4090 D memory qualification set `CUBLAS_WORKSPACE_CONFIG=:16:8` before Python to bound preparation workspace.

```python
periodic = prepare_periodic(model, degree=5, native_inference=True)
result = periodic.energy_and_forces_host(graph, pos_cpu, cell_cpu, stress=True)
```

`native_inference="auto"` selects explicit forces for covered interpolated frozen models and retains the preceding periodic route otherwise. Both accept dynamic state and FP64 sums. The host entry also accepts device-resident cells; in-place cell updates refresh periodic translations.

```python
periodic = prepare_periodic(model, intervals=intervals, degree=degree, native_inference="auto")
result = periodic.energy_and_forces_host(graph, pos_cpu, cell_cpu, stress=True)
```

This periodic route requires eager FP32 short-range Cartesian bridge-U, at least two layers, edge L≤3, fixed TP bases and Bessel polynomial cutoff. GPU CC must be≥8.0 with compatible CUDA/PyTorch/Triton. Channel tails use masked32-channel tiles; multiples of64 can use 64-channel tiles. Tail training uses FP64 geometry/radial fitting.

`channel_projection="auto"` keeps ordinary frozen models with hidden angular degree L≥2 and C≥64 on strict FP32 cuBLAS across domain sizes. The hidden degree comes from the intermediate node features, so hidden L=1 with edge L=3 retains the preceding dispatch. For other shapes, cuBLAS is selected at output width≥192, or width≥64 with at least 4096 rows in the current map; remaining maps use Triton. This policy supports two or more layers and arbitrary channel counts, including channels that are not multiples of 32.

`channel_projection="legacy"` restores the previous output-width/row-count dispatch for every hidden degree. `"triton"` and `"cublas"` force one implementation. All selections retain strict FP32 multiplication with TF32 disabled and FP64 energy accumulation. They use the same API on supported NVIDIA SM architectures (CC≥8.0), with CUDA/PyTorch/Triton built for the target GPU. For native LAMMPS deployment, the corresponding pair-style option is `channel_projection auto|legacy|triton|cublas`.

Frozen fits are built in FP64 layer/interval tiles and first-layer coefficients are written directly to their final layout. First-neighbor aggregation uses fused multiply/reduction from 16384 physical bonds. Deeper networks share geometry with separate per-layer tables and adjoints.

`prepare_periodic(...,native_inference=True,degree=3,degree_workspace=True)` is optional, off by default. For C≥128 divisible by 64, later messages use two output-degree groups, cuBLAS projections and a shared workspace. An explicit `channel_projection="triton"` is rejected when this workspace is active. For other channel counts, the workspace request has no effect and does not restrict the projection selection. Selection depends on channels, not atom count.

New MACE conversions retain source Bessel constants, FP64 E0 and effective readout/scale/shift matrices. These are used while consistent with loaded weights. SC uses checkpoint couplings/path weights. Older checkpoints promote readouts at evaluation.

CLI periodic training uses `--periodic-bonds --freeze-conv-tp-weight`, one GPU and complete unpadded edges. In Python, keep `model.train()`, prepare `training=True` and call `loss.backward(inputs=parameters)`. Messages use IEEE FP32; readout/sums use FP64. SM89 and tail-channel training additionally use FP64 geometry, fitting and first narrow projection. Each later interaction rebuilds its own live coefficients and retains its readout/parameters.

Ordinary periodic training defaults to `direct/batched`. Restore the previous recipe with:

```bash
--periodic-first-message moments --periodic-species-linear grouped
```

Both CLI switches require `--periodic-bonds` and are recorded in logs/checkpoint `operator_plan`. Batched species maps fall back when padding exceeds twice the atom rows.

Training adjoints default to degree order. `adjoint_layout="path"` was separately checked on C128/L3 Al/MgO; graph structure determines its smaller-batch tradeoff. `training_workspace="bounded"` or `--periodic-training-workspace bounded` tiles parameter gradients by 32 channels when a later unprojected message exceeds 64 MiB, recomputing messages for projection-weight gradients. It defaults to path order.

Training defaults to 128 quintic intervals matching values/slopes/curvatures. The four-layer C128 qualification used192 intervals. Cubic Hermite training can use 192 intervals; its large C128/L3 MgO checks passed, while a trained C64/L1 labeled small batch exceeded gradient/update limits and retains quintic interpolation.

With `joint_adjoint=True`, graphs with≥1024 atoms and≥16 bonds per atom may use receiver-CSR tangent messages and combine energy/force/stress parameter contributions in one later-layer bond traversal. Smaller batches use separate adjoints; `False` forces separate adjoints for all graphs.

## 5. Training

Configure a model with its intended trainability already set:

```python
configure_model(model, training=True, policy="generated", layout="packed")
model.train()
parameters = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(parameters, lr=1e-3)

optimizer.zero_grad(set_to_none=True)
out = energy_and_forces(model, pos, Z, batch, src, dst, shifts, cell, training=True)
loss = (out["energy"] - target_energy).square().mean() \
     + (out["forces"] - target_forces).square().mean()
loss.backward(inputs=parameters)
optimizer.step()
```

`training=True` retains force graphs and mixed derivatives; it does not call `model.train()` or change trainability. Restore checkpoint flags when returning from inference instead of enabling fixed base coefficients. If leaf-position loss gradients are needed, explicitly set `pos.requires_grad_(True)` and request the intended gradients. Parameter-only backward is the normal training route above.

`ForceTrainer` and the CLI expose layouts:

```python
trainer = ForceTrainer(
    model, train_loader, config=training_config, device="cuda", dtype=torch.float32,
    operator_plan="generated", generated_layout="fused_pack",
    backward_targets="parameters",  # other established trainer arguments unchanged
)
```

Train from preprocessed data, preparing data in the allocated compute task too:

```bash
mff-train --data-dir /task/data --dtype float32 \
  --channels 64 --lmax 3 --max-ell 3 --correlation 3 --num-interaction 3 \
  --route baseline --product-backend ictd-bridge-u --angular-basis ictd \
  --freeze-conv-tp-weight --operator-plan generated --generated-layout packed \
  --backward-targets parameters
```

Fixing TP coefficients is an explicit parameterization choice for new models, not a neutral optimization for arbitrary trainable checkpoints. `auto` preserves dtype and trainability. Explicit make_fx training capture uses reference mode under `auto`, separately from generated eager execution.

## 6. AOTI / LAMMPS

Prepare in Python:

```python
from mace_ictc.hp import prepare_for_export

model.eval().requires_grad_(False)
info = prepare_for_export(model, policy="generated", layout="fused_pack")
# Continue with the existing force make_fx -> torch.export -> AOTInductor pipeline.
# Optional preparation-only control: retain canonical U on its original device.
# info = prepare_for_export(model, policy="generated", reference_buffer_policy="device")
```

`layout=None` retains an explicit prior selection and defaults new models to packed. `dynamic=True` is default. Existing TorchScript e3nn submodules can specialize symbolic N; preparation reports offending module names. Set `e3nn.set_optimization_defaults(jit_script_fx=False)` before rebuilding/loading. Use `dynamic=False` only for an intentionally fixed-N export. The export CLI configures this before loading.

Preparation alone does not write a deployment package. Use the CLI for artifacts and LAMMPS metadata:

```bash
mff-export-aoti --checkpoint trained_model.pth --elements H,C,O \
  --device cuda --operator-plan generated --generated-layout packed \
  --avg-num-neighbors TRAINING_VALUE --embed-e0 --out /task/model.pt2
```

The CLI retains checkpoint weights, architecture and precision. `fused_pack` compiles fused copies into the new artifact; Python changes do not update old exports. Export preserves owned-energy inputs, dynamic N/E and message depth; `.meta` records requested layout. See [the package reference](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/lammps_user_mfftorch/README.md).

High-L preparation uses bounded implementations: L4/5 cor3 SC shares quadratic CG prefixes with sparse final couplings/analytic first adjoints; cor2 tails/non-scalar targets also use sparse export paths. High-L TP partitions input degrees and at most two paths, with 32-channel tiles at C≥32, retaining graph aggregation and geometry derivatives.

`reference_buffer_policy="auto"` retains original dense U on CPU after qualified single-device cor3 decomposition; `"device"` changes preparation residency, not exported operators. CLI: `--reference-buffer-policy auto|device`. No per-step transfer is introduced. Dense U retains checkpoint keys; only referenced factors/projections/frozen weights enter the export. Reprepare/re-export after parameter/U updates.

## 7. Coverage, defaults and fallbacks

Generated whole networks require Triton and NVIDIA CC≥8.0; `auto` selects reference PyTorch when devices do not qualify. Other requirements are CUDA FP32 including internal tensors, positive C/depth, nonnegative hidden/edge degrees with edge≥hidden, Cartesian ICTC, correlation 2/3 (1 compatible), native full-CG bridge-U, no interaction attention and no mixed cuEq modules. Inference requires frozen parameters; training requires fixed TP bases while radial/linear/SC trainability is preserved. Coverage does not imply faster execution for every workload.

### Unified configuration

Enable applicable strategies through one entry point:

```python
# Existing CUDA FP32 model; preserve its parameters and checkpoint keys.
info = configure_model(model, training=True, policy="generated")
print(info["selected"], info["counts"])
```

`wide_channel_policy` and `high_l_policy` default to `auto`. `generated` raises on unsupported coverage; `auto` reports reasons and may choose reference. Neither freezes parameters. Inference explicitly freezes the model and uses `training=False`.

| Component | Unified strategy |
|---|---|
| TP/messages/radial | Generated messages, live gates and radial recomputation with real gather/scatter and force derivatives |
| SC | Cor2 circuits; degree splitting for L4/5 training and L5-tail inference; bounded sparse cor3 at L4/5 |
| Channel/species matrices | Shared inference channel GEMMs; shared species GEMMs for C≥96, hidden/edge L≤3 and≤4 species |
| Aggregation | CSR for C≥96, hidden/edge L≤3, E≥4096 and average indegree≥16 |
| High-L TP | Streamed geometry at L4/5,C≥64; training/device-dependent tiles |
| Precision/parameters | Strict FP32, TF32 disabled; live SC/radial/linear weights and gradients |

These are mutually applicable schedules in one selector rather than optimizations to stack indiscriminately. Width-qualified species GEMMs avoid `[N,C,C]` replication/gradient scatter. Lower C retain previous schedules, independently of depth/correlation.

Disable just the two width optimizations with:

```python
configure_model(model, training=True, policy="generated", wide_channel_policy="auto")
# Restore the previous HP schedule for a controlled comparison.
configure_model(model, training=True, policy="generated", wide_channel_policy="off")
```

`high_l_policy="auto"` uses shared quadratic prefixes and sparse final couplings for L4/5 cor3, bounding monolithic cubic circuits. Cor2 retains circuits with degree splitting for training and L5-tail non-scalar inference. High-L C≥64 TP streams magnetic components. L4 training uses 32-channel tiles and inference its prior tiling; L5 cor2 training retains prior tiling and inference uses 32. L5 cor3 training uses 32; inference retains prior tiling on SM8.9 and uses 32 elsewhere. This selection was checked on 4090 D/A100 40 GB; actual benefit still depends on workload.

Sparse cor3 controls block size by coefficients per row. Original learning weights are projected live; training weights are not cached or coefficients truncated. TP/external features remain Cartesian, while SC retains its bridge-U/independent CG-prefix implementation.

```python
model = create_model(channels=128, lmax=5, correlation=3, num_interactions=3)
info = configure_model(model, training=True, policy="generated", high_l_policy="auto")
print(info["high_l_active"], info["counts"])
# Restore the preceding high-L schedules without replacing weights/checkpoints.
configure_model(model, training=True, policy="generated", high_l_policy="off")
```

Standalone SC uses the same policy. Pass `training=True` for bounded force-loss mixed adjoints and `high_l_policy="off"` for the preceding monolithic circuit. L≤3 defaults retain their existing route. Account separately for small-graph launch overhead and initial plan/JIT cost.

After qualification, original dense U/transposes for single-device L4/5 cor3 reside on CPU. Hot kernels use factored GPU constants; features, gates, learned weights and derivatives remain GPU FP32. Original buffers retain keys/shapes/dtypes/values, so `named_buffers()` can contain CPU and CUDA tensors. Reference/device policies restore device buffers, including differentiable-species reference routes. Generated export retains CPU U; checkpoint/fallback export restores device residency.

```python
# Same default one-call HP strategy, including qualified high-L memory savings.
configure_model(model, training=True, policy="generated")
# Retain conventional device buffers for external tooling or a control run.
configure_model(model, training=True, policy="generated", reference_buffer_policy="device")
# Standalone SC has the same escape.
configure_symmetric_contraction(sc, training=True, reference_buffer_policy="device")
```

Initialized process groups and DDP/DataParallel wrappers retain device buffers. Configure after wrapping; choose `device` before wrapping a model currently holding CPU constants. Frequent switching between discrete-species HPX and differentiable-attribute reference calls can transfer constants, so use `device` for that pattern. `prepare_for_export` accepts the same residency override.

Measure prepared Python, standalone `.pt2` and LAMMPS process peaks separately. Eager constant savings are not automatically the peak savings in exported processes. Eager CSR differs from prepared Triton export messages. Generated U reconstruction remains checked; failures raise rather than disguising a reference fallback as generated coverage.

```python
# Keep the established default; auto reports unsupported-model reasons.
info = configure_model(model, training=True, policy="auto", layout="packed")
# Opt in to fused copies on a qualified model.
info = configure_model(model, training=True, policy="generated", layout="fused_pack")
# Revert only the HP layout.
configure_model(model, training=True, policy="generated", layout="packed")
# Revert the eager operator recipe.
configure_model(model, training=True, policy="reference")
```

Training CLI reference: `--operator-plan reference`. Checkpoint/export retention: `operator_plan="checkpoint"` or `--operator-plan checkpoint`. `prepare_for_export(...,policy="checkpoint")` retains the current checkpoint route rather than undoing already-prepared deployment callables; reload the original checkpoint for a clean route. `fused_pack` remains optional; `packed` is default.

## 8. Separately qualified advanced combinations

Cor2/reduced-CG is outside current auto coverage. The lower-level `set_mace_backbone_plan` remains available for explicitly qualified combinations:

```python
from mace_ictc.models.operator_plans import set_mace_backbone_plan

set_mace_backbone_plan(
    model, bond_first=True, angular_backend="triton_full", path_assembly="concat",
    edge_fusion="triton_remat", activation_fusion=True, compact_contraction=True,
    factorized_circuit=True, streamed_gates=True, generated_message=True,
    generated_second=True, fused_harmonics=True, fold_frozen_path_weights=True,
    shared_channel_gemm=False, edge_chunk_size=65536, gate_cache_bytes=0,
    generated_layout="packed",
)
```

Module counts do not establish kernel coverage or correctness. Qualification includes FP32 energy/forces, atomic reference energies, all force-loss parameter gradients and reconstruction of the actual saved U span. Low-level choices do not bypass high-level support/trainability requirements.

## Low-order derivatives and graph-message scheduling

At L≤3, standalone `EdgeTensorProduct` selects kernels by requested first/mixed gradient roles. Edgewise double-backward retains native packed buffers and direct writes rather than passing through graph-layout conversions and atomics. Geometry/higher derivatives retain differentiable reference expressions. Fixed base coefficients and live radial gates preserve their semantics.

Whole networks expose `message_schedule`, default `"native"`:

```python
# Configure existing models without changing weights or architecture.
configure_model(model, training=True, policy="generated", layout="fused_pack",
                message_schedule="roles")
configure_model(model, training=False, policy="generated", layout="fused_pack",
                message_schedule="roles")

# Restore message scheduling; other SC/high-L/width policies remain independent.
configure_model(model, training=True, policy="generated", message_schedule="native")
```

`roles` uses native Cartesian coordinates and gradient-role CUDA adjoints. The retired `compact` coordinate switch is rejected; this is separate from standalone TP `execution="legacy"`. Explicit role scheduling covers hidden/edge L≤3. High-L retains native/high-L/export routes. Experimental canonical access, multi-warp and grouped schedules are not default recommendations.

For callers holding native 2-D buffers:

```python
from mace_ictc.hp import PackedGraphMessage

op = PackedGraphMessage.create(channels=64, input_lmax=3, edge_lmax=3,
                               cartesian_schedule="native", reduction="csr")
# x: [N, C*(L_in+1)**2], magnetic then channel within each degree
# sh: [E, (L_edge+1)**2]; g: [E, op.gate_width]
# src/dst: [E] int64 CUDA, valid, repeated or unsorted node indices
# output: [N, op.output_width], paths retained, EdgeTensorProduct.ir_mul layout
out = op(x, sh, g, src, dst)
grad_x, grad_g = torch.autograd.grad(out, (x, g), output_cotangent)
```

Wrap existing fixed coefficients with `PackedGraphMessage(tp,input_lmax=...,edge_lmax=...)`; `create` initializes unit fixed bases. `cartesian_schedule="native"` is the supported coordinate scheme. This eager CUDA FP32 interface supports ordinary/mixed autograd and is not a direct AOTI wrapper. Dictionary `GraphMessage` remains available for `[N,C,2l+1]` blocks. Edge-only throughput is distinct from complete energy/force throughput.

## Device CSR for large graphs

Explicit CSR/device grouping controls forward reduction; established first/mixed adjoints remain in place. C64/L3/50-neighbor graph-message checks improved that operator with similar memory, but whole-network paired-process inference gains were not stable. Treat these as explicit tuning choices rather than replacing defaults for every C/L/GPU.

```python
configure_model(model, training=False, policy="generated", layout="fused_pack",
                message_schedule="roles", graph_reduction="csr",
                topology_backend="device", csr_accumulator_limit=24)
configure_model(model, training=True, policy="generated", layout="fused_pack",
                message_schedule="roles", graph_reduction="csr",
                topology_backend="device", csr_accumulator_limit=24)

op = PackedGraphMessage.create(channels=64, input_lmax=3, edge_lmax=3,
     cartesian_schedule="native", reduction="csr", topology_backend="device",
     csr_accumulator_limit=24)
out = op(x, sh, g, src, dst)
```

`graph_reduction="auto"` retains width/high-L selection; `atomic/csr` explicitly selects forward. Default `topology_backend="native"` uses stable sorting; `device` counts/builds/groups current GPU indices per call, including unsorted/repeated nodes. It caches no graph, features or learned values. Sorted inputs preserve order; unsorted within-node order may vary under numerical tolerances. `csr_accumulator_limit=None` retains existing tiling; positive values bound accumulators. Reference mode bypasses device fast paths.

These choices preserve architecture, dtype and trainability. Coverage remains eager CUDA FP32 rather than added AOTI qualification. Experimental source-fused reverse, cross-degree fusion and persistent warps lacked consistent benefits and remain outside defaults.

## Native-basis boundaries

Forward/backward/training preserve ICTC angular coordinates and CG/SC conventions, without switching TP to an STF subset selected by z-index count. Existing direct mixed writes, gradient-role kernels, packed buffers, radial pages and width/high-L plans remain. `compact_contraction` names SC compression, not the retired coordinate change.

`configure_model(...,message_schedule="roles")` clears old experimental flags/coordinate caches while preserving weights, architecture, dtype and trainability. Explicit retired `compact` requests raise.

Optional `csr_slice_search=True` uses lower/upper bounds to restrict chunk traversal when stable node-grouped original edge IDs are monotone. Device grouping uses it only after confirming sorted inputs; otherwise it scans fully. CG, coordinates, paths and derivatives are unchanged. It defaults off and needs workload qualification.

## Indexed SC species weights

`configure_model(...,species_schedule="indexed")` and `configure_symmetric_contraction(...,species_schedule="indexed")` select per-node element-coefficient reads for L≤3 native full-CG circuits. They retain CG polynomials/live weight banks while avoiding per-element `nonzero`, grouping and full writeback. No features/groups/learned weights are cached across calls. First, parameter and mixed derivatives remain available.

Default `grouped` retains prior execution. High-L/partitioned/sparse SC keep their existing plans. Inspect `indexed_species_circuits` or standalone `indexed_species_active`; `reference` clears indexed selection. `node_type_idx` must be same-device int64 `[N]` within bank range. Attributes-only calls retain differentiable-species semantics.

This switch does not alter radial pages or gate-cache budgets. Validate full-model energy/forces/gradients/time/memory separately. It does not capture whole-network execution in a CUDA Graph.

## Native geometry and edge pages

Generated CG tables retain the original sparse-TP `1e-12` numerical-zero rule. Removed L3 construction residuals were around `1e-16`; bases, reference projections and learning weights remain unchanged.

`geometry_schedule="auto"` retains existing plans; `streamed` computes native geometry by input components in first adjoints to limit live temporaries; `native` restores preceding order.

Standalone graph operators already holding all gates can use larger chunks:

```python
op = PackedGraphMessage.create(
    channels=64, input_lmax=3, edge_lmax=3,
    reduction="csr", topology_backend="device", csr_accumulator_limit=24,
    csr_slice_search=True, geometry_schedule="streamed",
    edge_chunk_size=1_048_576,
)
y = op(x, sh, gates, src, dst)
```

Whole-network training can select the same geometry/chunking:

```python
configure_model(
    model, training=True, policy="generated", layout="packed",
    message_schedule="roles", graph_reduction="csr", topology_backend="device",
    csr_accumulator_limit=24, csr_slice_search=True,
    geometry_schedule="streamed", message_chunk_edges=1_048_576,
)
```

Memory-oriented force inference retains smaller streamed gates:

```python
model.eval().requires_grad_(False)  # Explicitly freeze the inference model.
configure_model(
    model, training=False, policy="generated", layout="packed",
    message_schedule="roles", graph_reduction="csr", topology_backend="device",
    csr_accumulator_limit=24, csr_slice_search=True,
    geometry_schedule="streamed", message_chunk_edges=65_536,
    gate_cache_bytes=0,
)
```

`message_chunk_edges=None` retains existing per-layer chunks; positive values override them. Larger full-gate training/standalone pages reduce launches, while larger streamed-inference pages enlarge gate temporaries. These eager tradeoffs do not imply exported-package performance.

## Training gate storage and mixed-adjoint tiles

`training_gate_schedule` changes intermediate retention within the same Cartesian/full-CG formulas:

| Value | Behavior |
|---|---|
| `"materialized"` | Default, established training route |
| `"cached"` | Retain current-forward gates; first backward retains narrow radial cotangents and mixed backward recomputes gate gradients by page |
| `"recompute"` | Additionally recompute forward gates by page during backward |

The optional routes trade recomputation/GEMMs for memory, without guaranteed speed gains. `message_chunk_edges` controls pages. Inference-only `gate_cache_bytes` must be zero during training. Training `cached` stores the current tape's complete gates independently of that inference budget.

```python
info = configure_model(
    model, training=True, policy="generated", layout="fused_pack",
    message_schedule="roles", species_schedule="indexed",
    graph_reduction="csr", topology_backend="device",
    csr_accumulator_limit=24, csr_slice_search=True,
    geometry_schedule="streamed", message_chunk_edges=65_536,
    training_gate_schedule="cached",  # Lower memory with added recomputation cost.
)
```

Coverage is eager CUDA FP32, hidden/edge L≤3, fixed TP coefficients and live radial parameters. Parameter identities/trainability/state keys and CG/SC polynomials remain unchanged. Mixed adjoints include harmonic-coordinate cotangents; higher-graph requests retain differentiable reference expressions. Paged training is separate from AOTI/inference performance.

Omitting the switch on reconfiguration or selecting `reference` restores `materialized`. Inspect returned schedule and `counts["paged_training_gates"]`.

`mixed_channel_tile=32/64` controls only generated mixed second-TP tiling, without changing forward/first-backward tiles or adding gate recomputation. Default `None` retains prior choices;0 requests one full-channel tile. It is an independent L≤3 training choice; omitting it on reconfiguration clears previous overrides.

## Radial checkpointing and per-layer gates

`radial_checkpoint=True` uses non-reentrant checkpointing for radial MLP activations. Full-gate routes checkpoint the entire `fc`; streamed routes checkpoint hidden layers while retaining the gate schedule's last projection. Layout temporaries are released before allocating returned tensors. The option defaults off and preserves parameters, precision and formulas.

`training_gate_schedule` accepts a tuple/list with one entry per interaction; a string applies to every layer. A separately checked two-layer C128/L3 tradeoff is:

```python
configure_model(
    model, training=True, policy="generated", layout="fused_pack",
    message_schedule="roles", species_schedule="indexed",
    graph_reduction="csr", topology_backend="device",
    csr_accumulator_limit=24, csr_slice_search=True,
    geometry_schedule="streamed", message_chunk_edges=1_048_576,
    mixed_channel_tile=64,
    training_gate_schedule=("cached", "materialized"),
    radial_checkpoint=True,
)
```

The first layer retains gates and recomputes gate gradients; the second keeps the established route. Both radial MLPs rematerialize activations, adding work in exchange for memory.

This is eager CUDA FP32 L≤3 training. Capture requests raise; compiled/proxy/functorch, CPU and non-FP32 radial calls retain ordinary computation. Reconfiguration without the flag, inference or reference clears it. Parameter/state identities remain. Match the schedule tuple to actual depth.

## Message layout for energy/force inference

`inference_message_layout="degree"` directly generates degree-segmented messages for subsequent linears, and the first force adjoint reads that layout. Angular polynomials, CG/SC, parameters and precision are retained. Degree feature slices use one split, with a single merge of nonoverlapping gradients.

A separately checked A100 two-layer/correlation 3/N8192/50-neighbor recipe is:

```python
# Explicitly freeze the dedicated inference model.
model.eval().requires_grad_(False)
configure_model(
    model, training=False, policy="generated", layout="fused_pack",
    message_schedule="roles", species_schedule="indexed",
    graph_reduction="csr", topology_backend="device",
    csr_accumulator_limit=24, csr_slice_search=True,
    geometry_schedule="streamed", message_chunk_edges=81_920,
    gate_cache_bytes=5 * 1024**3,
    inference_message_layout="degree",
)
```

`gate_cache_bytes` is a per-interaction budget, not a total-network cap. Pages, budget and graph size determine peaks. Zero recomputes gates by page for capacity-oriented execution.

The optional degree layout requires eager CUDA FP32, hidden/edge L≤3 and `fused_pack`. Explicit training/capture/high-L requests raise. Existing streamed frozen-gate conditions remain; unsupported tensor/parameter contexts retain ordinary computation and higher derivatives retain differentiable formulas. Backward does not overwrite cached gates, preserving retained-graph reuse. Reconfiguration without this option, reference or training clears it.

### Force-adjoint channel tiles

`inference_adjoint_channel_tile="auto"` is default; explicit64 is also available. It tiles the frozen-gate first adjoint only when feature gradients are needed. First-layer geometry/gate adjoints and forward remain unchanged, with no extra intermediate buffers. Harmonic gradients reuse output storage; floating merge order can change.

Values are `"auto"`,0 (preceding schedule),32 and64. Auto disables itself for training; explicit32/64 cannot use `training=True`. The switch preserves trainability and higher-order fallbacks. Omitting it resets to auto;0 or reference clears tiles. Capacity/speed-oriented runs keep their respective gate budgets independently.

The bounded auto rule currently targets A100/RTX 4090 D, degree layout, streamed geometry, role adjoints, E≥4096, C128–256 and maximum input/output angular widths 7 (L3). It selects 64 when the source-level live-value estimate `ceil(C/32) * max(2*input_width + output_width + 3)` is≥144. This estimate is not a hardware register count.

Both devices use the same structural rule. Qualification permits up to 5% timing regression for C192 on 4090 D without relaxing memory/numerical limits. Ordinary 4090/other Ada devices are not in that automatic allowlist. Selection reads metadata without online tuning, allocation or synchronization; unknown devices/loads/widths keep the preceding route, and N changes reuse kernels. This inference tile rule is distinct from the broader native LAMMPS device support.

### Frozen SC basis fusion and weight reuse

`configure_model(..., training=False, species_schedule="indexed")` enables
`inference_sc_fusion=True` by default. For the supported eager CUDA FP32
indexed-species SC plans, the generated forward and first feature-adjoint
kernels read the original features and write the original block-flat layout.
Basis transforms and channel packing are evaluated inside those kernels, so
the separate basis GEMMs and packing temporaries are unnecessary.

The plan determines the input/output angular dimensions and polynomial order;
the kernels do not assume a fixed channel, atom or species count. All basis
coefficients are retained at the resident dtype. Learned coefficients remain
runtime operands. Trainable banks and higher derivative graphs keep the
ordinary differentiable expression. Unsupported contexts retain their
existing route. Set `inference_sc_fusion=False` to restore separate SC transforms.

Frozen projected SC banks and folded TP path scales are reused across calls.
The cache checks parameter identity, storage, dtype/device and PyTorch tensor
versions. Use `load_state_dict` or updates such as `with torch.no_grad():
parameter.copy_(value)`; these invalidate the cached weights. Direct `.data`
mutations bypass PyTorch version tracking and are outside this cache contract.
Re-enabling SC parameter gradients discards its projected-bank cache.
No feature, coordinate, species partition or topology is cached by these changes.

Performance and capacity modes both retain the fused SC route. Their existing
gate budgets remain independent: `gate_cache_bytes=0` recomputes gate pages,
while a positive budget can retain them for force inference. Energy-only calls
without an adjoint no longer retain unused gate pages. These are eager-path
changes; existing exported packages require a separate re-export and validation.

### Frozen pair-dependent radial tables

`mace_ictc.models.periodic.pair_radial.fit` constructs the radial bank used by
two-interaction foundation adapters with a compact `core`, `atomic_numbers`,
and an optional original `radial_embedding` and `density_functions`. The
adapter must be frozen with `eval().requires_grad_(False)`; active elements
are indices into its complete element bank on the same device.

For Agnesi transforms, only pairs with exactly equal mean covalent radii in
the FP64 fitting dtype share coefficients. Nearby values are kept separate;
there is no tolerance, quantization, or change to element-conditioned node
weights or ZBL. Each distinct radial function retains the original
endpoint-constrained interpolation, FP64 fitting and FP32 coefficient storage.
The returned `pair_ids` maps active element pairs to their stored tables.

The fitter allocates each bank in its final storage and fills it directly,
avoiding a second complete bank during a list/stack conversion. `layout`
reports the number of stored tables and coefficient bytes. The control
option `share_pairs=False` retains separate symmetric pair tables with the
same arithmetic. The caller owns the graph schedule, force assembly, and
the original-network fallback for distances outside the fitted range.

Polynomial CUDA and Triton kernels use 64-bit coefficient offsets so large
banks do not wrap signed 32-bit addresses. Feature arithmetic is unchanged.

`plan_pair_storage(radii, widths, cache_bytes=512 << 20)` selects `table` or
`live` before allocating a bank. It estimates the FP32 coefficient bytes from
exact FP64 Agnesi means, fitted intervals, degree and stored output widths.
An optional `device_memory_bytes` caps this budget at one eighth of device
memory. The caller can override the budget and supplies the exact-network
route for `live`. This decision uses model/element metadata and the explicit
memory budget; it does not use an atom-count threshold or benchmark results.
The budget covers fixed coefficients, while both routes also need transient
message and force buffers. The OMat adapter below supplies both runtime routes.

## Official OMat frozen inference

Install the `hp` and `conversion` extras to load native OMat checkpoints. The
adapter preserves the full element bank, original Agnesi transform, both
learned density functions, E0 and ZBL. It currently supports the single-head,
two-density-interaction OMat architecture, with an input cutoff and Bessel
radial basis. Unsupported architectures raise an error. Native checkpoints
are pickled modules; load only files you trust.

```python
from mace_ictc.hp import PeriodicGraph, load_omat, prepare_omat_inference

model = load_omat("mace-omat-0-medium.model", device="cuda")
graph = PeriodicGraph.from_directed(numbers, batch, source, receiver,
                                    lattice_shifts, device="cuda")
plan = prepare_omat_inference(model, graph)  # mode="auto"
result = plan(positions, cells)
# result: FP64 energy[B], FP64 interaction_energy[B], FP32 forces[N,3]

# Rebuild all topology/species state when a neighbor list or composition changes.
plan = plan.with_graph(new_graph)
result = plan(new_positions, new_cells)
```

Positions `[N,3]` and cells `[B,3,3]` are matching FP32 or FP64 CUDA tensors. FP64 geometry is subtracted before FP32 feature evaluation. The graph must
contain each directed bond and its reverse, with integer lattice shifts, and
cover all interactions required by the checkpoint. Coordinates and cells may
change between calls while that neighbor list remains valid. The caller owns
neighbor construction and list validity. Models and graph plans are frozen;
rebuild a plan after changing weights. This interface computes first coordinate
derivatives for forces and optional global stress (`stress=True`), not force-training mixed derivatives.

`auto` uses bounded workspaces by default with a 1 GiB coefficient budget
(512 MiB with `bounded_workspace=False`), capped at one eighth of device memory. The choice uses model dimensions and
active element identities, without atom-count thresholds or comparison timings.
Auto first considers expanded gate tables, then narrow hidden tables, and
otherwise uses direct half-bond messages with original radial networks and
packed species GEMMs. Expanded-table selection reserves half the requested
budget for preparation storage; narrow tables may use the full budget. Equal
Agnesi pair means share coefficients by exact equality. All other species
weights and ZBL remain distinct. `mode="live"` explicitly disables tables;
`mode="table"` and `mode="hidden"` override automatic selection. The budget bounds coefficients,
not total runtime memory. Short bonds below `lower` (default 0.05 Angstrom) use
direct evaluation with the same weights. `plan.diagnostics()` reports the
preparation choice, coefficient bytes and retained elements.

Expanded radial tables with bounded workspaces default to
`moment_edge_schedule="indexed"`. The first-message force adjoint caches each
node page's incident half-bond IDs, deduplicating bonds whose two endpoints are
in that page. Pages still execute in the original order, and the per-bond
arithmetic, FP64 energy and force assembly are unchanged. Index storage is at
most two entries per half bond and is rebuilt with each new graph. Use
`moment_edge_schedule="scan"` or `--hpx-moment-edge-schedule scan` to restore
full-edge scans per page. This schedule is for frozen first-derivative inference.

Execution is dynamic, without CUDA Graphs, TF32 or reduced-precision
compensation. Atomic energy, layer energy, ZBL endpoint and graph sums use
FP64; force endpoint assembly also uses FP64. Feature and direct radial math
use native FP32. Generated kernels are built for the active CUDA device and
require SM80 or newer; no A100-specific cubin is shipped. Run with autocast and
`inference_mode` disabled; `no_grad` around the call is supported.

The installed `mff-omat-infer` command evaluates one supplied graph:

```sh
mff-omat-infer model.model graph.npz prediction.npz \
  --hpx-frozen-mode auto --hpx-radial-cache-bytes 536870912 \
  --min-bond-distance 0.05
```

The input NPZ contains `positions`, `numbers`, `batch`, `source`, `receiver`,
`units` (integer lattice shifts) and `cell` with the shapes above. The CLI loads
geometry as FP32. The output contains energy, interaction energy, atomic energy,
forces and JSON diagnostics. Checkpoint
conversion and execution use only installed library modules; no benchmark
directory, preconverted parameter map or experiment environment is required.
