# Changelog

## 0.2.0 (2026-12-30)

- Update ordinary, OMat-0 and MH-1 frozen execution with shape-aware messages,
  fused node/readout paths and bounded multi-element projection workspaces.
- Extend the fast complete-block schedules to automatic inference while retaining
  paged and distributed fallback paths and their memory budgets.
- Improve native LAMMPS full-graph admission and multilayer page planning,
  retaining the existing page-activation fix and wide-index support.
- Accelerate complete energy-and-force training through live species packing,
  radial projection reuse and joint mixed adjoint updates.
- Make validated CPU half-bond preprocessing the default OMat training dataset
  route. Keep directed input selectable and preserve custom raw batches.
- Support fresh e3nn model copies without mutating their source objects or global
  JIT settings. Preserve original canonical parameter and checkpoint conventions.
- Add the OMat training example, bilingual data-preparation/recovery guidance,
  and regression coverage for the updated inference and training paths.

The distribution remains `ictc-o3-hp` and the Python namespace remains
`mace_ictc`. Neural features use FP32, with FP64 energy accumulation including
offsets and ZBL. The dynamic paths do not require CUDA Graph capture, TF32 or
BF16 compensation. Benchmark materials and development history are maintained
separately from this release repository.

## 0.1.0 — 2026-12-11

First public release of MACE-ICTC-HPX (High Performance Extreme).

- Intrinsic Cartesian operators, generated GPU kernels and force-loss training adjoints.
- Dynamic energy, force and stress evaluation with FP64 scalar-energy accumulation.
- Ordinary MACE-compatible models and dedicated MH-1 and OMat-0 training and inference adapters.
- Memory-bounded inference, paging and rolling execution for supported multilayer models.
- A native LAMMPS interface with neighbor updates, global virials and distributed multi-GPU execution.
- English and Chinese manuals, runnable examples and public correctness tests.

The Python distribution remains `ictc-o3-hp`, and imports remain `mace_ictc` for
checkpoint compatibility. Python wheels contain the Python library and its JIT
sources. The source distribution and repository also contain the native LAMMPS
integration, manuals, examples and tests.

New HPX implementations retain the PolyForm Noncommercial 1.0.0 license.
Existing MIT permissions and third-party notices are retained as described in
`LICENSE_SCOPE.md`.

### Multilayer paging fix — 2026-12-13

Ordinary models with three or more interaction layers now initialize page
activation state before the first page is loaded. This fixes an
`AttributeError` for `_page_states` during paged inference. Regression tests
cover three through eight layers with host and device state storage.
