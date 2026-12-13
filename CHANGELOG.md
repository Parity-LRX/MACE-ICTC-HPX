# Changelog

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
