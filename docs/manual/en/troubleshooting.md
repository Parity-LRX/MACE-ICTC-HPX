# Troubleshooting

English · [简体中文](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/troubleshooting.md) · [Manual](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/README.md) · [Build](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/installation.md) · [LAMMPS](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/lammps.md)

## 1. Retain the relevant evidence

Record the launch command, input, checkpoint source/architecture, versions, GPU/rank binding and original logs. Start with `run 0` at a matched configuration before increasing steps or size.

```bash
python -c 'import sys,torch,mace_ictc; print(sys.executable); print(mace_ictc.__file__); print(torch.__version__,torch.version.cuda)'
"$HPX_LMP" -h
"$HPX_MPIEXEC" --version
"$CUDA_HOME/bin/nvcc" --version
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
```

Collect only relevant environment settings; avoid copying credentials from a complete process environment into public issues.

## 2. Build failures

| Error/symptom | Likely cause | Action |
|---|---|---|
| CMake does not recognize `PKG_USER-MFFTORCH` | Sources copied without both package-list registrations | Run installer `--apply`, then reconfigure |
| `Unrecognized pair style 'mff/torch/kk'` | Old binary or missing Kokkos/package build | Check the actual `HPX_LMP` and `lmp -h` |
| `native_periodic requires a build with MFF_ENABLE_PERIODIC_HP` | Native mode was not enabled | Configure `MFF_ENABLE_PERIODIC_HP=ON` and rebuild |
| Missing `torch/torch.h` | Incorrect Torch CMake prefix | Obtain `torch.utils.cmake_prefix_path` from the matching CUDA Python |
| Missing `Python.h` / `Development.Embed` | Missing matching Python development headers/libpython | Use a development-capable environment and check `Python3_EXECUTABLE` |
| Unsupported `compute_89` / `sm_89` | Actual nvcc is too old | Explicitly set CUDA toolkit, compiler and Kokkos architecture |
| `nvlink ... libcudadevrt.a ... newer than toolkit` | Static runtime from another environment | Align toolchain and library search order; inspect Conda MPI and `-L` paths |
| `Could NOT find MPI` despite installed MPI | MPI configure/link test failed | Read CMake test logs; explicitly select compiler/launcher |
| `MKL_INCLUDE_DIR-NOTFOUND` in Torch targets | Required MKL headers not found | Supply real headers/libraries or complete the environment |
| `override does not override` | Pair sources/CMake/core ABI mismatch | Reinstall current package and CMake files; default GPU/host staging does not need optional device Pair callbacks |

Use a new build directory when changing CUDA/SM, MPI or C++ compiler. Retain failed logs to distinguish source, compiler and linker problems.

### Shared libraries

If `libtorch.so`, `libpython3.x.so`, `libcudart.so` or NVIDIA wheel dependencies are missing, inspect the matching build/runtime environment:

```bash
ldd "$HPX_LMP"
python -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent/"lib")'
```

If existing CUPTI/NCCL libraries are not resolved by the linker, add their actual paths as needed:

```bash
-D CMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,/path/to/site-packages/nvidia/cuda_cupti/lib -Wl,-rpath-link,/path/to/site-packages/nvidia/nccl/lib"
```

These are environment-specific linking settings. Keep library versions consistent with the PyTorch wheel.

## 3. Python imports and checkpoints

| Error/symptom | Action |
|---|---|
| `No module named mace_ictc` | Check embedded/build interpreters and all-node installation/`PYTHONPATH` |
| Wrong checkout imported | Inspect `mace_ictc.__file__`; isolate the environment and source path |
| Missing MACE/e3nn classes | Install compatible conversion dependencies for serialized native models |
| Legacy e3nn CodeGen buffer error | Use `load_foundation_checkpoint` and retain the source model |
| `ScriptFunction cannot be pickled` | Use demo state dicts for ordinary generated examples; see [MH-1 packaging](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/mh1.md#8-package-fine-tuned-weights-as-a-native-model) for native foundation models |
| `Checkpoint architecture is ..., requested ...` | Match explicit `model_kind` to checkpoint architecture |
| Head absent | Inspect `heads` and select an existing name |
| Missing `fitted_E0.csv` | Ordinary checkpoint lacks embedded E0; provide the baseline defined by training/conversion |

Arbitrary zero E0 changes total-energy targets even though coordinate derivatives remain unchanged.

## 4. Native option errors

| Error fragment | Meaning/action |
|---|---|
| `cutoff ... must match model cutoff` | Use the checkpoint cutoff |
| `radial_lower must be positive and smaller` | Require `0 < radial_lower < cutoff` |
| `receiver_workspace must be auto, compact or full` | Correct spelling/value |
| `channel_projection must be auto, triton, cublas or legacy` | Check spelling; reinstall the package and rebuild an older LAMMPS binary |
| `channel_projection applies to ordinary-model native inference` | MH-1 and OMat-0 accept only `auto` |
| Active degree workspace conflicts with `channel_projection triton` | Explicit yes activates only for C≥128 divisible by 64; select projection `auto/cublas/legacy` or workspace `no/auto` |
| An older executable rejects `degree_workspace auto` | Reinstall/rebuild the matching C++ package; the older executable retains its original yes/no default behavior |
| `mpi_staging must be gpu, kokkos or host` | This is a pair setting, separate from CUDA-aware MPI |
| `mpi_forward_pack must be yes or no` | Supply `yes/no` |
| `mpi_mode must be layer or halo` | Layer exchange is the default |
| `depth disagrees with the native checkpoint` | Omit explicit depth or match the checkpoint |
| Native options treated as invalid base arguments | Put them after `native_periodic`, with one value per key |

Python CLI `--hpx-*` options are not LAMMPS pair keys. An unused input variable also does not affect the adapter.

## 5. Atom maps, Newton and neighbors

For `needs an atom map`, set `atom_modify map array` before `read_data`/box creation. Consider `hash` for sparse widely spaced IDs, validating its overhead.

For `requires newton pair off` or full-list Newton errors, use the wrapper's `neigh full newton off` and check for later input overrides.

For incorrect initial energy, inspect type/element order, head, units, E0 and masses/atomic numbers. Matching array shapes alone does not validate chemical mapping.

`radial_lower` retains short bonds. Check structures and integration while preserving original-radial fallback.

## 6. Pressure/stress

`provides global virial and per-atom energy` indicates a request for unsupported per-atom virial or physical caches. Use global pressure; `pe/atom` remains supported.

When signs differ from Python stress, convert units/signs and remove kinetic pressure. Use `compute pressure NULL virial` for the potential contribution.

## 7. Multiple-rank failures and boundary forces

Check in order:

1. Matching MPI build/launcher and correct GPU assignment.
2. Host-staged transport with `gpu/aware off`.
3. Actual native mode, checkpoint depth and `mpi_mode layer`.
4. Owned/ghost rows, send lists and migration.
5. Owned-only energy and reverse ghost forces.
6. Energy/forces at identical single/multiple-rank configurations.

`mpi_staging kokkos requires ... callbacks` means optional device Pair ABI qualification failed. Select default `gpu` or `host`; CUDA-aware MPI is not required.

`HPX ... packet exceeds MPI int ABI` means a packet exceeds the count ABI. Reduce rank load or adjust decomposition/communication splitting. Wider tensor addresses do not increase that ABI.

## 8. Memory and speed

| Symptom | Inspect first |
|---|---|
| One GPU uses much more memory | Binding, owned/ghost imbalance, subdomain shape and density |
| Huge ghost count in a small cell | Halo mode/depth expansion; inspect layer mode |
| Slow first call | Loading, basis/plan preparation and JIT; separate startup from steady time |
| Growing reserved memory | Dynamic dimensions and fragmentation; distinguish allocated, reserved and NVML |
| Slower with diagnostics | Synchronization, graph/packet checks and logging |
| Changes after C/N changes | Tiling, workspaces, neighbors, active species and selected plans |

N need not be padded to a multiple of128, and channel tails do not require different weights. Optional tile qualifications are separate from input divisibility.

Angular features use compact `2l+1` coordinates. Peaks also include paths, radial/SC states, adjoints and communication; hidden features alone do not determine total memory.

## 9. Numerical comparison

Use identical weights, physical coordinates/cell, periodic images, elements/head/E0 and complete neighbors. Check:

- Whether reference/deployment actually use the same FP32/FP64 geometry.
- Matching ZBL, density, scale/shift and E0.
- Whether free trajectories have diverged through chaotic dynamics; long-time coordinate differences are not pointwise force rounding errors.
- Equivalent coordinates differing by integer lattice vectors.
- Whether the error budget accounts for scale and reduction length rather than treating epsilon as a universal absolute tolerance.

Retain absolute errors, scales and predefined limits. Investigate geometry/mapping/output conventions before revising a failed criterion. Training also requires force-loss gradients with respect to original parameters.

## 10. API-specific errors

`Prepare a new periodic plan after updating frozen model parameters`: rebuild the frozen plan after updates. Use a live `training=True` plan during training.

`Expected a matching periodic graph ... supported dtype`: check graph, geometry, device, atom count, batch and dtype. Training inputs are FP32; qualified frozen geometry plans additionally accept FP64. Position/cell dtypes must match.

`The backbone is outside the native periodic inference configuration`: generated operators and frozen adjoints have different coverage. Use supported checkpoints when requiring native mode, or `native_inference='auto'` for the general periodic example.

`Full forces require autograd`: follow the interface's grad/no-grad contract rather than using `torch.inference_mode()` for an autograd force path.

`Use no_grad for periodic energy-only inference`: follow energy-entry execution-mode requirements.

For MH-1 multi-head dtype or serialization errors, follow the [dedicated chapter](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/mh1.md), including FP32 process defaults and native model packaging.

## 11. Updates appear ineffective

Python edits do not change objects already loaded in a process; C++ edits do not change existing binaries; source edits do not change old `.pt2` exports. Update each applicable artifact and start a fresh process from an identified version, then compare the same configuration.
