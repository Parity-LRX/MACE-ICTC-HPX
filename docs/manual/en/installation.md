# Installation and Build

English · [简体中文](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/installation.md) · [Manual](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/README.md) · [Next: Python and models](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/python.md)

## 1. Software components

The HPX Python library, LAMMPS C++/Kokkos extension and deployment Python interpreter must form a compatible environment.

| Component | Purpose | Configuration used here |
|---|---|---|
| Python | Model loading, HPX scheduling and training | Project requirement: Python ≥3.10 |
| CUDA PyTorch | Tensors, autograd, CUDA operations and LibTorch | Project requirement: PyTorch ≥2.7; validation used 2.7.1 |
| Triton, Ninja | Generated CUDA operators and extension compilation | Included in `.[hp]` |
| e3nn | Basis/model compatibility | Validation used 0.5.9 |
| MACE | Loading/converting native MACE, MH-1 and OMat checkpoints | `.[conversion]`; validation used 0.3.16 |
| CUDA toolkit | `nvcc`, CUDA headers and build tools | Select for the target GPU and PyTorch environment |
| C++ compiler | LAMMPS, LibTorch and CUDA host code | Validation used GCC 11.4 with C++17 |
| MPI | Multiple LAMMPS ranks | Use the same MPI for compilation and launch |
| LAMMPS/Kokkos | MD, domains, neighbors and device atom data | This recipe targets 22 Jul 2025 Update 5 |

The CUDA driver, runtime libraries shipped with a PyTorch wheel and an external `nvcc` are separate components. `torch.version.cuda` reports the PyTorch build version; `nvcc --version` reports the extension compiler version. Check both and the target SM before building. See [validation](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/validation.md) for exact versions and coverage.

Later LAMMPS versions may change C++/Kokkos requirements. Consult the [official Kokkos documentation](https://docs.lammps.org/Speed_kokkos.html) and use the Kokkos version shipped with the chosen LAMMPS release.

## 2. Create an isolated Python environment

```bash
git clone https://github.com/Parity-LRX/MACE-ICTC-HPX.git
cd MACE-ICTC-HPX
export HPX_ROOT="$PWD"

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
# Install CUDA PyTorch for the target GPU/driver before HPX.
python -m pip install -e '.[hp,train,conversion]'
```

To reuse an existing cluster CUDA PyTorch installation, create a dedicated `--system-site-packages` venv:

```bash
/path/to/cuda-python -m venv --system-site-packages /path/to/hpx-env
source /path/to/hpx-env/bin/activate
python -m pip install -e '/path/to/MACE-ICTC-HPX[hp,train,conversion]'
```

Use isolated environments or an explicit `PYTHONPATH` for different `mace_ictc` checkouts. Inspect the imported file to identify the library actually being executed:

```bash
python -c 'import sys,torch,mace_ictc; print(sys.executable); print(mace_ictc.__file__); print(torch.__version__,torch.version.cuda)'
python -c 'import torch; print(torch.cuda.get_device_name()); print(torch.cuda.get_device_capability())'
```

## 3. Place caches and temporary files

Choose a task directory on the compute machine:

```bash
export HPX_RUN_ROOT=/path/to/my-hpx-run
mkdir -p "$HPX_RUN_ROOT"/cache/{torch,triton,cuda,inductor,ictd} "$HPX_RUN_ROOT/tmp"
export TMPDIR="$HPX_RUN_ROOT/tmp"
export XDG_CACHE_HOME="$HPX_RUN_ROOT/cache/xdg"
export PYTHONPYCACHEPREFIX="$HPX_RUN_ROOT/cache/pycache"
mkdir -p "$XDG_CACHE_HOME/torch/kernels"
export TORCH_EXTENSIONS_DIR="$HPX_RUN_ROOT/cache/torch"
export TRITON_CACHE_DIR="$HPX_RUN_ROOT/cache/triton"
export CUDA_CACHE_PATH="$HPX_RUN_ROOT/cache/cuda"
export TORCHINDUCTOR_CACHE_DIR="$HPX_RUN_ROOT/cache/inductor"
export FSCETP_ICTD_CACHE_DIR="$HPX_RUN_ROOT/cache/ictd"
export OMP_NUM_THREADS=1
export NVIDIA_TF32_OVERRIDE=0
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
export MFF_CUDA_GRAPH=0
export TORCHINDUCTOR_CUDAGRAPHS=0
```

New architectures/shapes may trigger compilation. Retain caches for the same software environment to reduce later startup time. A cache is not a checkpoint and does not contain complete training state. MPI processes must be able to access the required source and cache directories.

## 4. Obtain LAMMPS source

```bash
export LAMMPS_ROOT=/path/to/lammps-hpx
git clone --depth 1 --branch stable_22Jul2025_update5 \
  https://github.com/lammps/lammps.git "$LAMMPS_ROOT"
```

This tag pins the source version used by the recipe. Install only the HPX package into this source tree in the next step.

## 5. Install USER-MFFTORCH sources

The installer uses only the Python standard library. It previews changes by default; `--apply` writes them:

```bash
python "$HPX_ROOT/lammps_user_mfftorch/install.py" "$LAMMPS_ROOT"
python "$HPX_ROOT/lammps_user_mfftorch/install.py" "$LAMMPS_ROOT" --apply
```

The installer:

1. Checks `src/` and `cmake/CMakeLists.txt`.
2. Registers `USER-MFFTORCH` in `STANDARD_PACKAGES` and `PKG_WITH_INCL`.
3. Copies package sources and package files for both supported CMake directory layouts.
4. Backs up replaced files under `.mfftorch-backups/` in the LAMMPS tree.
5. Reports changes, backup locations and optional Kokkos Pair callback detection.

An identical installation is a no-op and does not duplicate registration. If upstream CMake lists change, unrecognized layouts are rejected before writing. Inspect the two lists for that release.

Installation does not build LAMMPS or install a model. Reinstall sources and rebuild after updating C++ files.

## 6. Choose a GPU architecture

HPX Python prepares kernels for the current CUDA device. Kokkos/LAMMPS binaries must also target that GPU. Common mappings are below; consult the [NVIDIA compute-capability list](https://developer.nvidia.com/cuda/gpus).

| Example GPU | CC | Kokkos option | CMake CUDA architecture | Optional JIT setting |
|---|---:|---|---:|---|
| A100, A30 | 8.0 | `Kokkos_ARCH_AMPERE80=ON` | `80` | `TORCH_CUDA_ARCH_LIST=8.0` |
| RTX 3090, A10 | 8.6 | `Kokkos_ARCH_AMPERE86=ON` | `86` | `TORCH_CUDA_ARCH_LIST=8.6` |
| RTX 4090, L40 | 8.9 | `Kokkos_ARCH_ADA89=ON` | `89` | `TORCH_CUDA_ARCH_LIST=8.9` |
| H100, H200 | 9.0 | `Kokkos_ARCH_HOPPER90=ON` | `90` | `TORCH_CUDA_ARCH_LIST=9.0` |

These mappings are not a record of tests on every GPU. The native interface targets CUDA devices with CC≥8.0. New architectures also require matching CUDA, Kokkos, PyTorch and Triton support. Build and qualify binaries/caches separately for each deployment SM.

`Kokkos_ARCH_*`, `CMAKE_CUDA_ARCHITECTURES` and `TORCH_CUDA_ARCH_LIST` control Kokkos configuration, CUDA translation units and PyTorch extension JIT, respectively. Keep their targets consistent.

## 7. Configure CMake: RTX 4090 example

Select the toolchain explicitly. `CUDA_HOME` must contain `bin/nvcc`.

```bash
export CUDA_HOME=/usr/local/cuda-12.4
export CUDACXX="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
export HPX_PYTHON="$(command -v python)"
export HPX_TORCH_CMAKE="$("$HPX_PYTHON" -c 'import torch; print(torch.utils.cmake_prefix_path)')"
export HPX_BUILD_ROOT=/path/to/build-hpx-sm89
export HPX_MPI_CXX=/usr/bin/mpicxx
export HPX_MPIEXEC=/usr/bin/mpiexec
export NVCC_WRAPPER_DEFAULT_COMPILER=/usr/bin/g++-11

cmake -S "$LAMMPS_ROOT/cmake" -B "$HPX_BUILD_ROOT" \
  -D CMAKE_BUILD_TYPE=Release \
  -D BUILD_SHARED_LIBS=ON -D BUILD_MPI=ON \
  -D MPI_CXX_COMPILER="$HPX_MPI_CXX" \
  -D MPIEXEC_EXECUTABLE="$HPX_MPIEXEC" \
  -D CMAKE_CXX_COMPILER="$LAMMPS_ROOT/lib/kokkos/bin/nvcc_wrapper" \
  -D CMAKE_CUDA_COMPILER="$CUDACXX" \
  -D CMAKE_CUDA_ARCHITECTURES=89 \
  -D CMAKE_CUDA_STANDARD=17 \
  -D PKG_KOKKOS=ON -D Kokkos_ENABLE_CUDA=ON \
  -D Kokkos_ENABLE_CUDA_LAMBDA=ON -D Kokkos_ARCH_ADA89=ON \
  -D PKG_USER-MFFTORCH=ON -D MFF_ENABLE_PERIODIC_HP=ON \
  -D MFF_ENABLE_VIRIAL=ON \
  -D CMAKE_PREFIX_PATH="$HPX_TORCH_CMAKE" \
  -D Python3_EXECUTABLE="$HPX_PYTHON"
```

If the cluster provides an MPI module, use its compiler and launcher. Use a new build directory when changing MPI, CUDA, C++ compiler or SM, retaining the previous build records.

### Existing Conda environments

Environments carrying another MPI/CUDA static runtime can cause unintended detection. Set MPI explicitly and inspect the cache:

```bash
grep -E 'MPI_CXX_COMPILER|MPI_.*LIBRARY|Python3_EXECUTABLE|CMAKE_CUDA_COMPILER' \
  "$HPX_BUILD_ROOT/CMakeCache.txt"
```

If `nvlink` reports that the environment's `libcudadevrt.a` is newer than the toolkit, align toolchain/search order. Where system toolkit static libraries must take precedence, add:

```bash
-D CMAKE_CXX_FLAGS="-L$CUDA_HOME/lib64" \
-D CMAKE_CUDA_RUNTIME_LIBRARY=Shared
```

If Torch CMake reports `MKL_INCLUDE_DIR-NOTFOUND`, provide real installed MKL headers and libraries, for example:

```bash
-D MKL_INCLUDE_DIR=/opt/intel/oneapi/mkl/latest/include \
-D MKL_LIBRARY=/path/to/python-env/lib/libmkl_rt.so
```

An empty MKL directory does not resolve the dependency. See [troubleshooting](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/troubleshooting.md) for shared-library and `rpath-link` configuration.

## 8. Build and inspect

```bash
cmake --build "$HPX_BUILD_ROOT" -j 6
export HPX_LMP="$HPX_BUILD_ROOT/lmp"
"$HPX_LMP" -h
```

Help should list `mff/torch` and `mff/torch/kk`. Registration alone does not exercise native execution; run `run 0` to validate model loading, embedded Python, CUDA and kernels.

`MFF_ENABLE_PERIODIC_HP=ON` enables native mode. `MFF_ENABLE_VIRIAL=ON` also enables virial support for exported cores; native mode itself provides global virial. Optional `mpi_staging kokkos` depends on build-time Pair callback detection. Default `gpu` and `host` staging remain usable when those optional callbacks are unavailable.

## 9. Runtime libraries and interpreter

```bash
export HPX_TORCH_LIB="$("$HPX_PYTHON" -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent/"lib")')"
export LD_LIBRARY_PATH="$HPX_TORCH_LIB:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$HPX_ROOT${PYTHONPATH:+:$PYTHONPATH}"
```

With venv/Conda, also make `libpython` and the PyTorch wheel's NVIDIA libraries discoverable. Keep MPI library origins consistent.

`Python3_EXECUTABLE` and `CMAKE_PREFIX_PATH` must refer to the same PyTorch environment. Native mode embeds Python and imports `mace_ictc.interfaces.lammps_periodic_hp`; copying the `lmp` executable alone does not supply that environment.

## 10. Execution on clusters

CMake, first-use JIT, conversion and `run 0` may consume substantial CPU resources or initialize a GPU. Run them inside an `sbatch` allocation on clusters. Use login SSH sessions for source synchronization, batch preparation, submission and logs. On a dedicated workstation, first identify the assigned GPU and task directory.

Continue with the [LAMMPS example](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/README.en.md) and [dedicated interface](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/lammps.md).
