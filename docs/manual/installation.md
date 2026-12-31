# 安装与构建

[English](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/installation.md) · 简体中文

[返回说明书](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/README.md) · [下一章：Python 与模型准备](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/python.md)

## 1. 环境组成

HPX 的 Python 库、LAMMPS 的 C++/Kokkos 扩展和部署时的 Python 解释器必须配套。

| 部分 | 用途 | 本说明书使用的配置 |
|---|---|---|
| Python | 模型加载、HPX 调度和训练 | 项目要求 Python ≥3.10 |
| CUDA PyTorch | Tensor、autograd、CUDA 运算及 LibTorch | 项目要求 PyTorch ≥2.7；验证环境 2.7.1 |
| Triton、Ninja | 生成式 CUDA 算子与扩展编译 | `.[hp]` 提供依赖 |
| e3nn | 基变换/模型兼容等 | 验证环境 0.5.9 |
| MACE | 加载/转换原生 MACE、MH-1、OMat checkpoint | `.[conversion]`；验证环境 0.3.16 |
| CUDA toolkit | `nvcc`、CUDA 头文件及编译工具 | 按目标 GPU 和 PyTorch 环境选择 |
| C++ 编译器 | LAMMPS、LibTorch、CUDA host code | 验证环境 GCC 11.4，支持 C++17 |
| MPI | 多 rank LAMMPS | 编译和启动使用同一套 MPI |
| LAMMPS/Kokkos | MD、分域、邻居和 GPU 原子数据 | 本章配方针对 22 Jul 2025 Update 5 |

CUDA 驱动、PyTorch wheel 内置运行库与外部 `nvcc` 不是同一件事。`torch.version.cuda` 显示 PyTorch 的构建版本，`nvcc --version` 显示扩展编译工具链版本。先核对二者及目标 SM，再构建。验证环境的具体版本和覆盖范围见[验证记录](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/validation.md)。

LAMMPS 后续版本可能改变 C++/Kokkos 要求；升级时参考其[官方 Kokkos 文档](https://docs.lammps.org/Speed_kokkos.html)，并使用与该 LAMMPS 版本配套的 Kokkos。

## 2. 建立独立 Python 环境

```bash
git clone https://github.com/Parity-LRX/MACE-ICTC-HPX.git
cd MACE-ICTC-HPX
export HPX_ROOT="$PWD"

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
# 先安装适配目标 GPU/驱动的 CUDA PyTorch，然后安装 HPX。
python -m pip install -e '.[hp,train,conversion]'
```

已有 CUDA PyTorch 的集群环境，也可建立 `--system-site-packages` 的专用 venv 后安装 HPX，复用已有的 PyTorch 二进制。

```bash
/path/to/cuda-python -m venv --system-site-packages /path/to/hpx-env
source /path/to/hpx-env/bin/activate
python -m pip install -e '/path/to/MACE-ICTC-HPX[hp,train,conversion]'
```

不同 `mace_ictc` checkout 应使用独立环境或明确的 `PYTHONPATH`。用下面的实际导入位置判断当前执行的是哪一份库：

```bash
python -c 'import sys,torch,mace_ictc; print(sys.executable); print(mace_ictc.__file__); print(torch.__version__,torch.version.cuda)'
python -c 'import torch; print(torch.cuda.get_device_name()); print(torch.cuda.get_device_capability())'
```

## 3. 放置缓存和临时文件

在计算节点选择自己的任务目录：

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

首次遇到新架构/形状时可能编译算子；保留同一软件环境对应的缓存可以减少后续启动耗时。缓存不是 checkpoint，不包含训练所需的完整模型状态。MPI 中多个进程应能访问所需源码与缓存目录。

## 4. 取得 LAMMPS 源码

```bash
export LAMMPS_ROOT=/path/to/lammps-hpx
git clone --depth 1 --branch stable_22Jul2025_update5 \
  https://github.com/lammps/lammps.git "$LAMMPS_ROOT"
```

该 tag 固定了本章使用的源码版本。无需把本库复制成整个 LAMMPS 仓库；下一步只安装本库提供的 package。

## 5. 安装 USER-MFFTORCH 源码

本库提供仅依赖 Python 标准库的安装器。默认只预览；`--apply` 才写入：

```bash
python "$HPX_ROOT/lammps_user_mfftorch/install.py" "$LAMMPS_ROOT"
python "$HPX_ROOT/lammps_user_mfftorch/install.py" "$LAMMPS_ROOT" --apply
```

安装器会：

1. 检查 `src/` 和 `cmake/CMakeLists.txt`。
2. 在 `STANDARD_PACKAGES` 与 `PKG_WITH_INCL` 列表登记 `USER-MFFTORCH`。
3. 拷贝 package 源码，以及两种 LAMMPS CMake 目录布局对应的 package 文件。
4. 把被替换的既有文件保存到 LAMMPS 源码树下 `.mfftorch-backups/`。
5. 输出实际计划、备份路径和可选 Kokkos Pair 通信回调的检测结果。

再次执行相同安装不会重复追加 CMake 登记。若上游改变了 CMake 列表结构，安装器会在写入前拒绝无法识别的布局；按实际版本检查两个列表。

本步骤没有编译，也不把模型安装进 LAMMPS。更新本库 C++ 文件后，重新执行安装和构建。

## 6. 选择 GPU 架构

HPX Python 源码根据当前 CUDA 设备准备内核。Kokkos/LAMMPS 二进制仍需为目标 GPU 编译。常见对应如下，GPU 的 compute capability 可查 [NVIDIA 官方列表](https://developer.nvidia.com/cuda/gpus)。

| GPU 示例 | CC | Kokkos 选项 | CMake CUDA 架构 | JIT 可选设置 |
|---|---:|---|---:|---|
| A100、A30 | 8.0 | `Kokkos_ARCH_AMPERE80=ON` | `80` | `TORCH_CUDA_ARCH_LIST=8.0` |
| RTX 3090、A10 | 8.6 | `Kokkos_ARCH_AMPERE86=ON` | `86` | `TORCH_CUDA_ARCH_LIST=8.6` |
| RTX 4090、L40 | 8.9 | `Kokkos_ARCH_ADA89=ON` | `89` | `TORCH_CUDA_ARCH_LIST=8.9` |
| H100、H200 | 9.0 | `Kokkos_ARCH_HOPPER90=ON` | `90` | `TORCH_CUDA_ARCH_LIST=9.0` |

表中架构映射不等同于本轮逐卡测试。原生接口面向 CC≥8.0 的 CUDA 设备；新架构还需要所选 CUDA、Kokkos、PyTorch 和 Triton 版本提供对应支持。多种 SM 的部署应分别构建/核验其二进制和缓存。

`Kokkos_ARCH_*` 负责 Kokkos 配置，`CMAKE_CUDA_ARCHITECTURES` 负责 CUDA translation unit，`TORCH_CUDA_ARCH_LIST` 影响 PyTorch 扩展 JIT。它们需要指向相符的目标，不能只改其中一个就把整套部署视为已迁移。

## 7. 配置 CMake：以 4090 为例

先选定工具链；`CUDA_HOME` 必须含有 `bin/nvcc`，不要依赖机器默认 `nvcc` 恰好正确。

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

集群若提供 MPI module，应把两个 MPI 路径替换成该 module 的编译器和启动器。切换 MPI、CUDA、C++ 编译器或 SM 时，使用新的 build 目录，保留旧构建记录。

### 与已有 Conda 环境配合

若当前环境同时携带另一套 MPI/CUDA 静态库，CMake 可能检测到非预期路径。显式指定 MPI 后检查缓存，不把 `Could NOT find MPI` 一概当作未安装 MPI。

```bash
grep -E 'MPI_CXX_COMPILER|MPI_.*LIBRARY|Python3_EXECUTABLE|CMAKE_CUDA_COMPILER' \
  "$HPX_BUILD_ROOT/CMakeCache.txt"
```

若 `nvlink` 报环境里的 `libcudadevrt.a` 比当前 toolkit 新，先使工具链/搜索顺序一致。对于已确认需要系统 toolkit 静态库优先的配置，可添加：

```bash
-D CMAKE_CXX_FLAGS="-L$CUDA_HOME/lib64" \
-D CMAKE_CUDA_RUNTIME_LIBRARY=Shared
```

若 PyTorch 的 CMake 导出报告 `MKL_INCLUDE_DIR-NOTFOUND`，提供**实际存在的 MKL 头文件和库**，例如已安装 oneAPI 的环境：

```bash
-D MKL_INCLUDE_DIR=/opt/intel/oneapi/mkl/latest/include \
-D MKL_LIBRARY=/path/to/python-env/lib/libmkl_rt.so
```

不要创建空的“MKL 目录”来消除报错。具体动态库与 `rpath-link` 配置见[排错手册](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/troubleshooting.md)。

## 8. 编译与检查

```bash
cmake --build "$HPX_BUILD_ROOT" -j 6
export HPX_LMP="$HPX_BUILD_ROOT/lmp"
"$HPX_LMP" -h
```

帮助中应有 `mff/torch` 和 `mff/torch/kk`。看到 pair style 说明已登记 package；原生模式还需实际 `run 0` 才能验证模型加载、嵌入式 Python、CUDA 和内核。

`MFF_ENABLE_PERIODIC_HP=ON` 打开原生模式。`MFF_ENABLE_VIRIAL=ON` 同时启用导出 core 路线的 virial 支持；原生模式本身提供全局 virial。能否使用 `mpi_staging kokkos` 取决于构建时检测到的 Pair 通信回调。标准核心没有这些回调时，默认 `gpu` 与 `host` 路线仍可构建和使用。

## 9. 部署时的库和解释器

```bash
export HPX_TORCH_LIB="$("$HPX_PYTHON" -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent/"lib")')"
export LD_LIBRARY_PATH="$HPX_TORCH_LIB:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$HPX_ROOT${PYTHONPATH:+:$PYTHONPATH}"
```

如果使用 venv/Conda，还需让其 `libpython` 和 PyTorch wheel 的 NVIDIA 依赖库可被找到。保留 MPI 的动态库来源一致，避免系统 `mpiexec` 加载另一套环境内的 MPI。

`Python3_EXECUTABLE` 与 `CMAKE_PREFIX_PATH` 应指向同一 PyTorch 环境。原生模式嵌入 Python，并从中导入 `mace_ictc.interfaces.lammps_periodic_hp`；只拷贝一个 `lmp` 可执行文件不能替代这个运行环境。

## 10. 集群的执行位置

CMake、首次 JIT、模型转换和 `run 0` 都可能使用大量 CPU 或触发 GPU 初始化。集群上把它们放进 `sbatch` 获得的作业。SSH 登录会话用于同步源码、准备脚本、提交作业和读日志。独占工作站则在明确 GPU 和任务目录后运行。

完成环境配置后，继续 [LAMMPS 示例](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/README.md) 和[专用接口说明](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/lammps.md)。
