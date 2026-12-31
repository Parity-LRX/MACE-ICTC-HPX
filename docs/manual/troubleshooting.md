# 排错手册

[English](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/troubleshooting.md) · 简体中文

[返回说明书](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/README.md) · [构建](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/installation.md) · [LAMMPS](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/lammps.md)

## 1. 先保存最小证据

记录实际启动命令、输入 deck、checkpoint 来源/架构、软件版本、GPU/rank 绑定和原始日志。先在同一构型上做 `run 0`，再增加步数和规模。

```bash
python -c 'import sys,torch,mace_ictc; print(sys.executable); print(mace_ictc.__file__); print(torch.__version__,torch.version.cuda)'
"$HPX_LMP" -h
"$HPX_MPIEXEC" --version
"$CUDA_HOME/bin/nvcc" --version
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
```

只收集与问题有关的环境项，避免把包含凭据的整个进程环境复制进公开 issue。

## 2. 构建失败

| 错误或现象 | 常见原因 | 处理 |
|---|---|---|
| CMake 不认识 `PKG_USER-MFFTORCH` | 只有源码复制，没有登记两个 CMake 包列表 | 运行安装器 `--apply` 并重新配置 |
| `Unrecognized pair style 'mff/torch/kk'` | 启动了旧二进制，或没有构建 Kokkos/package | 检查实际 `HPX_LMP` 路径与 `lmp -h` |
| `native_periodic requires a build with MFF_ENABLE_PERIODIC_HP` | package 已装但原生开关未打开 | 配置 `MFF_ENABLE_PERIODIC_HP=ON` 并重编译 |
| `torch/torch.h` 找不到 | `CMAKE_PREFIX_PATH` 对应的 Torch 不对 | 从同一个 CUDA Python 获取 `torch.utils.cmake_prefix_path` |
| `Python.h` / `Development.Embed` 缺失 | 没有匹配的 Python development headers/libpython | 使用有开发文件的解释器/环境，并检查 `Python3_EXECUTABLE` |
| 不支持 `compute_89` / `sm_89` | 实际调用的 `nvcc` 太旧 | 显式指定 `CUDA_HOME`、`CMAKE_CUDA_COMPILER` 和 Kokkos arch |
| `nvlink ... libcudadevrt.a ... newer than toolkit` | 静态 CUDA runtime 来自另一环境 | 对齐工具链，检查 `-L` 顺序和 Conda MPI；见安装章节 |
| `Could NOT find MPI`，但 MPI 已安装 | MPI test 实际在链接阶段失败 | 阅读 CMake test 日志，显式固定 MPI compiler/launcher，不只重装 MPI |
| `MKL_INCLUDE_DIR-NOTFOUND` 出现在 Torch imported target | Torch CMake 导出需要的 MKL 头文件未找到 | 提供真实 MKL headers/library 或补齐环境，不造空目录 |
| `override does not override` | 混用了新 pair style 与不匹配的旧 package/CMake 或核心 ABI | 重新安装当前 package及其 CMake 文件；默认 gpu/host 不依赖可选 device Pair ABI |

切换 CUDA/SM、MPI 或 C++ 编译器时使用新的 build 目录。保留失败日志有助于区分源代码、编译器与链接库的问题。

### 共享库链接与版本

`libtorch.so`、`libpython3.x.so`、`libcudart.so` 或 NVIDIA wheel 依赖找不到时，检查构建和运行用的是同一个环境：

```bash
ldd "$HPX_LMP"
python -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent/"lib")'
```

如果链接器不能解析 wheel 依赖的 CUPTI/NCCL 符号，而实际库存在，可在相应构建中补充真实目录的 `rpath-link`：

```bash
-D CMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,/path/to/site-packages/nvidia/cuda_cupti/lib -Wl,-rpath-link,/path/to/site-packages/nvidia/nccl/lib"
```

这是具体环境的链接设置，不是 HPX 模型参数。不要把一种环境中的动态库版本强行覆盖到另一种 PyTorch wheel。

## 3. Python 导入或 checkpoint 加载失败

| 错误或现象 | 定位与处理 |
|---|---|
| `No module named mace_ictc` | 检查嵌入式 Python 与构建时解释器，以及所有节点的安装/`PYTHONPATH` |
| 导入的是另一个 checkout | 打印 `mace_ictc.__file__`，使用独立环境，调整实际 source path |
| MACE/e3nn 类缺失 | `.model` 可能包含对应原生类；安装 conversion 依赖，使用兼容版本 |
| legacy e3nn CodeGen buffer 加载错误 | 使用本库 `load_foundation_checkpoint` 的兼容加载路径，保留原 checkpoint |
| `ScriptFunction cannot be pickled` | 不直接 pickle 临时创建的 ScriptFunction；演示生成器保存原生 state dict，ICTC 部署用完整转换 checkpoint |
| `Checkpoint architecture is ..., requested ...` | 显式 `model_kind` 与实际架构不符，检查内容并选择正确适配器 |
| head 不在列表中 | 从原模型读取 `heads`，选择实际已有名称 |
| `fitted_E0.csv` 找不到 | 普通 checkpoint 缺少 E0 元数据，loader 请求外部基线文件 |

E0 缺失时，按原训练/转换定义补齐。随意添加零基线虽然不改变坐标导数，却改变总能量和能量损失，不能作为一般修复方法。

## 4. 原生参数错误

| 错误片段 | 含义 / 修复 |
|---|---|
| `cutoff ... must match model cutoff` | 使用 checkpoint 自身的 cutoff，不改成更小值省算力 |
| `radial_lower must be positive and smaller` | 必须满足 `0 < radial_lower < cutoff` |
| `receiver_workspace must be auto, compact or full` | 拼写或值不被识别 |
| `channel_projection must be auto, triton, cublas or legacy` | 检查拼写；旧二进制还需更新 package 并重编译 |
| `channel_projection applies to ordinary-model native inference` | MH-1 和 OMat-0 仅接受 `auto` |
| 角阶工作区生效时与 `channel_projection triton` 冲突 | 显式 yes 仅对 C≥128 且 C 是64倍数生效；改投影为 `auto/cublas/legacy`，或改工作区为 `no/auto` |
| 旧二进制拒绝 `degree_workspace auto` | 重新安装并重编译匹配的 C++ package；旧二进制保留其原 yes/no 默认行为 |
| `mpi_staging must be gpu, kokkos or host` | 这是 pair-style 值，不是 CUDA-aware MPI 开关 |
| `mpi_forward_pack must be yes or no` | 前向 packet 开关要求显式 `yes/no` |
| `mpi_mode must be layer or halo` | 默认是逐层交换 `layer` |
| `depth disagrees with the native checkpoint` | 删除不需要的显式 depth，或与 checkpoint 层数一致 |
| 原生选项被当成非法基类参数 | 检查 `native_periodic` 与后续键值对的位置；每个键必须有值 |

Python CLI 的 `--hpx-*` 不是 LAMMPS pair-style 键。输入变量若没有用于 pair style，单独 `-var` 也不会改变适配器设置。

## 5. 原子映射、Newton 与邻居

`needs an atom map`：在 `read_data` / 建盒之前设置 `atom_modify map array`。稀疏且跨度很大的 atom ID 可选择 `hash`，并验证对应开销。

`requires newton pair off` 或 Kokkos full-list Newton 错误：使用配套启动器的 `neigh full newton off`，检查输入是否又写了覆盖它的 `newton on`。

初态能量明显不对时，先核对 `pair_coeff` 元素顺序、模型 head、单位、E0 和 data 中的质量/原子序数。正确的数组形状不代表正确的元素映射。

出现短键时，`radial_lower` 不会删除该键或结构。保持原始径向求值回退，检查构型与积分设置。不要靠改插值下界掩盖原子碰撞。

## 6. 压力/应力错误

`provides global virial and per-atom energy` 表示请求了当前原生模式未提供的逐原子 virial 或物理缓存。使用全局压力输出；逐原子能量 `pe/atom` 仍支持。

压力和 Python stress 看起来符号相反时，检查是否已把 LAMMPS 压力转换成同单位的应力，并去掉不属于势能导数的动能项。`compute pressure NULL virial` 可给出 virial-only 压力。

## 7. 多 rank 崩溃或边界力错误

按顺序检查：

1. 编译和启动的 MPI 是否一致，各 rank 是否看到对应 GPU。
2. 是否保留 `gpu/aware off` 的 host-staged transport 配置。
3. 是否实际加载 `native_periodic`、正确深度和 `mpi_mode layer`。
4. owned/ghost、send lists 和原子迁移是否正确。
5. 能量是否只计 owned 原子，ghost 力是否回传。
6. 同一构型的单 rank、多 rank 能量/力是否一致。

`mpi_staging kokkos requires ... callbacks`：这个构建没有匹配的可选设备 Pair ABI。使用 `gpu`（默认）或 `host`；默认 GPU 打包仍可工作，不要求把 MPI 换成 CUDA-aware 版本。

`HPX ... packet exceeds MPI int ABI`：单包长度超过 ABI 上限。减少单 rank 负载或更改分域/通信拆分；这不同于 Tensor 使用64位地址。

## 8. 显存与速度

| 现象 | 优先检查 |
|---|---|
| 一张卡明显比其他卡高 | rank/GPU 映射、owned/ghost 不均、子域形状、局部密度 |
| 小盒子 ghost 极多 | `mpi_mode halo`、深度和 halo 放大；先核对 `layer` |
| 第一次特别慢 | 模型加载、基底/计划准备、JIT；把冷启动与持续步耗时分别记录 |
| MD 越跑越占 reserved | 动态尺寸和分配器碎片；区分 allocated、reserved、进程 NVML |
| 打开调试后变慢 | 逐次同步、图/packet 检查、频繁日志；关掉相应诊断再计稳定吞吐 |
| C/N 改变后性能跳变 | 不同 tile/工作区、邻居密度及 active species；记录实际执行计划 |

不要求通过补原子让 N 可被128整除，也不应为通道尾部直接换一套权重。可选 tile 优化条件不等于框架输入的整除限制。

框架的每阶特征使用紧凑的 `2l+1` 坐标。实际峰值还包含路径 multiplicity、径向、SC、伴随和通信工作区，不能只用隐藏层特征尺寸估算总显存。

## 9. 误差比较的口径

点值比较使用同一权重、同一物理坐标/晶胞、同一周期镜像关系、同一元素/head/E0 和完整邻居。特别检查：

- 参考是否先把坐标转成了 FP32，或反过来用了与实际部署不同的 FP64 几何。
- 两边是否都包含同一 ZBL、density、scale/shift 和 E0。
- 自由 MD 轨迹是否已因混沌动力学分离；长时坐标差不是某一步力求值的舍入误差。
- 对应坐标是否只相差整数晶格矢量；不要把等价周期镜像当作不同构型。
- 是否误把 FP32 epsilon 当作任何维度和归约长度下都相同的绝对误差单位。

实现验证保存绝对误差、对应尺度和预先定义的预算；超线保留原始标志，先查几何/映射/输出口径。训练还需核对力损失对原参数的梯度，不只核对 forward 能量。

## 10. API 特定错误

`Prepare a new periodic plan after updating frozen model parameters`：权重已经更新，重新准备冻结计划。训练时使用 `training=True` 的实时参数计划。

`Expected a matching periodic graph ... supported dtype`：检查 graph、position、cell 的设备、原子数、batch、dtype。训练几何输入为 FP32；冻结的高精度几何计划才接受相应 FP64 输入。position 与 cell 的 dtype 要一致。

`The backbone is outside the native periodic inference configuration`：生成式算子覆盖不等于原生冻结显式伴随覆盖。需要原生方案时选择受支持的 checkpoint；通用演示可用 `native_inference='auto'` 允许周期路线保留。

`Full forces require autograd`：不要在 `torch.inference_mode()` 中调用需要 autograd 的求力入口。按接口说明使用 grad/no_grad。

`Use no_grad for periodic energy-only inference`：按能量入口的模式约定调用，避免把仅能量接口误放在不支持的全局 inference mode。

## 11. 更新后结果没有变化

修改 Python 文件不改变已加载进程中的对象；修改 C++ 不改变已编译的 LAMMPS；修改库源码也不改变旧 `.pt2` 包。分别更新对应产物，从明确的版本和新运行目录启动，再做同构型检查。
