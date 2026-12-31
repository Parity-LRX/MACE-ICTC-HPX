# MACE-ICTC-HPX 使用说明书

[English](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/README.md) · 简体中文

HPX 的全称是 **High Performance Extreme**。本说明书从安装、模型准备、Python 训练与推理写到 LAMMPS 的专用 GPU 接口，面向需要实际运行原子模拟的用户。

仓库名为 `MACE-ICTC-HPX`，pip 发行名仍为 `ictc-o3-hp`，Python 包名仍为 `mace_ictc`。这是兼容既有 checkpoint 和导入语句的命名约定。

## 阅读顺序

| 文档 | 解决的问题 |
|---|---|
| [安装与构建](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/installation.md) | Python 环境、CUDA/SM、LAMMPS 安装脚本、Kokkos/LibTorch/Python 嵌入式构建 |
| [Python、训练与模型准备](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/python.md) | 算子、周期图、力损失二次反传、训练 CLI、MACE 转换、OMat 输入 |
| [默认动态推理与容量调度](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/inference.md) | 普通模型、OMat-0、MH-1 的统一入口，单块、GPU rolling、speed/prefix 切换 |
| **[MACE-MH-1 专章](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/mh1.md)** | 模型/head 检查、Python 推理、能量/力微调、恢复、打包和 LAMMPS 部署 |
| **[MACE-OMat-0 专章](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/omat0.md)** | HPX 半键参数训练、冻结推理、训练恢复、完整权重保存和 LAMMPS 部署 |
| [LAMMPS 专用接口](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/lammps.md) | `native_periodic` 完整用法、全部原生选项、模型类型、能量/力/压力、MD 与重启 |
| [MPI、多 GPU 与大体系](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/multi_gpu.md) | 每卡一个 rank、GPU 绑定、Slurm、halo、通信缓存、显存和负载排查 |
| [排错手册](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/troubleshooting.md) | 根据实际错误信息定位环境、模型、输入、通信与精度问题 |
| [验证范围与复现](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/validation.md) | 哪些示例做了实际验证、如何检查动态邻居、能量累加和重启 |
| [完整 Python API](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/HP_API.md) | 参数、布局、导数覆盖及高级调度的详细参考 |

首次部署建议先读安装章节，再完整运行一次 [LAMMPS 示例](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/README.md)。已有模型和 LAMMPS 可直接进入[专用接口](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/lammps.md)。
**使用 MH-1 时，直接阅读 [MH-1 推理、微调与部署](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/mh1.md)。**
**使用 OMat-0 时，直接阅读 [OMat-0 训练、推理与部署](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/omat0.md)。**

## 术语速查

| 名称 | 在本库中的含义 |
|---|---|
| `C` / channels | 各角阶块的通道 multiplicity；实际特征宽度还包含 `2l+1` 和路径数 |
| `lmax` / `edge_lmax` | 隐藏特征 / 边方向特征的最大角阶 |
| `correlation` / ν | 对称乘积的阶数；不等于消息层数 |
| TP / SC | 张量积耦合 / 对称收缩 |
| 半键 | 成对的双向边按一个物理键组织，计算时保留双端贡献和周期镜像 |
| 显式求力 | 使用相应前向计划的专用力伴随；调用接口直接返回力 |
| E0 | 按元素定义的原子参考能；决定总能量基准 |
| owned / ghost | 当前 rank 拥有的原子 / 邻域副本；全局能量只计 owned |
| MPI rank | 一个参与分域的进程；GPU 部署推荐每卡一个 rank |
| Kokkos / LibTorch | LAMMPS 的设备数据与执行组件 / PyTorch 的 C++ 库 |
| AOTI | AOTInductor 导出 core 路线；与本文直接读取 checkpoint 的原生路线分别配置 |
| SM / CC | GPU 架构与计算能力；决定相应 CUDA/Kokkos 二进制的编译目标 |

## 选择运行入口

| 任务 | 入口 | 模型与主要输出 |
|---|---|---|
| 单独使用笛卡尔算子 | `mace_ictc.hp` | TP、图消息、方向谐波、SC、通道线性层 |
| 普通 ICTC 模型的训练/微调 | `mff-train` 或 Python 周期训练 API | ICTC checkpoint，能量/力训练 |
| 普通 MACE 权重转换 | `mff-convert-mace` | 带架构元数据和 E0 的 ICTC `.pth` |
| 普通模型的动态能量/力 | `prepare_periodic` | 实时坐标、晶胞及双向邻居图 |
| MH-1 的推理/微调 | `prepare_mh1_inference` / `FoundationTrainHP` | 原生 MH-1 权重与完整元素库，详见[专章](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/mh1.md) |
| OMat `.model` 的 Python 动态推理 | `load_omat`、`prepare_omat_inference`；或 `mff-omat-infer` | 能量、相互作用能、力 |
| OMat 原始权重的 HPX 微调 | `OMatTrainHP` / `prepare_omat_training` | canonical 参数、显式半键与混合二次反传，详见[专章](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/omat0.md) |
| LAMMPS 的 HPX 原生 GPU 推理 | `mff/torch/kk ... native_periodic` | 直接加载支持的 checkpoint，无需预导出 `.pt2` |
| 已部署 `.pt2` / TorchScript core | `mff/torch` 或 `mff/torch/kk` 的导出 core 路线 | 使用原导出流程及其元数据 |

**本文的 LAMMPS 主线是 `mff/torch/kk native_periodic`。** 它通过 C++/Kokkos 接入嵌入式 Python HPX 执行器，动态读取坐标和邻居关系，执行半键显式求力。运行环境仍需可用的 Python、CUDA PyTorch 和本库。

原生接口和导出 core 使用同名 pair style 的不同模式，模型文件的准备方式不同。`.pth` / `.model` / `.pt2` 的扩展名本身不足以判断模型架构；加载器还会检查 checkpoint 内容。

## 安装后先运行什么

以下命令应在可用 GPU 的计算环境运行。Slurm 集群使用分配到的计算作业。

```bash
# 已安装 CUDA PyTorch；在本仓库根目录执行。
python -m pip install -e '.[hp,train,conversion]'

# 验证算子入口。
python examples/operators.py --lmax 3 --edges 257

# 周期能量/力、力损失反传以及邻居图替换。
python examples/periodic_model.py --channels 65 --layers 2 --steps 2

# 查看真实 CLI 参数。
mff-train --help
mff-convert-mace --help
mff-omat-infer --help
```

示例中初始化的权重用于检查接口连通性。生产 MD 应使用针对目标化学体系验证过的已训练模型。

## 最小 LAMMPS 原生输入

先按[构建说明](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/installation.md)得到启用了 `MFF_ENABLE_PERIODIC_HP` 的 LAMMPS，再使用：

```lammps
units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data system.data

# 6.0 必须与 checkpoint 的模型 cutoff 相同。
pair_style mff/torch/kk 6.0 cuda native_periodic
# 此处 type 1=O，type 2=Mg；按实际 data 文件调整。
pair_coeff * * model.pth O Mg

neighbor 0.5 bin
neigh_modify every 1 delay 0 check yes
fix integrate all nve
timestep 0.001
thermo 100
thermo_style custom step atoms temp pe ke etotal
run 1000
```

单卡启动：

```bash
export CUDA_VISIBLE_DEVICES=0
bash /path/to/MACE-ICTC-HPX/examples/lammps/run_rank.sh \
  /path/to/lmp -in in.lmp
```

数据必须定义质量和所需速度；若从静态结构开始，另行初始化速度。`metal` 的时间单位是 ps，`0.001` 对应 1 fs；时间步需要按模型和体系做积分误差检查。

## 数值与运行约定

- 原生 LAMMPS 路线保留 FP64 坐标/晶胞，学习特征使用原生 FP32，能量包含 E0、适配器中的 ZBL，并按 FP64 累加。
- 默认使用动态执行，不要求原子数是 128 的倍数，也不要求通道数是 32 的倍数。架构仍需属于对应适配器的支持范围。
- HPX 配置关闭 PyTorch matmul/cuDNN TF32，并把矩阵精度设为 `highest`。这些是进程级设置；配置不自动恢复此前的 TF32 状态。
- 本说明书的示例不启用 CUDA Graph、TF32、AMP 或 BF16 补偿。
- 位置、邻居拓扑和模型权重是不同层次的状态。改变邻居或元素后要重新建立图；改变冻结模型权重后要重新准备其冻结计划。
- 普通模型周期 Python API 的 `energy` 是相互作用能，原子 E0 由调用者按 FP64 添加；LAMMPS 专用适配器负责从 checkpoint 加入 E0。MH-1 专用推理入口返回含 E0 的总能量。不要重复添加基线。
- 独立算子和通用参考 helper 的输出 dtype 取决于具体接口。本文使用周期训练/原生部署入口，并在示例中显式检查能量为 FP64。

## 文件与发布范围

公开说明书和示例不包含模型权重、内部性能对照脚本或 benchmark 原始结果。使用第三方 checkpoint 时，应另外遵守权重本身的许可。代码许可见 [LICENSE_SCOPE](../../LICENSE_SCOPE.md)。

已编译的 LAMMPS 和生成式内核缓存各自绑定构建环境。升级 C++ pair style 后需重新安装其源码并重编译 LAMMPS；升级 Python 代码不能更新已存在的 `.pt2` 导出包。
