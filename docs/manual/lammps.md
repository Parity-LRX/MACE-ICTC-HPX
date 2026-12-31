# LAMMPS 专用接口：动态半键显式求力

[English](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/lammps.md) · 简体中文 · **[MH-1 专章](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/mh1.md)**

[返回说明书](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/README.md) · [构建](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/installation.md) · [MPI / 大体系](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/multi_gpu.md)

## 1. 本章使用哪条路径

```lammps
pair_style mff/torch/kk CUTOFF cuda native_periodic [选项 值 ...]
pair_coeff * * CHECKPOINT ELEMENT_1 ELEMENT_2 ...
```

这是 HPX 原生周期推理接口。LAMMPS/Kokkos 提供 GPU 原子数据、邻居表、分域和积分，嵌入式 Python 创建 HPX 模型计划，CUDA 内核完成半键消息与显式力伴随。

默认 `execution_profile auto` 按模型、拓扑和显存预算选择单块或分页。多层普通模型需要分页时，按结构选择 GPU rolling 或 prefix。`execution_profile speed` 强制每个 rank 使用完整本地图。`execution_profile capacity capacity_multilayer_schedule prefix capacity_state_storage host` 选择原多层 prefix 调度。显式 pair-style 选项需要重新构建当前 C++ 接口。详见[默认推理调度](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/inference.md)。

它直接加载支持的普通 ICTC checkpoint、MH-1 或 OMat 模型。该模式不需要 `.pt2` 导出，不把坐标或邻居图固定成 CUDA Graph。模型参数固定，坐标、晶胞、元素与邻居状态按实际运行更新。

```mermaid
flowchart TD
    A["LAMMPS: 积分、分域、邻居更新"] --> B["Kokkos: FP64 坐标/晶胞与当前邻居"]
    B --> C["原生适配器: 半键图、元素和 owned/ghost"]
    C --> D["HPX: 半键消息与逐层特征交换"]
    D --> E["FP64 能量归约、显式力伴随、全局 virial"]
    E --> F["ghost 力回传与 LAMMPS 输出"]
    F --> A
```

建图、模型常量与当前数值工作区分开维护。邻居重建更新图相关计划；冻结权重不必在每一步重复转换。

原生双层容量调度使用主机拓扑时，分块导出半键，并在主机保存完整拓扑，支持单 rank 和原生多 rank 层间交换。流式构图使用有界 GPU 端点暂存与本地行标签，双层原生 MPI 分页还可使用[临时CPU邻接索引](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/multi_gpu.md#临时cpu邻接索引)，避免在 Kokkos 邻居表之外再分配整图 GPU 半键数组。重建时，接口先同步计算，再释放旧图、分页及图相关工作区，之后才分配替代拓扑。冻结权重和可复用径向系数继续保留。该路径覆盖普通模型、OMat-0 和 MH-1，需要匹配的新 Python 包与重新编译的 C++ 接口。

启动前设置 `HPX_LAMMPS_TOPOLOGY=device` 可切回原生整图 GPU 半键导出，默认值为 `auto`。策略在模型加载时固定，修改后须重启进程。speed、多于两层的调度和独立 PyTorch 入口沿用各自的构图方式。分页仍需为主机拓扑、邻居重建和 LAMMPS/Kokkos 原子与邻居数组预留内存，GPU 缓冲有界不代表整个模拟的存储固定。

原生单 rank 双层 OMat-0 和 MH-1 在使用主机半键、CUDA 拓扑构建和默认径向设置时，每次邻居表重建都根据剩余显存选择整图或分页。估算使用转换后模型的张量尺寸和当前半键数。OMat-0 按单个角阶中最宽的路径投影估算显存，MH-1 分别计算隐藏特征和卷积消息的宽度。检查点文件名和输出头名称不参与决策。可用空间包含 PyTorch 可复用缓存，并扣除工作区余量和原生排序、邻居表增长所需空间。分页还要预留合并输出的空间，并逐页检查实际中心原子、一跳接收原子、完整两跳邻域及半键数。过大的区域继续二分，物理截断半径和邻域保持不变。

估算无法保证任意输入都能分配成功。整图计算同步完成后，驱动剩余空间不足且有足够可回收缓存时，才释放闲置的 PyTorch 缓存。显式设置 `capacity_tile_atoms` 或 `capacity_max_tile_atoms` 中任意一项会保留固定上限和原缓存策略。自定义径向策略沿用原有分页估算。设置 `MFF_DEBUG_BUNDLE=1` 可以查看 `native_capacity_budget` 的整图估算、实际页数、执行路径和分配器交接记录。支持范围仍以 [OMat-0](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/omat0.md) 和 [MH-1](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/mh1.md) 的模型加载条件为准。

双层多 rank 路径还会协商统一的 device／host 特征检查点及页上限。host 检查点只保存实际通信的边界行，内部状态在 GPU 页内重算，逆向通信维持原 FP64 部分和与加法顺序。整次调用结束时，仅在 CUDA 空闲量不足以容纳后续原生暂存、且存在可回收 PyTorch 缓存时执行分配器交接。显式页上限固定页面尺寸，`capacity_state_storage host/device` 可覆盖检查点选择。详见 [MPI 边界分页](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/multi_gpu.md#双层模型的边界分页)。

单 rank 普通双层模型（Le=3，Lh=1 或 3，C≥64）使用原生主机半键、CUDA 构图和受支持的冻结映射时，从 4096 个原子起按可用显存选择单块或分页。每次重建先估算整图各阶段峰值，预留输出、排序和邻居增长空间。分页后逐页校验实际两跳节点、首层接收节点和半键数。整套静态拓扑与最大工作区能同时驻留时，在邻居更新前复用各页的索引和 CSR。坐标、晶胞和几何量逐步更新。其余多页情况按页传输拓扑。

对上述普通模型，默认 `execution_profile auto` 可在导出拓扑前完成设备整图准入。重新构建的原生接口先释放旧图，再统计包含 skin 的完整邻居表半键数，按同一工作区及原生增长预算判断整图是否可容纳。获准后直接调用完整图后端，并保留 `auto` 的工作区预算，省去 CPU 拓扑导出、分页准备及重新上传。每次邻居重建都重新判断，放不下时仍走主机拓扑与分页。显式页上限、显式 `capacity` 模式、多 rank 及不受支持的模型保留原路径。启动前设置 `HPX_NATIVE_SINGLE_DIRECT=0` 可关闭这项双层导出前检查，继续使用主机拓扑预算。此功能需要重新编译 USER-MFFTORCH，`MFF_DEBUG_BUNDLE=1` 会将获准整图记录为 `topology_backend=cuda_native_direct`。

整图调用同步后，只有驱动可用显存低于预留量且有足够的闲置缓存时，普通模型才归还 PyTorch 缓存。预算无法保证 Kokkos 后续分配成功，若走主机导出路径，主机还需容纳全部拓扑。显式设置任一页上限可保留原策略。用 `MFF_DEBUG_BUNDLE=1` 查看 `native_capacity_budget` 中的 `route`（`direct`、`resident`、`streamed`）、估算峰值与分配器交接记录。

原生单 rank 的普通三层及以上模型（Lh=Le=3，C64 或 C128）沿用设备端半键和现有逐层调度。默认自动选择滚动检查点时，超过名义页上限的整图会按实际半键数、每层宽度、完整反向传播工作区和剩余显存再次检查。预留输出和原生工作空间后还能容纳整图时，直接用单块计算。否则保留原有的一跳分页上限。此项放宽仅适用于全自动配置，显式指定页上限、逐层策略、状态存储或执行模式 `capacity` 均沿用原策略。

同一全自动单卡配置下，三层及以上、Lh=Le=3、C>128 的普通模型沿用逐层前缀重算（`prefix`）。通过结构检查后，每次重建按当前显存和实际通道、路径、半键尺寸估算整图峰值。整图放不下时，按每个一跳页面的实际节点、中心原子和半键数继续二分。层间特征和伴随保存在主机，仅按页传输所需行。主机内存需求仍随原子数、宽度和层数增加。显式设置和多 rank 调度沿用原策略。

### 普通模型的整图检查和消息内核

上述原生预算的判断优先。若原生预算尚未给出结论，三层及以上的普通模型可在单 rank 上额外检查能否用单块计算。此检查要求 CUDA 拓扑、`execution_profile auto`、逐层策略和状态存储均为 `auto`，且未显式设置页上限。仅当图超过名义页上限且模型信息足够时，才按实际半键数、模型宽度、完整反向工作区、输出和原生预留量估算。显存充足时，原控制器保留层间恒等交换并使用整图内核。否则按原策略分页和缓存。设置 `MFF_DEBUG_BUNDLE=1` 后，可在执行计划的 `auto_complete_admission` 中查看本次额外检查的结果和实际页界限。

`auto` 和 `speed` 均可在合格的完整本地图上使用冻结消息内核。整图计算时，`auto` 仅用完整模型预算之外的剩余显存分配首层矩工作区。分页时，单卡双层接收前缀以及单卡或 MPI 的多层检查点页可在满足条件时借用现有临时存储额度计算首层矩。额度不足时沿用原首层消息。双层 MPI 保留原首层消息和缓存。后续层在合格的单卡或 MPI 页上可使用紧凑接收内核，输入伴随仍覆盖全部 halo 行。节点归属、通信次数和交换次序不变。

各内核独立检查 GPU 架构和模型条件。SM80 的默认内核选择以及其他设备可用的角基融合和读出见[冻结推理说明](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/inference.md)。在所有 rank 启动前设置 `HPX_AUTO_MESSAGES=0`，可恢复此前的 `auto` 消息调度并关闭额外的整图检查。原生拓扑预算和 `HPX_NATIVE_SINGLE_DIRECT` 仍独立生效。

原生模型准备阶段在每个 rank 初始化 FP64 晶胞行列式所需的线性代数资源，随后才协商分页预算。

`mff/torch` / `mff/torch/kk` 不带 `native_periodic` 时是另一条导出 core 路线。原有 [BUILD_AND_RUN](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/lammps_user_mfftorch/docs/BUILD_AND_RUN.md) 保留 `.pt2` / TorchScript 等兼容工作流。

## 2. 模型和构建要求

| 项目 | 原生模式约定 |
|---|---|
| LAMMPS 构建 | `PKG_KOKKOS=ON`、Kokkos CUDA、`PKG_USER-MFFTORCH=ON`、`MFF_ENABLE_PERIODIC_HP=ON` |
| CUDA 设备 | `cuda`，目标 GPU CC≥8.0；二进制的 SM 与目标 GPU 相符 |
| Python | 构建时选定的 Python 能导入本库、CUDA PyTorch 及模型所需类 |
| 单位 | `units metal` |
| 模型 | 受适配器覆盖的短程、无外场、冻结 FP32 模型 |
| 邻居 | Kokkos full list；原生计划内部转换为半键 |
| Newton | `newton pair off` |
| 单 rank atom map | `atom_modify map array` 或适当的 `hash` |
| 输出 | 全局能量、力、全局 virial、每原子能量 |

本工作流由 `USER-MFFTORCH` 自己的 pair style 管理数据与求值，构建依赖是本表中的 package；不要求启用 `PKG_ML-IAP`。部分 Python checkpoint 加载类沿用含 `MLIAP` 的历史名称，不改变当前实际入口 `mff/torch/kk native_periodic`。

包含长程求解器、外场、fidelity 输入等的导出 core 应按其专用路线部署。原生模式会拒绝其不支持的组合，不把这些物理项静默略去。

## 3. 从模型文件开始

### 普通 ICTC `.pth`

由本库训练保存或由 MACE 转换产生，带模型超参数、参数和 E0 元数据：

```lammps
pair_style mff/torch/kk 6.0 cuda native_periodic model_kind ordinary
pair_coeff * * /models/ordinary-ictc.pth O Mg
```

模型 cutoff、层数、通道和角阶从 checkpoint 读取。更深网络不需要为每层写不同的 pair style。

普通原生 MACE `ScaleShiftMACE` 模型先用 `mff-convert-mace` 转换；不要只更改扩展名。转换见 [Python 与模型准备](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/python.md)。

### MH-1

```lammps
pair_style mff/torch/kk 6.0 cuda native_periodic model_kind mh1 head omat_pbe
pair_coeff * * /models/mh1.model Li P S
```

`head` 选择 checkpoint 已有的能量 head；默认 `omat_pbe`。该选择不是训练新 head，也不是更改原子类型。实际可选名称由 checkpoint 的 `heads` 决定。

```bash
python -c 'from mace_ictc.interfaces.foundation_hp import load_foundation_checkpoint; m=load_foundation_checkpoint("/models/mh1.model"); print(m.heads); print(m.atomic_numbers.tolist()); print(float(m.r_max))'
```

`radial_bank auto|full|compact` 选择 MH-1 冻结径向缓存组织方式。`auto` 采用适配器默认调度；它不等于从 checkpoint 删除未出现在当前图里的元素权重。

### OMat

模型检查、原生微调、权重打包及 Python 推理见 **[OMat-0 专章](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/omat0.md)**。

```lammps
pair_style mff/torch/kk 6.0 cuda native_periodic model_kind omat radial_mode auto
pair_coeff * * /models/omat.model Li P S
```

OMat 适配器保留其径向函数、density normalization、ZBL、E0 和元素库。`radial_mode auto` 按默认预算选择表、窄径向隐藏状态或原始网络求值；`table`、`hidden`、`live` 显式指定相应方式。

### 自动识别

省略 `model_kind` 时为 `auto`。加载器按 checkpoint 的实际结构识别适配器；显式指定与结构不符的类型会报错。文件名中的 `mh1`、`omat` 或 `.pth` 不是识别依据。

## 4. `pair_coeff`：原子类型映射

`pair_coeff` 中的元素按 **LAMMPS atom type 顺序**排列。

```lammps
# data: type1=Li，type2=P，type3=S
pair_coeff * * /models/mh1.model Li P S
```

即使 checkpoint 的内部元素顺序是全部元素的原子序数升序，这里仍按 data 文件的类型顺序填写。以下概念应分清：

- LAMMPS type ID：1、2、3……，由 data 文件定义。
- 化学元素：Li、P、S 等；接口把它们映射到原子序数和模型元素库。
- MH-1 head：例如 `omat_pbe`，选择一套已有读出/能量基线。
- E0：checkpoint 中的原子参考能，适配器按元素加入。

类型数、元素数和模型支持范围应一致。本文示例使用所有类型的完整元素映射，不使用 `NULL` 排除部分类型，也不使用 `pair_style hybrid` 拆开同一个多体模型。

## 5. 原生选项完整参考

下表选项写在 `native_periodic` **之后**，每个键后必须跟一个值。键值对可以调换顺序。

| 选项 | 默认 | 值与作用 |
|---|---|---|
| `execution_profile` | `auto` | `auto` 选择单块或分页，`speed` 强制完整本地图，`capacity` 沿用原容量调度 |
| `capacity_multilayer_schedule` | `auto` | `auto/prefix/layer_rolling/layer_checkpoint`；仅多层普通模型 |
| `capacity_state_storage` | `auto` | `auto/host/device`；双层 MPI 按显存协商，rolling 默认 device，prefix 默认 host |
| `capacity_tile_atoms` | 按模型与设备 | 每页中心原子上限，正整数 |
| `capacity_max_tile_atoms` | 按模型与设备 | 含依赖邻域的页原子上限，不小于中心上限 |
| `model_kind` | `auto` | `auto/ordinary/mh1/omat`；自动检测或要求相应适配器 |
| `head` | `omat_pbe` | MH-1 已有 head 名称 |
| `radial_lower` | `0.05` Å | 正数且小于模型 cutoff；径向插值下界 |
| `radial_mode` | `auto` | OMat：`auto/table/hidden/live` |
| `radial_bank` | `auto` | MH-1：`auto/full/compact` |
| `degree_workspace` | `auto` | `auto/yes/no`；普通模型的角阶工作区复用，按下述模型条件选择 |
| `receiver_workspace` | `auto` | `auto/compact/full`；普通模型多 rank 层间交换时的 owned-row 工作区 |
| `channel_projection` | `auto` | 普通模型的通道投影实现：`auto/legacy/triton/cublas`，见下文 |
| `mpi_mode` | `layer` | `layer/halo`；逐层特征交换或展开多层 halo |
| `mpi_staging` | `gpu` | `gpu/host/kokkos`；数据打包/导入实现，见 MPI 章节 |
| `mpi_forward_pack` | `yes` | `yes/no`；在支持的层间 GPU/Kokkos staging 中打包前向 FP32 位模式 |
| `mpi_reverse_pack` | `auto` | `auto/yes/no`；请求反向特征打包或选择原 flat-double 协议，见下文 |

其中 `head`、`radial_mode`、`radial_bank` 分别作用于相应模型族；`receiver_workspace` 和 `degree_workspace` 不是对所有模型族都同义的全局显存旋钮。

`mpi_staging kokkos` 还要求 LAMMPS 核心有匹配的 Pair 设备通信 ABI 和调度控制字段。构建时自动检测；缺失或不匹配时会明确报错，默认 `gpu` 不依赖这组可选回调。

### 反向特征打包与 MPI 临时张量寿命

`mpi_reverse_pack auto` 默认请求反向特征打包；`yes` 同样请求打包并保留全部资格检查，`no` 使用原 flat-double 协议。省略该 CLI 选项时，兼容环境变量 `MFF_NATIVE_REVERSE_PACK=0|1` 可关闭或请求打包。显式 CLI 优先于环境变量，包括 `mpi_reverse_pack auto` 覆盖环境中的 `0`。

只有原生 `mpi_mode layer`、`mpi_staging gpu`、兼容的 CommBrick 通信器、有效索引计划与逐包计数均满足条件，且所有 rank 达成一致时，才启用打包。`host`、`kokkos` 或无法识别 Pair dispatcher 的 CommKokkos 构建统一回退 flat；单 rank 折叠和 `halo` 不执行这项逐层打包。

尚无 FP64 部分和的原始 FP32 源行把两个原始位模式装入一个64位载体；已有 FP64 部分和的行按原 double 值传输。接收端保持既有加法顺序、FP64 部分和与最终转换位置，不改变模型张量 dtype、FP64 能量或引入补偿算法。格式与资格细节见[MPI 章节](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/multi_gpu.md#6-前向打包与反向精度)。

普通模型 `FrozenInference` 的动态 MPI 显式伴随默认在最后一次读取入队后释放死临时张量。设置 `ICTC_HP_RELEASE_ADJOINT_SCRATCH=0` 可恢复此前的张量寿命；无 feature exchange 的单卡调用与 recorded 执行路径保持原行为。该控制只调整寿命，保留当前流同步和原计算精度。

### 普通模型的通道投影

`channel_projection auto` 根据模型的隐藏角阶和通道数选择通道线性映射。隐藏角阶 `Lh ≥ 2` 且 `C ≥ 64` 时，前向与伴随固定采用严格 FP32 的 cuBLAS，不随每个 rank 的局部原子数切换实现。这里的 `Lh` 指隐藏特征的最高角阶，不是边几何的最高角阶。其他配置沿用原调度。

| 值 | 作用 |
|---|---|
| `auto` | 采用上述模型配置调度，作为默认选项 |
| `legacy` | 恢复旧通道投影调度，并关闭 auto 角阶工作区；显式 `degree_workspace yes` 保留手动行为 |
| `triton` | 显式使用 Triton 通道投影 |
| `cublas` | 显式使用严格 FP32 的 cuBLAS 通道投影 |

```lammps
variable channel_projection index auto
pair_style mff/torch/kk 6.0 cuda native_periodic model_kind ordinary &
  channel_projection ${channel_projection}
```

例如，在启动命令中加 `-var channel_projection legacy` 可对照旧投影调度。该设置不要求通道数是 32 的倍数，奇数通道也适用。`degree_workspace yes` 仅在 `C ≥ 128` 且 C 是 64 的倍数时生效，生效时不能与 `channel_projection triton` 组合。其他通道配置会忽略角阶工作区请求，例如 C65 不因这组参数而报错。MH-1 和 OMat-0 使用各自的投影实现，仅接受 `channel_projection auto`。

新 C++ 接口默认 `degree_workspace auto`：仅对隐藏 `Lh ≥ 2`、`C ≥ 128` 且 C 是 64 倍数的普通模型启用按输出角阶复用工作区。选择 `channel_projection legacy` 或 `triton` 时，auto 将工作区关闭。隐藏 L1 / 边 L3 的模型保持关闭，MH-1 和 OMat-0 保留各自的工作区行为。这个选择只读取模型结构，不随原子数或分域变化。

```lammps
variable degree_workspace index auto
pair_style mff/torch/kk 6.0 cuda native_periodic degree_workspace ${degree_workspace}
```

用 `-var degree_workspace no` 关闭，或用 `-var degree_workspace yes` 显式请求原工作区方案。Python 专用类 `KokkosPeriodicHP` 的构造默认仍为 `degree_workspace=False`，显式传 `None` 才请求 auto。这样，旧 C++ 桥省略 false 参数时，其默认关闭和显式 no 仍有效。通用 `prepare_periodic` 的默认值也仍为 False。执行计划日志中的 `degree_workspace_requested` 为 null/false/true，分别表示 auto/no/yes，`degree_workspace` 则记录实际是否启用。

`degree_workspace auto`、`mpi_reverse_pack` 及其默认行为需要匹配的 Python 与原生 C++ 二进制。更新后重新安装 `USER-MFFTORCH`、使用匹配的 CMake 检测并完整重编译 LAMMPS，再启动新进程。仅更新 Python 不会给旧二进制增加新选项或默认值；旧工作区选项继续保留其 yes/no 行为。

基类另有 `depth K` 参数。如果确实要指定，放在 `native_periodic` 之前，并与 checkpoint 的层数完全一致。通常省略即可由模型确定。

```lammps
pair_style mff/torch/kk 6.0 cuda depth 3 native_periodic model_kind ordinary
```

### LAMMPS 选项与 Python CLI 的区别

`--hpx-node-page`、`--hpx-message-page-edges`、`--hpx-radial-cache-bytes` 等属于 OMat Python CLI/API，当前不属于原生 pair style 的键。把它们直接追加到 `pair_style` 会得到参数错误。

同样，`mff-train --periodic-first-message` 和 `--periodic-species-linear` 是训练调度，不能当作冻结 LAMMPS 推理选项。

## 6. cutoff、skin 和短键

模型 cutoff 是网络物理定义的一部分。输入中的 `CUTOFF` 要与 checkpoint 一致，不能为了更快或更省显存擅自缩短。

```lammps
neighbor 0.5 bin
neigh_modify every 1 delay 0 check yes
```

`0.5` 是邻居 skin；候选邻居可包含模型 cutoff 以外的边，模型仍按自身 cutoff 求值。候选图在有效 skin 内复用，在 LAMMPS 邻居重建时刷新。

`radial_lower` 是插值区间的下界，**不删除短键、不筛掉构型、不把力钳成常数**。普通原生计划中，图内出现短于下界的键时转为原始径向网络的直接半键求值；模型族适配器按自身原始径向回退实现处理。能量/力仍属于原模型。退回直接计算可能改变性能，应把实际键长范围纳入部署验证。

```lammps
variable radial_lower index 0.05
pair_style mff/torch/kk 6.0 cuda native_periodic radial_lower ${radial_lower}
```

```bash
lmp ... -var radial_lower 0.6 -in in.lmp
```

只有输入把该值定义成 `index` 变量并在 pair style 使用它，`-var` 才会影响该设置。

模板中的文件路径使用不含空格的目录，例如 `read_data ${data}`。LAMMPS 对引号内文本的变量替换有特殊规则；不要直接改成 `read_data "${data}"`。shell 命令里的 `-var data "$PATH_TO_DATA"` 仍按 shell 规则加引号。详见 [LAMMPS 输入解析规则](https://docs.lammps.org/Commands_parse.html)。

## 7. 完整可运行示例

仓库提供：

- [生成演示模型与 MgO data](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/prepare_demo.py)。
- [完整原生输入](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/in.native)。
- [重启输入](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/in.restart_native)。
- [每 rank 绑定一张 GPU 的启动器](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/run_rank.sh)。
- [逐条运行命令](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/README.md)。

可以复用输入模板加载自己的模型：

```bash
mkdir -p /runs/mh1-smoke
cd /runs/mh1-smoke
export CUDA_VISIBLE_DEVICES=0
bash "$HPX_ROOT/examples/lammps/run_rank.sh" "$HPX_LMP" \
  -in "$HPX_ROOT/examples/lammps/in.native" \
  -var data /data/system.data \
  -var model /models/mh1.model \
  -var elements 'Li P S' -var model_kind mh1 -var head omat_pbe \
  -var cutoff 6.0 -var steps 20 -var dt 0.0001 -var temperature 300
```

模板的默认步长是用于连通检查的 0.1fs；这不是对所有模型都最优的 MD 参数。模板会新建速度、NVE 积分器和固定名称的输出文件，应为每次运行选择独立目录。

## 8. 第一次 `run 0` 检查什么

```lammps
run 0
print "ENERGY $(pe:%.17g)"
write_dump all custom initial.dump id type x y z fx fy fz modify sort id format float %.17g
```

`run 0` 会实际加载模型、建立邻居/计划并计算能量和力。检查：

1. 没有模型、cutoff、元素、Python 或 CUDA 导入错误。
2. 能量和力均有限。
3. 与相同坐标/晶胞的参考实现对照。
4. 类型映射和 E0 一致；不能只比较每原子平均能量就忽略类型错配。

首次运行可临时设置 `MFF_DEBUG_BUNDLE=1` 查看模型族、层数、半键数、显式伴随与能量累加说明。正常生产不需要每次邻居重建都输出这些日志。

```bash
export MFF_DEBUG_BUNDLE=1
# 运行检查后：
unset MFF_DEBUG_BUNDLE
```

该诊断开关按环境变量是否存在判断；`MFF_DEBUG_BUNDLE=0` 仍会启用，关闭应使用 `unset`。

## 9. 能量、每原子能和单位

| 量 | 本接口中的单位 / 含义 |
|---|---|
| `pe` | eV，含 checkpoint 的 E0 和适配器保留的附加能量 |
| `fx,fy,fz` | eV/Å |
| `c_pe_atom` | eV/atom 的逐原子能量贡献 |
| LAMMPS `press/pxx/...` | `metal` 单位的 bar，通常含动能项 |
| Python 原生 `stress` | 应变能量导数除以体积，eV/Å³ |
| 时间 / 步长 | ps；1fs = 0.001ps |
| 质量 | `metal` 对应 g/mol |

```lammps
compute pe_atom all pe/atom
compute pe_sum all reduce sum c_pe_atom
thermo_style custom step atoms pe c_pe_sum temp
```

对只含该势的体系，owned 原子的每原子能量和应与全局势能一致。多 rank 会按所有权归约，不能再把完整 ghost 节点的能量重复加到全局能量里。

特征 FP32 不等于把总能量放在 FP32 中求和。原生路线把相应能量项在归约前保留/提升为 FP64，包括 ZBL 的相关能量累加；力最终按接口返回的 FP32 特征精度组装到 LAMMPS 力数组。

## 10. 全局压力与每原子应力

原生模式提供 **global virial**，因此可输出全局压力并用于需要它的积分器：

```lammps
thermo_style custom step temp pe pxx pyy pzz pxy pxz pyz vol
```

若要单独比较势的 virial 压力，排除动能项：

```lammps
compute pvir all pressure NULL virial
thermo_style custom step pe c_pvir[1] c_pvir[2] c_pvir[3] c_pvir[4] c_pvir[5] c_pvir[6]
```

Python 应力与 LAMMPS 压力存在符号和单位转换。不要把含动能的 `pxx` 与势能应变导数直接比较。

普通模型、MH-1 和 OMat-0 的 `native_periodic` 路径均在 HPX 求力过程中生成全局应变导数。请求压力时复用半键梯度并进行 FP64 归约，随后由接口转换为 LAMMPS virial，不切换到通用应变自动微分。每个 MPI rank 返回本地 owned 能量的应变导数，LAMMPS 对各 rank 的 virial 求和。晶胞变化和邻居重建后，周期位移、体积及对应的归约计划随之更新。

普通模型请求全局 virial 时，完整图以及 `prefix` 分页的能量和伴随计算沿用原消息路径。`prefix` 在此之前单独执行投影前向，这一步不计算 virial，仍可使用后续层的紧凑接收前向内核。多层检查点页仍可使用 `auto` 页内优化。`layer_rolling` 页的前向、重算和伴随使用同一首层角基，几何归约精度和 MPI 交换协议不变。

当前原生路径不提供 `compute stress/atom` 所需的逐原子 virial，也不提供导出 core 的 `compute mff/torch/phys` 物理缓存。请求这些量会明确报错。逐原子能量 `compute pe/atom` 属于支持输出。

## 11. NVE / NVT / NPT

选择一个积分器，并按真实体系设置步长、温度和阻尼。

```lammps
# NVE
fix integrate all nve

# 或 NVT；temperature 和阻尼的单位为 K / ps。
fix sample all nvt temp 800 800 0.1

# 或 NPT，采用全局压力；仅用于适合该系综/模型的体系。
fix sample all npt temp 300 300 0.1 iso 0 0 1.0
```

示意中的三个 `fix` 是三种选择，不能原样同时启用。压力控制时晶胞变化，接口会更新晶胞数据；候选图仍由 LAMMPS 邻居机制维护。全局 virial 的支持不等于已经为任意材料验证了合适的 NPT 参数。

结构最小化也反复请求实际位置的能量与力；可先用小规模、有限迭代的 `minimize` 检查，再按物理目标选择收敛条件。

## 12. 动态邻居与原子迁移

LAMMPS 在邻居重建、原子数/owned 行变化时通知原生适配器重新建立图状态。图相关状态包括半键索引、元素分组、页索引和 MPI 交换计划；不可变的模型常量在适用时复用。

用户不需要手动缓存一份从不变化的邻居图，也不应为了复用计划关闭必要的邻居重建。`neigh_modify every 1 delay 0 check yes` 是本说明书的起点。

在演示体系中，可移动一个原子并重新求值来检查图刷新：

```lammps
group move_one id 1
displace_atoms move_one move 0.7 0.03 0.01 units box
run 0
write_dump all custom graphB.dump id type x y z fx fy fz modify sort id format float %.17g
```

与参考比较时读取移动后的同一构型；模型权重和 cutoff 保持相同。

Python 用户自行创建 `PeriodicGraph` 时则承担对应责任：位置/晶胞可以随有效候选图变化；边、元素或 batch 变化后要重建图。详见 [Python 章节](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/python.md)。

## 13. 二进制重启

原生 pair style 的 `restartinfo=0`，**restart 不会把模型权重或 pair 参数变成自包含模型文件**。继续运行时仍需提供模型文件，并重新声明 pair style / pair coefficients。

```lammps
# 原运行中：
restart 50000 restart.*.bin
write_restart restart.final.bin
```

继续时：

```lammps
units metal
atom_style atomic
atom_modify map array
read_restart restart.final.bin
pair_style mff/torch/kk 6.0 cuda native_periodic model_kind mh1 head omat_pbe
pair_coeff * * /models/mh1.model Li P S
neighbor 0.5 bin
neigh_modify every 1 delay 0 check yes
# 与原运行相同的 fix ID 和 style，用于恢复其可持久化状态。
fix sample all nvt temp 800 800 0.1
run 0
run 100000
```

维持连续轨迹时保留原坐标、速度、周期镜像和时间步编号，不重抽速度。需要保留 MSD 原点等 compute 状态时，继续声明原有 compute/group ID 和定义，并检查 LAMMPS 的 restart state 分配日志。

`run 100000` 表示再推进100000步；`run 100000 upto` 表示推进到绝对 step100000。根据原时间步选择，避免把累计时长算错。

重新加载后先比较 `run 0` 的位置、速度、能量、力与前一段末态，再开始后续长段。周期等价坐标可能相差整数晶格矢量；核验物理状态时要同时考虑周期镜像。

## 14. 调显存的顺序

1. 先确认是原生模式、正确适配器和 `mpi_mode layer`。
2. 普通多 rank 模型保留 `receiver_workspace auto`；必要时用 `full` 做受控对照。
3. MH-1 使用 `radial_bank auto`，OMat 使用 `radial_mode auto`，记录实际选择。
4. 适用的普通高隐藏角阶模型保留 `degree_workspace auto`，用 `no` 做对照或用 `yes` 显式选择原工作区方案。
5. 对动态大图的碎片问题，可在启动前设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，前提是所用 PyTorch 支持。
6. 同时观察各 rank 的峰值；分域不均衡不能靠全卡平均显存掩盖。

这些控制项不改变模型 cutoff、元素定义或物理能量项。切到 `live` / 直接径向求值可能牺牲速度；选择 `full` 缓存也不保证显存更低。以实际工作负载验证。

## 15. 迁移、更新和排错入口

升级 HPX Python 时同步所有计算节点；更新 C++ 时重新安装 package 并重编译。已有进程持有旧 Python 模块和已加载计划，应从明确的软件版本启动新运行。

多 GPU 和 Slurm 的命令见[专章](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/multi_gpu.md)。发生错误时保留完整启动命令、`lmp -h`、模型元数据、GPU 绑定和原始日志，再按[错误信息索引](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/troubleshooting.md)定位。
