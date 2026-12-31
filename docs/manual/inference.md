# 默认动态推理与容量调度

[English](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/inference.md) · [说明书](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/README.md) · [LAMMPS](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/lammps.md)

## Python 入口

`prepare_inference` 加载普通 ICTC、OMat-0 或 MH-1 冻结 checkpoint，统一选择完整单块或分页能量、力和全局应力求值。低层 `prepare_periodic`、`prepare_omat_inference` 和训练 API 保持原有接口。

```python
import torch
from mace_ictc.hp import PeriodicGraph, prepare_inference

# 完整、双向的候选邻居图；拓扑可以留在 CPU。
graph = PeriodicGraph.from_directed(numbers, batch, source, receiver, units, device="cpu")
positions = torch.as_tensor(xyz, device="cuda", dtype=torch.float64)
cell = torch.as_tensor(box, device="cuda", dtype=torch.float64).reshape(1, 3, 3)
plan = prepare_inference("model.pth", graph, positions)  # execution_profile="auto"
result = plan(positions, cell, stress=True)
print(plan.diagnostics())
```

此入口要求一个完整周期胞，`batch` 全为 0。`model_kind="auto"` 根据 checkpoint 结构识别模型；MH-1 的 `head` 默认为 `omat_pbe`。返回 `energy[1]`、`interaction_energy[1]`、`atomic_energy[N]` 和 `forces[N,3]`，请求时还返回 `stress[1,3,3]`，单位为 eV/Å³。总能量包括 checkpoint 的 E0，`interaction_energy` 减去 E0，仍保留模型的 ZBL 等相互作用项。能量归约为 FP64，神经网络使用原生 FP32。

坐标和晶胞在每次调用时提供。邻居或元素改变后显式替换图：

```python
plan.with_graph(new_graph, new_positions)  # 原位更新，返回同一个 plan
result = plan(new_positions, new_cell)
```

计划是串行使用的单设备对象。冻结参数改变后重新准备计划。求力时关闭 `torch.inference_mode()` 和 autocast；入口支持 `torch.no_grad()`。执行不使用 CUDA Graph、TF32 或 BF16 补偿。

## 默认选择与显式切换

| 设置 | 行为 |
|---|---|
| `execution_profile="auto"`（默认） | 在名义页上限内或通过整图显存检查时采用单块，其余情况分页。普通模型可使用下述消息优化 |
| `execution_profile="speed"` | 强制完整图，启用适用的完整图优化 |
| `execution_profile="capacity"` | 沿用原容量调度，跳过 `auto` 专用的消息优化和额外整图检查 |
| `multilayer_schedule="auto"` | 多层普通模型需要分页时，兼容的结构走 GPU rolling，其余走 prefix |
| `multilayer_schedule="prefix", state_storage="host"` | 原多层 prefix 路径 |
| `multilayer_schedule="layer_rolling"` | 显式要求 rolling，结构不支持时报告错误 |

GPU rolling 当前覆盖 C64/C128、隐藏角阶与边角阶均为 3、三层及以上的兼容普通骨干。准备时还检查每层乘积、投影、skip、读出和能量项。默认调度在结构不满足时选择 prefix，并在 `automatic_schedule_reason` 中给出原因。两层普通模型采用完整感受野分块。

两层普通模型、OMat-0 和 MH-1 的单卡分页保留完整两跳邻居和几何量，再按每层实际所需的节点计算：第一层更新中心原子及其一跳邻居，第二层只更新中心原子。力和应力的伴随仍覆盖全部依赖边，包含 halo 对中心能量的贡献。页内特征随每次调用的坐标和晶胞重新计算。原来的空间二分与页大小界限继续控制工作区，单块完整图采用完整图快路径。普通模型设置 `receiver_workspace="full"` 时保留完整节点工作区。MPI 的 ownership 和特征交换仍采用各自的调度。

感受野分页中的 `evaluated_atoms` 统计各页包含 halo 的节点总量。`plan.diagnostics().get("layer_evaluated_atoms")` 给出两层实际更新的节点总量，未采用逐层节点范围的路径返回 `None`。邻居或元素变化后，通过 `with_graph` 重新绑定图和依赖范围，并重新统计 E0。

GPU rolling 默认将早期消息和投影检查点保存在设备上，仅在当前调用内复用页几何。`state_storage="host"` 可以显式选择 host 检查点。prefix 默认 host。`tile_atoms` 限制每页中心原子数，`max_tile_atoms` 限制包含依赖邻域的总原子数。默认值根据骨干、深度和设备总显存缩放。这些是节点数界限，实际字节用量还取决于邻居密度、模型状态、输出和通信字段。整图显存检查读取模型和图的尺寸及显存计数，无需试跑。分配失败后不会自动重试。

```python
speed = prepare_inference(path, graph, positions, execution_profile="speed")
prefix = prepare_inference(path, graph, positions, execution_profile="capacity",
    multilayer_schedule="prefix", state_storage="host")
```

显式参数只作用于该实例，优先于环境变量。未传参数时分别读取 `HPX_EXECUTION_PROFILE`、`HPX_CAPACITY_MULTILAYER_SCHEDULE`、`HPX_CAPACITY_STATE_STORAGE`、`HPX_CAPACITY_TILE_ATOMS` 和 `HPX_CAPACITY_MAX_TILE_ATOMS`。Python 单卡入口的自动 storage 为 rolling/两层 owner pages 选择 device，为 prefix 选择 host。原有 `prepare_capacity_inference` 保留完整感受野分页语义，默认新代码使用 `prepare_inference`。

## 普通模型的冻结优化与 ZBL

对无需计算应力的完整本地图，普通模型默认将第一层角基变换合入对称收缩，并选择适用的向量化角函数和融合读出。隐藏层投影与 SiLU 使用 FP32，能量尾项和读出输入伴随的加权归约保留 FP64。三个选项分别由 `HPX_ORDINARY_FIRST_BASIS_FUSION`、`HPX_ORDINARY_VECTOR_HARMONICS` 和 `HPX_ORDINARY_FP32_HIDDEN_READOUT` 控制，默认均为 `1`。在准备计划前设为 `0` 可分别关闭，不匹配的角基结构沿用原路径。这些选项与下述 SM80 内核的默认开关独立。其他 GPU 上满足条件的完整图仍可使用原有的角基融合和读出。显式设置 `ICTC_HP_BATCHED_FP64_READOUT=1` 时，适用的双层单元素批量读出优先于新读出。

在 SM80 上，采用冻结 FP32 权重、三次径向表和至少两层交互的普通网络，默认在合格的完整图上启用按元素分组的首层矩和后续层的接收端预收缩伴随。两项都要求至少 4,096 个输入原子和 16,384 条半键。内核按实际通道数、深度和耦合路径生成，支持边角阶 1–3、合法隐藏角阶及非 32 倍数的通道数。消息使用 FP32，能量、E0 和 ZBL 累加保留 FP64。各内核独立检查设备和结构。其他 SM 沿用各自默认设置，可显式请求支持的通用内核。录制执行和不匹配的结构沿用原路径。

`HPX_ORDINARY_FIRST_MOMENTS=0` 和 `HPX_ORDINARY_RECEIVER_MESSAGE=0` 分别关闭首层矩和后续层接收端预收缩。首层优化要求可分离的标量嵌入、可折叠的角基及 `HPX_ORDINARY_FIRST_BASIS_FUSION=1`，支持检查点元素库内任意元素组合。一至三种活跃元素保留原专用内核。更多元素的合格完整单块，在 C≤128 时默认共享一份径向表，分别保留发送元素因子和接收元素线性映射；反向复用半键两端的径向值，并在最后一次使用时原位消费私有首层伴随，避免新增整图中间场。`HPX_ORDINARY_FIRST_FACTORED=0` 可关闭这条路径。其他宽度在预算允许时使用按发送元素存储的系数表，接收元素选择在节点上计算一次；额度不足时按发送元素和接收节点分块，不构造完整的元素对系数表。

`HPX_ORDINARY_FIRST_MOMENTS_TILE` 指定首层矩分块行数上限，范围为 1–32,768，默认 32,768。原小元素路径和窗口路径的临时额度上限为 512 MiB。`speed` 的发送元素表及其临时张量合计上限为 1 GiB，`auto` 则使用完整模型预算扣除后的可用额度。超过后备表预算的大词表使用有界首层工作区。折叠常量以 FP64 构建后转为 FP32，消息求值使用 FP32。

默认 `auto` 和显式 `speed` 都可在合格的完整单块上使用这些内核。`auto` 在预留完整模型工作区、输出和原生运行时所需空间后，才用剩余显存分配首层矩工作区。余量不足时沿用原首层消息，后续层仍可独立优化。`auto` 保留原有径向系数表。

合格的 C64 双层模型继续使用专用内核。`HPX_ORDINARY_C64_FIRST_MOMENTS`、`HPX_ORDINARY_C64_FIRST_TILE` 和 `HPX_ORDINARY_C64_MESSAGE` 仍有效。通用开关优先，设为 `0` 关闭对应优化，设为 `1` 允许适用的通用或 C64 专用调度。未设置相应通用开关时，原 C64 关闭设置继续生效。

`auto` 分页时，后续消息可以分别指定输入行数与接收行数，输入伴随仍覆盖全部 halo 行。单卡双层紧凑接收前缀，以及单卡或 MPI 的多层检查点页（包括 rolling），满足条件时还可使用首层矩。小元素页的首层矩要求 SM80、边角阶 3、三次径向表和 64 个径向分量；更多元素的页按实际角阶、径向宽度和工作区额度选择窗口路径。额度不足时沿用原首层消息，页上限不变。双层 MPI 的首层消息和缓存沿用原调度，后续层可使用紧凑接收内核。节点归属、halo 范围和通信次数不变。

应力保持原角基变换、转置和 FP64 几何归约。更多元素且 C≤128 的合格完整本地图，默认在原有首层预留内分块计算共享径向表、发送因子和接收映射，接收元素和节点都按预算切分，不新增整图缓存。`HPX_ORDINARY_FIRST_FACTORED=0` 同时关闭这条应力路径。`prefix` 页的能量和伴随阶段保留原消息路径；其独立投影阶段先以无应力方式执行，后续层前向可使用紧凑接收内核。多层检查点页的应力调用仍可使用页内优化。`layer_rolling` 页的前向、重算和伴随使用同一首层角基。

普通冻结推理在未启用首层矩优化，或双层模型使用域交换时，保留不超过 1 GiB 的原配对表，并在容量规划前计入存储。更大的词表对已知原生交换计划使用有界窗口，临时额度取自原首层节点状态的预算，保留输入伴随、角基和缓存读写顺序。`HPX_ORDINARY_FIRST_MOMENTS=0` 可关闭这项临时扩窗。`HPX_AUTO_MESSAGES=0` 控制原有 auto 消息与整图准入，不关闭多元素后备路径的工作区选择。

超过三种活跃元素的合格完整本地图还默认使用 C64/C128 首层 CUDA 内核，覆盖边角阶1–3和64维三次径向表，元素可任意选自检查点词表。前向一次遍历全部角阶，伴随联合处理同一半键的两个端点，复用原工作区和私有首层伴随。`HPX_ORDINARY_FIRST_FACTORED_CUDA=0` 将首层边计算和接收映射一起切回原通用算子。一至三种活跃元素、其他宽度、径向布局、应力及未满足条件的所有权页保留原调度。首层矩路径的自动启用仍要求 SM80；内部 CUDA 算子在已启用该路径时支持 SM80 及以上设备。

同一合格路径的接收元素线性映射默认以 CUDA 块在原张量上计算，并在一次发射中覆盖全部角阶。块先把自己的所有输入读入共享内存，再写回结果，避免原位矩阵乘法覆盖未使用的输入。`HPX_ORDINARY_FIRST_SELECTOR_CUDA=0` 可单独关闭这一步，首层边计算仍可使用 CUDA 路径。两项优化都不新增全局工作区。

### OMat-0 与 MH-1 冻结融合

兼容架构的完整本地图默认在 `auto` 和 `speed` 中启用同一套节点、层间投影和读出融合。元素组合使用检查点内的真实元素编号，保留完整元素库和已有 heads。MH-1 按当前图实际占用的有向元素对准备径向表；OMat 按活跃元素组合准备表，并仅合并 FP64 拟合均值完全相同的 Agnesi 元素对。两者都受原显存预算限制。OMat 发送元素窗口只调整原额度内的形状，MH-1 可选缓存则在扣除原模型工作区后准备。真实分页、所有权前缀和 MPI halo 保留原预算。训练入口不应用这些冻结推理默认值。

`HPX_PRETRAINED_FUSION=0` 关闭这组自动默认值，仍尊重已有显式低层开关。选项在图准备时保存到各自计划，不通过修改进程环境传递。`diagnostics()['frozen_fusion']` 报告实际节点 VJP、层间桥接、OMat 窗口折叠与接收排序、向量系数包及激活缓存额度。邻居或元素改变后 `with_graph` 重新选择；待准备的计划不报告上一张图的融合状态。

### 整图显存检查

在单设备上使用 CUDA 拓扑时，三层及以上的普通模型可对超过名义页上限的图额外检查整图显存。执行模式、逐层策略和状态存储须均为 `auto`，且两个页上限都未显式设置。已有原生预算结论优先。检查按实际半键数、模型宽度、完整反向工作区、输出和原生预留量估算显存。通过后，原控制器使用完整图内核并保留层间恒等交换。未通过或缺少所需模型信息时，沿用原分页和缓存策略。双层模型、MPI、OMat-0 和 MH-1 的整图选择规则不变。

首次求值后查看 `plan.diagnostics()["schedule"]` 可确认实际执行路径。在 `auto` 下，`direct` 表示实际使用整图单块，即使 `capacity_multilayer_schedule` 显示 `layer_rolling`。`plan.diagnostics().get("auto_complete_admission")` 仅在执行额外检查时返回预算和选择结果。通过 `with_graph` 换图后会重新判断。准备计划前设置 `HPX_AUTO_MESSAGES=0` 可恢复此前的 `auto` 消息调度并关闭额外检查。原生拓扑预算继续生效，训练路径不变。

### ZBL 排斥项

普通 checkpoint 启用 ZBL 后也可使用半键显式求力。`prepare_inference` 和 LAMMPS 接口读取 checkpoint 的 ZBL 设置，保留其平滑截断、系数和边计数。排斥项在神经网络的能量缩放和平移之后加入，能量和几何导数使用 FP64。ZBL 外截断不能超过骨干模型截断。

低层 API 接受库内的 `ZBLRepulsionWrapper`，或通过 `ordinary_zbl` 传入同一份配置。以下两种方式任选一种：

```python
from mace_ictc.hp import configure_model, prepare_periodic
from mace_ictc.models.zbl import ZBLConfig, ZBLRepulsionWrapper

wrapped = ZBLRepulsionWrapper(model, ZBLConfig(enabled=True))
wrapped.eval().requires_grad_(False)
configure_model(wrapped, policy="generated")
plan = prepare_periodic(wrapped, native_inference=True, intervals=768, degree=3)
# 等价配置入口：prepare_periodic(model, ordinary_zbl=ZBLConfig(enabled=True), ...)
```

ZBL 同时进入应力、短键求值和分页的物理能量与力。分页重算神经网络伴随时不会重复加入排斥项。`prepare_periodic(wrapped, training=True)` 保留可微的 FP64 ZBL，用于能量、力和应力损失的参数梯度。上述冻结神经网络融合不改变训练内核。

训练使用独立加载的训练模型，保留原训练配置中的参数可训练性和 TP 路径权重冻结设置。先调用 `training_model.train()`，再以 `configure_model(training_model, training=True, policy="generated")` 配置，最后调用 `prepare_periodic(training_model, training=True)`。上面的 `eval().requires_grad_(False)` 示例用于冻结推理。

## 后续层消息调度

以下两项适用于合格的 `speed` 完整图，以及普通模型 `auto` 的完整单块和分页。完整图或当前页须有至少 4,096 个输入原子和 16,384 条半键。输入原子数包含 halo。设置 `HPX_ORDINARY_SHARED_FORWARD=0` 和 `HPX_ORDINARY_RECEIVER_GROUPS=original` 可切回上一版冻结消息调度，首层矩和接收端预收缩仍保留。分组开关只影响通用接收端伴随，专用 C64 receiver48 内核不变。

SM80 上满足前述冻结条件、边角阶为 3 且通道数至少为 64 的普通模型，在合格的完整图和页内默认将后续层每条边的角向耦合结果放在块内共享，供不同通道复用。`HPX_ORDINARY_SHARED_FORWARD=0` 可保留原前向，其他配置可显式设为 `1` 请求新前向。该路径不分配全图的边投影数组。`HPX_ORDINARY_SHARED_FORWARD_TILE` 可取 32/64/128（C≤64 时默认 64，其余默认 128），`HPX_ORDINARY_SHARED_FORWARD_FIELDS` 可取 32/48/56/64（默认 56），`HPX_ORDINARY_SHARED_FORWARD_WINDOW` 可取 8/16（默认 16），每块共享内存上限 24 KiB。关闭时忽略这三个调优参数。调度保留原始稀疏耦合求和顺序，并完整覆盖写出，省去输出清零。显式指定旧 C64 消息模式时，共享前向默认关闭。将通用前向开关设为 `1` 后，兼容的标准系数布局可使用共享前向。`speed` 中重新打包系数的开发模式保留专用前向。`auto` 的 C64 完整单块仅使用原表支持的 `single`、`receiver0` 或 `receiver48` 特化，请求重新打包时回退到 `single`。

`HPX_ORDINARY_RECEIVER_GROUPS=input` 将复用相同输入分量的伴随路径编入同组，保留 gate 编号和组内路径顺序。只有输入读取数或组数下降、且另一项不增加时才采用新分组，否则复用原内核。使用通用接收端伴随时，合格的 SM80 冻结模型默认使用 `input`，其他设备默认使用 `original`。请在准备模型前设置这些开关。Python 与 LAMMPS 使用相同的内核选择条件。

## 命令行

`mff-infer` 读取一个周期胞的 NPZ：`positions, numbers, batch, source, receiver, units, cell`。候选边和晶格平移遵循 [Python 图约定](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/python.md#4-周期图的数据约定)。CLI 使用 FP32 几何，Python 和 LAMMPS 入口还接受 FP64 几何。

```bash
mff-infer model.pth graph.npz result.npz --stress
mff-infer model.pth graph.npz result-speed.npz --hpx-execution-profile speed
mff-infer model.pth graph.npz result-prefix.npz --hpx-execution-profile capacity \
  --hpx-capacity-schedule prefix --hpx-capacity-state-storage host
mff-infer mh1.model graph.npz result.npz --model-kind mh1 --head omat_pbe
```

`mff-omat-infer` 共享上述调度选项，并保留 OMat 径向缓存、插值和内部工作区参数。其已有的多周期胞批量输入沿用完整图路径，显式 capacity 要求单胞。输出 NPZ 包含能量、力、可选应力和 JSON 字符串 `hpx_diagnostics`。

## LAMMPS

`mff/torch/kk native_periodic` 默认同样采用 auto，保留 `mpi_mode layer` 的 owned/ghost 语义和逐层特征交换。以下选项需要用当前 C++ 源码重新构建接口：

```lammps
# 默认自动调度
pair_style mff/torch/kk 6.0 cuda native_periodic
# 原完整图路径
pair_style mff/torch/kk 6.0 cuda native_periodic execution_profile speed
# 原 prefix 路径
pair_style mff/torch/kk 6.0 cuda native_periodic execution_profile capacity &
  capacity_multilayer_schedule prefix capacity_state_storage host
```

还可传 `capacity_tile_atoms N` 和 `capacity_max_tile_atoms N`。未提供的选项继承同名 HPX 环境变量，因此旧二进制可用环境变量选择运行时调度。所有 MPI rank 使用相同 profile、schedule 和 storage，分页数量可以不同。邻居重建、空 owner rank、短键原径向回退、全局应力和 ghost 力回传仍遵循原接口协议。参数及多卡启动见 [LAMMPS](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/lammps.md) 和 [多 GPU](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/multi_gpu.md)。

匹配新版原生二进制的双层 MPI 调度会按可用显存协商检查点位置和页上限。host 模式只保留实际通信的边界行，内部特征在 GPU 页内重算。该原生预算与 Python 单卡入口的整图显存检查和名义页上限分别管理，见 [双层边界分页](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/multi_gpu.md#双层模型的边界分页)。
