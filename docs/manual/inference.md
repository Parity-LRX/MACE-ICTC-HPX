# 默认动态推理与容量调度

[English](en/inference.md) · [说明书](README.md) · [LAMMPS](lammps.md)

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
| `execution_profile="auto"`（默认） | 单块完整图走原完整图内核；超出页界限后分页 |
| `execution_profile="speed"` | 强制原完整图路径 |
| `execution_profile="capacity"` | 显式采用与 auto 相同的容量调度 |
| `multilayer_schedule="auto"` | 兼容的多层普通模型走 GPU rolling，其余保留 prefix |
| `multilayer_schedule="prefix", state_storage="host"` | 原多层 prefix 路径 |
| `multilayer_schedule="layer_rolling"` | 显式要求 rolling，结构不支持时报告错误 |

GPU rolling 当前覆盖 C64/C128、隐藏角阶与边角阶均为 3、三层及以上的兼容普通骨干。准备时还检查每层乘积、投影、skip、读出和能量项。默认调度在结构不满足时选择 prefix，并在 `automatic_schedule_reason` 中给出原因。两层普通模型采用完整感受野分块。

两层普通模型、OMat-0 和 MH-1 的单卡分页保留完整两跳邻居和几何量，再按每层实际所需的节点计算：第一层更新中心原子及其一跳邻居，第二层只更新中心原子。力和应力的伴随仍覆盖全部依赖边，包含 halo 对中心能量的贡献。页内特征随每次调用的坐标和晶胞重新计算。原来的空间二分与页大小界限继续控制工作区，单块完整图采用完整图快路径。普通模型设置 `receiver_workspace="full"` 时保留完整节点工作区。MPI 的 ownership 和特征交换仍采用各自的调度。

感受野分页中的 `evaluated_atoms` 统计各页包含 halo 的节点总量。`plan.diagnostics().get("layer_evaluated_atoms")` 给出两层实际更新的节点总量，未采用逐层节点范围的路径返回 `None`。邻居或元素变化后，通过 `with_graph` 重新绑定图和依赖范围，并重新统计 E0。

GPU rolling 默认将早期消息和投影检查点保存在设备上，仅在当前调用内复用页几何。`state_storage="host"` 可以显式选择 host 检查点；prefix 默认 host。`tile_atoms` 限制每页中心原子数，`max_tile_atoms` 限制包含依赖邻域的总原子数。默认值根据骨干、深度和设备总显存缩放。这些是节点数界限，实际字节用量还取决于邻居密度、模型状态、输出和通信字段。它们不依据当前空闲显存自动试跑或在 OOM 后重试。

```python
speed = prepare_inference(path, graph, positions, execution_profile="speed")
prefix = prepare_inference(path, graph, positions, execution_profile="capacity",
    multilayer_schedule="prefix", state_storage="host")
```

显式参数只作用于该实例，优先于环境变量。未传参数时分别读取 `HPX_EXECUTION_PROFILE`、`HPX_CAPACITY_MULTILAYER_SCHEDULE`、`HPX_CAPACITY_STATE_STORAGE`、`HPX_CAPACITY_TILE_ATOMS` 和 `HPX_CAPACITY_MAX_TILE_ATOMS`。Python 单卡入口的自动 storage 为 rolling/两层 owner pages 选择 device，为 prefix 选择 host。原有 `prepare_capacity_inference` 保留完整感受野分页语义，默认新代码使用 `prepare_inference`。

## 命令行

`mff-infer` 读取一个周期胞的 NPZ：`positions, numbers, batch, source, receiver, units, cell`。候选边和晶格平移遵循 [Python 图约定](python.md#4-周期图的数据约定)。CLI 使用 FP32 几何，Python 和 LAMMPS 入口还接受 FP64 几何。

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

还可传 `capacity_tile_atoms N` 和 `capacity_max_tile_atoms N`。未提供的选项继承同名 HPX 环境变量，因此旧二进制可用环境变量选择运行时调度。所有 MPI rank 使用相同 profile、schedule 和 storage，分页数量可以不同。邻居重建、空 owner rank、短键原径向回退、全局应力和 ghost 力回传仍遵循原接口协议。参数及多卡启动见 [LAMMPS](lammps.md) 和 [多 GPU](multi_gpu.md)。

匹配新版原生二进制的双层 MPI 调度会按可用显存协商检查点位置和页上限。host 模式只保留实际通信的边界行，内部特征在 GPU 页内重算。该原生预算与 Python 单卡入口的固定默认页界限分别管理，见 [双层边界分页](multi_gpu.md#双层模型的边界分页)。
