# Python、训练与模型准备

[English](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/python.md) · 简体中文 · **[MH-1 专章](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/mh1.md)**

[返回说明书](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/README.md) · [API 全表](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/HP_API.md) · [LAMMPS](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/lammps.md)

## 1. 命名与入口

```python
from mace_ictc.hp import (
    EdgeTensorProduct, GraphMessage, PackedGraphMessage,
    direction_harmonics, create_symmetric_contraction,
    channel_linear, normalized_silu,
    create_model, check_model, configure_model,
    PeriodicGraph, prepare_periodic, prepare_inference,
    load_omat, prepare_omat_inference,
)
```

导入命名空间不会自行编译 CUDA。首次真正准备/执行计划时可能生成系数、编译扩展和建立缓存。

安装提供七个 console entry point：`mff-train`、`mff-preprocess`、`mff-convert-mace`、`mff-export-aoti`、`mff-export-core`、`mff-infer`、`mff-omat-infer`。可以用各自的 `--help` 查看当前安装版本的完整参数。

已有 checkpoint 的冻结推理默认从 **[`prepare_inference` / `mff-infer`](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/inference.md)** 开始，统一支持普通模型、OMat-0 和 MH-1。单块走原快路径，多层分页按结构选择 GPU rolling 或 prefix；CLI 保留 speed 和原 prefix。下文的 `prepare_periodic` 是模型对象级训练/推理接口，保持原有语义。

## 2. 独立算子

| 接口 | 输入要点 | 输出/语义 |
|---|---|---|
| `direction_harmonics(direction, L)` | 单位方向 `[E,3]` | degree0…L 的紧凑笛卡尔块 |
| `EdgeTensorProduct.create(...)` | packed 特征、谐波、每条路径的门控 | 每个输出 degree 的路径块 |
| `GraphMessage(...)` | 节点/边特征、`src/dst`、门控 | gather/TP/gate/scatter 后的节点消息 |
| `PackedGraphMessage(...)` | 原生二维缓冲、动态图索引 | packed 图消息 |
| `create_symmetric_contraction(...)` | 通道、L、correlation、元素条件 | 具有相应高性能计划的 SC 模块 |
| `channel_linear` | `[...,Cin,m]` 与 `[Cout,Cin]` | `[...,Cout,m]` |
| `normalized_silu` | 特征和显式归一化 scale | 对应 SiLU 值与导数 |

TP 路径顺序由 `op.paths` 定义，门控宽度用 `op.gate_width`，输出宽度用 `op.output_width`。不要按通道数自行猜测路径数。

`ir_mul` 与 `mul_ir` 描述内存布局，不是不同角基。把布局转换的耗时计入相应调用。详细形状、固定 TP 基础系数要求、ordinary/mixed autograd 覆盖见 [HP_API](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/HP_API.md)。

```bash
python examples/operators.py --lmax 3 --edges 257
```

## 3. 创建普通模型

```python
import torch
from mace_ictc.hp import create_model, check_model, configure_model

model = create_model(
    channels=65, lmax=1, edge_lmax=3,
    num_interactions=3, correlation=3,
    atomic_numbers=(8, 12), cutoff=6.0,
    device='cuda', dtype=torch.float32,
)
print(check_model(model, training=True))
info = configure_model(model, training=True, policy='generated', layout='fused_pack')
print(info)
```

`create_model` 初始化新权重，不加载预训练模型。`lmax` 是隐藏特征的最大角阶，`edge_lmax` 是边方向特征的最大角阶，二者不能混为一个参数；要求 `edge_lmax >= lmax`。`num_interactions` 是消息传递层数，`correlation` 控制乘积/体阶结构。

`check_model` 只读返回支持状态和原因。`configure_model` 选择调度，不替换模型架构、不改 trainability，不为开启快路径偷偷冻结原本可训练的参数。

策略语义：

- `policy='auto'`：选择被覆盖的生成式路径，未覆盖时说明原因并保留已有路线。
- `policy='generated'`：要求覆盖，失败时明确报错，适合确认实际路径。
- `policy='reference'`：选参考实现。

通道数为正整数，不要求32整除。具体训练/推理子计划仍需通过其架构、dtype、设备和导数条件检查。

## 4. 周期图的数据约定

| 数据 | 形状 | 内容 |
|---|---|---|
| `numbers` | `[N]`，整数 | 原子序数，不是 LAMMPS type ID |
| `batch` | `[N]`，整数 | 每个原子所属图编号 |
| `source/receiver` | `[E]`，整数 | 完整有向候选邻居边 |
| `units` | `[E,3]`，整数值 | 晶格平移次数，不是 Å 位移 |
| `positions` | `[N,3]` | 位置，Å |
| `cell` | `[B,3,3]` | 每行是一条晶格矢量，Å |

本接口的边向量约定是：

```text
vector = positions[receiver] - positions[source] + units @ cell
```

每条 `(source, receiver, units)` 都需要对应的 `(receiver, source, -units)`。不同周期镜像可以有相同端点索引，不能只按端点去掉这些物理上不同的边。

从 ASE 构图：

```python
import numpy as np
from ase.neighborlist import neighbor_list
from mace_ictc.hp import PeriodicGraph

src, dst, shift = neighbor_list('ijS', atoms, cutoff, self_interaction=False)
graph = PeriodicGraph.from_directed(
    atoms.numbers, np.zeros(len(atoms), dtype=np.int64),
    src, dst, shift, device='cuda',
)
```

`PeriodicGraph` 保存拓扑/元素/batch 的快照。坐标和晶胞可以在候选图有效期间变化；边、元素或 batch 改变后重新调用 `from_directed`。不能把改变过内容的旧 NumPy 数组当成已更新的 graph。

## 5. 周期能量与显式求力

以下代码可接上面的工厂模型示例。`native_inference='auto'` 按骨干条件选择冻结方案；`check_model` 的生成式算子覆盖与原生冻结显式伴随的覆盖分别检查。

```python
model.eval().requires_grad_(False)
configure_model(model, policy='generated', layout='fused_pack', species_schedule='indexed')
plan = prepare_periodic(
    model, lower=0.05, intervals=768, degree=3,
    native_inference='auto',
)
prediction = plan.energy_and_forces(graph, positions, cell, stress=True)
assert prediction['energy'].dtype == torch.float64
```

输出包含 `energy[B]`、`atomic_energy[N]`、`forces[N,3]`，请求时还包含 `stress[B,3,3]`。周期能量是模型相互作用能，不在这个低层入口中添加外部 E0。

`prepare_periodic(model)` 不传 `intervals/degree` 时，推理默认直接求原始径向网络。显式传入插值设置才启用该表调度；上例与普通 LAMMPS 原生路线的768区间三次表对应。出现短于下界的键时保留原始径向求值回退。

需要强制原生显式伴随时设置 `native_inference=True`，未覆盖的骨干会报错。LAMMPS 普通 checkpoint 适配器要求该原生方案；工厂演示模型使用 `auto` 保留可用的周期求值路线。冻结模型的参数更新后应重新准备计划；旧冻结表不能继续代表新参数。

完整示例：

```bash
python examples/periodic_model.py --channels 65 --layers 2 --steps 2
```

该示例先做力损失训练，再冻结模型求力，最后替换邻居图重新求值；使用 FP64 能量并检查 dtype。

## 6. 能量 E0 与 dtype

普通周期骨干不自动加入 E0。调用方可以按图累加原子基线：

```python
# e0_per_atom 是按模型元素库映射得到的 [N] 原子基线。
offset = torch.zeros(cell.shape[0], device=positions.device, dtype=torch.float64)
offset = offset.index_add(0, batch, e0_per_atom.to(torch.float64))
total_energy = prediction['energy'] + offset
```

坐标无关的 E0 不改变力，但它决定总能量基准和能量损失。预训练微调时保留模型原有 E0/scale/shift，或对有明确物理定义的新基准进行一致变换。不要把一套数据拟合的 E0 不加说明地套到另一模型。

`energy_and_forces` 通用 helper 使用模型自身的原子输出 dtype；它不是把任意模型强制转换成 FP64 能量归约的统一包装器。需要本文的 FP64 周期能量约定时使用 `prepare_periodic` 路线并显式检查 dtype。

求力接口内部可能需要 autograd。可以使用其支持的 `no_grad` 调用形式，不能把需要 autograd 的力计算放进 `torch.inference_mode()`。后者会被对应周期/通用求力入口拒绝。

## 7. 力损失训练的基本循环

```python
model.train()
configure_model(model, training=True, policy='generated', layout='fused_pack')
training_plan = prepare_periodic(model, training=True)
parameters = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(parameters, lr=1e-4)

optimizer.zero_grad(set_to_none=True)
prediction = training_plan.energy_and_forces(graph, positions, cell)
loss_e = (prediction['energy'] - target_interaction_energy).square().mean()
loss_f = (prediction['forces'] - target_force).square().mean()
loss = loss_e + 10.0 * loss_f
loss.backward(inputs=parameters)
optimizer.step()
```

力损失对参数的梯度包含二次反传。训练计划保留相关图；不要提前 detach 力，或把冻结推理表当成可训练权重的替代。

训练入口要求位置/晶胞为相同设备的 FP32 张量；启用的 FP64 几何/径向准备在计划内部进行。冻结的直接/原生推理计划还接受对应的 FP64 几何。恢复训练时保留基础 TP 系数原有的固定状态，只恢复设计上需要学习的参数，不对整个模型一概调用 `requires_grad_(True)`。

普通周期训练的默认是：

```python
training_plan = prepare_periodic(
    model, training=True,
    first_message_schedule='direct',
    species_linear_schedule='batched',
)
```

恢复前一方案：`first_message_schedule='moments', species_linear_schedule='grouped'`。两个选项可独立选择。它们属于训练；冻结推理默认使用其推理调度，不接收这两个新训练组合。

`training_workspace='bounded'` 控制后续层大图 cotangent 工作区。径向系数来自本次 forward 的实时参数；元数据/固定基底缓存不等于缓存优化器更新前的学习值。

## 8. 从数据到训练 CLI

预处理入口：

```bash
mff-preprocess \
  --input-file /data/train.extxyz \
  --output-dir /data/hpx-processed \
  --elements O Mg --atomic-energy-keys 8 12 \
  --energy-key REF_energy --force-key REF_forces \
  --max-radius 6.0 --num-workers 4 --train-ratio 0.95 --seed 1701
```

能量/力键名按实际文件替换。输出包含 `processed_train.h5`、`processed_val.h5`、拆分索引和相应 E0 文件等。使用 `--shards` 时，顶层 HDF5 可能用 external links 指向分片；移动数据时保留被链接的 shard，不能只拷贝最外层 H5。

普通模型训练示意：

```bash
mff-train \
  --data-dir /data/hpx-processed \
  --channels 65 --lmax 1 --max-ell 3 \
  --num-interaction 2 --correlation 3 --max-radius 6.0 \
  --dtype float32 --device cuda \
  --product-backend ictd-bridge-u --angular-basis ictd \
  --freeze-conv-tp-weight --operator-plan generated --generated-layout fused_pack \
  --periodic-bonds --periodic-training-workspace bounded \
  --epochs 100 --batch-size 4 --lr 1e-3 \
  --atomic-energy-keys '8,12' --atomic-energy-values '0.0,0.0' \
  --checkpoint /models/trained-ictc.pth
```

示意中的零 E0 只用于说明格式，应替换成目标数据/模型一致的参考能。批量、学习率、epoch 与 loss 权重是需要按任务选择的训练参数。

`--freeze-conv-tp-weight` 固定的是角基 TP 的基础路径系数；径向网络、通道图和 SC 学习参数仍训练。是否适合已有模型要按原始参数化选择，不能为了通过快路径检查改变一个本来要求训练 TP 基础系数的模型。

| 训练选项 | 含义 |
|---|---|
| `--dtype float32` | FP32 学习特征；CLI 默认 dtype 不是本手册的 HPX 训练设置，因而明确填写 |
| `--periodic-bonds` | 开启周期半键训练与 FP64 能量归约 |
| `--periodic-training-execution auto/legacy` | 默认 auto 使用适用的训练融合、分段元素归约与有界打包；legacy 恢复此前实现 |
| `--periodic-first-message direct/moments` | 第一层调度；默认 direct |
| `--periodic-species-linear batched/grouped` | 多元素线性层；默认 batched |
| `--periodic-training-workspace default/bounded` | cotangent 工作区 |
| `--periodic-training-degree 3/5` | 径向插值阶数；默认五次。显式选三次且未指定区间数时，训练器使用 1536 区间 |
| `--periodic-training-intervals` | 径向区间数；五次默认 128 |
| `--gradient-accumulation-steps` | 微批量梯度累积，不等于增大单次驻留 batch |
| `--checkpoint-interval-steps` | 保存带训练状态的 recovery checkpoint |
| `--checkpoint-state-source auto/raw/ema/swa` | 部署所用权重的选择元数据 |

周期半键训练需要未填充的完整双向边表；不要同时开启把不同样本填充到固定 node/edge 长度的选项。

`prepare_periodic(model, training=True, training_execution='legacy')` 是 Python 中对应的切回入口。调度只改变执行方式，所有原始学习参数、元素库、能量基线和损失保持不变。多元素打包受填充上限约束，元素分布失衡时继续使用 grouped 路径。推理和分页容量配置不受此训练选项控制。

适用的普通模型训练会在当前帧内筛除截断之外的候选边并按空间位置排列节点，返回前将力和逐原子能量恢复为输入顺序。邻居表和排序随每一帧重新构造，不会改写可复用的 `PeriodicGraph`。需要应力、原子掩码或位置输入梯度的调用沿用原路径。`ForceTrainer` 默认仍采用五次插值。直接调用底层 Python 入口选三次插值时，请明确传入 `prepare_periodic(model, training=True, degree=3, intervals=1536)`；底层函数不继承训练器的区间默认值。

## 9. 普通 checkpoint 的微调与断点续训

```bash
# 载入已有 ICTC 权重，开始新的优化器训练。
mff-train --data-dir /data/new-set --resume-checkpoint /models/source.pth \
  --finetune --dtype float32 --device cuda --periodic-bonds \
  --operator-plan generated --checkpoint /models/finetuned.pth

# 恢复保存的优化器/global_step/epoch 状态。
mff-train --data-dir /data/hpx-processed --resume-checkpoint /models/model.recovery.pth \
  --resume-training-state --dtype float32 --device cuda --periodic-bonds \
  --checkpoint /models/continued.pth
```

两者语义不同。`--finetune` 是 warm start，不与 `--resume-training-state` 混用。架构超参数会从兼容 checkpoint 对齐，显式改架构时还应检查加载日志和缺失/多余参数。

新版恢复文件会保存余弦学习率进度和原定总步数。轮中续训时请保持数据集、采样种子、批大小、梯度累积步数和进程数不变。加载器会按原顺序读过已完成的批次，只对剩余批次执行模型计算。旧版文件缺少批次位置，仍从下一轮开始。

## 10. MH-1 后训练的 Python 入口

完整的 head/元素检查、图准备、冻结推理、微调、恢复和模型打包见 **[MH-1 专章](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/mh1.md)**。

原生 MH-1 `.model` 不是普通 ICTC 字典 checkpoint，不能直接把它填进普通 CLI 的 `--resume-checkpoint`。当前 MH-1 后训练通过 [`FoundationTrainHP`](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/mace_ictc/interfaces/foundation_training.py) 和 `prepare_training_graph` 使用原生参数：

```python
import torch
from mace_ictc.interfaces.foundation_hp import load_foundation_checkpoint
from mace_ictc.interfaces.foundation_training import FoundationTrainHP

native = load_foundation_checkpoint('/models/mh1.model')
training_model = FoundationTrainHP(native, head='omat_pbe').cuda().float()
print(training_model.check_training())
# mace_batch 为完整元素表构造的 MACE AtomicData batch 的 to_dict()。
prepared = training_model.prepare_training_graph(mace_batch)
prediction = prepared(training=True, compute_force=True)
assert prediction['energy'].dtype == torch.float64
# 此处目标来自同一 MACE batch，能量含模型定义的 E0。
atoms_per_graph = (mace_batch['ptr'][1:] - mace_batch['ptr'][:-1]).to(prediction['energy'])
loss_e = ((prediction['energy'] - mace_batch['energy']) / atoms_per_graph).square().mean()
loss_f = (prediction['forces'] - mace_batch['forces']).square().mean()
loss = loss_e + 10.0 * loss_f
optimizer = torch.optim.AdamW(training_model.native.parameters(), lr=1e-4)
optimizer.zero_grad(set_to_none=True)
prepared.backward_loss(loss)
optimizer.step()
```

这里的 `mace_batch` 含 `positions`、`node_attrs`、`edge_index`、`shifts`、`unit_shifts`；批量图同时提供 `batch` 和 `ptr`。one-hot 列顺序必须与完整 checkpoint 元素表一致。

该接口针对已覆盖的 MH-1/Agnesi/ZBL 架构，默认 occupied 径向训练表、384区间、固定基底缓存上限64MiB，以及相反方向 Cartesian shift 的逐分量 FP32 舍入容差1e-6Å。端点和整数 image shift 仍需配对。容差不是对短键或结构的筛选。

更换图时使用 `prepared.with_graph(new_mace_batch)`，优化的对象始终是 canonical `training_model.native.parameters()`。保存 state dict 时连同原始架构/head/元素元数据保留；单独的 state dict 不是可直接供原生 LAMMPS 加载的完整 MACE 模型文件。完成模型打包后重新做 `run 0` 的对应检查。

OMat 的 `OMatTrainHP`、显式半键参数训练、FP64 能量、保存恢复和冻结推理见 **[OMat-0 专章](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/omat0.md)**。普通训练 CLI 不自动识别该密度架构。

## 11. 普通 MACE 转换成 ICTC

```bash
mff-convert-mace \
  --mace-model /models/ordinary-mace.model \
  --out /models/ordinary-ictc.pth \
  --dtype float32 --device cpu \
  --product-backend ictd-bridge-u
```

转换会写入重建所需超参数、E0、Bessel 常量和转换元数据，并保留用于高精度读出的相关信息。`--dtype float32` 是明确选择；该 CLI 的默认保存 dtype 为 float64。

转换后先用相同坐标/晶胞/元素/E0 对照能量和力，再开始新的训练或 MD。构型、单位、归一化和元素顺序变化不能算作基变换的数值误差。

## 12. OMat Python 推理

完整训练/推理/部署工作流见 **[OMat-0 独立专章](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/omat0.md)**。

```python
from mace_ictc.hp import prepare_omat_inference

plan = prepare_omat_inference('/models/omat.model', graph, mode='auto', lower=0.05)
prediction = plan(positions, cell)
print(plan.diagnostics())
# 更换边或元素后：
plan = plan.with_graph(new_graph)
```

NPZ CLI：

```bash
mff-omat-infer /models/omat.model graph.npz result.npz \
  --device cuda --hpx-frozen-mode auto --min-bond-distance 0.05
```

`graph.npz` 需有 `positions,numbers,batch,source,receiver,units,cell`。这个 CLI 当前把位置和晶胞载入 FP32；LAMMPS 原生适配器则保留其 FP64 几何。做逐值误差比较时必须比较实际部署所用的同一几何。

可选 CLI 包括 `--hpx-radial-cache-bytes`、`--hpx-node-page`、`--hpx-message-page-edges`、`--hpx-interpolation-intervals`、`--hpx-moment-edge-schedule indexed/scan` 和 bounded-workspace 开关。它们的作用范围与 LAMMPS 原生 pair 参数不同。

## 13. `.pt2` 导出与原生部署的关系

`mff-export-aoti` / `mff-export-core` 用于需要导出包的部署。保留产物及其 sidecar 元数据，使用与其兼容的 Torch、算子和 GPU 架构。更新源码不会自动更新旧导出包。

本手册的原生 LAMMPS 主线直接读取 checkpoint。先选定这两种工作流中的一种，再按对应模型格式、构建方式和验证方法运行。
