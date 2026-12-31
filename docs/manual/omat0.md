# MACE-OMat-0：训练、推理、权重与 LAMMPS

[返回说明书](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/README.md) · [English](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/omat0.md) · [LAMMPS 参数](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/lammps.md)

本章说明 **MACE-OMat-0** 的完整工作流：检查原始模型，使用 HPX 半键算子微调原始参数并保存权重，再建立 HPX 冻结推理计划，最后交给 `mff/torch/kk native_periodic`。

完整单胞的默认冻结入口为 [`prepare_inference` / `mff-infer`](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/inference.md)，设置 `model_kind="omat"`。单块复用原 OMat 快路径。双层模型的大图分页保留完整两跳几何，第一层只更新中心原子及其一跳邻居，第二层只更新中心原子。`mff-omat-infer` 同样默认 auto，并保留专用径向和内部工作区选项。下文的 `load_omat` / `prepare_omat_inference` 作为模型级接口继续有效。

## 1. 两条执行路径

| 任务 | 当前公开入口 | 参数与能量 |
|---|---|---|
| HPX 能量/力微调 | `OMatTrainHP` + `prepare_training_graph` | 原始参数、直接半键、联合混合伴随与 FP64 能量归约 |
| 原生参考 | `foundation_forward_fp64` | 原生 MACE autograd 和 FP64 能量归约 |
| 冻结 Python 推理 | `load_omat` + `prepare_omat_inference` | 专用 HPX 半键推理；保留 E0、Agnesi、两层 density 和 ZBL |
| NPZ 图推理 | `mff-omat-infer` | 固定权重，动态输入图；该 CLI 加载 FP32 几何 |
| LAMMPS MD | `mff/torch/kk ... native_periodic model_kind omat` | 直接读取完整原生 `.model`，保留 FP64 坐标/晶胞 |

**训练使用 `OMatTrainHP`，冻结推理使用 `FrozenOMat`。** 前者持有原始参数并通过每次前向重新绑定的可微映射参与 HPX 力损失二次反传；后者的固定表、投影和专用一阶伴随仍只用于推理。

普通 `mff-train --resume-checkpoint` 接收普通 ICTC 字典格式，不能直接接收原生 OMat `.model`。本章使用公开 Python 训练入口；MH-1 的 `FoundationTrainHP` 不适用于 OMat 密度架构。

## 2. 支持的模型和环境

安装、缓存与设备构建见[安装章节](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/installation.md)，Python 依赖使用 `.[hp,train,conversion]`。本章的 HPX 冻结适配器覆盖：

- 单 head、两层 density interaction 的 `ScaleShiftMACE`。
- 第一层 `RealAgnosticDensityInteractionBlock`，第二层 `RealAgnosticDensityResidualInteractionBlock`。
- 原始 Agnesi 距离变换、Bessel 基底、径向输入端 cutoff 和 ZBL。
- 完整 checkpoint 元素库与每层 density 归一化。

显式径向训练内核目前要求通道数为32的倍数，使用完整32/64通道 tile，edge lmax 为1–3。`check_training()` 报告实际支持情况；普通模型的其他 HPX 调度有各自的覆盖范围。

模型文件名不决定兼容性。先检查实际对象：

```python
import torch
from mace_ictc.interfaces.foundation_hp import load_foundation_checkpoint
from mace_ictc.interfaces.foundation_energy import foundation_forward_fp64
from mace_ictc.models.fp32_policy import strict_fp32

strict_fp32()
torch.set_default_dtype(torch.float32)
native = load_foundation_checkpoint('/models/mace-omat-0-medium.model')
print(type(native).__name__)
print([type(layer).__name__ for layer in native.interactions])
print(list(native.heads))
print(native.atomic_numbers.tolist())
print(float(native.r_max))
assert len(native.heads) == 1
head = native.heads[0]
```

OMat 的 head 从实际单 head 列表读取，不使用 MH-1 的 `omat_pbe` 作为通用名称。自定义架构需要另外确认适配器覆盖。

## 3. 为训练构建完整元素 MACE batch

示例结构含 `REF_energy` 和 `REF_forces`；单位分别为 eV、eV/Å，晶胞和位置为 Å。

```python
from ase.io import read
from mace.data import AtomicData, config_from_atoms
from mace.tools import AtomicNumberTable, torch_geometric

atoms = read('/data/structure.extxyz')
table = AtomicNumberTable(native.atomic_numbers.tolist())
assert set(atoms.numbers).issubset(set(native.atomic_numbers.tolist()))
configuration = config_from_atoms(atoms, head_name=head)
data = AtomicData.from_config(
    configuration, z_table=table, cutoff=float(native.r_max), heads=list(native.heads),
)
mace_batch = torch_geometric.batch.Batch.from_data_list([data]).to_dict()
```

`node_attrs` 列顺序对应完整元素库，不能把当前结构的少数元素重新编号为一个缩小的模型。图中 `edge_index` 是完整双向边；`shifts` 是 Cartesian 位移，`unit_shifts` 是整数晶格平移。训练保持 FP32 特征与匹配的 FP32 几何输入。

多个结构可先各自构造 `AtomicData`，再用同一个 `Batch.from_data_list`。`batch/ptr`、元素列和 head 应一致；损失中的每原子能量归一化按每个样本的原子数计算。

## 4. HPX 能量/力微调

适配器在内存中从完整 checkpoint 构造 ICTC core，校验参数排列与尺度，再用局部 canonical 绑定让原始参数参加 HPX 反传。无需私有脚本、预转换模型或外部参数映射文件。基变换、映射探测和首次 JIT 属于准备阶段。

```python
from dataclasses import asdict
from torch.utils.data import DataLoader
from mace_ictc.hp import OMatTrainHP, OMatTrainingConfig

energy_buffers = {name: value.detach().double().clone() for name, value in {
    'atomic_energies': native.atomic_energies_fn.atomic_energies,
    'scale': native.scale_shift.scale, 'shift': native.scale_shift.shift}.items()}
training_model = OMatTrainHP(native, config=OMatTrainingConfig()).cuda().float().train()
print(training_model.check_training())
native = training_model.native
native.atomic_energies_fn.atomic_energies = energy_buffers['atomic_energies'].cuda()
native.scale_shift.scale = energy_buffers['scale'].cuda()
native.scale_shift.shift = energy_buffers['shift'].cuda()
dataset = training_model.prepare_dataset([data])  # CPU AtomicData，逐结构只配对一次
loader = DataLoader(dataset, batch_size=1, collate_fn=dataset.collate_fn)
mace_batch = next(iter(loader))  # CPU 几何/标签 + 预处理半键
prepared = training_model.prepare_training_graph(mace_batch)
trainable_names = [name for name, p in native.named_parameters() if p.requires_grad]
parameters = [p for p in native.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(parameters, lr=1e-5, foreach=False, fused=False)
target_energy = torch.tensor([atoms.info['REF_energy']], dtype=torch.float64, device='cuda')
target_forces = torch.as_tensor(atoms.arrays['REF_forces'], dtype=torch.float32, device='cuda')
for step in range(2):
    optimizer.zero_grad(set_to_none=True)
    prediction = prepared(training=True, compute_force=True)
    assert prediction['energy'].dtype == torch.float64
    loss_e = ((prediction['energy'] - target_energy) / len(atoms)).square().mean()
    loss_f = (prediction['forces'] - target_forces).square().mean()
    loss = loss_e + 10.0 * loss_f
    prepared.backward_loss(loss)
    gradients = [p.grad for p in parameters if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    optimizer.step()
```

`training=True` 保留力损失二次反传；力张量保持连接。周期位移先在 FP64 中作减法，再转为 FP32 特征；节点、消息、径向网络和 density 保持 FP32。能量读出及层/原子/图累加采用 FP64，ZBL 半键值先升为 FP64 再归约到双端。保持动态执行，关闭 inference mode、autocast、TF32 和 BF16 补偿。

优化器只更新 `training_model.native` 的原始参数。目标总能量包含 checkpoint 的 E0、scale/shift 和 ZBL，不重复加入 E0。可冻结部分原始参数并记录实际 `trainable_names`。两个 step、学习率和 loss 权重用于展示接口；实际训练需要划分、批量与独立精度评估。

### 加入应力损失

`OMatTrainHP` 和准备好的计划均接受 `compute_stress=True`。输出增加 FP64 的 `stress[B,3,3]`，采用对称应变能量导数除以体积的约定，单位为 eV/Å³。应力复用直接半键伴随，包含 ZBL，并通过可微的分块 FP64 归约将应力损失传回原始参数。每个边块只保存六个归约值。

```python
target_stress = torch.as_tensor(atoms.info['REF_stress'],
    device='cuda', dtype=torch.float64).reshape(1, 3, 3)
optimizer.zero_grad(set_to_none=True)
prediction = prepared(training=True, compute_force=True, compute_stress=True)
loss_e = ((prediction['energy'] - target_energy) / len(atoms)).square().mean()
loss_f = (prediction['forces'] - target_forces).square().mean()
loss_s = (prediction['stress'] - target_stress).square().mean()
prepared.backward_loss(loss_e + 10.0 * loss_f + loss_s)
optimizer.step()
```

应力默认关闭。`compute_force=False, compute_stress=True` 仍计算应力所需的半键梯度，但不组装原子力。标签为 `[B,3,3]`，每个图需提供有限、非奇异的晶胞。固定拓扑下可传 `prepared(positions=new_positions, cell=new_cells, ...)`，邻居改变后重建计划。冻结推理的 `stress=True` 使用同一套分块归约，冻结计划和训练计划分别准备。

### 数据集拓扑准备

`prepare_dataset` 默认使用 `topology_schedule='preprocessed'`。它在 CPU 上物化固定结构和标签，逐结构验证双向邻居并保存半键。拼批时只组合这些半键，不拼接或上传完整双向边，也不在每个微批回传 CPU 配对排序。设备 CSR 与元素行分组仍按当前微批构造。

```python
dataset = training_model.prepare_dataset(atomic_data_records)  # CPU AtomicData 或字典
loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0,
                    collate_fn=dataset.collate_fn)
prepared = None
for mace_batch in loader:
    prepared = (training_model.prepare_training_graph(mace_batch) if prepared is None
                else prepared.with_graph(mace_batch))
    prediction = prepared(training=True, compute_force=True)
    target_energy = mace_batch['energy'].to(prediction['energy'])
    target_forces = mace_batch['forces'].to(prediction['forces'])
    # 按原训练方案构造损失，再调用 prepared.backward_loss(loss)。
```

使用 `torch.utils.data.DataLoader` 保留这里的 `collate_fn`。批次中的 `omat_topology` 自动由 `prepare_training_graph`、`with_graph` 和 `training_model(mace_batch)` 读取，无需逐批传 `topology=`。几何和标签保持 CPU 数据，分别由计划和损失代码传到设备，不要对整个批次字典统一调用 `.to('cuda')`。能量、力、应力和权重沿用 MACE 拼批约定，不对总能量减 E0。可通过 `prepared.diagnostics()['topology_route']` 查询实际路径。

保留原完整有向图路径：

```python
training_model.configure_training(topology_schedule='directed')
dataset = training_model.prepare_dataset(atomic_data_records)
loader = DataLoader(dataset, batch_size=16, collate_fn=dataset.collate_fn)
```

`OMatTrainingDataset` 与顶层 `collate_omat_training` 也可从 `mace_ictc.hp` 导入。数据集保存独立 CPU 快照，源数据或取出的张量改动不会修改内部样本。更改结构、邻居、周期像、元素、原子顺序、cutoff 或标签后重建数据集和 loader。缓存占用主机内存，`num_workers=0` 可避免 worker 副本开销；已启动的 worker 不会自动接收父进程重建的数据集。

已有自定义原始有向批次继续兼容，其实际路径为 `directed`；要省去拼批和传输开销，需要切换至上述默认数据入口。手工 `OMatTrainingTopology.from_mace` 和显式 `topology=` 接口仍有效。显式快照与批次内快照冲突时会报错。所有径向值和门控仍由当前坐标与当前权重重新求值。

完整的命令行训练示例在 [`examples/omat_training.py`](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/omat_training.py)：

```sh
python examples/omat_training.py --checkpoint /models/mace-omat-0-medium.model \
    --data /data/train.extxyz --output /models/omat-training.pt --batch-size 16
```

示例默认预处理半键，可用 `--topology-schedule directed` 切回原方案。它演示完整能量与力损失更新及训练状态保存，使用 extxyz 中的 `REF_energy` 和 `REF_forces`，可通过对应 CLI 参数修改标签名。生产训练的 E0、数据划分、微批累积、优化器和学习率方案由训练脚本保持一致。

### 默认调度与切回选项

| `OMatTrainingConfig` | 默认 | 含义 |
|---|---|---|
| `topology_schedule` | `preprocessed` | `prepare_dataset` 默认逐结构预处理半键；`directed` 保留完整双向边输入 |
| `training_execution` | `auto` | 当前训练融合与调度；`legacy` 恢复此前节点、元素归约和径向缓存策略 |
| `edge_chunk_size` | `65536` | 每页半键数，不按原子数切换 |
| `cache_gates` | `True` | 仅在当前 autograd 图内保留门控 |
| `joint_mixed` | `True` | 适用时采用联合混合伴随，其余导数使用完整伴随 |
| `species_linear_schedule` | `batched` | 有填充上限的元素 GEMM；失衡分布回退 grouped |
| `adjoint_tile` | `None` | 通道能整除64则选64，否则选32；可显式指定32/64 |
| `tabulate_radial` | `True` | 可训练五次径向/密度压缩；`False` 切回直接求值 |
| `min_bond_A` | `0.05` | 插值下界 r_min，单位 Å |
| `intervals` | `384` | 插值下界至 checkpoint 截断的均匀区间数 |
| `radial_table_layout` | `occupied` | 只构造占用的元素对/区间系数；`full` 构造全部区间 |
| `radial_linear_schedule` | `split` | FP64 节点 jets 的独立线性调用；也可选 `stacked` |
| `radial_pair_sharing` | `True` | 共享固定 Agnesi 半径的精确 FP64 均值；可学习半径保持独立元素对 |
| `radial_basis_cache_bytes` | `64<<20` | 固定径向基函数及一、二阶导数的缓存上限，含索引；`0` 关闭 |
| `radial_message_schedule` | `projected` | 开启 `tabulate_radial` 后选择投影系数消息；也可选 `hidden` 隐藏多项式消息 |
| `radial_projection_schedule` | `bounded` | 仅用于 `projected`：分块 FP64 系数投影与解析回传；`full` 使用完整 FP64 投影作对照 |
| `radial_projection_chunk_bytes` | `256<<20` | 仅用于 `projected` 的分块宽 FP64 临时张量预算，不含输出系数与窄隐藏状态 |

各层默认使用投影式径向/密度压缩、占用区间布局、分块投影和固定基缓存，学习到的系数每步重建。

自动训练对兼容的双层网络采用连续分量布局，并融合密度缩放的一阶与混合反传。首层可在有序元素对和占用区间上合并线性映射，投影表受 64 MiB 上限约束；超出条件时沿用通用消息路径。具备原生 FP64 矩阵指令的设备可直接将双精度系数投影写入 FP32 输出，并保留 FP64 参数梯度累加。其他设备和小工作区使用原分块 FP64 投影。原径向函数、五次插值、完整元素库和 canonical 参数均保留。

固定基缓存可在不同训练图之间复用。完整的固定 Agnesi 均值与径向结点表连同地址元数据能装入 `radial_basis_cache_bytes` 时，采用直接寻址，覆盖当前 checkpoint 支持的任意元素组合。预算不足时沿用占用结点的 LRU 缓存。可学习的径向参数或基函数状态更新会使相应缓存失效，径向网络、通道权重与 SC 权重仍在每步实时计算。`training_execution='legacy'` 可恢复此前训练实现，不改变推理或分页配置。

切回直接半键消息后重新准备图：

```python
training_model.configure_training(
    tabulate_radial=False,
    cache_gates=False, joint_mixed=False, species_linear_schedule='grouped',
    edge_chunk_size=65536,
)
prepared = training_model.prepare_training_graph(mace_batch)
```

`prepared.with_graph(new_batch)` 接受下一张合法 MACE batch，共享算子计划并重建拓扑与元素分组。坐标/晶胞变化且邻居仍有效时可调用 `prepared(new_positions, new_cells, training=True)`。模型迁移设备/dtype 或重配后重新准备图。

默认的 live 压缩直接使用当前原始 Agnesi/Bessel 模块和两套原始密度网络。固定径向基函数的 FP64 函数值、一阶与二阶导数可在预算内缓存，并由 `with_graph` 复用。基函数参数可训练时完整保留其当前计算图。每次 forward 都从当前 MLP 和密度参数重建 C2 五次 Hermite 系数，并使用当前 canonical 最终投影权重。局部多项式坐标从原 FP32 键长经 FP64 构造后转为 FP32。所有学习参数的系数梯度会传回 canonical 径向/密度参数。occupied 布局在每次 forward 根据当前坐标重新解析占用区间。

`radial_message_schedule='projected'` 是压缩路线的默认消息调度：先在 FP64 中用最终权重投影系数，再转为 FP32 系数库供共享的 HPX 多项式消息与混合伴随消费。其 `radial_projection_schedule='bounded'` 保持 FP64 构造与回传，按块生成宽投影并直接写入 FP32 系数库，避免整份宽 FP64 输出。回传先在 FP64 收缩投影，再将六个多项式阶的贡献汇回节点；最终权重梯度在各块的 FP64 累加结束后转回原 dtype。

在 `training_execution='auto'` 下，若矩阵形状和分块预算符合要求，且 CUDA 驱动报告的 FP32 与 FP64 吞吐量之比为正且不超过 4，分块投影可使用专用 FP64 内核。比值较高或无法查询时，HPX 沿用通用的分块 FP64 路径。两条路径均以 FP64 累加。

`radial_message_schedule='hidden'` 保留窄隐藏多项式的 FP64 系数 `[cells,6,H]`，逐半键以 FP64 Horner 求值后转为 FP32 隐藏值 `[E,H]`，再与当前 canonical FP32 最终投影权重交给既有 paired `Message`。这条路线不构造宽投影系数库；普通与混合反传的系数梯度保持 FP64。`radial_projection_schedule` 和 `radial_projection_chunk_bytes` 只对 `projected` 生效。两种消息调度都逐次重建 live 系数，不跨优化器步缓存学习到的激活或系数。

固定基缓存检测参数、buffer、元素编号、设备、dtype 和网格设置的变化。可训练参数或可微 buffer 不进入固定缓存。

```python
prepared = training_model.prepare_training_graph(
    mace_batch, tabulate_radial=True, min_bond_A=0.5,
    intervals=384, radial_table_layout='occupied',
    radial_message_schedule='projected',  # 也可显式选择 'hidden'
)
```

这些逐图选项也可放入 `OMatTrainingConfig`，并由 `prepared.with_graph(new_batch)` 继承。默认 `tabulate_radial=True`；可在配置或准备图时显式设置 `tabulate_radial=False` 切回 direct。只要有键短于 `min_bond_A`，整个调用就使用原始 direct 径向路径；没有运行时误差对照门控。`cache_gates` 和边分页控制 direct 与 hidden 的 paired 消息，projected 消费本次 forward 的投影系数库。插值仍是近似方法，两种压缩调度的舍入位置也不同；区间数与下界应针对数据选择，并核对能量、力及全部 canonical 力损失梯度。

OMat 的 Agnesi 变换只通过共价半径均值依赖元素。当半径固定时，完全相同的 FP64 均值共享图/节点元数据，不做量化或容差合并；学习到的系数仍逐次重建。原始与执行模块的参数注册和梯度标志共同禁止可学习半径的均值别名，保留各元素半径独立的 canonical 导数。固定 buffer 的版本变化会重建布局。可在配置或准备图时设 `radial_pair_sharing=False` 做 ordered-pair 对照。ZBL、节点特征和 canonical 元素权重保持原元素索引。

`reciprocal_shift_atol_A=1e-6` 检查 Cartesian shift 与整数 image/cell 的舍入一致性，不筛选结构。原生参考需要完整有向图，独立构造 `directed_reference = torch_geometric.batch.Batch.from_data_list([data]).to('cuda').to_dict()`，再调用 `foundation_forward_fp64(native, directed_reference, training=True, compute_force=True)`。

## 5. 保存与恢复训练状态

保留原始架构来源、全参数、参数可训练性、优化器和进度：

```python
torch.save({
    'base_checkpoint': '/models/mace-omat-0-medium.model',
    'training_config': asdict(training_model.training_config),
    'head': head, 'step': step + 1,
    'atomic_numbers': native.atomic_numbers.tolist(),
    'trainable_names': trainable_names,
    'native_state_dict': {k: v.detach().cpu() for k, v in native.state_dict().items()},
    'optimizer_state_dict': optimizer.state_dict(),
}, '/models/omat0-training-state.pth')
```

```python
saved = torch.load('/models/omat0-training-state.pth', map_location='cpu', weights_only=False)
restored_training = OMatTrainHP(
    saved['base_checkpoint'], config=OMatTrainingConfig(**saved['training_config']),
).cuda().float().train()
restored = restored_training.native
for module_name, field in [('atomic_energies_fn', 'atomic_energies'),
                           ('scale_shift', 'scale'), ('scale_shift', 'shift')]:
    setattr(getattr(restored, module_name), field,
            saved['native_state_dict'][f'{module_name}.{field}'].to(device='cuda'))
restored.load_state_dict(saved['native_state_dict'], strict=True)
assert list(restored.heads) == [saved['head']]
assert restored.atomic_numbers.tolist() == saved['atomic_numbers']
selected = set(saved['trainable_names'])
for name, parameter in restored.named_parameters():
    parameter.requires_grad_(name in selected)
restored_parameters = [p for p in restored.parameters() if p.requires_grad]
optimizer_type = {'torch.optim.Adam': torch.optim.Adam, 'torch.optim.AdamW': torch.optim.AdamW}[
    saved.get('optimizer_class', 'torch.optim.AdamW')]
restored_optimizer = optimizer_type(restored_parameters, **saved.get('optimizer_kwargs', {'lr': 1e-5}))
restored_optimizer.load_state_dict(saved['optimizer_state_dict'])
restored_prepared = restored_training.prepare_training_graph(mace_batch)
```

恢复后用 `restored_prepared` 继续 HPX 训练，参数映射由基础架构重新准备。数据集和 loader 采用保存的 `topology_schedule` 重建，尤其不能把预处理批次传给恢复的 `directed` 配置。若使用 scheduler、EMA、随机采样或梯度累积，还需保存其状态、拆分索引和采样进度。基础 `.model` 与恢复字典需一起保留；字典不是可直接交给 LAMMPS 的势函数。

## 6. 保存完整原生部署权重

部署应保存原生 density 模型，包括 Agnesi、两个 density 函数、ZBL、E0、元素表和读出。不要只保存 `FrozenOMat.core`，否则会丢失辅助物理项或其语义。

```python
import copy

deployment = copy.deepcopy(native).cpu().eval()
for module in deployment.modules():
    if module.__class__.__name__ == 'SphericalHarmonics':
        module.__dict__.pop('sph_func', None)
torch.save(deployment, '/models/omat0-finetuned.model')
reloaded = load_foundation_checkpoint('/models/omat0-finetuned.model')
assert reloaded.atomic_numbers.tolist() == native.atomic_numbers.tolist()
assert list(reloaded.heads) == list(native.heads)
```

移除的 `sph_func` 是旧 e3nn 兼容加载时添加的可重建字段，由加载器恢复。模型的原始参数和物理模块保留。封装 hooks 不被写入模型。打包后先核对相同结构的能量/力，再进行 LAMMPS `run 0`。

## 7. HPX 冻结 Python 推理

下面从完整 `.model` 准备专用推理计划。ASE 邻居图使用完整双向边和整数晶格位移：

```python
import numpy as np
from ase.neighborlist import neighbor_list
from mace_ictc.hp import PeriodicGraph, load_omat, prepare_omat_inference

source, receiver, units = neighbor_list('ijS', atoms, float(reloaded.r_max), self_interaction=False)
graph = PeriodicGraph.from_directed(
    atoms.numbers, np.zeros(len(atoms), dtype=np.int64), source, receiver, units, device='cuda',
)
positions = torch.tensor(atoms.positions, dtype=torch.float64, device='cuda')
cells = torch.tensor(atoms.cell.array[None], dtype=torch.float64, device='cuda')
frozen = load_omat(reloaded, device='cuda')
plan = prepare_omat_inference(frozen, graph, mode='auto', lower=0.05)
prediction = plan(positions, cells, stress=True)
assert prediction['energy'].dtype == torch.float64
print(plan.diagnostics())
```

输出为 `energy[B]`、`interaction_energy[B]`、`atomic_energy[N]`、`forces[N,3]`；`stress=True` 时另有 `stress[B,3,3]`。总能量已含 E0，stress 是对称应变能量导数除以体积，单位 eV/Å³。力和 stress 为一阶几何导数，不提供力损失训练。

位置和晶胞可使用设备上的 FP32 或 FP64，且两者 dtype 一致。FP64 几何先计算边向量再转为 FP32 特征。拓扑、元素或 batch 变动时调用 `plan = plan.with_graph(new_graph)`；坐标/晶胞随有效候选邻居变化可直接传入。更新权重后重新 `load_omat` 和准备计划。

## 8. 推理调度与显存参数

| Python 选项 | 默认 | 含义 |
|---|---|---|
| `mode` | `auto` | 在 `table`、`hidden`、`live` 之间按系数预算选择 |
| `radial_cache_bytes` | `None` | bounded 默认1GiB，旧非 bounded 路线默认512MiB；实际选择还受设备显存的1/8限制 |
| `lower` | `0.05` Å | 插值下界；更短键转原始径向求值 |
| `intervals` | `256` | 径向区间数 |
| `degree` | `7` | 径向多项式阶数 |
| `page_edges` | `None` | 默认由消息宽度和设备预算决定，不按固定原子数切换 |
| `node_page` | `None` | 合格完整本地图默认32,768行，所有权页及原调度默认8,192行；显式正整数覆盖 |
| `bounded_workspace` | `True` | 限制冻结求力中间消息/节点工作区 |
| `moment_edge_schedule` | `indexed` | `indexed/scan`，第一层节点页的半键索引或逐页全边扫描 |

`auto` 先评估展开门控表，再尝试窄径向隐藏表，超预算时使用原始网络。`table/hidden` 显式覆盖自动选择；它们并不承诺小于总显存上限。预算针对固定系数，不是整个运行的显存 cap。Agnesi 元素对只有在 FP64 拟合均值完全相同时才共享表，其他元素权重和 ZBL 保持独立。

首层消息支持检查点元素库内任意元素组合。一至三种活跃元素保留原专用路径。更多元素按实际接收行数、半键数、通道数和门控缓存比较计算量，选择有界发送元素窗口或原消息路径，不按元素数量设置切换阈值。Agnesi 仍依赖原来的两个端点元素，接收元素选择保持在学习到的密度归一化之前。临时页借用原矩张量或门控页额度，不按元素数扩张为整图工作区。`HPX_OMAT_FIRST_WINDOWS=0` 可恢复原首层调度，`HPX_OMAT_FIRST_WORKSPACE_BYTES` 可缩小新首层工作区。默认关闭的 `HPX_OMAT_FIRST_BOND_PAGES=1` 可显式请求复用门控存储的半键页。`diagnostics()` 的 `first_message` 为 `window`、`legacy`、`moments` 或 `bond_pages`，对应的 `first_moment_window` 和 `first_bond_page` 报告工作区和预算。

```python
plan = prepare_omat_inference(
    frozen, graph, mode='auto', lower=0.05,
    radial_cache_bytes=1024 << 20, node_page=8192,
    bounded_workspace=True, moment_edge_schedule='indexed',
)
```

`diagnostics()` 报告实际路线、系数字节数、保留元素、工作区和数值约定。`mode='live'` 用于直接径向对照；短键回退不筛掉构型，不改变 cutoff。

合格的完整本地图默认启用冻结节点、首层投影、第二层消息、层间桥接及读出融合，`auto` 与 `speed` 共用相同内核。窄表及原始径向路径也可使用冻结节点融合。多元素窗口在原有临时额度内合并发送元素，默认目标为每窗口8种，并相应缩小接收行数；`HPX_OMAT_FIRST_SENDER_SPAN=0` 恢复原窗口形状。真正的所有权页、halo 和通信计划保留原节点页、预算和执行次序。

当 C128 完整图使用投影径向表、发送元素可由一个窗口覆盖且逐角阶节点与末层融合均可用时，默认将接收元素映射折叠入首层窗口。SM80 及以上设备满足末层融合和前向驻留条件时，还会按接收元素的稳定顺序访问节点，输出仍按原节点编号写回。折叠常量和排序索引同时计入原首层窗口与末层驻留预算。`HPX_OMAT_WINDOW_FOLD=0` 和 `HPX_OMAT_RECEIVER_ORDER=0` 可分别关闭这两项；仅恢复原发送跨度不一定关闭折叠和排序。更多元素超出这些条件时使用原有有界窗口、窄表或直接径向路径。`diagnostics()` 的 `window_fold`、`receiver_order` 反映实际安装状态，`first_moment_window` 给出当前安装窗口的尺寸；短键临时回退不改写这份计划信息。

`HPX_PRETRAINED_FUSION=0` 关闭自动融合配置，已有显式低层开关继续生效。`HPX_OMAT_NODE_PAGE` 只覆盖完整本地图的默认节点行数，显式 Python `node_page` 优先。邻居图或元素改变后重新绑定；自动解析的完整本地图页不会沿用到后续所有权页。配置在准备时按计划保存，不修改进程环境，也不进入训练路径。统一 Python 入口的 `diagnostics()['frozen_fusion']` 报告实际安装的节点算子和层间融合。

对已准备计划请求应力、`owned_mask` 或 `feature_exchange` 时，当前计划恢复原调度；通过 `with_graph` 重新绑定合格完整本地图后可再次启用自动融合。

## 9. NPZ 命令行推理

```python
np.savez('/data/omat0-graph.npz', positions=atoms.positions, numbers=atoms.numbers,
    batch=np.zeros(len(atoms), dtype=np.int64), source=source, receiver=receiver,
    units=units, cell=atoms.cell.array[None])
```

```bash
mff-omat-infer /models/omat0-finetuned.model /data/omat0-graph.npz /runs/omat0-prediction.npz \
  --device cuda --hpx-frozen-mode auto --min-bond-distance 0.05 \
  --hpx-node-page 8192 --hpx-bounded-workspace
```

CLI 当前读取 FP32 位置/晶胞。与 Python 逐值对照时使用相同 FP32 几何。输出 NPZ 含能量、相互作用能、每原子能、力及 `hpx_diagnostics`。传入 `--stress` 时增加 FP64 的 `stress[B,3,3]`，单位 eV/Å³；默认 `--no-stress`。

## 10. LAMMPS 单/多 GPU 部署

先按[构建章节](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/installation.md)准备专用接口，不要求 `.pt2` 导出。下面保存为 `in.omat0`，以类型顺序为 O、Mg 的 `system.data` 为例：

```lammps
units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data system.data
pair_style mff/torch/kk 6.0 cuda native_periodic model_kind omat &
 radial_lower 0.05 radial_mode auto mpi_mode layer mpi_staging gpu mpi_forward_pack yes
pair_coeff * * /models/omat0-finetuned.model O Mg
neighbor 0.5 bin
neigh_modify every 1 delay 0 check yes
thermo 10
thermo_style custom step atoms pe temp press
thermo_modify format float %.17g flush yes
run 0
velocity all create 300.0 1701 mom yes rot no dist gaussian
fix integrator all nve
timestep 0.0001
run 20
write_restart omat0.restart
```

将示例 `6.0` 换成第2节读取的模型 `r_max`，元素按 data 的 type 顺序填写；LiPS 类型顺序若为 Li/P/S，末尾改为 `Li P S`。`neighbor 0.5` 是额外 skin，不是模型 cutoff。这里 `0.0001 ps` 为0.1 fs，仅作短 NVE 部署演示。OMat 使用 `radial_mode`；MH-1 的 `radial_bank` 不控制 OMat。`node_page` 和 `radial_cache_bytes` 是 Python 控制，当前不能直接追加为 pair-style 键。

```bash
export CUDA_VISIBLE_DEVICES=0
bash "$HPX_ROOT/examples/lammps/run_rank.sh" "$HPX_LMP" -in in.omat0
```

多卡使用每 GPU 一个 rank、默认 `mpi_mode layer`，按[绑定说明](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/multi_gpu.md)分配设备。原生接口返回含 E0/ZBL 的 FP64 能量、力、每原子能和全局 virial；LAMMPS 压力为 bar。`compute stress/atom` 当前不支持。不要把一张 GPU 上的两个功能测试 rank 当作多卡效率结果。

完整 NVE/NVT/NPT、邻居更新和二进制重启见[运行示例](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/README.md)与[接口专章](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/lammps.md)。重启仍需原 `.model` 和相同 pair 参数，不重抽速度。

## 11. 验证与错误定位

先比较同一权重、位置、晶胞、head、元素、cutoff、E0 和 ZBL，再增加步数/规模。训练还检查力损失参数梯度；恢复后核对参数、优化器和输出；部署后再次核对完整模型求值。

- 冻结模型报训练错误：使用 `OMatTrainHP`，不解冻 `FrozenOMat`。
- head 或 one-hot 错误：从原模型读取单 head 和完整元素表。
- 能量有固定偏差：核对 E0、scale/shift 和是否重复添加。
- CLI/API 逐值差异：核对实际几何 dtype。
- 显存高：查看实际 `diagnostics()` 路线和各项预算；固定系数 cap 不等于总进程 cap。
- 换图/更新权重后值不对：刷新图或重建冻结计划。
- 保存 `.model` 报 ScriptFunction：使用原生模型副本并处理本章的兼容字段。

HPX 训练、拓扑批量组装、恢复、完整模型保存及更新权重的冻结推理/LAMMPS 流程在4090验证；具体判据与覆盖见[验证章节](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/validation.md)。此前推理 `live` 路线的舍入观察单独保留。示例训练不用于报告材料精度或收敛，也不替代真实体系稳定性检查。
