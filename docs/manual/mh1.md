# MACE-MH-1：推理、微调与 LAMMPS 部署

[返回说明书](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/README.md) · [English](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/mh1.md) · [LAMMPS 参数](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/lammps.md)

本章专门说明 **MACE-MH-1** 的 HPX 工作流。MH-1 使用其原生非线性、元素 embedding、径向函数、归一化、ZBL 和多个读出 head；加载原始 `.model` 或完整的微调模型，使用专门的 foundation 适配器。

完整单胞的默认冻结入口为 [`prepare_inference` / `mff-infer`](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/inference.md)，设置 `model_kind="mh1", head="omat_pbe"`。单块复用原 MH-1 快路径。双层模型的大图分页保留完整两跳几何，第一层只更新中心原子及其一跳邻居，第二层只更新中心原子。下文的 `prepare_mh1_inference` 保留其专用数据字典接口，训练方式保持不变。

## 1. 选择入口

| 任务 | 入口 |
|---|---|
| 检查权重、元素库、cutoff 和 head | `load_foundation_checkpoint` |
| Python 冻结模型动态推理 | `prepare_mh1_inference` |
| Python 能量/力微调 | `FoundationTrainHP.prepare_training_graph` |
| LAMMPS 单/多 GPU MD | `mff/torch/kk ... native_periodic model_kind mh1` |
| 保存和恢复训练 | 原生参数 state dict、优化器、架构来源与 head 元数据 |
| 将微调权重用于 LAMMPS | 打包完整原生 `.model`，再做同构型 `run 0` 对照 |

普通 ICTC 的 `mff-train --resume-checkpoint` 接收另一种 checkpoint 格式。当前 MH-1 后训练使用本章的 Python 入口。`mff-omat-infer` 属于 OMat，不能作为 MH-1 的命令行入口。

## 2. 安装并检查模型

环境依赖和缓存设置沿用[安装说明](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/installation.md)。在已分配的 GPU 环境运行，安装 `.[hp,train,conversion]`，并从模型提供方取得合法使用的 MH-1 权重。

```python
import torch
from mace_ictc.interfaces.foundation_hp import load_foundation_checkpoint
from mace_ictc.models.fp32_policy import strict_fp32

strict_fp32()
torch.set_default_dtype(torch.float32)
native = load_foundation_checkpoint('/models/mh1.model')
print(type(native).__name__)
print(list(native.heads))
print(native.atomic_numbers.tolist())
print(float(native.r_max))
head = 'omat_pbe'
assert head in native.heads
```

`head` 必须是实际已有的名称；`omat_pbe` 是适配器默认值。它选择读出和原子参考能，不会新建 head。微调共享骨干也会影响其他 head 的预测，不应把选择一个 head 理解为其余预测被固定。

## 3. 用完整元素表构建 MACE 图

下面准备一个周期结构。`node_attrs` 的列必须覆盖 checkpoint 的完整元素表，不能只保留当前体系的 Li/P/S 等少数元素。

```python
from ase.io import read
from mace.data import AtomicData, config_from_atoms
from mace.tools import AtomicNumberTable, torch_geometric

atoms = read('/data/structure.extxyz')
table = AtomicNumberTable(native.atomic_numbers.tolist())
assert set(atoms.numbers).issubset(set(native.atomic_numbers.tolist()))
configuration = config_from_atoms(atoms, head_name=head)
previous_dtype = torch.get_default_dtype()
try:
    torch.set_default_dtype(torch.float64)
    data = AtomicData.from_config(
        configuration, z_table=table, cutoff=float(native.r_max), heads=list(native.heads),
    )
finally:
    torch.set_default_dtype(previous_dtype)
mace_batch = torch_geometric.batch.Batch.from_data_list([data]).to('cuda').to_dict()
```

输入包含 `positions,node_attrs,edge_index,shifts,unit_shifts,batch,ptr`。`shifts` 是 Cartesian 位移，`unit_shifts` 是整数晶格平移。双向边的端点和整数平移必须成对。冻结推理示例保留 FP64 几何，训练入口在内部准备匹配模型的 FP32 几何输入。

执行 FP32 特征模型时保持进程默认 dtype 为 FP32。上例只在构图时暂时使用 FP64 并立即恢复，避免原生多 head 读出临时掩码随全局默认值升为 FP64。

冻结推理入口针对一张完整结构图。训练可用合法的 MACE batch；批量中的 `batch/ptr`、head 和元素列顺序必须一致。

## 4. Python 动态推理

```python
from mace_ictc.interfaces.mh1_inference import prepare_mh1_inference

inference = prepare_mh1_inference(
    native, mace_batch, head=head, device='cuda',
    min_bond_A=0.05, radial_bank='auto', intervals=192,
)
energy, forces = inference()
details = inference.energy_and_forces(stress=True)
assert energy.dtype == torch.float64
print(energy.item(), tuple(forces.shape))
```

`energy` 已包含所选 head 的 E0 和保留的 ZBL，不重复添加。`energy_and_forces` 的详细输出包含 `energy`、`atomic_energy`、`forces`；请求应变导数时返回未除体积的 `virial_derivative`。

此准备入口使用 CPU 上的原生模型做基变换和校准，再把适配器移到指定 GPU。上面的 `native` 由加载器保留在 CPU；微调后使用 CPU 模型副本或重新加载的部署文件，不直接传入 CUDA 上的训练骨干。

```python
volume = mace_batch['cell'].reshape(-1, 3, 3)[0].double().det().abs()
stress = details['virial_derivative'] / volume
```

这里的 stress 单位为 eV/Å³，LAMMPS 压力还要处理符号和 bar 转换。保持相同图与有效周期平移时可传入新位置 `inference(new_positions)`；邻居、元素、晶胞或权重改变后重新调用 `prepare_mh1_inference`。

| 推理选项 | 默认 | 含义 |
|---|---|---|
| `head` | `omat_pbe` | 已有 head |
| `min_bond_A` | `0.05` | 径向拟合下界，不筛掉短键 |
| `radial_bank` | `auto` | `auto/full/compact`，径向缓存组织 |
| `intervals` | `192` | 正整数，冻结推理径向区间数 |
| `node_page` | `None` | 可选正整数，节点阶段分页上限 |

冻结推理使用 FP32 节点矩阵与 FP64 能量累加，动态发射 CUDA 内核。默认路径不启用 CUDA Graph、TF32 或 BF16 补偿。训练不复用冻结推理表作为可训练权重的替代。

`radial_bank='auto'` 支持完整元素库内的任意组合，按当前图实际占用的有序元素对准备系数。调度结合每层边数、前缀内元素对和可用显存，选择完整投影表、分块投影或原紧凑边计算。投影块借用原门控工作区，紧凑表仅在设备额度不足时放到主机。`HPX_MH1_PAIR_CACHE_BYTES` 可显式设置紧凑缓存上限，初始默认额度为 512 MiB；未显式设置时，大表可按实际设备余量留在 GPU。`HPX_MH1_PAIR_BLOCK_BYTES` 设置投影块上限，通常为 128 MiB。兼容双层 MH-1 的完整本地图可借用原门控值及其伴随的临时额度，避免多元素表将节点融合切回通用执行。扩大的块只覆盖实际占用的中心元素行，且不超过原门控工作区。显式块上限、真实所有权页及 halo 保留原规则。低层计划的内部字段 `inference._plan.radial_storage` 记录实际路径、元素对数及主机、设备和投影工作区字节数。元素或邻居改变后重新准备图，不能按元素数量相同而复用旧拓扑。

合格的完整本地图使用设备分块表时，默认仅投影当前帧命中的“元素对、径向区间”组合。索引、紧凑系数和投影结果共用原临时空间；每次扫描重建占用列表，并将少量区间前缀读回主机。区间过密或工作区不足时，自动使用原完整区间投影。`HPX_MH1_OCCUPIED_CELLS=0` 可独立关闭区间压缩，保留节点融合和接收端伴随优化。`radial_storage.occupied_projection_eligible` 只表示该计划可以使用此布局，实际每步仍按当前坐标选择。

兼容 MH-1 布局的完整本地图默认启用冻结节点、层间投影及读出融合，Python `auto` 与 `speed` 使用同一套内核。节点融合也覆盖完整本地图的紧凑径向表；真实的所有权页、halo 和交换计划保留原调度。默认不会改动训练模型或训练计算图。

完整投影表默认以 10,752 行准备节点页，分块投影保留原 1,024 行页。可选节点激活缓存上限为 1,792 MiB，并在扣除原整网工作区和返回预留后自动缩小。完整本地图的向量系数包上限为 768 MiB，也受实际设备余量约束；不满足时保留原系数布局。`radial_storage.vector_pack_bytes` 单独记录向量副本的实际字节数。

合格的双层完整本地图超过原 64 MiB 边信息打包上限时，可在 CUDA 块内按原接收邻居顺序即时组装边信息并共享几何量，无需新增整图边缓存。此路径复用向量径向表和原节点融合；所有权页、MPI 及不满足索引或布局条件的图保留原算子。`HPX_MH1_SPLINE_ARCS=0` 同时关闭原打包和这项块内共享优化。

`HPX_PRETRAINED_FUSION=0` 关闭自动融合配置，原有显式低层开关继续生效。`HPX_MH1_NODE_PAGE`、`HPX_MH1_NODE_CACHE_BYTES` 和 `HPX_MH1_SPLINE_PACK_BYTES` 可分别覆盖完整本地图的节点行数、激活缓存和向量包额度。选项在准备时按计划保存，不修改进程环境。`prepare_inference(...).diagnostics()['frozen_fusion']` 给出实际节点算子、层间融合及系数布局，不能仅用 `schedule='direct'` 判断融合是否生效。

## 5. 能量/力微调

以下示例为一个带 `REF_energy` 和 `REF_forces` 的结构。能量单位为 eV，力为 eV/Å；目标总能量需与 checkpoint 的 E0、head、scale/shift 定义一致。

```python
from mace_ictc.interfaces.foundation_training import FoundationTrainHP

training_model = FoundationTrainHP(native, head=head).cuda().float()
status = training_model.check_training()
assert status['supported'], status['reasons']
prepared = training_model.prepare_training_graph(mace_batch)
parameters = [p for p in training_model.native.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(parameters, lr=1e-4)
target_energy = torch.tensor([atoms.info['REF_energy']], device='cuda', dtype=torch.float64)
target_forces = torch.as_tensor(atoms.arrays['REF_forces'], device='cuda', dtype=torch.float32)
for step in range(2):
    optimizer.zero_grad(set_to_none=True)
    prediction = prepared(training=True, compute_force=True)
    loss_e = ((prediction['energy'] - target_energy) / len(atoms)).square().mean()
    loss_f = (prediction['forces'] - target_forces).square().mean()
    loss = loss_e + 10.0 * loss_f
    prepared.backward_loss(loss)
    gradients = [p.grad for p in parameters if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    optimizer.step()
```

示意的两个 step 和 loss 权重用于展示接口；训练数据拆分、epoch、batch size、学习率与物理精度按真实任务确定。`prepared.backward_loss` 将力损失的二次反传送回 **canonical `training_model.native.parameters()`**。不要对冻结推理缓存做优化器更新。

下一批次的拓扑/元素改变时使用 `prepared = prepared.with_graph(next_mace_batch)`；从 checkpoint 恢复或移动模型设备/dtype 后，重新创建训练计划。真实 minibatch 的目标能量形状为 `[B]`，力为 `[N,3]`，能量的每原子归一化按 `ptr.diff()` 分别计算。

### 加入应力损失

训练计划接受 `compute_stress=True`，返回 FP64 的 `stress[B,3,3]`，单位为 eV/Å³。它复用半键求力的梯度，计算对称应变能量导数除以晶胞体积。六个独立分量采用分块 FP64 归约，反传沿用 HPX 的混合伴随，不展开逐边的 3×3 张量。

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

应力默认关闭。只训练能量和应力时可设 `compute_force=False, compute_stress=True`，这样不组装原子力。每个结构需提供有限、非奇异的 `cell`。晶胞、周期位移或邻居变化后使用 `prepared.with_graph(updated_mace_batch)`，同时更新几何和体积。标签采用应变能量导数的符号，LAMMPS 的势能压力取相反号。保存和恢复仍使用同一套原始参数。

## 6. 训练显存与径向设置

| `prepare_training_graph` 选项 | 默认 | 作用 |
|---|---|---|
| `min_bond_A` | `0.05` Å | 拟合下界；短键按原始几何/径向求值处理 |
| `intervals` | `384` | 训练径向区间数，与冻结推理的默认192不同 |
| `radial_table_layout` | `occupied` | 只构造当前图访问的元素对/区间；`full` 保留完整表路线 |
| `radial_basis_cache_bytes` | `64 << 20` | 固定基底 jets 的缓存上限；0关闭该缓存 |
| `radial_table_fusion` | `None` | occupied 默认融合；full 默认不融合 |
| `reciprocal_shift_atol_A` | `1e-6` Å | 相反 Cartesian shift 的逐分量 FP32 舍入容差；0为严格比较 |

```python
prepared = training_model.prepare_training_graph(
    mace_batch, intervals=384, radial_table_layout='occupied',
    radial_basis_cache_bytes=64 << 20, reciprocal_shift_atol_A=1e-6,
)
```

缓存保存固定基底信息，学习网络的值仍来自当前参数。容差不改变端点/整数周期像的配对，也不删除结构。全元素训练保持完整元素库；occupied 布局按当前图组织临时工作，而不是裁剪模型。

底层 `prepare_mh1_training` 还暴露 `tabulate_radial=False` 以直接计算径向基底；这是该函数的参数，不是 `FoundationTrainHP.prepare_training_graph` 的额外关键字。

推理和表路径训练的默认 `min_bond_A` 为 `0.05` Å。准备计划时显式传入 `min_bond_A=0.5` 可使用旧下界；短于所选下界的键保留原始径向回退。

MH-1 训练默认融合密度归一化、残差相加及其一阶/混合二阶伴随，并分别计算径向网络的 FP64 值、斜率和曲率线性映射，避免为反传保留拼接副本。元素数量和原子数量不改变这两项默认调度；完整元素库、canonical 参数和 checkpoint 格式保持一致。每一步仍从当前参数计算学习到的径向系数。

通过 `FoundationTrainingConfig` 可以独立切换这两项调度。下面恢复此前的归一化和拼接线性实现，供诊断或既有流程复现：

```python
from mace_ictc.interfaces.foundation_training import FoundationTrainingConfig

training_model.configure_training(FoundationTrainingConfig(
    density_normalization='native', radial_linear_schedule='stacked',
))
prepared = training_model.prepare_training_graph(mace_batch)
```

默认值分别为 `density_normalization='fused'` 和 `radial_linear_schedule='split'`。这两个选项属于训练模型配置，不是 `prepare_training_graph` 的关键字。归一化的分母仍由当前 density、alpha 和 beta 计算，保留这些量的参数梯度；能量（含 ZBL）仍以 FP64 累加。新内核按当前 CUDA 设备编译，不绑定 A100 的 SM 编号。

`FoundationTrainingConfig(training_execution='auto')` 默认对适用的 MH-1 层使用按角阶排列的节点融合与训练伴随调度，保留全部元素和 heads。`training_execution='legacy'` 切回此前节点、径向坐标与伴随实现。节点排列和参数归约元数据随当前训练图重建，学习到的线性权重、径向系数和 SC 权重每步仍由当前 canonical 参数计算。两种实现都支持能量与力损失的完整参数梯度。

自动训练路径还会在兼容的双层结构中合并相邻线性映射，每次 forward 从当前参数重建组合矩阵。大径向表可通过相邻五次多项式共用中心结点的值、斜率和曲率，减少投影行和驻留系数；完整五次项和原插值下界仍保留。SC 的能量与力损失参数贡献可在同一生成内核中归约。完整参数、heads 和 checkpoint 格式不变，`training_execution='legacy'` 仍可切回此前实现。

## 7. 保存与恢复微调

保留架构来源和完整参数，保存优化器与训练进度。下面的保存格式由本章明确构造，不是普通 ICTC CLI checkpoint：

```python
torch.save({
    'base_checkpoint': '/models/mh1.model', 'head': head, 'step': step + 1,
    'atomic_numbers': training_model.atomic_numbers.tolist(),
    'native_state_dict': {k: v.detach().cpu() for k, v in training_model.native.state_dict().items()},
    'optimizer_state_dict': optimizer.state_dict(),
}, '/models/mh1-training-state.pth')
```

```python
saved = torch.load('/models/mh1-training-state.pth', map_location='cpu', weights_only=False)
base = load_foundation_checkpoint(saved['base_checkpoint'])
restored = FoundationTrainHP(base, head=saved['head']).cuda().float()
restored.native.load_state_dict(saved['native_state_dict'], strict=True)
restored_optimizer = torch.optim.AdamW(
    [p for p in restored.native.parameters() if p.requires_grad], lr=1e-4,
)
restored_optimizer.load_state_dict(saved['optimizer_state_dict'])
restored_plan = restored.prepare_training_graph(mace_batch)
```

若使用 scheduler、AMP scaler、EMA、随机采样或梯度累积，还需保存相应状态和拆分/采样信息。这里的 HPX 示例关闭 AMP。基础 `.model` 和恢复文件需要一起保留；只有 state dict 不能让 LAMMPS 重建整个 MH-1 架构。

## 8. 将微调权重打包为原生 `.model`

从 canonical 原生模型打包，保留各层、元素、head、ZBL 和参考能。兼容加载器为老 e3nn 增加的 `SphericalHarmonics.sph_func` 是可重建字段；序列化前从副本移除，由本库加载器在读取时恢复：

```python
import copy

deployment = copy.deepcopy(training_model.native).cpu().eval()
for module in deployment.modules():
    if module.__class__.__name__ == 'SphericalHarmonics':
        module.__dict__.pop('sph_func', None)
torch.save(deployment, '/models/mh1-finetuned.model')
reloaded = load_foundation_checkpoint('/models/mh1-finetuned.model')
assert list(reloaded.heads) == list(training_model.heads)
```

加载该文件后用同一结构重新准备冻结推理计划，核对能量/力，再做 LAMMPS `run 0`。不把训练恢复字典直接传给 `pair_coeff`，也不只重命名文件扩展名。

## 9. LAMMPS 单/多 GPU

```lammps
units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data lips.data
pair_style mff/torch/kk 6.0 cuda native_periodic model_kind mh1 head omat_pbe &
 radial_lower 0.05 radial_bank auto mpi_mode layer mpi_staging gpu mpi_forward_pack yes
pair_coeff * * /models/mh1-finetuned.model Li P S
```

cutoff 按实际模型修改，元素按 LAMMPS type 顺序填写。完整积分、每原子能、全局压力和 restart 输入见[示例](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/README.md)。单卡运行：

```bash
export CUDA_VISIBLE_DEVICES=0
bash "$HPX_ROOT/examples/lammps/run_rank.sh" "$HPX_LMP" -in in.mh1
```

多 GPU 每卡一个 MPI rank，使用 `mpi_mode layer` 的逐层特征/伴随通信。资源分配和绑定方式见[MPI 章节](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/multi_gpu.md)。`radial_bank auto/full/compact` 是 MH-1 的 pair 参数；普通模型的 `degree_workspace` 不是 MH-1 的通用显存开关。

## 10. 验证与常见问题

- head/元素列顺序错误：先读取原模型元数据；不要按当前体系重新编号完整元素库。
- 能量差而力近似相同：检查是否重复加入 E0、head 或 scale/shift 不一致。
- 训练力没有参数梯度：使用训练计划和 `prepared.backward_loss`，保留 force-loss 图。
- 换图或更新权重后结果不对：重建对应图或冻结计划。
- `ScriptFunction cannot be pickled`：按本章对原生模型副本处理兼容字段，保留原始 checkpoint。
- 多 rank 的边界力不一致：先在同一结构检查 owned 能量、特征交换和 ghost 力回传。

既有4090验证覆盖了 MH-1 单/双 rank 原生推理和动态换图，详见[验证记录](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/validation.md)。本章新增流程也已在4090通过：FP64 参考对照、两步合成目标力损失训练、参数/优化器恢复、完整 `.model` 保存重载和微调模型 LAMMPS 运行。接口演示不用于报告材料精度或训练收敛。
