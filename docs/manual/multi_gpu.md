# MPI、多 GPU 与大体系

原生入口现默认自动选择完整单块或容量分页。兼容的多层普通模型分页时使用逐层 rolling，当前工作区按预算放在 GPU 或 CPU，其余保持既有容量算法。所有 rank 使用相同 profile、schedule 和检查点 storage，允许各 rank 的页数不同；空 owner rank 也参与规定的逐层交换。切回完整图或原 prefix 的参数见[默认推理调度](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/inference.md)。

双层普通模型的 owner 分页在使用 device 检查点时缓存第一层输出的标量部分。末层计算直接读取这个标量块和交换后的投影特征，再把局部读出的伴随留到全局投影伴随返回后一起回传。因此仍有三次页遍历，第一层节点伴随只计算一次。未命中下述消息缓存时，第一层消息计算两次。标量缓存使用 FP32，并原地复用为读出伴随，每次能量与力调用结束后释放。设 `HPX_MPI_DEFER_FIRST_READOUT=0` 可保留 auto 分页并恢复原来的第一层重算顺序。

MH-1 的融合 spline 路径按 owned 节点数分配消息工作区，投影状态由下述分页调度管理，返回的力保留完整 owned/ghost 范围。OMat-0 使用既有的径向表与有界工作区调度。每层的前向与逆向交换次数保持原有顺序。坐标与晶胞在每次调用时重新计算，邻居重建后重新绑定图。可设置 `MFF_DEBUG_BUNDLE=1` 查看当前调度；普通双层分页的 `first_readout_schedule="deferred"` 与 `first_state_cache_width` 给出标量缓存是否启用及其通道宽度。

### 双层 device 分页的有界缓存

普通双层模型与 OMat-0 的 device 页在同一 PyTorch CUDA 流内完成计算，页内能量以 FP64 按原页顺序累加，整次调用结束时再取回主机标量。rank 的前向和逆向通信保留原有同步。返回原生 LAMMPS 接口前，先完成最终力的 FP32 转换，再同步产生输出的 CUDA 流，确保独立的 Kokkos 执行流可直接读取结果。此行为在默认分页路径自动启用。

普通双层模型与 OMat-0 的 device 分页默认按字节预算选择有界缓存，可以在邻居表有效期内保留整组 GPU 页拓扑。准入同时核对真实路径宽度、当前页计算、rank 输出和原生通信的工作集，并预留设备及库工作区。未知模型布局、预算不足、host 状态和其他模型使用原流式调度。缓存额度最多为设备总显存的五分之一，不依赖 GPU 名称或 SM 编号。

拓扑准入后，剩余额度可保留当前能量与力调用中第一层消息的完整页。投影阶段每页最多保存一次 FP32 消息，末层及第一层伴随阶段只读取同一调用的消息。放不下的页保持重算，命中页的每次读取使用独立可写副本。消息在本次调用结束后全部释放，坐标、晶胞、角向量、径向值和求导记录不会跨步复用。OMat-0 的命中路径仍用当前几何执行原有转置。

OMat-0 还可在同一额度内保存第一层节点特征和 FP64 读出。命中页的末层遍历直接读取这两个输出，把局部读出及残差路径的伴随原位存回缓存。rank 的投影伴随返回后，将两部分相加，再调用原第一层节点与消息的转置。第一层伴随遍历只执行所需的节点反向重放，省去未被物理读出消费的前向节点求值。每页的节点缓存占 `4*owners*state_width + 8*owners` 字节，并在消息缓存分配前预留；未命中页保留原算法。设置 `HPX_MPI_OMAT_FIRST_NODE_CACHE=0` 可单独关闭这项优化。

在启动 MPI 前设置 `HPX_MPI_PAGE_CACHE=0` 可关闭拓扑及其依赖的消息缓存，`HPX_MPI_FIRST_MESSAGE_CACHE=0` 可仅关闭消息缓存；`1` 和 `auto` 均须通过相同预算与结构校验。诊断字段 `immutable_page_cache` 记录准入原因、工作集、拓扑额度和上次调用实际缓存的消息字节及页数。邻居重建会丢弃旧页，短键的 exact/live 回退在分配原工作区前退休可选缓存，并在本次邻居表有效期内保持关闭。

`HPX_CAPACITY_PARTITION=balanced` 可选择按目标页数均分的空间分区，减少二分树在页数边界附近产生的额外小页；默认仍为 `dyadic`。该开关只调整页划分，每页保留完整一跳依赖、原半键顺序和相同的前向／逆向通信顺序。

### 双层模型的边界分页

原生 `mpi_mode layer` 的双层分页支持普通模型、OMat-0 和 MH-1。默认 `capacity_state_storage auto` 根据各 rank 的可用显存协商 device 或 host 检查点，并统一页上限。预算计入 Kokkos 已占用的显存、可复用 PyTorch 缓存、模型输出、通信状态和后续原生积分所需的余量。它使用当前设备的字节预算，不依赖 GPU 名称或固定 SM 列表。

对匹配紧凑布局、标量读出缓存及等宽结构的双层普通模型，预算分别估算投影、末层伴随、第一层伴随和通信阶段的峰值。使用真实通道与路径宽度、邻居度上界及原生 packet 尺寸选择页上限，先缩小 device 页，最小完整一跳页仍放不下时再选择 host。其他结构保留原预算。所有 rank 在开始新控制流程前核对结构资格，并共识最大邻居度。

device 路径保留 rank 范围的投影特征。host 路径只在 CPU 保存 LAMMPS 实际发送、接收和中继使用的边界行，不保存完整 rank 的内部特征。每页在 GPU 重算内部第一层状态，使用导入的 ghost 投影完成末层计算。局部伴随随页回传，ghost 伴随经一次有序逆向交换返回 owner，再完成边界第一层的力贡献。每次调用仍只有一次前向和一次逆向特征交换，页回调不进入 MPI。能量只计 owned 原子。

设边界行数为 B、交换宽度为 W，跨页特征存储随 B×W 增长。GPU 神经工作区随当前页增长。完整力输出、原生原子和邻居数组仍随本地体系增长，主机拓扑也需要内存。原子迁移、owned 数变化或邻居重建会重新协商通信行和预算，空 owner rank 也参与同一集体调用顺序。

host 边界分页的短键或无边页回退在特征通信前由所有 rank 统一选择完整图求值，此时使用完整图工作区。

显式 `capacity_state_storage device` 保留原 rank 检查点，`host` 请求边界分页。`capacity_tile_atoms` 和 `capacity_max_tile_atoms` 可固定页上限，或用 `execution_profile speed` 选择完整图。旧 Python feature callback 若未提供原生边界行协议，仍使用原完整 host 检查点调度。新原生路径需要同时更新 Python 包和重编译 LAMMPS。

`MFF_DEBUG_BUNDLE=1` 输出 `[HPX_DOMAIN_CAPACITY_BUDGET]`，并在执行计划中记录 `interlayer_state_storage`、`boundary_state_rows` 和 `interior_state_schedule`。`MFF_CHECK_BOUNDARY_TRANSPORT=1` 额外验证 CPU 边界交换与原 GPU 交换的逐位一致性。它与其他 transport 审计开关均只用于验证，正式计时和显存测量时关闭。

### 多层模型的边界交换与 host rolling

对普通模型的三个及更多 interaction，匹配的新 Python 包和原生接口会协商每个层边界的实际投影宽度。当前 checkpoint/rolling 优化适用于通过原生结构校验的 C64/C128、hidden-L3 模型；其他结构在自动调度下保留 prefix。`capacity_state_storage auto` 将所有 rank 的显存预算合并，再选择 device rolling 或 host 检查点。device 估算包括各层保留的消息与投影、当前状态和伴随、可选页几何缓存，以及原生通信的 packet 和索引。host 模式在第一次特征交换前共同选择短键等回退。

选择 host 后，CPU 保存所选调度需要的早期层检查点。host rolling 在构图后，根据实际页大小、独立的投影／skip 计算块和当前可用显存，依次选择 GPU 完整滚动工作区、仅 GPU owner 状态或完整 CPU 滚动工作区。第一档把当前投影、投影伴随及当前／下一层 owner 状态留在 GPU，第二档只保留 owner 状态，第三档按页或计算块上传 CPU 行。各 rank 可以使用不同档位，该选择不缩小既有页上限，并保留各页与各层的计算顺序。

检查点存储、本地 rolling 档位与所有 rank 一致的特征回调载体分别选择。如果所有 rank 的完整 CUDA 特征场、页／整网工作区及通信 packet、FP64 反向部分和与索引都通过预算，分页 host rolling 沿用原 CUDA 全字段回调，早期检查点仍在 CPU。否则所有 rank 共同使用紧凑 CPU 边界行，只发送、接收及中继实际需要的行。回调保留用户选择的 `mpi_staging`。host prefix、layer checkpoint、额外通信审计、`HPX_NATIVE_RETIRE_ADJACENCY=1`，以及 private Kokkos Device Pair 路由保留紧凑 CPU 载体；缺少新版 packet 预算信息的已协商路径也不升级载体。网络有 D 个 interaction 时，每次完整求值按层进行 D−1 次前向交换，再按相反顺序进行 D−1 次伴随交换。逆向通信已经包含 owner 的原始伴随，紧凑写回时替换这些边界 owner 行，内部 owner 行保留本地贡献。

单块复用完整图求值及其工作区，不采用上述分页检查点档位。满足名义单块上限且完整整网工作区通过预算的已验证模型，保留该 rank 的单块上限，不重复扣除多页 rolling 状态和页面参考预算。其余自动页上限按共同的可用显存选择。显式 `capacity_state_storage device` 保留既有设备调度，不进入新的 host 检查点／载体协商；`capacity_multilayer_schedule prefix capacity_state_storage host` 可选择 host prefix。各 rank 的显式页上限可以不同，空 owner rank 仍完成相同的逐层通信。旧二进制未协商此协议时保留原多层路径。

满足原生邻接表独占和必要 host 条件的多层域，也可复用下述邻接表显存并在原生消费者完成后释放坐标副本。多层紧凑 CPU 交换沿用共享通信缓冲；独立 Host Pair 通道的开关及其双层适用范围保持原样。上述存储与通信调度不依赖固定 SM 编号。

### 临时CPU邻接索引

双层原生 MPI 分页可在主机建立压缩稀疏行（CSR）邻接索引，按局部邻接提取页依赖。一次真实拓扑构造只建立一份索引，供主体页、边界投影页及超限细分页共用，构造结束或异常退出时释放。细分只处理超限子页，已完成页按原顺序保留。邻居表保持有效时，后续 MD 步复用已建分页。

MPI 启动前通过 `HPX_CAPACITY_HOST_INDEX` 选择：

| 值 | 构图方式 |
|---|---|
| `auto`（默认） | 按分页规模和已知主机预算选择临时 CSR；资源未知、编译不可用或内存压力时使用流式构图 |
| `stream` | 强制流式端点构图，不建立临时 CSR |
| `csr` | 显式要求 CSR；预算不足、索引不可用或中途内存不足时明确报错，不静默切换 |

CSR 准入使用 MPI／Slurm rank 数、`SLURM_MEM_PER_NODE` 作业内存配额、当前 rank RSS 和主机 `MemAvailable`。每个 rank 只能使用保守份额，页临时缓冲和输出在分配前共享字节额度；CPU 并行受该进程实际 affinity 核数约束。`auto` 回退前会释放索引和本次部分页输出。该开关保留原节点、边及周期多重边顺序，不改变 GPU 页上限、神经与力内核的 FP32 运算或 FP64 能量累加。执行计划的 `host_topology_construction` 记录选择、回退原因及索引释放状态。

`HPX_CAPACITY_BUILD_TRACE=1` 可单独输出分区、索引和页提取阶段的耗时、实际构图选择以及协商后的 GPU 字节预算，默认关闭。

CPU 空间划分默认最多使用 8 个 affinity 内的 worker，并保留原二分操作和完整页顺序。并行临时内存按原子数、树节点和 worker 预留，在实际 Slurm 配额、RSS 与主机可用内存中准入。资源未知或不足时使用原串行路径。设置 `HPX_CAPACITY_PARTITION_WORKERS=1` 可固定串行，其他正整数仍受 8 个 worker 和 affinity 上限约束。

### 流式页组共享端点传输

流式构图把每 64 个 owner 页编码为一组整数标签。多个页组可共享一次半键端点上传，并合并取边计数和紧凑索引回传。每一跳读取该跳开始时的标签，完成整图遍历后才更新下一跳，节点、边、周期像及页的顺序保持一致。新增整数内核在运行时接收图的行数和边数，便于邻居数量变化时复用已编译版本。临时标签在模型页计算前释放，后续 MD 步仍按邻居表的实际有效期复用分页。

完整主机图保留 int64 端点。共享流程在原子数小于 `2^31` 时用 int32 临时缓冲上传端点，内核在地址运算前转换回 int64，较大图保留 int64 传输。构图时主机同时保存各页组的候选边偏移，因此并行组数也影响主机内存峰值。

MPI 启动前设置 `HPX_CAPACITY_STREAM_PACKS`。默认 `auto` 根据当前设备的可用显存选择最多 4 组并行。设置 `1` 使用原单组流程，`2` 至 `8` 指定并行组数上限，实际组数仍受可用显存约束。多组准入保留 512 MiB 余量，并将此阶段的标签与临时工作区限制在设备总显存的三分之一以内。单组流程保留原有准入行为。这个设置控制构图工作区，不改变原子页上限、模型深度、FP32 计算或 FP64 能量累加。开启 `HPX_CAPACITY_BUILD_TRACE=1` 后，`[HPX_HOST_STREAM_PAGE_BUILD]` 记录实际并行组数与临时字节预算。

### 原生邻接表与神经页复用显存

符合条件的大型原生 MPI 域（双层或已协商的多层普通模型）默认在独占的 Kokkos 邻接数组与神经页之间复用 GPU 显存：完整 CPU 拓扑导出后释放邻接数组。GPU 神经页计算后，原生 force/stress 输出先被消费，再释放当前页并归还 allocator cache，核对下一次邻居表恢复所需的实际字节额度。原生积分器继续按原邻居更新规则重建邻接表。

未设置 `HPX_NATIVE_RETIRE_ADJACENCY` 时，当前 rank 必须拥有原子，且一个完整 FP32 投影场的大小 `4*N*W` 必须严格超过该 GPU 总显存。这条默认规则同时约束显式 host 与 auto 状态，存储选择仍由原协商策略决定。小 host/auto 图、显式 device、空 owner 和不兼容配置保留原路径；当前空 rank 不借用上一次图的资格。

设置 `HPX_NATIVE_RETIRE_ADJACENCY=0` 可保留邻接数组。显式 `1` 还允许小图及空 rank 的显式 host 诊断；auto 仍须满足严格字节证明。该机制要求双层原生路径或已协商的多层普通模型、独占全邻居表，以及无额外力场或邻居消费者的 atomic Verlet/Kokkos 配置。资格不符时不释放邻接；已经释放后若恢复额度不足，仍按阶段准入失败停止，不能吞掉错误并继续使用已清空的表，也不将它报告为 CUDA 分配 OOM。handoff 收据记录 `activation_mode`。需要用本版源码重编译原生接口。

邻接表释放路径在完整消费能量、应力和本地／ghost 力之后，也释放当前求力调用的全域 FP64 坐标副本。下一次求力仍从原生坐标重建该副本，保留元素缓冲的行数独立判断拓扑是否变化，因此坐标缓存的释放不会触发额外邻居表导出。恢复预算和数值计算保持原样。

### 独立主机 Pair 通信缓冲区（实验开关）

`HPX_NATIVE_HOST_PAIR_CHANNEL` 默认关闭。对使用 `CommKokkos` 的双层原生 MPI Pair，启用后，CPU 特征和伴随使用独立的 FP64 主机缓冲区。通用 GPU 缓冲区按原子、速度、bond、fix、compute、dump 和动态数组通信的实际需求分配，模型仍声明完整的 `W/W+1` 通信宽度。正向 FP32 位模式、反向 FP64 累加顺序及 Device Pair 的正反向通信保持不变。

本开关需要匹配的原生核心补丁。目前的配方支持 `30 Sep 2026 Update 1` 通信源码布局，安装时显式选择并重新编译接口：

```bash
python lammps_user_mfftorch/install.py /path/to/lammps --apply --kokkos-host-pair-channel
cmake --build /path/to/build -j4
export HPX_NATIVE_HOST_PAIR_CHANNEL=1
```

设置 `HPX_NATIVE_HOST_PAIR_CHANNEL=0` 可恢复原通信布局。它与邻接表释放开关独立。三层以上、非当前 Pair 和其他通信类保留原通道；未打补丁的核心在显式请求 `1` 时给出重编译提示。主机和设备路径切换时会释放失效的 GPU 包计划，下一次设备通信按实际行数和宽度重新分配。

对匹配核心上的双层原生路径，`mpi_staging kokkos` 的设备通信预算包含私有缓冲区的实际容量和扩容峰值。在缓冲区确需增长时，接口检查 CUDA driver 的可用空间，空间不足才归还 PyTorch 的空闲缓存并复查。已有容量足够时跳过这一步。默认 `mpi_staging gpu` 和主机通信不增加该检查，也不预留不存在的 Kokkos 设备缓冲区。未打补丁的核心保留既有通信方式和保守预算。

`MFF_DEBUG_BUNDLE=1` 输出实际共享和私有 GPU 数组字节数、主机容量及逻辑宽度。独立通信审计会保留原缓冲区，并在所有 rank 上检查完整 `N×W` 参照所需的资源。审计输出用于验证；吞吐测试关闭这些审计。

### 活动页的 GPU 邻接准备

原生双层 MH-1 分页默认省去模型未读取的通用邻接数组，保留 MH-1 自己的分块有向邻接与归约顺序。MPI 启动前设置 `HPX_NATIVE_PAGE_CSR=torch` 可恢复原准备路径。OMat-0 默认保留原稳定排序；显式设置 `HPX_NATIVE_PAGE_CSR=stable` 可选择输出顺序相同的页内整数排序，设备或行大小不支持时使用原排序。该设置只作用于原生分页适配器。

[English](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/multi_gpu.md) · 简体中文

[返回说明书](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/README.md) · [原生接口](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/lammps.md)

## 1. 一个 MPI rank 使用一张 GPU

HPX 原生接口在每个 rank 的当前 CUDA 设备上建立模型计划。推荐每 GPU 一个 rank，每个 rank 只看见自己的一张卡，然后使用 `-k on g 1`。

仓库提供 [run_rank.sh](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/run_rank.sh)。它只负责 GPU 选择和原生 Kokkos 启动参数，不申请资源、不下载模型、不修改模型。

### 作业内共享可见 GPU 列表

```bash
# 仅示例：这些卡必须已经分配给当前任务。
export CUDA_VISIBLE_DEVICES=0,1,2,3
export HPX_GPU_BINDING=shared
mpiexec -np 4 bash "$HPX_ROOT/examples/lammps/run_rank.sh" "$HPX_LMP" \
  -in /runs/input/in.lmp
```

启动器按 node-local rank 选择列表中的相应条目，保留列表给定的设备 ID/UUID。它使用 OpenMPI、Intel MPI、Slurm 或 PMI 的本地 rank 环境变量，不把全局 rank 当成本机 GPU 编号。

当本机 rank 数超过共享列表长度时，启动器会拒绝运行，以免无意中把多个 rank 放到同一卡。

### 调度器已经逐 rank 指定 GPU

若调度器让每个进程的 `CUDA_VISIBLE_DEVICES` 已经只含一张不同的 GPU：

```bash
export HPX_GPU_BINDING=rank-local
# 在已分配的作业内，使用集群支持的逐任务 GPU 绑定方式启动 run_rank.sh。
```

`rank-local` 模式要求每个 rank 仅有一个可见条目，并直接保留它。调用者必须确认不同 rank 实际获得不同 GPU。每个进程中的 `cuda:0` 只是本进程的可见编号，不表示全机都在使用物理 GPU0。

启动日志中的 `[HPX_RANK]` 给出 local rank、可见掩码和绑定模式。把它与调度器的 GPU 分配记录一起检查。

## 2. Slurm 提交示例

下面是作业脚本主体。分区、节点、账户和 GPU 请求格式按集群规定补齐；构建、首次 JIT 和运行都在作业资源内执行。

```bash
#!/bin/bash
#SBATCH --job-name=hpx-md
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=6
#SBATCH --time=04:00:00
#SBATCH --output=hpx-md-%j.log
set -euo pipefail

export HPX_ROOT=/path/to/MACE-ICTC-HPX
export HPX_LMP=/path/to/build-hpx/lmp
source /path/to/hpx-env/bin/activate
export PYTHONPATH="$HPX_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export NVIDIA_TF32_OVERRIDE=0
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
export MFF_CUDA_GRAPH=0
export TORCHINDUCTOR_CUDAGRAPHS=0
export HPX_GPU_BINDING=shared

mkdir -p /runs/hpx-md/"$SLURM_JOB_ID"
cd /runs/hpx-md/"$SLURM_JOB_ID"
# 设置同一运行环境的 CUDA、LibTorch、Python 动态库路径和任务缓存。
mpiexec -np "$SLURM_NTASKS" \
  bash "$HPX_ROOT/examples/lammps/run_rank.sh" "$HPX_LMP" \
  -in /runs/inputs/in.lmp
```

通过 `sbatch` 提交，并使用集群批准的 MPI 启动器。如果集群采用 `srun`，把它放在已获资源的 batch 作业内，并根据集群的每任务 GPU 掩码设置选择 `rank-local`。

多节点时每个节点都要能访问 Python 环境、HPX 源码、模型和所需数据；每个节点的 local rank 从0重新计数。不要把整个多节点世界的卡号拼成单一可见列表。

## 3. 默认 `mpi_mode layer`

```lammps
pair_style mff/torch/kk 6.0 cuda native_periodic mpi_mode layer mpi_staging gpu
pair_coeff * * model.pth O Mg
```

每个 rank 保留 owned 原子和一跳邻域。在消息层之间交换下一层需要的特征，伴随阶段反向交换对应贡献；最终 ghost 力返回所有者。网络深度来自 checkpoint，双层和更深普通模型使用相同的调用形式。

一跳邻域的通信半径仍与模型 cutoff 和候选 skin 有关。层数增加时，不把物理 cutoff 缩短，而通过层间交换获得所需信息。

全局能量仅累加 owned 原子的能量项。ghost 的参与是为了完成局部消息与力依赖，不能把 ghost 节点能量再次当作独立原子能量求和。

## 4. `mpi_mode halo`

```lammps
pair_style mff/torch/kk 6.0 cuda native_periodic mpi_mode halo
```

该模式展开覆盖多层依赖的 halo，并通过 owned 能量求导收集力。模型深度为 K 时，所需 halo 会随 K 增长。它可用于检查分域结果、比较路线或处理特定部署要求；默认仍为 `layer`。

小子域里，展开 halo 可能使 ghost 数远大于 owned 数。因此不能仅按总原子数估算单卡显存，也不能把 `halo` 与 `layer` 的显存直接归因于模型权重大小。

## 5. staging 三种实现

| 值 | 工作 | MPI transport |
|---|---|---|
| `gpu`（默认） | GPU 打包/导入及分组反向更新，走经典 LAMMPS Pair packet 回调 | host-staged MPI |
| `host` | 原 CPU 打包/更新实现 | host-staged MPI |
| `kokkos` | 匹配的 Kokkos device Pair 回调 | 同样支持 host-staged MPI；需构建检测通过 |

`gpu` 表示打包/导入在 GPU 上执行，**不表示 MPI 一定直接接收 CUDA 指针**。默认路线不依赖 CUDA-aware MPI，因此启动器使用 `gpu/aware off`。

上表描述完整 CUDA 特征载体。双层 host 边界分页和选择 CPU 载体的多层 host 调度使用紧凑 CPU 行，此时 `mpi_staging` 继续指定原生回调及其传输格式资格。多层 host 检查点也可另行协商 CUDA 载体，此时使用上表对应的 staging 实现。FP32 位模式、原 FP64 逆向部分和与加法顺序保持一致。

如果 LAMMPS 核心没有被覆盖的 Pair 通信 ABI，`mpi_staging kokkos` 会明确报错；选择默认 `gpu` 或 `host`。缺少可选回调不会让默认原生路线失去多 rank 层间交换。

`gpu/aware off` 的一般用途可查 [LAMMPS 官方 Kokkos 说明](https://docs.lammps.org/Speed_kokkos.html)。本库的实际 packet 语义以这里和当前 C++ 实现为准。

## 6. 前向打包与反向精度

`mpi_forward_pack yes` 在支持的 `layer` + GPU/Kokkos staging 中，把两个 FP32 位模式放进一个64位前向 packet word。奇数宽度只填充最后一个未使用槽。

这不是把两个数相加、量化或转成 BF16。打包载体不做浮点运算，接收时恢复原始 FP32 bit pattern。关闭方式：

```lammps
pair_style mff/torch/kk 6.0 cuda native_periodic mpi_forward_pack no
```

反向默认 `mpi_reverse_pack auto`，其选择如下：

| 值 | 请求与回退 |
|---|---|
| `auto`（默认） | 请求打包；所有 rank 均符合资格时启用，否则统一使用原 flat-double 协议 |
| `yes` | 同样请求打包，保留全部资格检查与统一回退 |
| `no` | 选择原 flat-double 协议 |

省略该 CLI 选项时，`MFF_NATIVE_REVERSE_PACK=0|1` 可覆盖默认请求。显式 `auto`、`yes` 或 `no` 优先于环境变量，因此显式 `auto` 也会覆盖环境中的 `0`。例如，可在自己的输入中把 `mpi_reverse_pack` 绑定为 `index` 变量，再用 `-var` 切换。

打包只适用于原生 `layer` + `gpu` staging、兼容的 CommBrick 通信器及有效的当前通信计划，并检查每包的 MPI int-count 上限。`host` 或 `kokkos` staging 统一使用 flat；若 CommKokkos 构建既未定义 `MFF_KOKKOS_COMM_LEGACY`，也未定义 `MFF_KOKKOS_COMM_CLASSIC`，则统一回退 flat。任一 rank 不具备资格时，所有 rank 使用同一 flat 协议。

没有 FP64 部分和的原始 FP32 源行按位双值打包；FP64 部分和行完整传输 double。接收端保持图像重复、relay、多个来源与跨 packet 的既有加法顺序，以及原 FP64 部分和与最终转换位置。载体不做浮点运算，不引入 BF16 或补偿求和，也不改变模型张量 dtype 和 FP64 能量累加。

新 CLI、默认请求和调度检测需要匹配的原生二进制：重新安装当前 `USER-MFFTORCH` 与 CMake 模块并完整重编译 LAMMPS，单独更新 Python 不足以启用它们。设置 `MFF_DEBUG_BUNDLE=1` 可查看逐 rank 的 `[HPX_REVERSE_WIRE_CONFIG]` 中的 `requested` 字段与 `[HPX_REVERSE_WIRE]` 中的 `active` 字段，分别记录请求和实际启用状态。`MFF_CHECK_NATIVE_REVERSE_PACK=1` 是默认关闭的逐位诊断，会额外执行交换，计时与显存测量时保持关闭。

这类开关只影响适用的通信阶段；单 rank 或不使用逐层交换时，不应期待它产生同样的效果。

## 7. owned 工作区

普通模型默认 `receiver_workspace auto`。在多 rank 层间交换并存在 ghost 时，第一层消息、节点状态和投影路径工作区尽量只保存 owned 行；需要通信的特征与伴随仍带必要的 ghost 行。

```lammps
# 显式要求 ownership 布局。
pair_style mff/torch/kk 6.0 cuda native_periodic receiver_workspace compact

# 对照前一全节点工作区。
pair_style mff/torch/kk 6.0 cuda native_periodic receiver_workspace full
```

该开关针对普通模型；MH-1 和 OMat 保留其自身的分页/工作区方案。它不是在所有模型族上都同义的“capacity 模式”。

普通模型的 `channel_projection auto` 在隐藏角阶 `Lh ≥ 2` 且 `C ≥ 64` 时固定使用严格 FP32 cuBLAS，使分域后局部行数的变化不再触发通道投影实现切换。该规则不要求 C 是 32 的倍数，也不限制为双层模型。用 `channel_projection legacy` 恢复旧投影调度，或用 `cublas/triton` 显式选择实现。

新 C++ 接口默认 `degree_workspace auto`，仅对隐藏 `Lh ≥ 2`、`C ≥ 128` 且 C 是 64 倍数的普通模型启用角阶工作区。`channel_projection legacy` 或 `triton` 使 auto 工作区关闭。显式 `degree_workspace yes/no` 保留原选择，其中实际生效的 yes 不兼容 Triton。Python 专用构造函数默认仍为 False，显式 None 才请求 auto，因此旧二进制省略 false 的行为仍可兼容。参数完整说明和二进制更新要求见 [LAMMPS 专章](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/lammps.md#普通模型的通道投影)。

普通模型 `FrozenInference` 的 MPI 显式伴随默认在最后一次读取入队后释放死临时张量，供反向通信复用分配器缓存。用 `ICTC_HP_RELEASE_ADJOINT_SCRATCH=0` 恢复此前寿命。无 feature exchange 的单卡调用和 recorded 路径保持不变；流同步、数值运算与张量 dtype 也保持不变。

## 8. 迁移与通信计划失效

原子迁移、send lists、ownership 或邻居关系变化后，旧通信索引不能继续使用。接口会核对实际发送列表和所有权并刷新图相关计划。

本库缓存不可变的模型系数和可复用索引；并不把图像、位置或原子归属永久固化。用户应保留正常邻居更新和原子迁移机制。

长 MD 建议同时保存 timestep、原子数、温度、能量、压力、邻居重建记录和二进制 restart。节点/模型加载故障后从已验证的二进制状态续跑，不用重新随机赋速度来冒充原连续轨迹。

## 9. 大体系与索引

模型特征是 FP32，元素地址/字节偏移的宽度是另一回事。冻结内核按缓冲地址范围选择32/64位 element offset；动态 launch packet 也保留超过4GiB的字节偏移。

当前实现不要求 N 是128的倍数，不要求 C 是32的倍数。某个可选优化的 tile 条件与整套框架可接受的通道数是两回事，例如 `degree_workspace` 有更窄的启用条件。

仍需考虑：

- 每个 rank 的实际 owned + ghost、边数、特征宽度和临时工作区。
- GPU 可用显存与分配器碎片。
- CUDA launch 尺寸上限。
- LAMMPS/MPI 单次 packet 的 int count ABI；接口对越界 packet 报错，不能用更宽的数组地址掩盖它。

## 10. 检查每张卡，不只看总显存

一个 rank OOM 可能来自局部密度、ghost 比例或分域几何不均衡，即使其余 GPU 仍有余量。记录每卡/每进程峰值以及对应 rank，而不是把全机显存除以卡数。

初步检查可使用：

```bash
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv
```

设备总 used 可能包含桌面和其他进程。严格报告时按已确认的 LAMMPS PID 用 NVML 采样，并标明峰值涵盖初始化还是仅涵盖稳定运行。`torch.cuda.max_memory_allocated` 只统计 PyTorch allocator，不能替代整个 LAMMPS 进程的 GPU 显存。

`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 是可选的进程级分配器设置，可在所用 PyTorch 支持时减少动态图碎片；它不改变运算精度，也不能解决单个 rank 的真实工作集超过显存。

## 11. 正确计算吞吐与扩展效率

使用完整 LAMMPS loop time，包含积分、邻居、通信和势函数，而非只取网络 kernel 时间。

```text
step time = loop seconds / simulated steps
throughput = global atoms / step time     # atom-steps/s
strong efficiency(p) = t(1) / (p*t(p))   # 固定全局原子数
weak efficiency(p) = t(1) / t(p)         # 固定每rank原子数
```

比较时固定权重、元素/head、cutoff、skin、时间步、物理输出、精度、计时范围和 GPU 型号。若比较各自单卡容量上限，要明确两边的全局原子数不同；该结果不能解释为相同物理负载的时间比。

单4090上的两个 rank 可以检查 MPI 分域和归约正确性，但不能代表两张 GPU 的强/弱扩展效率。真实硬件扩展需要不同 GPU 上的相应 rank 数。

## 12. 推荐的多 rank 排错顺序

先得到单 rank 的参考能量/力，再使用同一权重和同一构型检查多 rank。然后检查每个 rank 的 GPU 掩码、owned/ghost 数、通信模式、能量计数和力回传，最后才增加规模或调整性能参数。

若全局能量近似倍增，优先检查是否重复计入 ghost 能量；若边界原子的力有差别，检查 halo、层间特征及反向回传。不要先通过改变 cutoff 或误差容差来掩盖这些差异。
