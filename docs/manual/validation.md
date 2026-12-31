# 验证范围与复现

[English](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/validation.md) · 简体中文

[返回说明书](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/README.md) · [安装](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/installation.md) · [LAMMPS](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/lammps.md)

本章记录本说明书配套示例的功能验证口径。内部 benchmark 脚本、模型权重、性能扫描和原始结果继续单独保存，公开库只包含运行说明与使用示例。

2026-11-23，本轮主验证的20个 LAMMPS 运行/预期报错用例和28项数值/状态检查全部通过；另通过8项 MD、压力与重启能量检查。下面列出配置、检查范围与复现入口。

## 1. 本轮验证环境

| 项目 | 配置 |
|---|---|
| GPU | 单张 NVIDIA GeForce RTX 4090 D，24GiB，SM8.9 |
| 系统 / Python | Linux x86-64 / Python 3.11.15 |
| PyTorch | 2.7.1+cu128 |
| Triton / e3nn | 3.3.1 / 0.5.9 |
| MACE / ASE | 0.3.16 / 3.28.0 |
| 外部 CUDA toolkit | nvcc 12.4.131；PyTorch 自带 CUDA 构建版本为12.8 |
| LAMMPS | 22 Jul 2025 Update 5，Kokkos CUDA、MPI、嵌入式 Python |
| LAMMPS 编译器 | GCC 11.4，Kokkos nvcc_wrapper，SM89 |
| 部署路线 | `mff/torch/kk native_periodic` |
| 算术与执行 | FP32 学习特征、FP64 能量累加、动态执行；关闭 CUDA Graph/TF32/AMP/BF16 补偿 |

所有本轮构建、数据准备、算子、训练示例和 LAMMPS 检查均在4090任务目录内执行。本地 Mac 用于代码、文档和 Git。

## 2. 从干净构建开始

按[安装章节](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/installation.md)使用独立的 LAMMPS 源码副本、build 目录、Python 环境和缓存，检查：

1. 安装器 dry-run 不写入目标源码。
2. `--apply` 保存变更文件的备份并登记 package。
3. 相同源码再次安装为 no-op，不重复登记。
4. CMake 按目标 SM 编译，`lmp -h` 登记两个 pair style。
5. `run 0` 实际进入原生模式，成功加载 Python、checkpoint 和 CUDA 内核。

该 LAMMPS 核心使用 `forward_pair_comm_classic/reverse_pair_comm_classic` 调度字段。默认 `mpi_staging gpu` 和 `host` 使用兼容路线；可选 `kokkos` staging 需要另一组匹配的设备 Pair ABI，未通过检测时明确拒绝。

## 3. Python 与模型准备

公开命令：

```bash
python examples/operators.py --lmax 3 --edges 257
python examples/periodic_model.py --channels 65 --layers 2 --steps 2
python examples/periodic_model.py --channels 128 --layers 3 --steps 2
python examples/periodic_model.py --channels 64 --layers 2 --lmax 2 --steps 1
```

周期示例检查能量 dtype 为 FP64、力损失反传到可训练参数、梯度有限，并在移动原子后替换邻居图再次求力和应力。演示目标是构造的 loss，不能据此报告模型物理精度或训练收敛。

LAMMPS 演示模型由 [prepare_demo.py](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/prepare_demo.py) 创建。使用双层 C65/L1、三层 C128/L1 和双层 C48/L3 检查非32整除通道、多层及不同角阶；配置均为 correlation=3、edge L=3、cutoff=6Å。

`create_model` 的生成式算子支持与冻结原生显式伴随的覆盖是两套检查。周期 Python 示例使用 `native_inference='auto'`；LAMMPS 演示 checkpoint 从普通 MACE 转换并使用其原生适配器。不要把通用工厂模型的成功运行直接解释为某个冻结快路径已被强制启用。

## 4. LAMMPS 检查矩阵

按[可运行示例](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/README.md)分别检查：

| 维度 | 内容 |
|---|---|
| 模型 | 普通双层 C65/L1、三层 C128/L1、双层 C48/L3；MH-1 与 OMat |
| 单 rank | `run 0`、短 NVE、力、全局压力、每原子能量与全局能量 |
| 积分与晶胞 | NVT/NPT 各2步、有限迭代最小化、三斜晶胞短 NVE |
| 动态图 | 移动一个原子、触发邻居重建，使用同一权重重新求值 |
| 多 rank 功能 | 两 MPI rank 分域，层间交换、ghost 力回传和 owned 能量归约 |
| 通信/工作区 | `gpu/host`、forward pack 开/关、compact/full receiver、layer/halo；适用时 degree workspace |
| restart | 读二进制、重声明 pair、`run 0` 对照末态，再继续 NVE |
| 非法输入 | cutoff、插值下界、receiver workspace、缺少 atom map、逐原子 stress、不可用 kokkos staging |

两 MPI rank 的功能验证在**同一张4090上共享设备**，是显式受控检查。公开启动器的正常默认仍要求每 GPU 一个 rank；共享单卡的功能通过不能用于宣称多 GPU 吞吐或扩展效率。多节点也应在实际部署环境另测。

## 5. 同构型数值检查

对初始图和替换后的图，使用完全相同的权重、元素、head、cutoff、坐标、晶胞、E0 和附加物理项，与原始模型的 FP64 求值对照。

- 每个能量/力分量保存绝对误差、参考尺度和预定义门限。
- 对应的 FP32 检查预算使用 `32 * eps_fp32 * max(1, max_abs_reference)`，分别按能量与力分量的实际尺度计算。
- 每原子能量先按 FP64 求和，再核对全局势能；该检查使用 FP64 归约预算。
- 全局压力输出与力/能量输出使用同一套原子状态。与 Python stress 比较时还需转换符号、体积和单位，并去掉动能项。

初始图与替换图共26个状态通过能量/力及每原子能量求和检查。另对普通 C65 的单 rank、两 rank 和三斜晶胞检查 virial-only 压力，使用该 LAMMPS 版本的 `metal` 转换常数，与原模型 FP64 应力的符号和六分量顺序一致。

这个预算是有限样例的验收口径，不是任意图、通道、训练状态或归约长度下的统一误差定理。新的模型部署仍应保存同构型对照；训练还要比较力损失对原始模型参数的梯度。

## 6. 重启核对

`in.native` 的 `forces.final.dump` 与 `in.restart_native` 的 `forces.restarted.dump` 分别记录续跑前后同一个状态。逐项核对：

```text
step, id, type, x/y/z, vx/vy/vz, ix/iy/iz, energy, fx/fy/fz
```

保持原 atom ID、速度、image flags、时间步与模型。二进制 restart 不打包该 pair style 的权重/参数，继续运行仍要提供同一 checkpoint 和元素映射。

## 7. 生产部署前追加的检查

把示例权重换成自己的已训练模型与真实体系后，先做同构型单/多 rank 对照，再检查所需的 NVT/NPT、温度、步长、能量漂移、原子迁移、长时 restart 和每卡峰值显存。实际多 GPU 效率需要独立 GPU 上的1/2/4/8等相应 rank 数与匹配的负载口径。

本轮文档示例不提供最大规模/OOM、长时材料性质或全部 NVIDIA SM 的逐卡性能结论。

## 8. 新增 MH-1 专章验证

[MH-1 专章](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/mh1.md)的8项额外检查全部在同一4090通过：冻结能量/力与 virial、原模型 FP64 对照、训练覆盖、两步力损失反传、参数/优化器恢复、原生 `.model` 重载和微调权重 LAMMPS 运行。恢复参数逐项相同，求值差异按既有 FP32 预算验收。训练目标为接口验证构造，不是材料训练成绩。

## 9. 新增 OMat-0 专章验证

[OMat-0 专章](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/omat0.md)使用官方 OMat-0 medium 完整元素权重，在同一4090的8原子 MgO 周期结构上验证。使用微扰位置和有非零 ZBL 的键长，构造目标完成两步原生 MACE 力损失训练，然后用这份更新后的权重继续检查：

- 标准 ZBL 逐条有向边能量先转 FP64，再归约到接收原子；与逐边独立求值的 FP64 求和一致，力和参数混合导数通过检查。
- 原生参数及 state key 保持不变；正常返回和异常返回后均移除临时 hooks。
- 参数、可训练集合和优化器恢复；完整原生 `.model` 保存/重载；参数逐项一致。
- HPX `auto/table/hidden` 能量/力通过第5节预算，stress 输出有限。
- 默认 `auto` 路线换图、NPZ CLI，以及更新权重的 LAMMPS 单/双 rank 能量/力对照通过；共享 FP64 能量封装的 MH-1 回归通过。

部署阶段10项检查全部通过；另直接执行专章的20步 NVE 输入并成功写出 restart。双 rank 仍共享一张4090，只验证分域与通信正确性。本节记录首次原生 MACE 参考流程；新公开 HPX 训练适配器的验证见第10节。

额外指定 `mode='live'` 的同构型最大力偏差约为 `5–6e-6 eV/Å`，高于本章 `3.81e-6 eV/Å` 检查线，未计为该判据通过；原生 FP32 MACE 对 FP64 参考也超过这条线。记录保留原阈值，不将这项现象据此判为超出一般 FP32 舍入范围，也不据此宣称其满足所有图的误差界。默认 `auto` 在该构型通过原判据。

## 10. 公开 OMat HPX 训练适配器

`OMatTrainHP` 和 `OMatTrainingTopology` 的14项验证在同一4090通过。使用官方 OMat-0 medium 的全部9,063,204个原始参数，覆盖256原子、89元素的周期压力样例，以及小型 MgO 单/双晶胞 batch。

全元素能量、力和全部 canonical 参数梯度沿用此前 OMat 训练资格检查：以原生 FP64 为参考，运行9种原生 FP32 边顺序；每项限值为原生最大绝对误差包络加 `max_abs_reference * 2**-24`。它是有限样例的经验判据，与第5节小型部署示例的32-epsilon预算分别记录。早期配置的未通过标志保留，最终配置不改阈值。

功能检查包含：直接图与已验证 host 拓扑的能量/力对照、双晶胞拓扑组装、两个前向图交替参与力损失、所有原始参数的有限梯度及实际更新、参数与优化器精确恢复、设备/调度变化后的旧计划拒绝、关闭门控缓存和 grouped 元素 GEMM、完整 `.model` 保存重载，以及更新权重的冻结推理和 LAMMPS。联合混合伴随在两层中均实际触发。

周期位移使用 FP64 减法后进入 FP32 特征；所有能量归约包含 ZBL 均为 FP64。训练不使用冻结插值缓存，不启用 CUDA Graph、TF32、AMP 或 BF16 补偿。A100 论文口径复测及其原始性能结果单独保留在私有实验目录，未作为本章功能验证的性能承诺。
