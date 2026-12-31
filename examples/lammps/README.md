# HPX 原生 LAMMPS 示例

[English](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/README.en.md) · 简体中文 · [MH-1 专章](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/mh1.md)

这些示例演示 `mff/torch/kk native_periodic`。完整说明见 [LAMMPS 专用接口](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/lammps.md)；编译见[安装章节](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/installation.md)。

## 1. 准备环境和路径

在可用 GPU 的计算环境中执行，先安装本库 `.[hp,train,conversion]`，并完成带 `MFF_ENABLE_PERIODIC_HP=ON` 的 LAMMPS 构建。

```bash
export HPX_ROOT=/path/to/MACE-ICTC-HPX
export HPX_LMP=/path/to/build-hpx/lmp
export HPX_RUN_ROOT=/path/to/my-native-example
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$HPX_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export NVIDIA_TF32_OVERRIDE=0
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
export MFF_CUDA_GRAPH=0
export TORCHINDUCTOR_CUDAGRAPHS=0
export OMP_NUM_THREADS=1
mkdir -p "$HPX_RUN_ROOT"/models "$HPX_RUN_ROOT"/run "$HPX_RUN_ROOT"/restart
```

还需配置当前 Python/LibTorch/CUDA 的动态库和任务缓存路径。不要在输出目录里反复覆盖自己的生产结果。
本模板使用不含空格的模型/data/restart 路径；输入中的 `${data}` 等按 LAMMPS 规则替换，shell 命令里的路径仍加引号。

## 2. 生成接口演示模型

```bash
python "$HPX_ROOT/examples/lammps/prepare_demo.py" \
  --out-dir "$HPX_RUN_ROOT/models/demo" \
  --channels 65 --lmax 1 --edge-lmax 3 --layers 2
```

输出：

| 文件 | 内容 |
|---|---|
| `demo-ictc.pth` | 可由原生接口加载的演示 checkpoint |
| `system.data` | 64原子 MgO 周期单胞，type1=O、type2=Mg |
| `demo-native-state.pt` | 原始演示 MACE 的 state dict 和重建配置，用于独立验证 |
| `manifest.json` | 通道、角阶、层数、cutoff、元素和路径 |

演示权重没有用物理数据训练。它用于检查安装、模型转换、力计算和运行流程；材料性质模拟应替换成已验证的训练模型。`demo-native-state.pt` 是 state dict，不是可直接传给 LAMMPS 的完整模型。

再次生成时选择新的 `--out-dir`，脚本会拒绝覆盖已有的演示输出。

## 3. 单卡完整运行

```bash
cd "$HPX_RUN_ROOT/run"
bash "$HPX_ROOT/examples/lammps/run_rank.sh" "$HPX_LMP" \
  -in "$HPX_ROOT/examples/lammps/in.native" \
  -var data "$HPX_RUN_ROOT/models/demo/system.data" \
  -var model "$HPX_RUN_ROOT/models/demo/demo-ictc.pth" \
  -var elements 'O Mg' -var model_kind ordinary \
  -var steps 20 -var dt 0.0001
```

输入执行 `run 0`、短 NVE、能量/力/全局压力输出、每原子能量求和和二进制 restart。默认步长0.1fs是接口演示设置。

关键输出：

- `forces.initial.dump`：初始位置/速度/力和每原子能。
- `forces.final.dump`：短 MD 末态。
- `restart.bin`：可恢复的原子与积分状态。
- `final.data`：静态 data 快照。
- 日志中的 `HPX_INITIAL_ENERGY`、`HPX_FINAL_ENERGY` 和初态 virial-only pressure。

数据中 `c_atom_energy` 的和应与 `pe` 相符。普通 `pxx` 等包含相应温度的动能项；`c_pvir` 是 virial-only 压力。

全局应力和变胞 NPT 可使用 `-in "$HPX_ROOT/examples/lammps/in.npt_native"`，其余模型、数据参数相同。该模板输出总压力与纯势能压力的六个分量，`-var pressure 0.0` 以 bar 为单位设置目标压力。温度、步长和阻尼按实际模型与体系选择。同一模板支持普通模型、MH-1 和 OMat-0，并可按每 GPU 一个 rank 运行。这里不请求逐原子应力。

## 4. 从二进制继续

```bash
cd "$HPX_RUN_ROOT/restart"
bash "$HPX_ROOT/examples/lammps/run_rank.sh" "$HPX_LMP" \
  -in "$HPX_ROOT/examples/lammps/in.restart_native" \
  -var restart "$HPX_RUN_ROOT/run/restart.bin" \
  -var model "$HPX_RUN_ROOT/models/demo/demo-ictc.pth" \
  -var elements 'O Mg' -var model_kind ordinary \
  -var steps 10 -var dt 0.0001
```

`forces.restarted.dump` 是继续积分前的 `run 0` 状态，可与上一段 `forces.final.dump` 对照。时间步编号、速度和周期镜像应被恢复。输入重新声明 pair style / coefficients；模型不被嵌入二进制 restart。

## 5. 换成 MH-1 或 OMat

同一输入模板可接自己的模型和 data：

```bash
bash "$HPX_ROOT/examples/lammps/run_rank.sh" "$HPX_LMP" \
  -in "$HPX_ROOT/examples/lammps/in.native" \
  -var data /data/lips.data -var model /models/mh1.model \
  -var elements 'Li P S' -var model_kind mh1 -var head omat_pbe \
  -var cutoff 6.0 -var temperature 800 -var dt 0.001 -var steps 1000
```

OMat 使用 `-var model_kind omat` 和相应模型路径。cutoff、元素映射和 MD 参数按实际模型/体系填写；示例不会替你验证模型对目标材料的物理准确性。

## 6. 多卡

```bash
export CUDA_VISIBLE_DEVICES=0,1
export HPX_GPU_BINDING=shared
mpiexec -np 2 bash "$HPX_ROOT/examples/lammps/run_rank.sh" "$HPX_LMP" \
  -in "$HPX_ROOT/examples/lammps/in.native" \
  -var data /data/system.data -var model /models/model.pth -var elements 'O Mg'
```

只使用已分配给当前任务的设备。Slurm 和逐任务 GPU 掩码说明见 [MPI 章节](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/multi_gpu.md)。

## 7. 输入参数覆盖

`in.native` 用 `index` 变量暴露了 `model_kind`、`head`、`radial_lower`、`degree_workspace`、`receiver_workspace`、`mpi_mode`、`mpi_staging`、`mpi_forward_pack`、`steps`、`dt` 和 `temperature` 等控制。
`degree_workspace` 默认 `auto`，需要与当前 Python 包匹配的新原生二进制。可用 `-var degree_workspace no` 关闭角阶工作区，或在使用旧二进制时保留原来的显式 `no` 配置。

```bash
# 例如用原始 widened forward packets 做通信对照：
... -var mpi_forward_pack no
# 或设置插值下界：
... -var radial_lower 0.6
```

这两个省略号是对上一条完整启动命令追加参数的示意，不能作为独立 shell 命令执行。所有原生 pair 选项的适用范围见[参数表](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/lammps.md#5-原生选项完整参考)。
