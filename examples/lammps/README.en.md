# Native HPX LAMMPS Examples

English · [简体中文](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/README.md)

These examples use `mff/torch/kk native_periodic`. See the [interface manual](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/lammps.md) and [installation guide](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/installation.md). MH-1 has a [dedicated chapter](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/mh1.md).

## 1. Environment and paths

Use an allocated GPU environment, install `.[hp,train,conversion]`, and build LAMMPS with `MFF_ENABLE_PERIODIC_HP=ON`.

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

Configure matching Python/LibTorch/CUDA shared-library paths and task-local caches. Use separate output directories for separate runs. The templates use model/data/restart paths without spaces. `${data}` expands under LAMMPS rules; shell paths remain quoted.

## 2. Generate a demonstration model

```bash
python "$HPX_ROOT/examples/lammps/prepare_demo.py" \
  --out-dir "$HPX_RUN_ROOT/models/demo" \
  --channels 65 --lmax 1 --edge-lmax 3 --layers 2
```

Outputs:

| File | Contents |
|---|---|
| `demo-ictc.pth` | Demonstration checkpoint accepted by the native adapter |
| `system.data` | Periodic 64-atom MgO cell, type1=O and type2=Mg |
| `demo-native-state.pt` | Original MACE state dict and reconstruction settings for independent checks |
| `manifest.json` | Channels, angular degrees, depth, cutoff, elements and paths |

The weights are untrained and exercise installation, conversion, forces and execution. Use a validated trained model for material simulations. `demo-native-state.pt` is a state dict rather than a complete deployable model.

Choose a new `--out-dir` for a new generation; existing demo outputs are protected from overwrite.

## 3. Run on one GPU

```bash
cd "$HPX_RUN_ROOT/run"
bash "$HPX_ROOT/examples/lammps/run_rank.sh" "$HPX_LMP" \
  -in "$HPX_ROOT/examples/lammps/in.native" \
  -var data "$HPX_RUN_ROOT/models/demo/system.data" \
  -var model "$HPX_RUN_ROOT/models/demo/demo-ictc.pth" \
  -var elements 'O Mg' -var model_kind ordinary \
  -var steps 20 -var dt 0.0001
```

The input performs `run 0`, short NVE, energy/force/global-pressure output, atomic-energy summation and binary restart. The default 0.1 fs timestep is an interface demonstration setting.

Outputs:

- `forces.initial.dump`: initial positions, velocities, forces and atomic energies.
- `forces.final.dump`: the final short-MD state.
- `restart.bin`: recoverable atom/integrator state.
- `final.data`: static data snapshot.
- Log markers `HPX_INITIAL_ENERGY`, `HPX_FINAL_ENERGY` and initial virial-only pressure.

Summed `c_atom_energy` should match `pe`. Ordinary `pxx` includes kinetic pressure; `c_pvir` is virial-only pressure.

For global stress and pressure-driven cell updates, use `-in "$HPX_ROOT/examples/lammps/in.npt_native"` with the same model/data options. This template runs NPT and prints the six components of both total pressure and potential-only pressure. `-var pressure 0.0` sets the target pressure in bar. Choose temperature, timestep and damping for the actual model and system. The same input supports ordinary, MH-1 and OMat-0 checkpoints and one rank per GPU. It does not request per-atom stress.

## 4. Continue from binary restart

```bash
cd "$HPX_RUN_ROOT/restart"
bash "$HPX_ROOT/examples/lammps/run_rank.sh" "$HPX_LMP" \
  -in "$HPX_ROOT/examples/lammps/in.restart_native" \
  -var restart "$HPX_RUN_ROOT/run/restart.bin" \
  -var model "$HPX_RUN_ROOT/models/demo/demo-ictc.pth" \
  -var elements 'O Mg' -var model_kind ordinary \
  -var steps 10 -var dt 0.0001
```

`forces.restarted.dump` records `run 0` before continued integration. Compare it with the previous `forces.final.dump`, including timestep, velocities and images. The input redeclares pair settings/coefficients; the model is not embedded in the restart.

## 5. Use MH-1 or OMat

The same template accepts your checkpoint and data:

```bash
bash "$HPX_ROOT/examples/lammps/run_rank.sh" "$HPX_LMP" \
  -in "$HPX_ROOT/examples/lammps/in.native" \
  -var data /data/lips.data -var model /models/mh1.model \
  -var elements 'Li P S' -var model_kind mh1 -var head omat_pbe \
  -var cutoff 6.0 -var temperature 800 -var dt 0.001 -var steps 1000
```

For OMat, set `-var model_kind omat` and use its model file. Match cutoff, element mapping and MD parameters to the actual model/system. Evaluate physical accuracy separately.

## 6. Multiple GPUs

```bash
export CUDA_VISIBLE_DEVICES=0,1
export HPX_GPU_BINDING=shared
mpiexec -np 2 bash "$HPX_ROOT/examples/lammps/run_rank.sh" "$HPX_LMP" \
  -in "$HPX_ROOT/examples/lammps/in.native" \
  -var data /data/system.data -var model /models/model.pth -var elements 'O Mg'
```

Use only allocated devices. See [MPI deployment](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/multi_gpu.md) for Slurm and per-task GPU masks.

## 7. Override input parameters

`in.native` exposes `index` variables for `model_kind`, `head`, `radial_lower`, `degree_workspace`, `receiver_workspace`, `mpi_mode`, `mpi_staging`, `mpi_forward_pack`, `steps`, `dt` and `temperature`.
`degree_workspace` defaults to `auto` and requires the updated native binary matching the Python package. Set `-var degree_workspace no` to disable degree workspaces or retain the previous explicit `no` setting with an older executable.

```bash
# Compare the original widened forward packets:
... -var mpi_forward_pack no
# Or change the radial interpolation lower bound:
... -var radial_lower 0.6
```

The ellipses indicate additions to a complete launch command, not standalone shell commands. See the [native option table](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/lammps.md#5-complete-native-option-reference) for applicability.
