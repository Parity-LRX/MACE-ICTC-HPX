# Validation and Reproduction

English · [简体中文](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/validation.md) · [Manual](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/README.md) · [Installation](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/installation.md) · [LAMMPS](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/lammps.md)

This chapter records functional checks for the manual's examples. Internal benchmark scripts, weights, scans and raw results remain separate; the public library contains documentation and usage examples.

On 2026-11-23, all 20 main LAMMPS execution/expected-error cases and all 28 numerical/state checks passed. Eight additional MD, pressure and restart-energy checks passed. Configuration and reproduction entry points follow.

## 1. Validation environment

| Item | Configuration |
|---|---|
| GPU | One NVIDIA GeForce RTX 4090 D,24 GiB, SM8.9 |
| System / Python | Linux x86-64 / Python 3.11.15 |
| PyTorch | 2.7.1+cu128 |
| Triton / e3nn | 3.3.1 / 0.5.9 |
| MACE / ASE | 0.3.16 / 3.28.0 |
| External CUDA toolkit | nvcc 12.4.131; PyTorch CUDA build version 12.8 |
| LAMMPS | 22 Jul 2025 Update5, Kokkos CUDA, MPI and embedded Python |
| LAMMPS compiler | GCC 11.4, Kokkos nvcc_wrapper, SM89 |
| Deployment | `mff/torch/kk native_periodic` |
| Arithmetic/execution | FP32 learned features, FP64 energy sums, dynamic execution; CUDA Graphs/TF32/AMP/BF16 compensation disabled |

Builds, preparation, operators, training examples and LAMMPS checks ran in the 4090 task directory. The local Mac was used for source, documentation and Git.

## 2. Start with a clean build

Use separate source/build directories, Python environment and caches as in [installation](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/installation.md). Check that:

1. Installer dry-run leaves target sources unchanged.
2. `--apply` backs up changed files and registers the package.
3. Reapplying identical sources is a no-op.
4. CMake targets the GPU SM and `lmp -h` lists both pair styles.
5. `run 0` actually loads native Python, the checkpoint and CUDA kernels.

The tested LAMMPS core uses `forward_pair_comm_classic/reverse_pair_comm_classic`. Default `gpu` and `host` staging use the compatible route. Optional `kokkos` staging needs a different matching device Pair ABI and is rejected when qualification fails.

## 3. Python and model preparation

Public commands:

```bash
python examples/operators.py --lmax 3 --edges 257
python examples/periodic_model.py --channels 65 --layers 2 --steps 2
python examples/periodic_model.py --channels 128 --layers 3 --steps 2
python examples/periodic_model.py --channels 64 --layers 2 --lmax 2 --steps 1
```

Periodic examples check FP64 energy, nonempty finite parameter gradients from a force loss, and force/stress evaluation after moving an atom and replacing the graph. Their constructed losses demonstrate APIs rather than physical accuracy or convergence.

[prepare_demo.py](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/prepare_demo.py) creates the LAMMPS models. Two-layer C65/L1, three-layer C128/L1 and two-layer C48/L3 cover channels not divisible by 32, different depths and angular degrees; all use correlation 3, edge L3 and cutoff 6 Å.

Generated-operator coverage for `create_model` and frozen native-adjoint coverage are separate checks. Periodic Python examples use `native_inference='auto'`. LAMMPS demo checkpoints are converted from ordinary MACE and require their native adapter.

## 4. LAMMPS check matrix

Use the [runnable examples](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/examples/lammps/README.en.md):

| Dimension | Checked |
|---|---|
| Models | Ordinary C65/L1/depth 2, C128/L1/depth 3, C48/L3/depth 2, MH-1 and OMat |
| Single rank | `run 0`, short NVE, forces, global pressure and per-atom/global energy |
| Integration/cells | Two NVT/NPT steps, bounded minimization and short triclinic NVE |
| Dynamic graph | Move an atom, rebuild neighbors and reevaluate the same weights |
| Multiple ranks | Two-rank decomposition, layer exchange, ghost forces and owned-energy sums |
| Communication/workspace | GPU/host, packed/unpacked forward, compact/full receivers, layer/halo and applicable degree workspaces |
| Restart | Read binary, redeclare pair settings, compare `run 0`, continue NVE |
| Invalid input | Cutoff, lower bound, receiver layout, missing atom map, per-atom stress and unavailable Kokkos staging |

The two MPI ranks **shared one 4090** in a controlled functional check. Normal public launch defaults remain one rank per GPU. This test establishes communication/reduction correctness, not multi-GPU throughput or scaling efficiency. Qualify multi-node deployment on its actual hardware.

## 5. Matched-configuration numerical checks

Compare initial and replacement graphs against the original model in FP64, using identical weights, elements, head, cutoff, coordinates, cell, E0 and additional physical terms.

- Retain absolute errors, reference scales and predefined limits for energy and force components.
- The FP32 check budget is `32 * eps_fp32 * max(1, max_abs_reference)`, applied at the relevant energy/force-component scale.
- Sum atomic energies in FP64 and compare with global potential energy under an FP64 reduction budget.
- Pressure comparisons use the same state, consistent signs, volume and units, and exclude kinetic pressure.

All 26 initial/replacement states passed energy/force and atomic-energy-sum checks. Ordinary C65 also passed virial-only pressure checks for one rank, two ranks and a triclinic cell, using the pinned LAMMPS `metal` conversion constant and the original model's FP64 stress.

This is a finite-example acceptance budget, not a universal rounding theorem for arbitrary graphs, channels, training states or reduction lengths. New deployments need matched-state comparisons; training additionally needs force-loss parameter-gradient comparisons.

## 6. Restart checks

`forces.final.dump` from `in.native` and `forces.restarted.dump` from `in.restart_native` record the same state before further integration. Compare:

```text
step, id, type, x/y/z, vx/vy/vz, ix/iy/iz, energy, fx/fy/fz
```

Preserve IDs, velocities, images, timestep and model. Binary restart does not embed this pair style's weights/settings; redeclare the same checkpoint and element mapping.

## 7. Checks for production

After substituting a trained model and real system, compare single/multiple ranks at matching configurations, then check the intended NVT/NPT conditions, timestep, drift, migration, long restart and per-GPU memory. Actual scaling needs distinct GPUs at the corresponding1/2/4/8-rank counts and matched load definitions.

These documentation examples do not establish OOM limits, long-time material properties or measured performance on every NVIDIA SM. See the [MH-1 chapter](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/mh1.md) for its dedicated fine-tuning/recovery workflow.

## 8. Additional MH-1 workflow validation

Eight additional checks for the [MH-1 chapter](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/mh1.md) passed on the same 4090: frozen energy/forces/virial, original FP64 reference, training coverage, two force-loss steps, parameter/optimizer recovery, native `.model` reloading and a LAMMPS run with fine-tuned weights. Recovered parameters match exactly; evaluations use the established FP32 acceptance budget. Training targets were constructed for interface verification rather than material-accuracy reporting.

## 9. Additional OMat-0 workflow validation

The [OMat-0 chapter](https://github.com/Parity-LRX/MACE-ICTC-HPX/blob/main/docs/manual/en/omat0.md) uses complete official OMat-0 medium element banks and an eight-atom periodic MgO structure on the same 4090. Perturbed positions and bonds with nonzero ZBL exercise two native MACE force-loss training steps with constructed targets. The updated weights then undergo these checks:

- Standard ZBL directed-edge energies are promoted before receiver sums, matching an FP64 sum of independently evaluated edges. Force and parameter mixed-derivative checks pass.
- Canonical parameters and state keys remain intact; scoped hooks are removed after both successful and exceptional calls.
- Parameters, trainability and optimizer state recover; complete native `.model` saving/reloading preserves every parameter exactly.
- HPX `auto/table/hidden` energy/forces pass the section 5 budget, with finite stress outputs.
- Default `auto` graph replacement, the NPZ CLI and single/two-rank LAMMPS energy/forces pass with updated weights. The shared FP64 helper also passes its MH-1 regression.

All ten deployment-stage checks pass; the chapter's literal 20-step NVE input also runs and writes a restart. Both ranks still share one 4090, establishing decomposition/communication correctness. This section records the initial native MACE reference workflow; section 10 validates the new public HPX training adapter.

An additional explicit `mode='live'` check has a maximum force deviation of about `5–6e-6 eV/Å`, above the `3.81e-6 eV/Å` check line for this state, and is not counted as passing that criterion. Native FP32 MACE also exceeds this line against the FP64 reference. The original threshold and observation are retained; this alone neither establishes an error beyond general FP32 rounding nor a bound for all graphs. Default `auto` passes the original criterion on this state.

## 10. Public OMat HPX training adapter

All fourteen checks for `OMatTrainHP` and `OMatTrainingTopology` pass on the same 4090. The complete official OMat-0 medium model retains all 9,063,204 canonical parameters. Coverage includes a 256-atom, 89-element periodic stress fixture and small single/two-cell MgO batches.

All-element energy, forces and every canonical parameter gradient use the preceding OMat training qualification protocol: compare against native FP64 and nine native FP32 edge orders. Each limit is the maximum native absolute-error envelope plus `max_abs_reference * 2**-24`. This finite-example empirical criterion is recorded separately from section 5's 32-epsilon deployment budget. Earlier failed configurations are retained; the final configuration does not change the thresholds.

Functional coverage includes directed-input versus validated host topology, two-cell composition, two forward graphs contributing force losses, finite gradients and actual updates of all canonical parameters, exact parameter/optimizer recovery, stale-plan rejection after device/schedule changes, uncached gates/grouped species GEMMs, complete `.model` saving/reloading, and updated-weight frozen inference/LAMMPS. Both layers actually execute the joint mixed adjoint.

Periodic displacements are subtracted in FP64 before FP32 features; all energy reductions, including ZBL, use FP64. Training does not use frozen interpolation caches, CUDA Graphs, TF32, AMP or BF16 compensation. A100 manuscript-protocol replay and raw performance results remain in private experiment directories rather than being performance promises from these functional examples.
