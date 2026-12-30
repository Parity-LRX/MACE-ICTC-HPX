# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Fine-tune an OMat checkpoint with CPU half-bond preprocessing by default."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Original OMat .model checkpoint")
    parser.add_argument("--data", required=True, help="Extxyz with total energies and force labels")
    parser.add_argument("--output", required=True, help="Training-state checkpoint to write")
    parser.add_argument("--topology-schedule", choices=("preprocessed", "directed"), default="preprocessed")
    parser.add_argument("--energy-key", default="REF_energy")
    parser.add_argument("--forces-key", default="REF_forces")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--force-weight", type=float, default=10.)
    parser.add_argument("--seed", type=int, default=1701)
    args = parser.parse_args()
    if args.batch_size < 1 or args.steps < 1 or args.num_workers < 0 or args.lr <= 0:
        parser.error("Use positive batch size, steps and learning rate, and nonnegative workers")

    import torch
    from ase.io import iread
    from mace.data import AtomicData, config_from_atoms
    from mace.tools import AtomicNumberTable
    from torch.utils.data import DataLoader
    from mace_ictc.hp import OMatTrainHP, OMatTrainingConfig
    from mace_ictc.interfaces.foundation_hp import load_foundation_checkpoint
    from mace_ictc.models.fp32_policy import strict_fp32

    strict_fp32()
    torch.manual_seed(args.seed)
    native = load_foundation_checkpoint(args.checkpoint)
    heads = list(native.heads)
    atomic_numbers = native.atomic_numbers.tolist()
    cutoff = float(native.r_max)
    table = AtomicNumberTable(atomic_numbers)
    baseline = native.atomic_energies_fn.atomic_energies.detach().double().clone()
    scale = native.scale_shift.scale.detach().double().clone()
    shift = native.scale_shift.shift.detach().double().clone()
    config = OMatTrainingConfig(topology_schedule=args.topology_schedule)
    model = OMatTrainHP(native, config=config).cuda().float().train()
    model.native.atomic_energies_fn.atomic_energies = baseline.cuda()
    model.native.scale_shift.scale = scale.cuda()
    model.native.scale_shift.shift = shift.cuda()

    def records():
        for atoms in iread(args.data, index=":"):
            if args.energy_key not in atoms.info or args.forces_key not in atoms.arrays:
                raise ValueError("Each frame must contain the requested total-energy and force labels")
            if not set(atoms.numbers).issubset(set(atomic_numbers)):
                raise ValueError("Dataset species must belong to the complete checkpoint element bank")
            data = AtomicData.from_config(config_from_atoms(atoms, head_name=heads[0]),
                z_table=table, cutoff=cutoff, heads=heads).to_dict()
            data["energy"] = torch.tensor(atoms.info[args.energy_key], dtype=torch.float64)
            data["forces"] = torch.as_tensor(atoms.arrays[args.forces_key], dtype=torch.float32)
            yield data

    dataset = model.prepare_dataset(records())
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed),
                        num_workers=args.num_workers, collate_fn=dataset.collate_fn)
    parameters = [p for p in model.native.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=args.lr, fused=True)
    plan, completed = None, 0
    while completed < args.steps:
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            plan = model.prepare_training_graph(batch) if plan is None else plan.with_graph(batch)
            prediction = plan(training=True, compute_force=True)
            counts = batch["ptr"].diff().to(device="cuda")
            target_e = batch["energy"].to(prediction["energy"]).reshape(-1)
            target_f = batch["forces"].to(prediction["forces"])
            loss_e = ((prediction["energy"] - target_e)/counts).square().mean()
            per_atom_f = (prediction["forces"] - target_f).square().mean(-1)
            graph_ids = batch["batch"].to(device="cuda")
            loss_f = per_atom_f.new_zeros(len(counts)).index_add(0, graph_ids, per_atom_f)
            loss_f = (loss_f/counts).mean()
            loss = loss_e + args.force_weight*loss_f
            plan.backward_loss(loss)
            torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
            completed += 1
            print({"step": completed, "loss_e": float(loss_e.detach()),
                   "loss_f": float(loss_f.detach()), "topology_route": plan.topology_route}, flush=True)
            if completed == args.steps:
                break

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"base_checkpoint": str(Path(args.checkpoint).resolve()),
                "native_state_dict": {key: value.detach().cpu() for key, value in model.native.state_dict().items()},
                "training_config": asdict(config), "optimizer_state_dict": optimizer.state_dict(),
                "optimizer_class": "torch.optim.Adam", "optimizer_kwargs": {"lr": args.lr, "fused": True},
                "head": heads[0],
                "trainable_names": [key for key, value in model.native.named_parameters() if value.requires_grad],
                "step": completed, "atomic_numbers": atomic_numbers,
                "arguments": vars(args)}, output)


if __name__ == "__main__":
    main()
