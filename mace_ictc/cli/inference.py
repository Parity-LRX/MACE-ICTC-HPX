# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Dynamic checkpoint inference with automatic full-graph or paged execution."""

import argparse
import json
from pathlib import Path

from .._defaults import DEFAULT_RADIAL_LOWER_A


def add_execution_arguments(parser):
    """Expose per-plan settings; unspecified values respect HPX environment settings."""
    parser.add_argument("--hpx-execution-profile", choices=("auto", "speed", "capacity"),
                        help="Default: auto; speed forces the original full-graph path")
    parser.add_argument("--hpx-capacity-schedule",
                        choices=("auto", "prefix", "layer_rolling", "layer_checkpoint"),
                        help="Default: auto; prefix restores the original multi-layer scheduler")
    parser.add_argument("--hpx-capacity-state-storage", choices=("auto", "host", "device"),
                        help="Default: GPU rolling checkpoints, host prefix checkpoints")
    parser.add_argument("--hpx-capacity-tile-atoms", type=int,
                        help="Maximum owned atoms per page")
    parser.add_argument("--hpx-capacity-max-tile-atoms", type=int,
                        help="Maximum atoms including a page's dependency halo")


def execution_options(args):
    return dict(execution_profile=args.hpx_execution_profile,
                multilayer_schedule=args.hpx_capacity_schedule,
                state_storage=args.hpx_capacity_state_storage,
                tile_atoms=args.hpx_capacity_tile_atoms,
                max_tile_atoms=args.hpx_capacity_max_tile_atoms)


def evaluate_graph(args, *, omat_options=None):
    import numpy as np
    import torch
    from mace_ictc.hp import PeriodicGraph, prepare_inference

    with np.load(args.graph, allow_pickle=False) as source:
        data = dict(source)
    # Keep the full candidate graph on the host until a tile needs it.
    graph = PeriodicGraph.from_directed(data["numbers"], data["batch"], data["source"],
                                        data["receiver"], data["units"], device="cpu")
    positions = torch.as_tensor(data["positions"], device=args.device, dtype=torch.float32)
    cell = torch.as_tensor(data["cell"], device=args.device, dtype=torch.float32)
    if cell.shape == (3, 3):
        cell = cell[None]
    fallback_reason = None
    if args.model_kind == "omat" and graph._min_cells != 1:
        # Preserve the OMat CLI's existing batched full-graph contract.
        from mace_ictc.hp import prepare_omat_inference
        from mace_ictc.hp.inference_policy import execution_profile

        requested = execution_profile(args.hpx_execution_profile)
        if requested == "capacity":
            raise ValueError("Paged inference requires one complete periodic cell")
        device_graph = PeriodicGraph.from_directed(data["numbers"], data["batch"], data["source"],
            data["receiver"], data["units"], device=args.device)
        plan = prepare_omat_inference(args.checkpoint, device_graph,
            mode=args.hpx_frozen_mode, lower=args.min_bond_distance, **(omat_options or {}))
        fallback_reason = "Batched OMat graphs use the original full-graph path"
    else:
        plan = prepare_inference(args.checkpoint, graph, positions, device=args.device,
            model_kind=args.model_kind, head=args.head, lower=args.min_bond_distance,
            radial_mode=getattr(args, "hpx_frozen_mode", "auto"), omat_options=omat_options,
            **execution_options(args))
    result = plan(positions, cell, stress=args.stress)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    diagnostics = plan.diagnostics()
    if fallback_reason:
        diagnostics.update(requested_execution_profile=requested, execution_profile="speed",
                           automatic_schedule_reason=fallback_reason)
    np.savez(output, **{key: value.detach().cpu().numpy() for key, value in result.items()},
             hpx_diagnostics=np.asarray(json.dumps(diagnostics)))


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="Trusted ordinary ICTC, OMat-0 or MH-1 checkpoint")
    parser.add_argument("graph", help="One-cell NPZ: positions, numbers, batch, source, receiver, units, cell")
    parser.add_argument("output", help="Output NPZ: total/interaction/atomic energy, forces and diagnostics")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model-kind", choices=("auto", "ordinary", "omat", "mh1"), default="auto")
    parser.add_argument("--head", default="omat_pbe")
    parser.add_argument("--stress", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--min-bond-distance", type=float, default=DEFAULT_RADIAL_LOWER_A)
    add_execution_arguments(parser)
    return parser


def main(argv=None):
    evaluate_graph(build_arg_parser().parse_args(argv))


if __name__ == "__main__":
    main()
