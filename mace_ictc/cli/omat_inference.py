# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Evaluate an official OMat checkpoint on a supplied bidirectional graph."""

import argparse
from .._defaults import DEFAULT_RADIAL_LOWER_A
from .inference import add_execution_arguments, evaluate_graph

def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="Trusted native OMat checkpoint")
    parser.add_argument("graph", help="NPZ: positions, numbers, batch, source, receiver, units, cell")
    parser.add_argument("output", help="Output NPZ with energy, interaction_energy and forces")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stress", action=argparse.BooleanOptionalAction, default=False,
                        help="Include symmetric global stress [B,3,3] in eV/Angstrom^3")
    parser.add_argument("--hpx-frozen-mode", choices=("auto", "table", "hidden", "live"), default="auto")
    parser.add_argument("--hpx-radial-cache-bytes", type=int, default=None)
    parser.add_argument("--hpx-bounded-workspace", action=argparse.BooleanOptionalAction, default=True,
                        help="Bound frozen force intermediates; disable to restore the previous schedule")
    parser.add_argument("--hpx-message-page-edges", type=int, default=None)
    parser.add_argument("--hpx-node-page", type=int, default=None,
                        help="Override node replay rows; default uses the eligible complete/page schedule")
    parser.add_argument("--hpx-moment-edge-schedule", choices=("indexed", "scan"), default="indexed")
    parser.add_argument("--hpx-interpolation-intervals", type=int, default=None)
    parser.add_argument("--min-bond-distance", type=float, default=DEFAULT_RADIAL_LOWER_A,
                        help=f"Lower interpolation bound in Angstrom (default {DEFAULT_RADIAL_LOWER_A}); shorter bonds evaluate the original radial network")
    add_execution_arguments(parser)
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    args.model_kind, args.head = "omat", "omat_pbe"
    evaluate_graph(args, omat_options=dict(radial_cache_bytes=args.hpx_radial_cache_bytes,
        bounded_workspace=args.hpx_bounded_workspace, page_edges=args.hpx_message_page_edges,
        node_page=args.hpx_node_page, intervals=args.hpx_interpolation_intervals,
        moment_edge_schedule=args.hpx_moment_edge_schedule))


if __name__ == "__main__":
    main()
