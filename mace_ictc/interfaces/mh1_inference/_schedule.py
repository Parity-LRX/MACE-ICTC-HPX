"""One dynamic inference plan for a frozen MH-1 checkpoint and reciprocal graph."""

import torch

from .frozen_node import freeze_products
from .fused_mh1 import FusedMH1
from .packed_node import pack_stages
from .paged import PagedMH1


@torch.no_grad()
def make_hpx_mh1(model, graph, half, *, min_bond_A, radial_bank="auto", intervals=192,
                 node_page=None, reuse=None):
    page = 32768
    # The full table is paid once per live graph. Use a conservative upper
    # bound on its size so graphs rich in species do not force the wide bank.
    types = graph["node_attrs"].argmax(dim=1).unique().numel()
    gates = [conv.projection[-1].out_features for conv in model.convolutions]
    table_values = types**2 * intervals * 6 * sum(width + 1 for width in gates)
    widest_message = graph["edge_index"].size(1) * max(gates)
    use_full = radial_bank == "full" or (
        radial_bank == "auto" and widest_message >= 4 * table_values
    )
    if use_full:
        large = graph["positions"].size(0) >= 65536
        node_tile = node_page if node_page is not None else (8192 if large else 2048)
        fuse_repulsion = large and type(getattr(model.native, "pair_repulsion_fn", None)).__name__ == "ZBLBasis"
        plan = FusedMH1(model, graph, half, chunk=page, intervals=intervals, node_page=node_tile,
                        lower=min_bond_A, fuse_repulsion=fuse_repulsion, reuse=reuse)
    else:
        node_tile = node_page if node_page is not None else 1024
        plan = PagedMH1(model, graph, half, chunk=page, intervals=intervals, node_page=node_tile,
                        full=False, lower=min_bond_A, reuse=reuse)

    freeze_products(plan)
    pack_stages(plan)
    return plan
