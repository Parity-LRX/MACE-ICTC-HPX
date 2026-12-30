"""One dynamic inference plan for a frozen MH-1 checkpoint and reciprocal graph."""

from types import SimpleNamespace

import torch

from ..frozen_policy import automatic, explicit, factory, getenv, install_nodes, limit_default
from . import _require_autocast_disabled
from .blocked_spline import active_pairs, compact_allowance, pair_policy
from .frozen_node import freeze_products
from .fused_mh1 import FusedMH1
from .packed_node import pack_stages
from .paged import PagedMH1, _pair_ids, _reuse_bank


def _compact_budget(model, graph, half, reuse, lower, intervals, compact, info):
    """Admit an already-budgeted compact table on the current device."""
    from ...hp.native_capacity_budget import cuda_memory_snapshot
    from ...hp.native_foundation_pages import _workspace
    from ..layer_prefix import layer_atoms

    keys = graph["_mh1_pairs"][0]
    resident = compact if _reuse_bank(reuse, model, intervals, lower, False, keys, False) else 0
    widths = tuple(linear.output_width if hasattr(linear, "output_width") else linear.irreps_out.dim
                   for linear in (layer.linear_up for layer in model.native.interactions[1:]))
    # The table itself is the object being admitted. Get only the other
    # live buffers from the native page estimator, including geometry and
    # message workspace, with zero pair columns to avoid double counting.
    work = _workspace(SimpleNamespace(kind="mh1", depth=len(model.convolutions), model=model,
        radial_bank="auto", _capacity_elements=0, exchange_widths=widths))
    if work is None:
        return 512 << 20, 512 << 20
    n = graph["_mh1_species"].numel()
    first, owners = layer_atoms(graph, n) or (n, n)
    reserve = work.estimate(owners, first, n, half.edges.size(1))
    # _PagedMessage retains projected fields for node replay. Its raw path
    # and projected arrays use the *input* extents N, first even when only
    # first, owners receiver rows are consumed. Charge the retained fields
    # and two extra widest fields for degree assembly/concatenation and VJP.
    fields = tuple(4 * rows * sum((2*ell+1)*width for ell, width in layer.output_degrees.items())
                   for rows, layer in zip((n, first), model.convolutions, strict=True))
    projection = sum(fields) + 2*max(fields)
    edge_reserve = work.estimate(first, n, n, half.edges.size(1)) + projection
    memory = cuda_memory_snapshot(keys.device)
    available = compact_allowance(memory, n, reserve, resident=resident)
    edge_available = compact_allowance(memory, n, edge_reserve, resident=resident)
    info.update(compact_working_bytes=reserve, compact_available_bytes=available,
                edge_working_bytes=edge_reserve, edge_available_bytes=edge_available,
                edge_projection_bytes=projection, compact_resident_bytes=resident)
    return available, edge_available


@torch.no_grad()
@factory("mh1")
def make_hpx_mh1(model, graph, half, *, min_bond_A, radial_bank="auto", intervals=192,
                 node_page=None, reuse=None):
    # no_grad does not disable autocast. Check before any frozen products,
    # basis transformations or radial coefficients are materialized.
    _require_autocast_disabled()
    from ...models.fp32_policy import strict_fp32

    strict_fp32()
    page = 32768
    use_full, budget = radial_bank == "full", None
    info = {}
    if radial_bank == "auto" and graph["edge_index"].size(1):
        species = graph["node_attrs"].argmax(dim=1)
        pairs = _pair_ids(species, *graph["edge_index"], len(model.native.atomic_numbers))
        graph = dict(graph, _mh1_species=species, _mh1_pairs=pairs)
        complete_nodes = (automatic() and intervals == 192
            and tuple(layer.projection[-1].out_features for layer in model.convolutions) == (512, 1280)
            and all(layer.hidden_width == 64 for layer in model.convolutions)
            and not any(hasattr(readout, "linear_mid") for readout in model.native.readouts)
            and getenv("HPX_FROZEN_NODE_FUSION", "0") == "1"
            and getenv("HPX_MH1_DEGREE_NODES", "0") == "1"
            and graph.get("_frozen_local", True)
            and graph.get("_capacity_layer_atoms") is None
            and graph.get("owned_nodes", len(graph["positions"])) == len(graph["positions"]))
        elements = len(model.native.atomic_numbers)
        use_full, budget = pair_policy(model.convolutions, pairs[0].numel(),
            graph["edge_index"].size(1), intervals, page,
            allowance=lambda n: _compact_budget(model, graph, half, reuse, min_bond_A, intervals, n, info),
            activity=lambda: active_pairs(graph, len(model.convolutions), pairs[0].numel()),
            diagnostics=info, complete_nodes=complete_nodes,
            pair_groups=lambda: torch.bincount(pairs[0] % elements, minlength=elements).max().item())
    # Owner-only output masks and exchange plans may both need messages
    # for all N nodes. Their message extent alone cannot prove locality.
    local = graph.get("_frozen_local", True)
    if use_full or budget is not None:
        large = graph["positions"].size(0) >= 65536
        # Experimental direct-graph override. Explicit API page sizes and
        # prefix/ghost schedules keep their established precedence.
        override = getenv("HPX_MH1_NODE_PAGE")
        # Blocked banks keep their original small replay page. Their cache
        # allowance does not authorize a larger transient node workspace.
        if automatic() and budget is not None and not explicit("HPX_MH1_NODE_PAGE"):
            override = None
        if (local and override is not None and node_page is None
                and graph.get("_capacity_layer_atoms") is None
                and graph.get("owned_nodes", len(graph["positions"])) == len(graph["positions"])):
            try:
                node_page = int(override)
            except ValueError as exc:
                raise ValueError("HPX_MH1_NODE_PAGE must be a positive integer") from exc
            if node_page < 1:
                raise ValueError("HPX_MH1_NODE_PAGE must be a positive integer")
        default_tile = 1024 if budget is not None else (8192 if large else 2048)
        node_tile = node_page if node_page is not None else default_tile
        fuse_repulsion = large and type(getattr(model.native, "pair_repulsion_fn", None)).__name__ == "ZBLBasis"
        plan = FusedMH1(model, graph, half, chunk=page, intervals=intervals, node_page=node_tile,
                        lower=min_bond_A, fuse_repulsion=fuse_repulsion, reuse=reuse, budget=budget)
    else:
        node_tile = node_page if node_page is not None else 1024
        plan = PagedMH1(model, graph, half, chunk=page, intervals=intervals, node_page=node_tile,
                        full=False, lower=min_bond_A, reuse=reuse)

    plan.radial_storage.update(info)
    freeze_products(plan)
    pack_stages(plan)
    # Check this plan's ownership and layer prefixes on every graph bind.
    # A reused radial bank does not establish eligibility for the new graph.
    # Partial owners and capacity prefixes keep their original operators and
    # memory budget. Complete compact banks may still use bounded node VJPs.
    full_local = (local and graph["edge_index"].size(1) and plan.graph.layer_atoms is None
                  and plan.graph.owned_nodes == len(plan.species))
    if full_local and getenv("HPX_FROZEN_NODE_FUSION", "0") == "1":
        if automatic() and not explicit("HPX_MH1_NODE_CACHE_BYTES") and (use_full or budget is not None):
            from .frozen_budget import extra_allowance

            limit_default("HPX_MH1_NODE_CACHE_BYTES", extra_allowance(plan))
        from .frozen_node_vjp import FrozenNodeVJP
        nodes_ready = install_nodes(plan.node_stages, FrozenNodeVJP)
        if not nodes_ready:
            plan.radial_storage["node_fusion_fallback"] = "unsupported frozen node layout"
        if nodes_ready and (use_full or budget is not None) and getenv("HPX_MH1_DEGREE_NODES", "0") == "1":
            from .frozen_degree import install_degree

            installed = install_degree(plan)
            if not installed and explicit("HPX_MH1_DEGREE_NODES"):
                raise ValueError("Degree-major node fusion requires a qualified two-layer MH-1 plan")
            if installed and getenv("HPX_MH1_BRIDGE", "0") == "1":
                from .frozen_bridge import make_bridge

                plan.bridge_stages = make_bridge(plan)
    return plan
