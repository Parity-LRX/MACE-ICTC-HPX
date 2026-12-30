# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Bound ordinary Kokkos first-message storage and D2 exchange windows."""


def restore_exchange_table(plan, feature_exchange):
    """Keep a bounded legacy table for disabled moments or D2 exchange."""
    native = plan._native_inference
    domain_d2 = feature_exchange is not None and len(plan.model.interactions) == 2
    if native.first_table is not None or (native._c64_first_page != 0 and not domain_d2):
        return
    model, table, specs = plan.model, plan._radial, plan._first_specs
    # Match the complete shape and dtype in _prepared_radial, independent
    # of how many species this rank or the first topology happens to see.
    size = (model.node_embedding.weight.element_size()*len(model.atomic_numbers)**2
            * table.intervals*(table.degree+1)*len(specs)*model.channels)
    if size > 1 << 30:
        return
    import torch
    from .frozen_inference import _prepared_radial

    # Construction only, before an arena can be borrowed, a page can
    # capture this model or a capacity snapshot can charge its residents.
    native._first_arena = None
    native.first_arena_bytes = 0
    with torch.no_grad():
        native.first_table = _prepared_radial(table, model, specs)


def stage_budget(exchange, *, receivers, nodes, edges, state_width, arena_bytes):
    """Return the existing state payload available to the transient window."""
    from ...hp.domain_capacity import _BoundaryPageExchange, _PageExchange, _RankTransport
    from ...interfaces.ghost_features import DomainExchange

    if (type(exchange) is not DomainExchange or type(receivers) is not int
            or not 0 < receivers <= nodes or exchange.owned_nodes != receivers
            or edges <= 0 or type(state_width) is not int or state_width <= 0):
        return 0
    callback = exchange.callback
    if type(callback) is _RankTransport:
        owner = callback.owner
        if not owner.direct or owner.transport is not callback or owner.owned != receivers:
            return 0
    elif type(callback) in (_PageExchange, _BoundaryPageExchange):
        owner = callback.owner
        if (owner.direct or owner.stage is not callback or callback.page is None
                or callback.phase not in ("projection", "last", "first_vjp")
                or callback.capacity_last_only):
            return 0
        page = callback.page
        needed = page.layer_atoms[0] if page.layer_atoms else page.core
        if needed != receivers or callback.capacity_vjp and page.core != receivers:
            return 0
    else:
        return 0
    if owner._last_fallback is not None:
        return 0
    # FWD precedes creation of a (or da on a first-VJP replay). Both are
    # dead on return from _bilayer_adjoint. Do not count the projected
    # field: the deferred VJP may have already released that gather.
    available = 4*receivers*state_width - (4*edges if edges < 16384 else 0)
    return available if available//512*512 > arena_bytes else 0


def prepare_exchange(native, graph, receivers, exchange):
    """Keep the existing non-folded basis for all phases and cache hits."""
    if (len(native.circuits) != 2 or not native._c64_first_page or native.first_table is not None
            or native.first_map.input_size != native.circuits[0].output_size):
        return None
    budget = stage_budget(exchange, receivers=receivers, nodes=graph.num_atoms, edges=graph.num_bonds,
                          state_width=native.first_map.input_size, arena_bytes=native.first_arena_bytes)
    if not budget:
        return None
    from .frozen_first_windows import prepare_window

    model = native._c64_model_ref()
    if model is None:
        return None
    helper = prepare_window(model, native.table, native._c64_first_specs, native._c64_first_odd,
                            graph, receivers, page=native._c64_first_page, budget=budget, arena=None)
    if helper is None or helper.planned_bytes <= native.first_arena_bytes:
        return None
    helper.folded = False
    return helper
