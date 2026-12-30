# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Optional ordinary message schedules after capacity admission.

Original direct/page selection and cache budgets remain authoritative. Only a
complete local call can admit extra first-moment storage. Prefix messages use
the existing graph, coefficient bank, path storage and halo cotangents.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import os
import weakref

import torch


@dataclass(frozen=True)
class AutoMessageScope:
    graph_ref: object
    exchange: object
    complete: bool
    first_budget: int = 0

    def matches(self, graph, exchange, stress, recorder=None):
        return (self.graph_ref() is graph and self.exchange is exchange
                and not stress and recorder is None)


def enabled(profile):
    policy = os.environ.get("HPX_AUTO_MESSAGES", "1")
    if policy not in ("0", "1"):
        raise ValueError("HPX_AUTO_MESSAGES must be 0 or 1")
    return profile == "auto" and policy == "1"


def _kind(backend, graph, exchange):
    """Prove full-local or one of the existing owner-page boundaries."""
    from ..interfaces.ghost_features import DomainExchange
    from ..interfaces.layer_prefix import DependencyPrefix
    from .domain_capacity import _PageExchange, _BoundaryPageExchange
    from .layer_capacity import _LayerPage, _LayerTransport

    if (exchange is None and backend.owned_mask is None
            and getattr(graph, "_frozen_local", False)
            and getattr(graph, "_capacity_layer_atoms", None) is None):
        return True
    if isinstance(exchange, DependencyPrefix):
        counts = getattr(graph, "_capacity_layer_atoms", None)
        if (counts is not None and len(counts) == 2
                and 0 < counts[1] <= counts[0] == exchange.owned_nodes <= graph.num_atoms):
            return False
        return None
    raw = exchange.callback if isinstance(exchange, DomainExchange) else exchange
    if isinstance(raw, _LayerTransport):
        owner = raw.owner
        if (raw is owner.transport and owner.direct and getattr(owner, "distributed", True) is False
                and owner.owned == graph.num_atoms and owner._last_fallback is None
                and backend.owned_mask is None):
            return True
    if isinstance(raw, (_PageExchange, _BoundaryPageExchange, _LayerPage)):
        owner = raw.owner
        if (raw is owner.stage and raw.page is not None and not owner.direct
                and owner._last_fallback is None
                and 0 < getattr(exchange, "owned_nodes", 0) <= graph.num_atoms):
            return False
    return None


def _complete_metadata(backend):
    """Inspect all already-qualified ordinary full-model widths, without paging restrictions."""
    try:
        n, depth = backend.native, backend.depth
        if (backend.kind != "ordinary" or depth < 3 or len(n.circuits) != depth
                or len(n.product_maps) != depth or len(n.message_maps) != depth-1
                or len(n.linear_ups) != depth-1 or len(n.specs) != depth-1):
            return None
        maps = (*n.product_maps, *n.message_maps, *n.linear_ups)
        temporary = 0
        for mapping in maps:
            for parts, incoming, outgoing in (
                    (mapping.forward_parts, mapping.input_order, mapping.output_order),
                    (mapping.adjoint_parts, mapping.output_order, mapping.input_order)):
                temporary = max(temporary,
                    (max(p[2]*p[4] for p in parts) if incoming != 2 else 0)
                    + (2*max(p[3]*p[4] for p in parts) if outgoing != 2 else 0))
        skip = max((2*ell+1)*int(w.shape[1]) for group in n.skips for ell, w in enumerate(group))
        return dict(schema="ordinary_multilayer_complete_v1",
            message_widths=tuple(c.input_size for c in n.circuits),
            product_widths=tuple(c.output_size for c in n.circuits),
            state_widths=tuple(m.output_size for m in n.product_maps),
            path_width=max(n._path_width(s) for s in n.specs), map_skip_width=temporary+3*skip,
            compact_receivers=n.receiver_workspace != "full", species=n.species)
    except (AttributeError, IndexError, TypeError, ValueError):
        return None


def _first_budget(backend, graph, exchange):
    """Use surplus over the unchanged complete-graph estimate, never page bytes."""
    native = backend.native
    if not native._c64_first_page or native._first_basis is None or not graph._species:
        return 0
    from .native_capacity_budget import cuda_memory_snapshot

    if backend.depth == 2:
        from .native_ordinary_pages import page_bytes
        from .ordinary_page_cache_budget import ordinary_d2_shapes

        shape = ordinary_d2_shapes(backend,
            release_scratch=exchange is not None and os.environ.get("ICTC_HP_RELEASE_ADJOINT_SCRATCH", "1") == "1")
        if shape is None:
            return 0
        baseline = sum(page_bytes(shape, owners=graph.num_atoms, first=graph.num_atoms,
                                  nodes=graph.num_atoms, edges=graph.num_bonds))
    else:
        from .multilayer_capacity_budget import _direct_peak

        meta = _complete_metadata(backend)
        if meta is None:
            return 0
        baseline = _direct_peak(meta, nodes=graph.num_atoms, owners=graph.num_atoms,
            edges=graph.num_bonds, angular_size=(native.degree+1)**2,
            widths=tuple(backend.exchange_widths), transport=0, private=0,
            release_scratch=False
            )["additional_peak_bytes"]
    cached = native._c64_first
    retained = 0
    if cached is not None and cached.matches(graph, torch.cuda.current_stream(graph.device)):
        if getattr(cached, "retained_bytes", None) is None:
            retained = (sum(w.numel()*w.element_size() for degree in cached.weights for w in degree)
                        + sum(order.numel()*order.element_size() for _, order, _ in cached.pages))
        else:
            retained = cached.retained_bytes
    else:
        native._c64_first = None
    del cached
    memory = cuda_memory_snapshot(graph.device)
    reusable = min(memory.total_bytes, memory.driver_free_bytes
                   + max(0, memory.torch_reserved_bytes-memory.torch_allocated_bytes) + retained)
    native_growth = max(64*graph.num_atoms, 2*graph.num_bonds)
    margin = max(512 << 20, reusable//(10 if backend.depth == 2 else 8))
    output = 0 if backend.depth == 2 else 60*graph.num_atoms
    return max(0, reusable-margin-native_growth-output-baseline)


@contextmanager
def message_scope(backend, graph, exchange, *, stress):
    # The scope and the native evaluation share one reentrant lock. A second
    # caller must not replace a live frame's authorization while waiting for
    # the executor's usual host lock.
    with backend.native._host_lock:
        with _message_scope_unlocked(backend, graph, exchange, stress=stress):
            yield


@contextmanager
def _message_scope_unlocked(backend, graph, exchange, *, stress):
    native = backend.native
    previous = getattr(native, "_auto_message_scope", None)
    native._auto_message_scope = None
    try:
        native._auto_message_diagnostics = {}
        if (not getattr(native, "_auto_messages_enabled", False)
                or not native._c64_capacity_guard or stress or not graph.num_bonds):
            yield
            return
        complete = _kind(backend, graph, exchange)
        if complete is None:
            yield
            return
        scope = AutoMessageScope(weakref.ref(graph), exchange, complete,
                                _first_budget(backend, graph, exchange) if complete else 0)
        native._auto_message_scope = scope
        native._auto_message_diagnostics = dict(complete=complete, first_budget_bytes=scope.first_budget)
        yield
    finally:
        native._auto_message_scope = previous
