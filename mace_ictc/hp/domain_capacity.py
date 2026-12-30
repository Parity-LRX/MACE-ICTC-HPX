# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Owner-paged inference with rank-wide forward/reverse feature exchanges.

Page callbacks never enter MPI. Device checkpoints retain the original
rank-wide feature exchange. Negotiated host checkpoints exchange only the native halo's
boundary rows, and recompute interior first-layer states within complete
two-hop pages. Force outputs retain their rank-local owned+ghost domain.
"""

import os
import time
import weakref

import numpy as np
import torch

from .capacity import _Tile, _split


def _trace_construction(phase, **fields):
    if os.environ.get("HPX_CAPACITY_BUILD_TRACE") == "1":
        import json
        import sys

        print("[HPX_DOMAIN_PAGE_BUILD] " + json.dumps(dict(phase=phase, **fields),
              default=str), file=sys.stderr, flush=True)


class _ProjectionReady(Exception):
    """End a recomputed first-layer sweep after its projected rows are stored."""


def _retire_page_cache(owner, reason):
    """Keep optional page storage disabled until the next topology rebuild."""
    owner._page_states.clear()
    owner.first_message_cache = None
    states = getattr(owner, "first_node_cache", None)
    for state in (states or {}).values():
        state.close()
    owner.first_node_cache = None
    owner._first_node_cache_enabled = False
    owner._first_node_cache_limit = 0
    owner._first_message_cache_enabled = False
    owner._cached_guard_complete = False
    owner._page_cache_pending = False
    owner._page_cache_probe_done = True
    owner._page_cache.update(enabled=False, first_message_cache=False,
                             first_message_bytes=0, first_message_pages=0,
                             first_node_bytes=0, first_node_pages=0,
                             limit_bytes=0, reason=reason)


class _RankTransport:
    """Complete an otherwise-unused boundary on geometry-independent ranks."""

    def __init__(self,owner):
        self.owner = weakref.proxy(owner)
        self.forward = self.reverse = 0

    def __call__(self,values,adjoint):
        if adjoint:
            if self.forward != 1 or self.reverse:
                raise RuntimeError("Invalid two-layer reverse exchange sequence")
            self.reverse += 1
        else:
            if self.forward:
                raise RuntimeError("A two-layer rank must exchange projections only once")
            self.forward += 1
        return self.owner.callback(values,adjoint)

    def complete(self):
        if self.forward and self.reverse:
            return
        empty = torch.zeros(self.owner.graph.num_atoms,self.owner.width,
                            device=self.owner.device,dtype=torch.float32)
        if not self.forward:
            self(empty,False)
        if not self.reverse:
            self(empty,True)


class _PageExchange:
    @property
    def capacity_physical_terms(self):
        return self.phase == "last"

    capacity_page_device_output = True

    def __init__(self, owner):
        self.owner = weakref.proxy(owner)
        self.phase = None
        self.page = None
        self.ids = None
        self.field = None

    @property
    def capacity_vjp(self):
        return self.phase == "first_vjp"

    @property
    def capacity_last_only(self):
        return self.owner.defer_first_readout and self.phase == "last"

    def capacity_capture_scalar(self, values):
        if self.owner.defer_first_readout and self.phase == "projection":
            self.owner.scalar_cache.index_copy_(0, self.ids[:self.page.core],
                                                values[:self.page.core, :self.owner.scalar_width])

    def capacity_scalar(self):
        return self.owner.scalar_cache.index_select(0, self.ids[:self.page.core])

    def capacity_store_scalar_adjoint(self, gradient):
        self.owner.scalar_cache.index_copy_(0, self.ids[:self.page.core], gradient)

    def capacity_scalar_gradient(self):
        return self.capacity_scalar() if self.owner.defer_first_readout else None

    def capacity_first_message(self, values=None):
        owner = self.owner
        if values is not None and self.phase == "projection":
            if not getattr(owner, "_first_message_cache_enabled", False):
                return None
            if owner.first_message_cache is None:
                from .domain_page_cache import PageMessageCache

                retained = owner._page_cache["retained_bytes"]
                owner.first_message_cache = PageMessageCache(
                    max(0, owner._page_cache["limit_bytes"]-retained
                        -getattr(owner, "_first_node_cache_limit", 0)))
            bank = owner.first_message_cache
            bank.capture(id(self.page), values, self.page.core)
            owner._page_cache.update(first_message_cache=bool(bank.pages),
                first_message_bytes=bank.used_bytes, first_message_pages=len(bank.pages))
            return None
        bank = getattr(owner, "first_message_cache", None)
        if bank is None:
            return None
        if values is None and self.phase in ("last", "first_vjp"):
            # The native VJP can overwrite its input. Give it an independent
            # gather, never a view into another owner's retained moments.
            return bank.get(id(self.page))
        return None

    def capacity_first_node(self, features=None, energy0=None):
        owner = self.owner
        if features is not None and self.phase == "projection":
            if not getattr(owner, "_first_node_cache_enabled", False):
                return None
            from ..interfaces.omat_deferred_node import PageFirstNodeState

            if owner.first_node_cache is None:
                owner.first_node_cache = {}
            states = owner.first_node_cache
            if id(self.page) in states:
                return None
            required = features.numel()*features.element_size()+energy0.numel()*energy0.element_size()
            used = sum(state.nbytes for state in states.values())
            if required > owner._first_node_cache_limit-used:
                return None
            states[id(self.page)] = PageFirstNodeState().capture(features, energy0)
            owner._page_cache.update(first_node_bytes=used+required, first_node_pages=len(states))
            return None
        states = getattr(owner, "first_node_cache", None)
        if features is None and states is not None and self.phase in ("last", "first_vjp"):
            return states.get(id(self.page))
        return None

    def capacity_live_fallback(self):
        """Retire optional checkpoints before OMat allocates its live path."""
        _retire_page_cache(self.owner, "omat_live_radial")

    def capacity_gradient(self):
        page = self.page
        indices = self.ids[:page.core] if self.field.is_cuda else page.nodes[:page.core]
        return self.field.index_select(0, indices).to(self.owner.device)

    def __call__(self, values, adjoint):
        if self.phase == "projection":
            if adjoint:
                raise RuntimeError("A projection-only sweep cannot run reverse communication")
            self.field.index_copy_(0, self.ids[:self.page.core], values[:self.page.core])
            raise _ProjectionReady
        if self.phase != "last":
            raise RuntimeError("Unexpected page feature-exchange phase")
        if adjoint:
            self.field.index_add_(0, self.ids, values)
            # This pass differentiates physical readouts with the imported
            # projection held fixed. Its first-layer VJP follows the one
            # rank-wide reverse exchange in a separate bounded sweep.
            # OMat's node readout and local residual retain their separate
            # feature gradients. The imported projection is independent in
            # this pass; its owner VJP follows the rank-wide reverse exchange.
            detached_projection = (self.owner.defer_first_readout
                or getattr(self.owner.backend, "kind", None) == "omat")
            return None if detached_projection else torch.zeros_like(values)
        field = self.owner.projected
        indices = self.ids if field.is_cuda else self.page.nodes
        return field.index_select(0, indices).to(values.device)


class _BoundaryPageExchange:
    """Substitute imported ghost projections without retaining interior states.

    The two-hop page computes every locally owned first-layer state needed by
    its final owner readouts. A ghost's first-layer message is incomplete on a
    one-hop MPI graph, so its projected value is replaced by its owner's value.
    The reverse callback returns only local cotangents to that page and stores
    ghost cotangents for the single ordered native reverse exchange.
    """

    capacity_boundary_prefix = True
    capacity_last_only = False

    @property
    def capacity_physical_terms(self):
        return self.phase == "last"

    def __init__(self, owner):
        self.owner = weakref.proxy(owner)
        self.phase = self.page = self.ids = self.field = None

    @property
    def capacity_vjp(self):
        return self.phase == "first_vjp"

    def capacity_capture_scalar(self, values):
        return None

    def capacity_scalar_gradient(self):
        return None

    def capacity_gradient(self):
        slots = self.owner._boundary_slots(self.page.nodes[:self.page.core])
        return self.field.index_select(0, slots).to(self.owner.device)

    def __call__(self, values, adjoint):
        owner, page = self.owner, self.page
        if self.phase == "projection":
            if adjoint:
                raise RuntimeError("A projection-only sweep cannot run reverse communication")
            slots = owner._boundary_slots(page.nodes[:page.core])
            self.field.index_copy_(0, slots, values[:page.core].detach().cpu())
            raise _ProjectionReady
        if self.phase != "last":
            raise RuntimeError("Unexpected boundary-page feature-exchange phase")
        rows, slots = owner._page_boundary_rows(page)
        if not rows.numel():
            return values
        device_rows = rows.to(values.device)
        result = values.clone()
        if adjoint:
            # Page nodes are unique. Each CPU addition therefore has exactly
            # the existing page traversal order, without an intra-page atomic
            # reduction. Native communication retains its FP64 packet order.
            gradient = values.index_select(0, device_rows).detach().cpu()
            self.field.index_add_(0, slots, gradient)
            result.index_fill_(0, device_rows, 0.)
        else:
            offset = getattr(owner, "projected_ghost_offset", 0)
            imported = owner.projected.index_select(0, slots-offset).to(values.device)
            result.index_copy_(0, device_rows, imported)
        return result


class DomainCapacity:
    """Exact two-layer local-energy inference on an owned-prefix MPI graph."""

    def __init__(self, backend, graph, positions, source, receiver, lattice, *, owned,
                 callback, tile_atoms, max_tile_atoms, state_storage=None, boundary_nodes=None,
                 page_cache_native_budget=None):
        construction_started = time.perf_counter()
        from .inference_policy import domain_page_options

        self._page_cache_options = domain_page_options()
        host_index_mode = os.environ.get("HPX_CAPACITY_HOST_INDEX", "auto")
        if host_index_mode not in ("auto", "stream", "csr"):
            raise ValueError("HPX_CAPACITY_HOST_INDEX must be auto, stream or csr")
        if backend.depth != 2 or backend.kind not in ("ordinary","omat","mh1"):
            raise ValueError("Owner-paged layer inference requires a supported two-layer model")
        if not 0 <= owned <= graph.num_atoms:
            raise ValueError("Owned prefix lies outside the rank graph")
        self.backend, self.graph, self.owned = backend, graph, owned
        self.callback = callback
        self.tile_atoms, self.max_tile_atoms = tile_atoms, max_tile_atoms
        self.device = torch.device(positions.device)
        self.width = backend.exchange_widths[0]
        self.scalar_cache = None
        self.first_message_cache = None
        self.first_node_cache = None
        self._first_node_cache_enabled = False
        self._first_node_cache_limit = 0
        self._init_page_activation()
        self._page_cache_native_budget = (None if page_cache_native_budget is None
                                          else dict(page_cache_native_budget))
        self._first_message_cache_enabled = self._cached_guard_complete = False
        from .inference_policy import checkpoint_storage

        self.state_storage = checkpoint_storage("owner_pages", state_storage)
        if self.state_storage not in ("device","host"):
            raise ValueError("HPX_CAPACITY_STATE_STORAGE must be device or host")
        self.boundary_paged = self.state_storage == "host" and boundary_nodes is not None
        self.boundary_nodes = None
        self.boundary_owned_rows = 0
        self.projected_ghost_offset = 0
        self.boundary_pages = ()
        self._boundary_page_rows = {}
        if self.boundary_paged:
            # The outer native interface obtains these IDs collectively,
            # including empty-owner ranks, before constructing any local plan.
            if (not isinstance(boundary_nodes, torch.Tensor)
                    or boundary_nodes.device.type != "cpu"
                    or boundary_nodes.dtype != torch.int64
                    or boundary_nodes.ndim != 1 or not boundary_nodes.is_contiguous()
                    or boundary_nodes.numel() and (int(boundary_nodes[0]) < 0
                        or int(boundary_nodes[-1]) >= graph.num_atoms
                        or bool((boundary_nodes[1:] <= boundary_nodes[:-1]).any()))):
                raise ValueError("Boundary paging requires sorted unique CPU int64 native halo row IDs")
            self.boundary_nodes = boundary_nodes
            self.boundary_owned_rows = int(torch.searchsorted(boundary_nodes,
                torch.tensor(owned, dtype=torch.int64, device="cpu")))
        # Host checkpoints bound persistent device storage. Retain their
        # original replay instead of adding a rank-wide GPU scalar bank.
        self.defer_first_readout = (backend.kind == "ordinary" and
            self.state_storage == "device" and
            backend.native.receiver_workspace != "full" and
            os.environ.get("HPX_MPI_DEFER_FIRST_READOUT", "1") == "1")
        self.scalar_width = backend.native.channels if self.defer_first_readout else 0
        self.direct = (not self.boundary_paged and owned <= tile_atoms
                       and graph.num_atoms <= max_tile_atoms and host_index_mode != "csr")
        self._host_topology_construction = dict(requested_mode=host_index_mode,
            selected_mode="direct" if self.direct else "stream", index_status="not_attempted",
            estimated_additional_bytes=0, index_released=True, construction_seconds=0.)
        self.pages = ()
        self.stage = (_BoundaryPageExchange(self) if self.boundary_paged else _PageExchange(self))
        self.transport = _RankTransport(self)
        self._direct_topology_active = False
        self._isolated_page = False
        self._last_fallback = None
        self.projected = None
        backend._capacity_bounded = True
        if self.direct:
            backend.feature_exchange = self.transport
            backend.set_topology(graph._numbers.to(self.device),source.to(self.device),
                receiver.to(self.device),lattice.to(self.device),owned)
            self._direct_topology_active = True
            self._host_topology_construction["construction_seconds"] = time.perf_counter()-construction_started
            return
        from ..models.capacity_topology import build_tiles

        _trace_construction("partition_begin", owned=owned, nodes=graph.num_atoms,
                            half_edges=source.numel())
        from .domain_partition import partition_domain_cores

        xyz_started = time.perf_counter()
        xyz = positions.detach().cpu().double().numpy()
        xyz_seconds = time.perf_counter()-xyz_started
        split_started = time.perf_counter()
        cores,partition_info = partition_domain_cores(np.arange(owned,dtype=np.int64),xyz,tile_atoms)
        split_seconds = time.perf_counter()-split_started
        partition_seconds = time.perf_counter()-construction_started
        _trace_construction("partition_complete", initial_core_pages=len(cores),
                            elapsed_seconds=partition_seconds, xyz_seconds=xyz_seconds,
                            split_seconds=split_seconds, partition_workers=partition_info["workers"],
                            partition=partition_info)
        from .host_topology_budget import host_topology_index_budget, HostTopologyIndexUnavailable

        cpu_topology = all(value.device.type == "cpu" for value in (source,receiver,lattice))
        required = 0
        if cpu_topology and host_index_mode != "stream":
            from ..models.capacity_incident import incident_index_bytes

            required = incident_index_bytes(graph.num_atoms,source.numel())
        allowance, scratch_guard, topology_info = host_topology_index_budget(
            mode=host_index_mode, cpu_topology=cpu_topology, initial_core_pages=len(cores),
            required_bytes=required)
        self._host_topology_construction = topology_info
        topology_info.update(index_released=True, index_build_seconds=0.,
                             partition_seconds=partition_seconds,
                             xyz_seconds=xyz_seconds, split_seconds=split_seconds,
                             partition_workers=partition_info["workers"], partition=partition_info,
                             csr_build_calls=0, stream_build_calls=0)
        incident_index = None
        index_active = False

        def construct(pending_cores, depth, prefixes=False):
            nonlocal index_active
            # Keep every final core alive until flattening so its identity can
            # name an immutable completed page without copying its tensors.
            leaves, completed = list(pending_cores), {}
            while pending_cores:
                options = dict(layer_prefixes=prefixes)
                if source.device.type == "cpu":
                    options["device"] = self.device
                result = None
                if index_active:
                    topology_info["csr_build_calls"] += 1
                    # Direct dispatch makes forced CSR fail before a hidden
                    # streamed fallback could scan the complete edge graph.
                    result = incident_index.try_build_tiles(source,receiver,lattice,pending_cores,
                        graph.num_atoms,depth,max_tile_atoms,layer_prefixes=prefixes)
                    if result is None:
                        incident_index.close()
                        index_active = False
                        topology_info.update(index_status="released_after_fallback",
                            selected_mode="stream_after_csr",
                            fallback_reason=incident_index.fallback_reason or "temporary_index_unavailable")
                        if host_index_mode == "csr":
                            raise HostTopologyIndexUnavailable(
                                "Requested host-topology CSR index became unavailable: "
                                + topology_info["fallback_reason"])
                if result is None:
                    topology_info["stream_build_calls"] += 1
                    result = build_tiles(source,receiver,lattice,pending_cores,
                        graph.num_atoms,depth,max_tile_atoms,**options)
                pages,oversized = result
                bad = set(oversized)
                replacements, following = {}, []
                for index,core in enumerate(pending_cores):
                    if index not in bad:
                        completed[id(core)] = _Tile(*pages[index])
                    elif len(core) == 1:
                        raise ValueError("One owner's complete message neighborhood exceeds max_tile_atoms")
                    else:
                        children = _split(core,xyz)
                        replacements[id(core)] = children
                        following.extend(children)
                if not oversized:
                    return tuple(completed[id(core)] for core in leaves)
                # Replace only failed leaves, preserving the original
                # left/right traversal and every already-completed page.
                leaves = [child for core in leaves
                          for child in replacements.get(id(core),(core,))]
                pending_cores = following
            return ()

        try:
            if allowance is not None:
                from ..models.capacity_incident import try_build_incident_index

                try:
                    workers = min(8,len(os.sched_getaffinity(0)))
                except (AttributeError,OSError):
                    workers = 1
                factory_info = {}
                index_started = time.perf_counter()
                incident_index = try_build_incident_index(source,receiver,graph.num_atoms,
                    memory_budget_bytes=allowance, diagnostics=factory_info,
                    workers=workers, scratch_guard=scratch_guard)
                topology_info.update(index_build_seconds=time.perf_counter()-index_started,
                                     index_factory=factory_info, workers=workers)
                index_active = (incident_index is not None and not incident_index.closed
                                and factory_info.get("status") == "ready")
                topology_info.update(index_status="ready" if index_active else "unavailable",
                                     selected_mode="csr" if index_active else "stream",
                                     index_released=not index_active)
                if not index_active:
                    topology_info["fallback_reason"] = factory_info.get("reason","temporary_index_unavailable")
                _trace_construction("index_complete", **topology_info)
            if host_index_mode == "csr" and not index_active:
                raise HostTopologyIndexUnavailable("Requested host-topology CSR index is not ready: "
                    + topology_info.get("fallback_reason",topology_info["reason"]))
            self.pages = construct(cores, 2 if self.boundary_paged else 1, self.boundary_paged)
            _trace_construction("main_pages_complete", pages=len(self.pages),
                                elapsed_seconds=time.perf_counter()-construction_started)
            self._isolated_page = any(not page.source.numel() for page in self.pages)
            if self.boundary_paged:
                boundary_owned = boundary_nodes[boundary_nodes < owned].numpy()
                boundary_started = time.perf_counter()
                boundary_cores,boundary_partition = partition_domain_cores(boundary_owned,xyz,tile_atoms)
                topology_info.update(boundary_split_seconds=time.perf_counter()-boundary_started,
                                     boundary_partition=boundary_partition)
                self.boundary_pages = construct(boundary_cores, 1)
                self._isolated_page |= any(not page.source.numel() for page in self.boundary_pages)
        finally:
            if incident_index is not None:
                incident_index.close()
            topology_info.update(index_released=incident_index is None or incident_index.closed,
                construction_seconds=time.perf_counter()-construction_started)
            _trace_construction("construction_complete", **topology_info)
        backend.feature_exchange = self.stage
        self._prepare_page_cache()

    def _prepare_page_cache(self, *, plan_ready=False, defer_unprepared=False):
        """Admit retained topology only beside a qualified dynamic working set."""
        from .domain_page_cache import live_projection_credit, topology_cache_budget
        from .native_capacity_budget import cuda_memory_snapshot

        backend, graph = self.backend, self.graph
        requested = self._page_cache_options["topology_cache"]
        first_mode = self._page_cache_options["first_message_cache"]
        self._page_cache = dict(enabled=False, reason="disabled", requested=requested,
                               retained_bytes=0, limit_bytes=0, first_message_cache=False,
                               first_message_bytes=0)
        self._first_message_cache_enabled = self._cached_guard_complete = False
        self._first_node_cache_enabled = False
        self._first_node_cache_limit = 0
        self._page_cache_pending = False
        if requested == first_mode == "0":
            return
        if self.state_storage != "device" or backend.kind not in ("ordinary", "omat"):
            self._page_cache["reason"] = "streaming_state_or_model"
            return
        native_budget = self._page_cache_native_budget
        if native_budget is None or any(key not in native_budget for key in
                ("native_packet_rows", "native_send_rows", "native_device_private_peak_increment_bytes")):
            self._page_cache["reason"] = "unknown_native_transport_budget"
            return
        if backend.kind == "omat" and not plan_ready:
            # The first graph-specific table plan and its coefficient bank
            # must exist before taking their memory snapshot and dimensions.
            self._page_cache_pending = True
            self._page_cache["reason"] = "awaiting_omat_page_metadata"
            return
        working_options = dict(page_nodes=tuple(p.nodes.numel() for p in self.pages),
            page_owners=tuple(p.core for p in self.pages),
            page_edges=tuple(p.source.numel() for p in self.pages),
            rank_nodes=graph.num_atoms, rank_owned=self.owned,
            packet_rows=native_budget["native_packet_rows"], send_rows=native_budget["native_send_rows"],
            native_device_private_bytes=native_budget["native_device_private_peak_increment_bytes"],
            first_message_cache=False, stress=True)
        if backend.kind == "ordinary":
            from .ordinary_page_cache_budget import ordinary_page_cache_metadata, ordinary_page_cache_working

            metadata = ordinary_page_cache_metadata(backend, defer_first_readout=self.defer_first_readout)
            working = ordinary_page_cache_working(metadata, **working_options)
            channels = backend.native.channels
            angular_size = (backend.native.degree+1)**2
            species = backend.native.species
        else:
            from .omat_page_cache_budget import omat_page_cache_metadata, omat_page_cache_working

            metadata = omat_page_cache_metadata(backend, plan=backend.plan)
            working = omat_page_cache_working(metadata, **working_options)
            channels = backend.model.core.channels
            degree = max(group["l2"] for group in backend.model.core.interactions[0].tp._groups)
            angular_size = (degree+1)**2
            species = backend.model.atomic_numbers.numel()
        if working is None:
            self._page_cache["reason"] = "unqualified_page_workspace"
            self._page_cache_pending = backend.kind == "omat" and defer_unprepared
            return
        memory = cuda_memory_snapshot(self.device)
        credit = live_projection_credit(model_kind=backend.kind, storage=self.state_storage,
            phase=self.stage.phase, field=self.stage.field, nodes=graph.num_atoms, width=self.width,
            device=self.device, rank_field_bytes=working.get("rank_field_bytes"))
        reusable = min(memory.total_bytes, memory.driver_free_bytes
            + max(0, memory.torch_reserved_bytes-memory.torch_allocated_bytes)+credit)
        self._page_cache = topology_cache_budget(
            page_nodes=working_options["page_nodes"], page_edges=working_options["page_edges"], nodes=graph.num_atoms,
            feature_width=self.width, channels=channels, angular_size=angular_size,
            model_species=species, model_kind=backend.kind,
            total_bytes=memory.total_bytes, reusable_bytes=reusable,
            device_state=self.state_storage == "device", requested=requested,
            page_working_bytes=working["working_peak_bytes"])
        self._page_cache.update(working_schema=working["schema"], working_phase_bytes=working["phase_peak_bytes"],
                                admission_live_field_credit_bytes=credit)
        if backend.kind == "omat" and self._page_cache["limit_bytes"] > 0:
            signatures = {tuple(torch.unique(graph._numbers[p.nodes]).tolist()) for p in self.pages}
            if len(signatures) != 1 or next(iter(signatures)) != backend.plan.graph._species:
                # The existing coefficient reuse is keyed by the current
                # species tuple. Retaining alternating signatures would keep
                # multiple independently fitted banks outside this budget.
                self._page_cache.update(enabled=False, reason="mixed_page_species", limit_bytes=0)
        self._first_message_cache_enabled = bool(first_mode != "0" and self._page_cache["enabled"]
            and self.state_storage == "device"
            and (backend.kind == "ordinary" and self.defer_first_readout or backend.kind == "omat")
            and self._page_cache["limit_bytes"] > 0)
        self._page_cache.update(first_message_cache=self._first_message_cache_enabled,
            first_message_bytes=0)
        if (backend.kind == "omat" and self._page_cache["enabled"]
                and self._page_cache_options.get("first_node_cache", "0") != "0"):
            available = max(0, self._page_cache["limit_bytes"]-self._page_cache["retained_bytes"])
            self._first_node_cache_limit = min(available, self.owned*(4*metadata["first_state_width"]+8))
            self._first_node_cache_enabled = self._first_node_cache_limit > 0
            self._page_cache.update(first_node_bytes=0, first_node_pages=0,
                                   first_node_limit_bytes=self._first_node_cache_limit)
        self._cached_guard_complete = bool(self._page_cache["enabled"] and backend.kind == "ordinary"
            and bool(((graph._source < self.owned) | (graph._receiver < self.owned)).all()))

    def diagnostics(self):
        return dict(execution_profile="capacity",mpi_mode="layer",depth=2,
            schedule="direct" if self.direct else "owner_pages",owned_atoms=self.owned,
            atoms=self.graph.num_atoms,half_bonds=self.graph.num_bonds,
            tiles=1 if self.direct and self.owned else len(self.pages),
            tile_atoms=self.tile_atoms,max_tile_atoms=self.max_tile_atoms,
            largest_tile_atoms=self.graph.num_atoms if self.direct else max((p.nodes.numel() for p in self.pages),default=0),
            halo_hops=1,feature_width=self.width,forward_exchanges=1,reverse_exchanges=1,
            topology_storage="host" if not self.direct else "device",
            interlayer_state_storage=self.state_storage if not self.direct else "device",
            boundary_state_rows=(self.boundary_nodes.numel() if self.boundary_paged else 0),
            boundary_projection_tiles=len(self.boundary_pages),
            interior_state_schedule="page_recompute" if self.boundary_paged else "rank_checkpoint",
            first_readout_schedule="deferred" if self.defer_first_readout and not self.direct else "replayed",
            first_state_cache_width=self.scalar_width if not self.direct else 0,
            immutable_page_cache=dict(self._page_cache, retained_pages=len(self._page_states)),
            host_topology_construction=dict(self._host_topology_construction))

    def _boundary_slots(self, nodes):
        slots = torch.searchsorted(self.boundary_nodes, nodes)
        if (slots.numel() and (int(slots.max()) >= self.boundary_nodes.numel()
                or not torch.equal(self.boundary_nodes[slots], nodes))):
            raise RuntimeError("A required page row is missing from the native boundary plan")
        return slots

    def _page_boundary_rows(self, page):
        key = id(page)
        if key not in self._boundary_page_rows:
            needed = page.nodes[:page.layer_atoms[0]] if page.layer_atoms else page.nodes
            rows = (needed >= self.owned).nonzero().flatten()
            self._boundary_page_rows[key] = rows, self._boundary_slots(page.nodes[rows])
        return self._boundary_page_rows[key]

    def _retain_boundary_projection(self, values):
        """Release already-sent owner primals before allocating cotangents."""
        offset = self.boundary_owned_rows
        # A view would keep the complete owner+ghost storage alive. Clone the
        # ghost suffix so its owner's sent rows really retire at this boundary.
        self.projected = values[offset:].clone() if offset else values
        self.projected_ghost_offset = offset

    def _init_page_activation(self):
        """Start uncached. Only two-layer plans negotiate topology retention."""
        self._page_states = {}
        self._page_cache = dict(enabled=False, reason="not_prepared")
        self._page_cache_pending = False
        self._page_cache_probe_done = False

    def _activate(self,page,positions):
        from .domain_page_cache import PageTopologyState, retire_page_geometry

        if self._page_states:
            retire_page_geometry(self.backend)
        if self.backend.feature_exchange is not self.stage:
            self.backend.feature_exchange = self.stage
            self.backend._capacity_active_tile = None
        self._direct_topology_active = False
        cached = self._page_states.get(id(page))
        ids = page.nodes.to(self.device) if cached is None else cached.ids
        self.stage.page,self.stage.ids = page,ids
        if cached is not None:
            cached.restore(self.backend)
            self.backend._capacity_active_tile = page
        elif getattr(self.backend,"_capacity_active_tile",None) is not page:
            options = dict(capacity_layer_atoms=page.layer_atoms) if page.layer_atoms else {}
            self.backend.set_topology(self.graph._numbers[page.nodes].to(self.device),
                page.source.to(device=self.device,dtype=torch.long),
                page.receiver.to(device=self.device,dtype=torch.long),page.lattice.to(self.device),page.core,**options)
            self.backend._capacity_active_tile = page
            if self._page_cache_pending and not self._page_cache_probe_done:
                self._page_cache_probe_done = True
                self._prepare_page_cache(plan_ready=True, defer_unprepared=True)
            if self._page_cache["enabled"]:
                self._page_states[id(page)] = PageTopologyState.capture(self.backend, ids)
        return positions.index_select(0,ids)

    def _fallback_reason(self,positions,cell):
        if not self.graph.num_bonds or self._isolated_page:
            return "empty_edge_page"
        if self.backend.kind != "ordinary":
            return None
        # The ordinary first-projection VJP is explicit. Detect live short
        # bonds before entering any model collective, then use the existing
        # full-rank exact route with the same F/R order. Scratch for the check
        # is bounded independently of the full edge count.
        from ..models.indexing import wide_offsets
        from ..models.periodic.frozen_inference import _edge_geometry, launch

        table = self.backend.native.table
        flag = torch.zeros((),device=self.device,dtype=torch.int32)
        cached = (getattr(self, "_cached_guard_complete", False)
                  and len(self._page_states) == len(self.pages))
        domains = (((state.graph, positions.index_select(0, state.ids))
                    for state in self._page_states.values()) if cached else ((self.graph, positions),))
        for graph, local in domains:
            for begin in range(0,graph.num_bonds,262144):
                sl = slice(begin,begin+262144)
                source = graph._source[sl].to(self.device, non_blocking=True)
                receiver = graph._receiver[sl].to(self.device, non_blocking=True)
                lattice = graph._lattice[sl].to(self.device, non_blocking=True)
                edges = source.numel()
                vectors = torch.empty(edges,3,device=self.device,dtype=torch.float64)
                radius = torch.empty(edges,device=self.device,dtype=torch.float64)
                unit = torch.empty(edges,3,device=self.device,dtype=torch.float32)
                coordinate = torch.empty(edges,device=self.device,dtype=torch.float32)
                interval = torch.empty(edges,device=self.device,dtype=torch.int32)
                # The identical FP64 geometry/range predicate runs on either
                # all canonical bonds or a verified covering set of pages.
                launch(_edge_geometry,((edges+127)//128,),local,cell,source,receiver,lattice,
                    vectors,radius,unit,coordinate,interval,flag,edges,table.lower,table.cutoff,
                    table.scale,table.intervals,128,WIDE=wide_offsets(local,vectors,lattice),
                    num_warps=4,enable_fp_fusion=False)
        return "short_bond" if flag.item() else None

    def _evaluate_direct(self,positions,cell,total_energy,atomic_energy,stress,reason=None):
        if not self._direct_topology_active:
            self.backend.feature_exchange = self.transport
            self.backend.set_topology(self.graph._numbers.to(self.device),
                self.graph._source.to(self.device),self.graph._receiver.to(self.device),
                self.graph._lattice.to(self.device),self.owned)
            self.backend._capacity_active_tile = None
            self._direct_topology_active = True
        if reason is not None and reason != self._last_fallback:
            import json
            import sys

            print("[HPX_DOMAIN_CAPACITY_FALLBACK] "+json.dumps(dict(reason=reason,
                owned_atoms=self.owned,atoms=self.graph.num_atoms,bounded_neural_workspace=False,
                forward_exchanges=self.backend.depth-1,reverse_exchanges=self.backend.depth-1)),file=sys.stderr,flush=True)
        self._last_fallback = reason
        self.transport.forward = self.transport.reverse = 0
        result = self.backend.evaluate(positions,cell,self.backend.graph._numbers,
                                       total_energy,atomic_energy,stress)
        self.transport.complete()
        return result

    def _evaluate_page(self, local, cell, total_energy, atomic_energy, stress):
        evaluate = self.backend.evaluate
        if (getattr(self, "state_storage", None) == "device"
                and getattr(self.backend, "kind", None) in ("ordinary", "omat")):
            evaluate = getattr(self.backend, "_evaluate_page", evaluate)
        return evaluate(local, cell, self.backend.graph._numbers,
                        total_energy, atomic_energy, stress)

    @torch.no_grad()
    def evaluate(self,positions,cell,numbers,total_energy,atomic_energy,stress):
        if self.direct:
            return self._evaluate_direct(positions,cell,total_energy,atomic_energy,stress)
        fallback = (self._collective_fallback if hasattr(self, "_collective_fallback")
                    else self._fallback_reason(positions,cell))
        if fallback is not None:
            _retire_page_cache(self, "exact_fallback")
            return self._evaluate_direct(positions,cell,total_energy,atomic_energy,stress,fallback)
        if getattr(self, "boundary_paged", False):
            return self._evaluate_boundary(positions,cell,total_energy,atomic_energy,stress)
        self._last_fallback = None
        nodes = self.graph.num_atoms
        force = torch.zeros(nodes,3,device=self.device,dtype=torch.float64)
        atomic = torch.zeros(nodes,device=self.device,dtype=torch.float64)
        virial = torch.zeros(1,3,3,device=self.device,dtype=torch.float64) if stress else None
        energy = 0.
        try:
            if self.defer_first_readout:
                # Only the first node state's scalar block enters physical
                # readouts. Reuse this bank in place for its readout cotangent,
                # then combine it with the returned projection VJP in one sweep.
                self.scalar_cache = torch.empty(self.owned,self.scalar_width,device=self.device,dtype=torch.float32)
            field = torch.zeros(nodes,self.width,device=self.device,dtype=torch.float32)
            self.stage.phase,self.stage.field = "projection",field
            for page in self.pages:
                local = self._activate(page,positions)
                try:
                    self._evaluate_page(local,cell,False,False,False)
                except _ProjectionReady:
                    pass
                else:
                    raise RuntimeError("Owner projection did not reach its layer boundary")
            # The native callback sees its required full owned+ghost row domain.
            imported = self.callback(field,False)
            self.stage.field = None
            del field
            self.projected = imported.cpu() if self.state_storage == "host" else imported
            del imported
            cotangent = torch.zeros(nodes,self.width,device=self.device,dtype=torch.float32)
            self.stage.phase,self.stage.field = "last",cotangent
            for page in self.pages:
                local = self._activate(page,positions)
                e,a,f,s,explicit = self._evaluate_page(local,cell,True,True,stress)
                if not explicit:
                    raise ValueError("Owner-paged capacity requires the qualified explicit force backend")
                energy += e
                atomic[self.stage.ids[:page.core]] = a[:page.core]
                force.index_add_(0,self.stage.ids,f.double())
                if stress:
                    virial.add_(s)
                del a,f,s,local
            self.projected = None
            returned = self.callback(cotangent,True)
            self.stage.field = None
            del cotangent
            gradient = returned.cpu() if self.state_storage == "host" else returned
            del returned
            self.stage.phase,self.stage.field = "first_vjp",gradient
            for page in self.pages:
                local = self._activate(page,positions)
                _,_,f,s,explicit = self._evaluate_page(local,cell,False,False,stress)
                if not explicit:
                    raise ValueError("Owner-paged capacity requires the qualified explicit force backend")
                force.index_add_(0,self.stage.ids,f.double())
                if stress:
                    virial.add_(s)
                del f,s,local
        finally:
            if (getattr(self, "_page_states", None)
                    or getattr(self, "_page_cache_pending", False)):
                from .domain_page_cache import retire_page_geometry

                retire_page_geometry(self.backend)
            self.projected = None
            self.scalar_cache = None
            self.first_message_cache = None
            for state in (getattr(self, "first_node_cache", None) or {}).values():
                state.close()
            self.first_node_cache = None
            self.stage.field,self.stage.page,self.stage.ids,self.stage.phase = None,None,None,None
        # The reverse result is a caller-owned rank field. It must retire
        # before the next-call working-set snapshot counts that field anew.
        del gradient
        # Keep the page traversal's FP64 sum order, then finish every output
        # producer before the independent native/Kokkos stream reads them.
        force_out = force.float()
        if total_energy and torch.is_tensor(energy):
            energy = energy.item()
        torch.cuda.current_stream(self.device).synchronize()
        if getattr(self, "_page_cache_pending", False):
            # Both node stages are now prepared. Admission affects the next
            # evaluation; this call never reads a partially written bank.
            self._prepare_page_cache(plan_ready=True)
        return energy if total_energy else 0.,atomic if atomic_energy else None,force_out,virial,True

    @torch.no_grad()
    def _evaluate_boundary(self, positions, cell, total_energy, atomic_energy, stress):
        """Keep only halo feature rows between otherwise independent GPU pages."""
        self._last_fallback = None
        nodes = self.graph.num_atoms
        force = torch.zeros(nodes,3,device=self.device,dtype=torch.float64)
        atomic = torch.zeros(nodes,device=self.device,dtype=torch.float64)
        virial = torch.zeros(1,3,3,device=self.device,dtype=torch.float64) if stress else None
        energy = 0.
        try:
            field = torch.zeros(self.boundary_nodes.numel(),self.width,device="cpu",dtype=torch.float32)
            self.stage.phase,self.stage.field = "projection",field
            for page in self.boundary_pages:
                local = self._activate(page,positions)
                try:
                    self.backend.evaluate(local,cell,self.backend.graph._numbers,False,False,False)
                except _ProjectionReady:
                    pass
                else:
                    raise RuntimeError("Boundary projection did not reach its layer boundary")
                del local
            imported = self.callback(field,False)
            self.stage.field = None
            self._retain_boundary_projection(imported)
            del imported,field
            # Local-owner cotangents stay in the current GPU page. Only ghost
            # contributions await the single native reverse exchange.
            cotangent = torch.zeros(self.boundary_nodes.numel(),self.width,device="cpu",dtype=torch.float32)
            self.stage.phase,self.stage.field = "last",cotangent
            for page in self.pages:
                local = self._activate(page,positions)
                e,a,f,s,explicit = self.backend.evaluate(local,cell,self.backend.graph._numbers,True,True,stress)
                if not explicit:
                    raise ValueError("Boundary-paged capacity requires the qualified explicit force backend")
                energy += e
                atomic[self.stage.ids[:page.core]] = a[:page.core]
                force.index_add_(0,self.stage.ids,f.double())
                if stress:
                    virial.add_(s)
                del a,f,s,local
            self.projected = None
            gradient = self.callback(cotangent,True)
            self.stage.phase,self.stage.field = "first_vjp",gradient
            del cotangent
            for page in self.boundary_pages:
                local = self._activate(page,positions)
                _,_,f,s,explicit = self.backend.evaluate(local,cell,self.backend.graph._numbers,False,False,stress)
                if not explicit:
                    raise ValueError("Boundary-paged capacity requires the qualified explicit force backend")
                force.index_add_(0,self.stage.ids,f.double())
                if stress:
                    virial.add_(s)
                del f,s,local
        finally:
            self.projected = self.scalar_cache = None
            self.projected_ghost_offset = 0
            self.stage.field,self.stage.page,self.stage.ids,self.stage.phase = None,None,None,None
        torch.cuda.current_stream(self.device).synchronize()
        return energy if total_energy else 0.,atomic if atomic_energy else None,force.float(),virial,True
