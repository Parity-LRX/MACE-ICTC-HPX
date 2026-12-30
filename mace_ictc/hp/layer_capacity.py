# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Owner pages and triangular prefix VJPs for ordinary D>=3 interactions."""
import os
import json
import sys
import weakref

import numpy as np
import torch

from .capacity import _Tile, _split
from .domain_capacity import DomainCapacity, _ProjectionReady
from ..interfaces.ghost_features import FeatureVJP


class _LayerTransport:
    def __init__(self, owner):
        self.owner = weakref.proxy(owner)
        self.forward = self.reverse = 0

    def __call__(self, values, adjoint):
        widths = self.owner.widths
        if adjoint:
            if self.forward != len(widths) or self.reverse >= len(widths):
                raise RuntimeError("Invalid multi-layer reverse exchange sequence")
            width = widths[-1-self.reverse]
            index = len(widths)-1-self.reverse
            self.reverse += 1
        else:
            if self.reverse or self.forward >= len(widths):
                raise RuntimeError("Invalid multi-layer forward exchange sequence")
            width = widths[self.forward]
            index = self.forward
            self.forward += 1
        if values.ndim != 2 or values.size(1) != width:
            raise ValueError("The layer transport received the wrong feature width")
        return self.owner._exchange(index, values, adjoint)

    def complete(self):
        device = "cpu" if self.owner.boundary_exchange is not None else self.owner.device
        for width in self.owner.widths[self.forward:]:
            self(torch.zeros(self.owner.graph.num_atoms, width,
                            device=device, dtype=torch.float32), False)
        for width in tuple(reversed(self.owner.widths))[self.reverse:]:
            self(torch.zeros(self.owner.graph.num_atoms, width,
                            device=device, dtype=torch.float32), True)


class _LayerPage:
    @property
    def capacity_physical_terms(self):
        return self.phase == "energy"

    def __init__(self, owner):
        self.owner = weakref.proxy(owner)
        self.page = self.ids = self.phase = self.target = self.seed = self.field = None

    def capacity_exchange(self, values, adjoint, index):
        owner, page = self.owner, self.page
        if adjoint:
            if self.phase not in ("energy", "prefix_vjp") or (
                    self.phase == "prefix_vjp" and index >= self.target):
                raise RuntimeError("Unexpected page-local projection cotangent")
            field = owner.cotangents[index]
            ids = self.ids if field.is_cuda else page.nodes
            field.index_add_(0, ids, values.to(field.device))
            return torch.zeros_like(values)
        if self.phase == "projection" and index == self.target:
            field = self.field
            ids = self.ids[:page.core] if field.is_cuda else page.nodes[:page.core]
            field.index_copy_(0, ids, values[:page.core].to(field.device))
            raise _ProjectionReady
        if self.phase == "prefix_vjp" and index == self.target:
            ids = self.ids[:page.core] if self.seed.is_cuda else page.nodes[:page.core]
            raise FeatureVJP(values, self.seed.index_select(0, ids).to(values.device))
        if not 0 <= index < len(owner.projected):
            raise RuntimeError("The requested imported projection is not prepared")
        field = owner.projected[index]
        ids = self.ids if field.is_cuda else page.nodes
        return field.index_select(0, ids).to(values.device)

    def __call__(self, values, adjoint):
        raise RuntimeError("Multi-layer pages require an indexed projection boundary")


class LayerCapacity(DomainCapacity):
    """Recompute one-hop owner prefixes; exchange once per interaction boundary.

    Earlier imported projections are independent inputs to each prefix VJP.
    All local skip derivatives survive the cut. Physical readouts contribute
    only in the complete-energy sweep. Host checkpoints are the default for
    D>=3. Negotiated native host checkpoints communicate only halo rows.
    """

    def __init__(self, backend, graph, positions, source, receiver, lattice, *, owned,
                 callback, tile_atoms, max_tile_atoms, distributed=True, state_storage=None,
                 boundary_nodes=None, page_budget=None):
        if backend.kind != "ordinary" or backend.depth < 3:
            raise ValueError("LayerCapacity requires an ordinary model with at least three interactions")
        if not 0 <= owned <= graph.num_atoms:
            raise ValueError("Owned prefix lies outside the rank graph")
        self.backend, self.graph, self.owned = backend, graph, owned
        self.callback, self.depth = callback, backend.depth
        self.distributed = distributed
        self.widths = tuple(backend.exchange_widths)
        if len(self.widths) != self.depth-1:
            raise ValueError("One projected width is required per interaction boundary")
        self.width = max(self.widths)
        self.device = torch.device(backend.device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.tile_atoms, self.max_tile_atoms = tile_atoms, max_tile_atoms
        from .inference_policy import checkpoint_storage

        self.state_storage = checkpoint_storage("prefix", state_storage)
        if page_budget is not None and (distributed or self.state_storage != "host"):
            raise ValueError("Native prefix page budgets require single-rank host state")
        self._local_host_fields = page_budget is not None
        if self.state_storage not in ("device", "host"):
            raise ValueError("HPX_CAPACITY_STATE_STORAGE must be device or host")
        self.boundary_exchange = None
        if boundary_nodes is not None:
            if not self.distributed or self.state_storage != "host":
                raise ValueError("Native layer boundary negotiation requires distributed host checkpoints")
            from .layer_boundary import LayerBoundaryExchange

            self.boundary_exchange = LayerBoundaryExchange(graph.num_atoms, owned, boundary_nodes)
        self.boundary_nodes = (None if self.boundary_exchange is None else
                               self.boundary_exchange.boundary_nodes)
        self.direct = owned <= tile_atoms and graph.num_atoms <= max_tile_atoms
        self.pages = ()
        self._init_page_activation()
        self.stage, self.transport = _LayerPage(self), _LayerTransport(self)
        self.projected, self.cotangents = [], []
        self._direct_topology_active = self._isolated_page = False
        self._last_fallback = None
        backend._capacity_bounded = True
        if self.direct:
            backend.feature_exchange = self.transport
            backend.set_topology(graph._numbers.to(self.device), source.to(self.device),
                                 receiver.to(self.device), lattice.to(self.device), owned)
            self._direct_topology_active = True
            return
        from ..models.capacity_topology import build_tiles

        xyz = positions.detach().cpu().double().numpy()
        pending = [np.arange(owned, dtype=np.int64)] if owned else []
        cores = []
        while pending:
            core = pending.pop()
            if len(core) > tile_atoms:
                left, right = _split(core, xyz)
                pending.extend((right, left))
            else:
                cores.append(core)
        while cores:
            pages, oversized = build_tiles(source, receiver, lattice, cores, graph.num_atoms, 1, max_tile_atoms,
                                            device=self.device)
            if page_budget is not None:
                oversized = set(oversized)
                oversized.update(i for i, page in enumerate(pages)
                                 if i not in oversized and not page_budget.fits(page))
            if not oversized:
                self.pages = tuple(_Tile(*page) for page in pages)
                self._isolated_page = any(not page.source.numel() for page in self.pages)
                break
            bad, refined = set(oversized), []
            for index, core in enumerate(cores):
                if index not in bad:
                    refined.append(core)
                elif len(core) == 1:
                    raise ValueError("One owner's complete one-hop neighborhood exceeds max_tile_atoms")
                else:
                    refined.extend(_split(core, xyz))
            cores = refined
        backend.feature_exchange = self.stage

    def diagnostics(self):
        return dict(execution_profile="capacity", mpi_mode="layer", depth=self.depth,
            schedule="direct" if self.direct else "layer_owner_pages", owned_atoms=self.owned,
            atoms=self.graph.num_atoms, half_bonds=self.graph.num_bonds,
            tiles=1 if self.direct and self.owned else len(self.pages), tile_atoms=self.tile_atoms,
            max_tile_atoms=self.max_tile_atoms, halo_hops=1, feature_widths=self.widths,
            largest_tile_atoms=self.graph.num_atoms if self.direct else max((p.nodes.numel() for p in self.pages), default=0),
            forward_exchanges=self.depth-1 if self.distributed else 0,
            reverse_exchanges=self.depth-1 if self.distributed else 0,
            identity_boundaries=0 if self.distributed else self.depth-1,
            topology_storage="device" if self.direct else "host",
            interlayer_state_storage="device" if self.direct else self.state_storage,
            boundary_exchange_enabled=self.boundary_exchange is not None,
            boundary_state_rows=(0 if self.boundary_exchange is None else
                                 self.boundary_exchange.boundary_nodes.numel()),
            exchange_carrier=("cuda_full_rank_fp32" if self.boundary_exchange is not None
                and self.boundary_exchange.device_carrier else
                "cpu_boundary_fp32" if self.boundary_exchange is not None else "full_rank"),
            prefix_readout_adjoint=False)

    def _exchange(self, index, values, adjoint):
        expected = len(self.widths)-1-self._reverse if adjoint else self._forward
        if index != expected or (adjoint and self._forward != len(self.widths)):
            raise RuntimeError("Layer capacity violated the rank-wide boundary order")
        if adjoint:
            self._reverse += 1
        else:
            if self._reverse:
                raise RuntimeError("A forward boundary followed a reverse boundary")
            self._forward += 1
        result = (self.callback(values, adjoint) if self.boundary_exchange is None else
                  self.boundary_exchange(values, adjoint, self.callback))
        if os.environ.get("MFF_DEBUG_BUNDLE"):
            print("[HPX_LAYER_EXCHANGE] "+json.dumps(dict(
                rank=int(os.environ.get("PMI_RANK", "0")),layer=index+1,
                direction="reverse" if adjoint else "forward",width=values.size(1),
                owned=self.owned,nodes=self.graph.num_atoms,
                transport=("native_cpu_boundary" if self.boundary_exchange is not None
                           and not self.boundary_exchange.device_carrier else
                           "native" if self.distributed else "identity"))),file=sys.stderr,flush=True)
        return result

    def _check_exchanges(self):
        if (self._forward != len(self.widths) or self._reverse != len(self.widths)
                or self.transport.forward != len(self.widths) or self.transport.reverse != len(self.widths)):
            raise RuntimeError("Layer capacity did not complete every rank-wide boundary")

    @torch.no_grad()
    def evaluate(self, positions, cell, numbers, total_energy, atomic_energy, stress):
        self._forward = self._reverse = 0
        self.transport.forward = self.transport.reverse = 0
        if self.direct:
            result = self._evaluate_direct(positions, cell, total_energy, atomic_energy, stress)
            self._check_exchanges()
            return result
        fallback = (self._collective_fallback if hasattr(self, "_collective_fallback")
                    else self._fallback_reason(positions, cell))
        if fallback is not None:
            result = self._evaluate_direct(positions, cell, total_energy, atomic_energy, stress, fallback)
            self._check_exchanges()
            return result
        self._last_fallback = None
        nodes = self.graph.num_atoms
        storage = self.device if self.state_storage == "device" else torch.device("cpu")
        # The native single-rank callback is identity. Keep the whole prefix
        # and its cotangent on the host, uploading just the requested rows.
        host_exchange = self.boundary_exchange is not None or self._local_host_fields
        force = torch.zeros(nodes, 3, device=self.device, dtype=torch.float64)
        atomic = torch.zeros(nodes, device=self.device, dtype=torch.float64)
        virial = torch.zeros(1, 3, 3, device=self.device, dtype=torch.float64) if stress else None
        self.projected, self.cotangents = [], []
        energy = 0.
        try:
            for index, width in enumerate(self.widths):
                field = torch.zeros(nodes, width, device=storage, dtype=torch.float32)
                self.stage.phase, self.stage.target, self.stage.field = "projection", index, field
                for page in self.pages:
                    local = self._activate(page, positions)
                    try:
                        self.backend.evaluate(local, cell, self.backend.graph._numbers, False, False, False)
                    except _ProjectionReady:
                        pass
                    else:
                        raise RuntimeError("The owner prefix did not reach its projection boundary")
                    del local
                exchange_field = field if host_exchange else field.to(self.device)
                imported = self.transport(exchange_field, False)
                self.projected.append(imported.to(storage))
                self.stage.field = None
                del exchange_field, imported, field
            self.cotangents = [torch.zeros(nodes, width, device=storage, dtype=torch.float32) for width in self.widths]
            self.stage.phase, self.stage.target = "energy", None
            for page in self.pages:
                local = self._activate(page, positions)
                e, a, f, s, explicit = self.backend.evaluate(local, cell, self.backend.graph._numbers, True, True, stress)
                if not explicit:
                    raise ValueError("Layer capacity requires the qualified explicit force backend")
                energy += e
                atomic[self.stage.ids[:page.core]] = a[:page.core]
                force.index_add_(0, self.stage.ids, f.double())
                if stress:
                    virial.add_(s)
                del local, a, f, s
            for index in reversed(range(len(self.widths))):
                # This boundary's primal is dead after later prefix VJPs.
                self.projected[index] = None
                exchange_gradient = (self.cotangents[index] if host_exchange else
                                     self.cotangents[index].to(self.device))
                self.cotangents[index] = None
                returned = self.transport(exchange_gradient, True)
                self.stage.seed = returned.to(storage)
                self.stage.phase, self.stage.target = "prefix_vjp", index
                del exchange_gradient, returned
                for page in self.pages:
                    local = self._activate(page, positions)
                    _, _, f, s, explicit = self.backend.evaluate(local, cell, self.backend.graph._numbers, False, False, stress)
                    if not explicit:
                        raise ValueError("Layer capacity requires the qualified explicit prefix VJP")
                    force.index_add_(0, self.stage.ids, f.double())
                    if stress:
                        virial.add_(s)
                    del local, f, s
                self.stage.seed = None
        finally:
            self.projected, self.cotangents = [], []
            self.stage.page = self.stage.ids = self.stage.phase = self.stage.target = self.stage.seed = self.stage.field = None
        self._check_exchanges()
        torch.cuda.current_stream(self.device).synchronize()
        return energy if total_energy else 0., atomic if atomic_energy else None, force.float(), virial, True
