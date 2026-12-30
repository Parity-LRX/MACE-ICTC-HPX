# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Non-folded first message for a complete frozen ordinary stress frame.

The caller rotates the harmonics and applies the transpose to their adjoint.
It also owns the final, disposable message cotangent. No full-node field is
allocated here. The spline, sender factors, receiver selectors and sorted
row descriptors all fit in the existing model-owned fallback reservation.
"""
from typing import NamedTuple

import torch
import triton

from .frozen_c64_first import _buffer, _full_receivers, _strict
from .frozen_first_factored import _adjoint, _factors, _message, _selectors, _transform
from .frozen_first_moments import _prefix_product
from .frozen_first_windows import _receiver_tiles, prepare_window


class _Size(NamedTuple):
    cap: int
    blocks: int
    elements: int
    spline: int
    factors: int
    selectors: int
    indices: int
    peak: int


def stress_size(c, degree, intervals, radial_degree, species, receivers, page, budget):
    """Include the model ID vector and the worst possible singleton tails."""
    if min(c, intervals, species, receivers, page, budget) <= 0:
        return None
    d = degree+1
    spline = 4*d*intervals*(radial_degree+1)*c
    factors = 4*d*species*c
    per_element = 4*d*c*c
    available = budget//512*512
    # A singleton needs one order word and one three-word descriptor.
    room = available-spline-factors-8*species
    cap = min(page, receivers, (room-per_element)//32)
    if cap < 1:
        return None
    # A tile has at most one partial 16-row block per species.
    blocks = min(cap, (cap+15*species)//16)
    indices = 8*(species+cap+3*blocks)
    elements = min(species, (available-spline-factors-indices)//per_element)
    if elements < 1:
        return None
    selectors = elements*per_element
    peak = (spline+factors+selectors+indices+511)//512*512
    return _Size(cap, blocks, elements, spline, factors, selectors, indices, peak)


def prepare_stress(model, table, specs, odd, graph, *, page, arena):
    """Require a complete local graph with no page, mask or transport."""
    if (model is None or graph is None or arena is None or graph.device.type != "cuda"
            or not _strict() or not _full_receivers(graph, False) or not graph.num_bonds
            or not 3 < len(graph._species) <= 65535 or not 1 <= model.channels <= 128
            or type(page) is not int or not 1 <= page <= 32768
            or any(p.requires_grad for p in model.parameters())
            or not _buffer(graph._node_type, graph.device, torch.int64, (graph.num_atoms,))
            or not _buffer(graph._source, graph.device, torch.int64, (graph.num_bonds,))
            or not _buffer(graph._receiver, graph.device, torch.int64, (graph.num_bonds,))):
        return None
    size = stress_size(model.channels, model.ictd_fix_edge_lmax, table.intervals, table.degree,
                       len(graph._species), graph.num_atoms, page, arena.nbytes)
    if size is None:
        return None
    window = prepare_window(model, table, specs, odd, graph, graph.num_atoms, page=page,
                            budget=arena.nbytes, arena=arena)
    return None if window is None else _StressFactored(window, table.intervals, size)


class _StressFactored:
    backend = "factored_stress"
    consume_first = True
    folded = False
    retained_bytes = blas_bytes = 0

    def __init__(self, window, intervals, size):
        self._window, self._size = window, size
        self.stream, self.intervals = window.stream, intervals
        self.elements, self.counts, self.species = window.elements, window.counts, window.species
        self.receivers, self.page, self.cap = window.receivers, window.page, size.cap
        self.channels, self.degree, self.hd = window.channels, window.degree, window.hd
        self.radial_width, self.radial_degree = window.radial_width, window.radial_degree
        self.sender_window, self.receiver_window = 1, size.elements
        self.weight_bytes = size.spline+size.factors+size.selectors
        self.order_bytes = self.scratch_bytes = size.indices
        self.planned_bytes, self.budget_bytes = size.peak, window.budget_bytes

    def forward(self, coordinate, interval, y, flat):
        self._apply(coordinate, interval, y, flat, None, None)

    def adjoint(self, coordinate, interval, y, flat, dy, dr, *, consume=False):
        if consume is not True or dy is None or dr is None:
            raise ValueError("The stress transpose requires a donated final cotangent")
        self._apply(coordinate, interval, y, flat, dy, dr)

    @torch.no_grad()
    def _apply(self, coordinate, interval, y, flat, dy, dr):
        if not _strict():
            raise RuntimeError("The factored stress projection requires strict FP32")
        graph, model, table = self._window._check(coordinate, interval, y, flat, dy, dr)
        with self._window._arena.borrow(self.stream) as arena:
            self._run(graph, model, table, arena, coordinate, interval, y, flat, dy, dr)

    def _run(self, graph, model, table, arena, coordinate, interval, y, flat, dy, dr):
        size = self._size
        reverse = dy is not None
        c, d, k, s = self.channels, self.degree+1, self.radial_width, self.species
        rows = self.intervals*(self.radial_degree+1)
        # Put the int64 views first so odd channel widths never misalign them.
        ids, order, desc = arena[:size.indices//4].view(torch.int64).split(
            (s, self.cap, size.blocks*3))
        blocks = desc.view(-1, 3)
        raw = arena[size.indices//4:(size.indices+self.weight_bytes)//4]
        r, a, q = raw.split((size.spline//4, size.factors//4, size.selectors//4))
        spline, factors = r.view(d, rows, c), a.view(d, s, c)
        selectors = q.view(d, size.elements, c, c)
        # The public inference path has already resolved these IDs. Direct
        # callers may have no graph cache; populate the same arena in-place.
        cached = getattr(graph, "_species_cache", None)
        if cached is not None and cached[0] == (model.atomic_numbers, self.stream):
            ids.copy_(cached[1])
        else:
            for i, z in enumerate(self.elements):
                ids[i].fill_(z)
        layer, embedding = model.interactions[0], model.node_embedding.weight
        up = layer.linear_up.adapters["0"]
        normalizer = max(1.e-8, float(layer.avg_num_neighbors))
        for ell, path in enumerate(self._window.paths):
            _prefix_product[(triton.cdiv(rows, 16), triton.cdiv(c, 32))](
                table, layer.fc[-1].weight[path*c:(path+1)*c], spline[ell],
                rows, c, k, True, normalizer)
            _factors[(triton.cdiv(s, 16), triton.cdiv(c, 32))](
                embedding, up.weight, up.bias, layer.tp.weight[path], ids, factors[ell],
                s, len(model.atomic_numbers), embedding.size(0), c)
            if not reverse:
                _message[(self.receivers, triton.cdiv(c, 32))](
                    spline[ell], factors[ell], coordinate, interval, y, graph._pointer,
                    graph._incidences, graph._sender_type, flat, c, self.hd,
                    self.radial_degree, ell, num_warps=4)
        tile = max(16, triton.next_power_of_2(c))
        for start in range(0, s, size.elements):
            stop = min(s, start+size.elements)
            for ell in range(d):
                _selectors[(triton.cdiv(c, 16), triton.cdiv(c, 32), stop-start)](
                    layer.message_selector.weights[str(ell)], layer.message_linear.weights[str(ell)],
                    ids[start:stop], selectors[ell], c)
            # Suppress rows outside this Q window. Nonempty descriptors index
            # only the compact selector slots; node IDs remain absolute.
            counts = tuple(n if start <= z < stop else 0 for z, n in enumerate(self.counts))
            for local, descriptors in _receiver_tiles(graph, range(-start, s-start), counts, order, blocks):
                for ell in range(d):
                    groups = (1, 4, 8, 8)[ell]
                    _transform[(descriptors.size(0)*groups,)](
                        flat, selectors[ell], local, descriptors, c, self.hd, ell, tile,
                        reverse, num_warps=4)
        if reverse:
            _adjoint[(triton.cdiv(graph.num_bonds, 4),)](
                spline, factors, coordinate, interval, y, graph._source, graph._receiver,
                graph._node_type, flat, dy, dr, graph.num_bonds, c, self.hd, s,
                self.intervals, self.radial_degree, self.degree, triton.next_power_of_2(c), num_warps=4)
