# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Ordinary first moments over bounded sender, receiver and node windows.

Graph-local species numbers index CSR senders. Model indices select the
embedding and receiver selector independently. The receiver selector acts
on the shared channel field after the last sender block, once per node.
All page data live in one allocation, without a species-pair cache.
"""

from contextlib import contextmanager
from math import isfinite
from threading import Lock
from typing import NamedTuple
import weakref

import torch
import triton
import triton.language as tl

from .frozen_c64_first import _buffer, _strict
from .frozen_first_moments import (
    _extension, _prefix_counts, _prefix_gate, _prefix_product, _prefix_project,
)


class _Sizes(NamedTuple):
    senders: int
    cap: int
    base: int
    setup: int
    weights: int
    runtime: int
    peak: int


def window_size(c, inputs, k, degree, species, receivers, page, budget):
    """Account for FP64 preparation and FP32 execution with disjoint lifetimes."""
    available = min(budget, 512 << 20)//512*512
    d = degree+1
    best = None
    for s in range(min(4, species), 0, -1):
        # The projection grid's y dimension is the output width in 32s.
        if s*k > 65535*32 or c > 65535*32:
            continue
        # Keep the channel field and the packed receiver order while walking
        # the sender windows. Even a singleton can require its own descriptor.
        field = 4*d*d*c + 8*4
        weights = 4*d*c*s*k
        setup = weights+8*s*(inputs+c+c*k)
        row = 4*d*d*s*k
        cap = min(page, receivers, (available-weights)//(field+row), (available-setup)//field)
        if cap < 1:
            continue
        base = cap*field
        peak = (base+max(setup, weights+cap*row)+511)//512*512
        best = _Sizes(s, cap, base, setup, weights, cap*row, peak)
        # Give up some sender batching if otherwise every receiver would
        # need a very short projection. A single row still works.
        if cap >= min(page, receivers, 128):
            break
    return best


def fallback_bytes(model, table):
    """Replace the old model-wide table with a smaller resident reservation.

    Zero leaves the original table in place for small vocabularies, or when
    an unusually short table already costs less than one window.
    """
    z, c, degree = len(model.atomic_numbers), model.channels, model.ictd_fix_edge_lmax
    if z <= 3 or degree not in (1, 2, 3):
        return 0
    size = 4*z*z*table.intervals*(table.degree+1)*(degree+1)*c
    minimum = window_size(c, model.node_embedding.weight.size(0), table.first.size(2),
                          degree, 1, 1, 1, 512 << 20)
    if minimum is None or minimum.peak > size:
        return 0
    return min(size//512*512, max(8 << 20, minimum.peak))


class FirstArena:
    """One model-owned fallback buffer, serialized across CUDA streams."""

    def __init__(self, sample, nbytes):
        self.nbytes = nbytes
        self._storage = sample.new_empty(nbytes//4, dtype=torch.float32)
        self._lock = Lock()
        self._stream = torch.cuda.current_stream(sample.device)
        self._ready = torch.cuda.Event()
        self._ready.record(self._stream)

    @contextmanager
    def borrow(self, stream):
        with self._lock:
            if stream != self._stream:
                stream.wait_event(self._ready)
                self._storage.record_stream(stream)
            try:
                yield self._storage
            finally:
                # Protect prior launches even if a later projection fails.
                self._ready.record(stream)
                self._stream = stream


def prepare_window(model, table, specs, odd, graph, receivers, *, page, budget, rows=None, arena=None):
    """Build only a weak, stream-local binding. Allocate the arena on use."""
    c, degree = model.channels, model.ictd_fix_edge_lmax
    d, size = degree+1, len(model.atomic_numbers)
    if (model.training or (arena is None and (not _strict() or any(p.requires_grad for p in model.parameters())))
            or degree not in (1, 2, 3) or c < 1 or type(receivers) is not int
            or not 0 <= receivers <= graph.num_atoms or not receivers and arena is None
            or table.degree not in (3, 5, 7) or table.intervals < 1 or table.first.ndim != 3
            or len(specs) != d or sorted(p for p, _, _ in specs) != list(range(d))
            or any(l != i or q.shape != (2*i+1, 2*i+1) for i, (_, l, q) in enumerate(specs))
            or odd != (0xfe0e if degree == 3 else 0xe) or not graph._species):
        return None
    layer = model.interactions[0]
    up, selector = layer.linear_up.adapters["0"], getattr(layer, "message_selector", None)
    inputs, k = model.node_embedding.weight.size(0), table.first.size(2)
    device = graph.device

    def fp32(t, shape):
        # Native inference also accepts eval-mode models whose parameters
        # have requires_grad set. Its existing frozen version check applies.
        return _buffer(t.detach() if arena is not None else t, device, torch.float32, shape)

    if (layer.training or layer.channels != c or layer.input_lmax != 0 or layer.target_lmax != degree
            or layer.tp.num_paths != d or layer.use_self_connection or model.node_embedding.bias is not None
            or layer.fc[-1].bias is not None or selector is None or selector.bias is not None
            or not isinstance(layer.message_norm, torch.nn.Identity)
            or not isinstance(layer.message_output_scale, torch.nn.Identity)
            or layer.avg_num_neighbors is None or not isfinite(layer.avg_num_neighbors)
            or k < 1 or inputs < 1 or not fp32(table.first, (table.intervals, table.degree+1, k))
            or not fp32(model.node_embedding.weight, (inputs, size)) or not fp32(up.weight, (c, inputs))
            or (up.bias is not None and not fp32(up.bias, (c,)))
            or not fp32(layer.tp.weight, (d, c)) or not fp32(layer.fc[-1].weight, (d*c, k))
            or any(not fp32(layer.message_linear.weights[str(l)], (c, c))
                   or not fp32(selector.weights[str(l)], (size, c, c)) for l in range(d))
            or not _buffer(graph._pointer, device, torch.int64, (graph.num_atoms+1,))
            or not _buffer(graph._incidences, device, torch.int64, (2*graph.num_bonds,))
            or not _buffer(graph._sender_type, device, torch.int32, (2*graph.num_bonds,))):
        return None
    lookup = {z: i for i, z in enumerate(model.atomic_numbers)}
    if (len(lookup) != size or any(z not in lookup for z in graph._species)
            or len(set(graph._species)) != len(graph._species)):
        return None
    elements = tuple(lookup[z] for z in graph._species)
    counts = _prefix_counts(graph, receivers, elements, rows) if receivers else (0,)*len(elements)
    if counts is None:
        return None
    if arena is not None:
        budget = min(budget, arena.nbytes)
    sizes = window_size(c, inputs, k, degree, len(elements), receivers or 1, page, budget)
    if sizes is None:
        return None
    return _Windows(model, table, specs, odd, graph, receivers, elements, counts, page, budget, sizes, arena)


@triton.jit(do_not_specialize=["n", "first", "begin", "element"])
def _pack_receivers(ROWS, ORDER, BLOCKS, n, first, begin, element):
    i = tl.program_id(0).to(tl.int64)*256 + tl.arange(0, 256)
    tl.store(ORDER+first+i, tl.load(ROWS+i, i < n, 0), i < n)
    # Each block contains at most 16 nodes of one receiving element. No
    # padded rows enter the CSR traversal (especially important in reverse).
    j = tl.program_id(0).to(tl.int64)*16 + tl.arange(0, 16)
    desc = BLOCKS+(begin+j)*3
    valid = j*16 < n
    tl.store(desc, first+j*16, valid)
    tl.store(desc+1, first+tl.minimum(n, j*16+16), valid)
    tl.store(desc+2, element, valid)


def _receiver_tiles(graph, elements, counts, order, blocks):
    """Fill a reusable compact order. Each node occurs exactly once."""
    first = begin = 0
    for rows, z, count in zip(graph._species_rows, elements, counts, strict=True):
        start = 0
        while start < count:
            n = min(count-start, order.numel()-first)
            _pack_receivers[(triton.cdiv(n, 256),)](
                rows[start:], order, blocks, n, first, begin, z)
            first += n
            begin += triton.cdiv(n, 16)
            start += n
            if first == order.numel():
                yield order, blocks[:begin]
                first = begin = 0
    if first:
        yield order[:first], blocks[:begin]


@triton.jit
def _select_channels(U, FLAT, W, ORDER, BLOCKS, rows, C: tl.constexpr, HD: tl.constexpr,
                     ELL: tl.constexpr, REVERSE: tl.constexpr, PACKED: tl.constexpr):
    """Apply one model selector or its transpose to an indexed receiver tile."""
    m: tl.constexpr = 2*ELL+1
    pid = tl.program_id(0).to(tl.int64)
    desc = BLOCKS+(pid//m)*3
    first, end, z = tl.load(desc), tl.load(desc+1), tl.load(desc+2)
    i = pid % m*16 + tl.arange(0, 16)
    row, component = first+i//m, i % m
    node = tl.load(ORDER+row, row < end, 0)
    # Grouped moments use contiguous (degree, sorted node, m, c). The sender
    # spline uses (node, harmonic, c); both map to (node, degree, c, m).
    if PACKED:
        u = (ELL*ELL*rows + row*m + component)*C
    else:
        u = (node*HD + ELL*ELL + component)*C
    f = (node*HD + ELL*ELL)*C + component
    j = tl.program_id(1)*64 + tl.arange(0, 64)
    acc = tl.full((16, 64), 0., tl.float32)
    for block in range(tl.cdiv(C, 16)):
        k = block*16 + tl.arange(0, 16)
        valid = (row[:, None] < end) & (k[None, :] < C)
        if REVERSE:
            x = tl.load(FLAT+f[:, None]+k[None, :]*m, valid, 0.)
            offset = k[:, None]*C + j[None, :]
        else:
            x = tl.load(U+u[:, None]+k[None, :], valid, 0.)
            offset = k[:, None] + j[None, :]*C
        weights = tl.load(W+z*C*C+offset, (k[:, None] < C) & (j[None, :] < C), 0.)
        acc = tl.dot(x, weights, acc, input_precision="ieee")
    active = (row[:, None] < end) & (j[None, :] < C)
    if REVERSE:
        tl.store(U+u[:, None]+j[None, :], acc, active)
    else:
        tl.store(FLAT+f[:, None]+j[None, :]*m, acc, active)


def _select(layer, field, flat, order, blocks, degree, c, *, reverse, packed):
    for ell in range(degree+1):
        grid = (blocks.size(0)*(2*ell+1), triton.cdiv(c, 64))
        _select_channels[grid](field, flat, layer.message_selector.weights[str(ell)],
            order, blocks, order.numel(), c, (degree+1)**2, ell, reverse, packed, num_warps=4)


class _Windows:
    retained_bytes = blas_bytes = order_bytes = 0

    def __init__(self, model, table, specs, odd, graph, receivers, elements, counts, page, budget, sizes, arena):
        self._model, self._table, self._graph = weakref.ref(model), weakref.ref(table.first), weakref.ref(graph)
        self.stream = torch.cuda.current_stream(graph.device)
        self.channels, self.degree = model.channels, model.ictd_fix_edge_lmax
        self.hd, self.radial_width = (self.degree+1)**2, table.first.size(2)
        self.paths, self.odd, self.radial_degree = tuple(p for p, _, _ in specs), odd, table.degree
        self.receivers, self.elements, self.counts = receivers, elements, counts
        self.species, self.sender_window = len(elements), sizes.senders
        self.page, self.cap, self.budget_bytes = page, sizes.cap, budget
        self.base_bytes, self.prepare_bytes = sizes.base, sizes.setup
        self.weight_bytes, self.scratch_bytes = sizes.weights, sizes.runtime
        self.planned_bytes = sizes.peak
        self._arena = arena
        self.folded = arena is None
        self.backend = "omat_window" if self.hd == 16 and self.radial_width == 64 else "grouped_window"

    @property
    def graph(self):
        return self._graph()

    def matches(self, graph, stream):
        return graph is not None and self.graph is graph and self.stream == stream

    def forward(self, coordinate, interval, y, flat):
        self._apply(coordinate, interval, y, flat, None, None)

    def adjoint(self, coordinate, interval, y, flat, dy, dr):
        if dy is None or dr is None:
            raise ValueError("First moments require both cotangent buffers")
        self._apply(coordinate, interval, y, flat, dy, dr)

    def _sender_base(self, model, sender, base, scratch):
        layer, s = model.interactions[0], len(sender)
        c, k, inputs = self.channels, self.radial_width, model.node_embedding.weight.size(0)
        width = s*k
        features, bank, gate = scratch.view(torch.float64)[:s*(inputs+c+c*k)].split(
            (s*inputs, s*c, c*width))
        for i, z in enumerate(sender):
            features.view(s, inputs)[i].copy_(model.node_embedding.weight[:, z])
        up = layer.linear_up.adapters["0"]
        normalizer = max(1.e-8, float(layer.avg_num_neighbors))
        _prefix_product[(1, triton.cdiv(c, 32))](
            features, up.weight, bank, s, c, inputs, True, None, up.bias)
        for ell, path in enumerate(self.paths):
            _prefix_gate[(triton.cdiv(c*width, 256),)](
                bank, layer.tp.weight[path], layer.fc[-1].weight[path*c:(path+1)*c], gate, c, s, k)
            _prefix_product[(triton.cdiv(c, 16), triton.cdiv(width, 32))](
                layer.message_linear.weights[str(ell)], gate, base[ell], c, width, c, False, normalizer)

    def _check(self, coordinate, interval, y, flat, dy, dr):
        graph, model, table = self.graph, self._model(), self._table()
        if (graph is None or model is None or table is None or model.training
                or self._arena is None and not _strict()
                or not self.matches(graph, torch.cuda.current_stream(graph.device))):
            raise RuntimeError("Rebind first-moment windows on the current graph and FP32 CUDA stream")
        reverse, device, edges = dy is not None, graph.device, graph.num_bonds
        c, hd = self.channels, self.hd
        fast = self.backend == "omat_window"
        if (not _buffer(coordinate, device, torch.float32, (edges,))
                or not _buffer(interval, device, torch.int32, (edges,))
                or not _buffer(y, device, torch.float32, (edges, hd)) or fast and y.data_ptr() % 16
                or not _buffer(flat, device, torch.float32, (self.receivers, c*hd))
                or (reverse and (not _buffer(dy, device, torch.float32, y.shape)
                                 or not _buffer(dr, device, torch.float32, coordinate.shape)))):
            raise ValueError("Invalid first window buffers")
        arrays = (coordinate, interval, y, flat, dy, dr) if reverse else (coordinate, interval, y, flat)
        spans = sorted((x.data_ptr(), x.data_ptr()+x.numel()*4) for x in arrays)
        if any(stop > start for (_, stop), (start, _) in zip(spans, spans[1:])):
            raise ValueError("First window buffers must not overlap")
        return graph, model, table

    @torch.no_grad()
    def _apply(self, coordinate, interval, y, flat, dy, dr):
        graph, model, table = self._check(coordinate, interval, y, flat, dy, dr)
        if not self.receivers:
            if dy is not None:
                dy.zero_()
            return
        if self.backend == "omat_window":
            from ...interfaces.omat_grouped_moments import _extension as grouped

            extension = grouped(self.radial_degree, self.odd)
        else:
            extension = _extension()
        if self._arena is None:
            self._run(model, table, graph, extension, y.new_empty(self.planned_bytes//4),
                      coordinate, interval, y, flat, dy, dr)
        else:
            with self._arena.borrow(self.stream) as storage:
                self._run(model, table, graph, extension, storage[:self.planned_bytes//4],
                          coordinate, interval, y, flat, dy, dr)

    def _run(self, model, table, graph, extension, arena, coordinate, interval, y, flat, dy, dr):
        reverse, fast = dy is not None, self.backend == "omat_window"
        c, k, hd, d = self.channels, self.radial_width, self.hd, self.degree+1
        layer = model.interactions[0]
        if reverse:
            dy.zero_()
        # Order, block descriptors and the channel field survive all sender
        # windows. The FP64 setup scratch dies before the FP32 CSR moments.
        order = arena[:2*self.cap].view(torch.int64)
        blocks = arena[2*self.cap:8*self.cap].view(torch.int64).view(-1, 3)
        nw = self.weight_bytes//4
        size = max(self.prepare_bytes//4-nw, self.scratch_bytes//4)
        scratch, bank, storage = arena[8*self.cap:8*self.cap+size+nw+self.cap*hd*c].split(
            (size, nw, self.cap*hd*c))
        for rows, descriptors in _receiver_tiles(graph, self.elements, self.counts, order, blocks):
            n = rows.numel()
            field = storage[:n*hd*c].view(-1, c)
            if reverse:
                _select(layer, field, flat, rows, descriptors, self.degree, c, reverse=True, packed=True)
            for offset in range(0, self.species, self.sender_window):
                sender = self.elements[offset:offset+self.sender_window]
                s, width = len(sender), len(sender)*k
                weights = bank[:d*c*width].view(d, c, width)
                self._sender_base(model, sender, weights, scratch[:self.prepare_bytes//4-nw])
                values = scratch[:n*hd*width].view(n, hd, s, k)
                args = (table, y, graph._pointer, graph._incidences, graph._sender_type,
                        rows, coordinate, interval, values, 0)
                if not reverse:
                    if fast:
                        extension.grouped_forward_window(*args, True, offset)
                    else:
                        extension.grouped(*args, coordinate, y, False, offset)
                for ell in range(d):
                    m = 2*ell+1
                    source = values.view(-1, width).narrow(0, n*ell*ell, n*m)
                    target = field.narrow(0, n*ell*ell, n*m)
                    x, out = (target, source) if reverse else (source, target)
                    _prefix_project[(triton.cdiv(n*m, 32), triton.cdiv(out.size(1), 64))](
                        x, weights[ell], out, n*m, x.size(1), out.size(1), reverse,
                        not reverse and offset != 0, num_warps=4)
                if reverse:
                    if fast:
                        extension.grouped_reverse_window(*args, dr, dy, False, offset)
                    else:
                        extension.grouped(*args, dr, dy, True, offset)
            if not reverse:
                _select(layer, field, flat, rows, descriptors, self.degree, c, reverse=False, packed=True)
