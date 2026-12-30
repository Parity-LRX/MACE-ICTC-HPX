# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""One spline per active sender and a receiver-indexed first-layer map.

The scalar embedding, path scale, radial readout, message linear map and
neighbor normalization are folded in FP64. Only the resulting FP32 spline
is retained. The receiver selector commutes with neighbor summation, so
it acts once on a node field, or once on its cotangent before the edge VJP.
"""
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from ..indexing import wide_offsets
from .frozen_c64_first import _buffer
from .frozen_first_windows import _receiver_tiles, _select, prepare_window


class _Size(NamedTuple):
    spline: int
    order: int
    blocks: int
    setup: int
    scratch: int
    retained: int
    peak: int


def sender_size(c, inputs, k, degree, intervals, radial_degree, species, receivers, blocks):
    d, sw = degree+1, min(species, 4)
    spline = 4*species*intervals*(radial_degree+1)*d*c
    setup = 8*sw*(d*c*k+inputs+c+c*k)
    scratch = 4*receivers*d*d*c
    order, descriptors = 8*receivers, 24*blocks
    retained = sum((size+511)//512*512 for size in (spline, order, descriptors))
    peak = retained+(max(setup, scratch)+511)//512*512
    return _Size(spline, order, descriptors, setup, scratch, retained, peak)


@triton.jit
def _compose(TABLE, BASE, OUT, ROWS: tl.constexpr, K: tl.constexpr, C: tl.constexpr,
             D: tl.constexpr, SW: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)*16 + tl.arange(0, 16)
    j = tl.program_id(1)*32 + tl.arange(0, 32)
    path = tl.program_id(2).to(tl.int64)
    sender, ell = path//D, path % D
    base = BASE+((ell*C+j)*SW+sender)*K
    acc = tl.full((16, 32), 0., tl.float64)
    for k in range(K):
        r = tl.load(TABLE+i*K+k, i < ROWS, 0.).to(tl.float64)
        w = tl.load(base+k, j < C, 0.)
        acc += r[:, None]*w[None, :]
    dest = OUT+((sender*ROWS+i[:, None])*D+ell)*C+j[None, :]
    tl.store(dest, acc, (i[:, None] < ROWS) & (j[None, :] < C))


@torch.no_grad()
def prepare_sender(model, table, specs, odd, graph, receivers, *, page, budget, rows=None):
    """Return None before any persistent allocation if the full field will not fit."""
    if (len(graph._species) <= 3 or not graph.num_bonds or not receivers
            or not 1 <= model.channels <= 1024
            or not _buffer(graph._node_type, graph.device, torch.int64, (graph.num_atoms,))
            or not _buffer(graph._source, graph.device, torch.int64, (graph.num_bonds,))
            or not _buffer(graph._receiver, graph.device, torch.int64, (graph.num_bonds,))):
        return None
    window = prepare_window(model, table, specs, odd, graph, receivers,
                            page=page, budget=budget, rows=rows)
    if window is None:
        return None
    blocks = sum((count+15)//16 for count in window.counts)
    size = sender_size(model.channels, model.node_embedding.weight.size(0), table.first.size(2),
        model.ictd_fix_edge_lmax, table.intervals, table.degree, len(graph._species), receivers, blocks)
    if size.peak > budget or blocks*(2*window.degree+1) >= 2**31:
        return None
    return _Sender(model, table, graph, window, size)


class _Sender:
    backend = "sender_table"
    folded = True
    blas_bytes = 0

    def __init__(self, model, table, graph, window, size):
        self._window = window
        self.stream = window.stream
        self.elements, self.counts, self.species = window.elements, window.counts, window.species
        self.channels, self.degree, self.hd = window.channels, window.degree, window.hd
        self.radial_width, self.radial_degree = window.radial_width, window.radial_degree
        self.cap = self.receivers = window.receivers
        self.page, self.budget_bytes = window.page, window.budget_bytes
        self.sender_window = min(self.species, 4)
        self.intervals = table.intervals
        self.order_bytes = size.order+size.blocks
        self.weight_bytes, self.prepare_bytes, self.scratch_bytes = size.spline, size.setup, size.scratch
        self.retained_bytes, self.planned_bytes = size.retained, size.peak
        self.order = graph._pointer.new_empty(self.receivers)
        self.blocks = graph._pointer.new_empty(size.blocks//24, 3)
        next(_receiver_tiles(graph, self.elements, self.counts, self.order, self.blocks))
        d, c, k = self.degree+1, self.channels, self.radial_width
        rows = table.intervals*(table.degree+1)
        self.spline = table.first.new_empty(self.species, rows, d*c)
        scratch = table.first.new_empty(size.setup//8, dtype=torch.float64)
        for offset in range(0, self.species, self.sender_window):
            sender = self.elements[offset:offset+self.sender_window]
            sw = len(sender)
            n = d*c*k*sw
            base = scratch[:n].view(d, c, sw*k)
            window._sender_base(model, sender, base, scratch[n:])
            _compose[(triton.cdiv(rows, 16), triton.cdiv(c, 32), d*sw)](
                table.first, base, self.spline[offset:], rows, k, c, d, sw)

    @property
    def graph(self):
        return self._window.graph

    def matches(self, graph, stream):
        return self._window.matches(graph, stream)

    def forward(self, coordinate, interval, y, flat):
        self._apply(coordinate, interval, y, flat, None, None)

    def adjoint(self, coordinate, interval, y, flat, dy, dr):
        if dy is None or dr is None:
            raise ValueError("First sender adjoint requires angular and radial buffers")
        self._apply(coordinate, interval, y, flat, dy, dr)

    @torch.no_grad()
    def _apply(self, coordinate, interval, y, flat, dy, dr):
        from .frozen_inference import _first_adjoint, _first_message

        graph, model, _ = self._window._check(coordinate, interval, y, flat, dy, dr)
        layer = model.interactions[0]
        n, c, e = self.receivers, self.channels, graph.num_bonds
        field = torch.empty_like(flat)
        wide = wide_offsets(field, y, self.spline)
        # Graph-local types address the packed splines. Descriptor IDs address
        # the model vocabulary and can be unrelated to their graph-local IDs.
        src, dst, types = graph._source, graph._receiver, graph._node_type
        if dy is None:
            _first_message[(n, triton.cdiv(c, 32), self.degree+1)](
                self.spline, coordinate, interval, y, graph._pointer, graph._incidences,
                src, dst, types, field, c, self.hd, self.species, self.intervals,
                self.radial_degree, self.degree, 32, True, WIDE=wide, SENDER_ONLY=True, num_warps=4)
            _select(layer, field, flat, self.order, self.blocks, self.degree, c,
                    reverse=False, packed=False)
        else:
            _select(layer, field, flat, self.order, self.blocks, self.degree, c,
                    reverse=True, packed=False)
            _first_adjoint[(triton.cdiv(e, 4),)](
                self.spline, coordinate, interval, y, src, dst, types, field, dy, dr,
                e, n, c, self.hd, self.species, self.intervals, self.radial_degree, self.degree,
                triton.next_power_of_2(c), 4, True, n != graph.num_atoms,
                WIDE=wide, SENDER_ONLY=True, num_warps=4)
