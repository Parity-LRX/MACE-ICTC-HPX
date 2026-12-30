# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""First message with one scalar spline shared by both endpoints.

For degree l the pre-selector channel field is the neighbor sum of
Y_l * R_l(radius) * A_l(sender). R folds the radial readout and neighbor
normalization, A folds the embedding, scalar up map and TP scale. Q folds
the receiver selector with the message map. All three constants are
prepared in FP64 and cast once to the frozen FP32 execution precision.
"""
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from .frozen_c64_first import _buffer, _full_receivers
from .frozen_first_moments import _prefix_product
from .frozen_first_windows import _receiver_tiles, prepare_window


class _Size(NamedTuple):
    spline: int
    factors: int
    selector: int
    order: int
    blocks: int
    setup: int
    scratch: int
    retained: int
    peak: int


def factored_size(c, degree, intervals, radial_degree, species, receivers, blocks, *, consume=False):
    d = degree+1
    spline = 4*d*intervals*(radial_degree+1)*c
    factors, selector = 4*d*species*c, 4*d*species*c*c
    order, descriptors = 8*receivers, 24*blocks
    setup = 8*species
    scratch = 0 if consume else 4*receivers*d*d*c
    retained = sum((size+511)//512*512 for size in (spline, factors, selector, order, descriptors))
    peak = retained+(max(setup, scratch)+511)//512*512
    return _Size(spline, factors, selector, order, descriptors, setup, scratch, retained, peak)


@triton.jit
def _factors(EMBEDDING, UP, BIAS, TP, IDS, OUT, NS: tl.constexpr, Z: tl.constexpr,
             INNER: tl.constexpr, C: tl.constexpr):
    i = tl.program_id(0)*16 + tl.arange(0, 16)
    j = tl.program_id(1)*32 + tl.arange(0, 32)
    z = tl.load(IDS+i, i < NS, 0)
    acc = tl.full((16, 32), 0., tl.float64)
    for k in range(INNER):
        emb = tl.load(EMBEDDING+k*Z+z).to(tl.float64)
        w = tl.load(UP+j*INNER+k, j < C, 0.).to(tl.float64)
        acc += emb[:, None]*w[None, :]
    if BIAS is not None:
        acc += tl.load(BIAS+j, j < C, 0.).to(tl.float64)[None, :]
    scale = tl.load(TP+j, j < C, 0.).to(tl.float64)
    tl.store(OUT+i[:, None]*C+j[None, :], acc*scale[None, :], (i[:, None] < NS) & (j[None, :] < C))


@triton.jit
def _selectors(SELECTOR, MAP, IDS, OUT, C: tl.constexpr):
    i = tl.program_id(0)*16 + tl.arange(0, 16)
    j = tl.program_id(1)*32 + tl.arange(0, 32)
    species = tl.program_id(2).to(tl.int64)
    z = tl.load(IDS+species)
    acc = tl.full((16, 32), 0., tl.float64)
    for k in range(C):
        v = tl.load(SELECTOR+(z*C+i)*C+k, i < C, 0.).to(tl.float64)
        w = tl.load(MAP+k*C+j, j < C, 0.).to(tl.float64)
        acc += v[:, None]*w[None, :]
    tl.store(OUT+(species*C+i[:, None])*C+j[None, :], acc, (i[:, None] < C) & (j[None, :] < C))


@triton.jit
def _transform(FIELD, Q, ORDER, BLOCKS, C: tl.constexpr, HD: tl.constexpr,
               ELL: tl.constexpr, TILE: tl.constexpr, REVERSE: tl.constexpr):
    """A CTA owns entire node/degree planes, including all channel tails."""
    m: tl.constexpr = 2*ELL+1
    nodes: tl.constexpr = (16, 4, 2, 2)[ELL]
    groups: tl.constexpr = 16//nodes
    pid = tl.program_id(0).to(tl.int64)
    desc = BLOCKS+(pid//groups)*3
    first, end, z = tl.load(desc), tl.load(desc+1), tl.load(desc+2)
    i = tl.arange(0, 16)
    row = first+pid % groups*nodes+i//m
    valid = (i < nodes*m) & (row < end)
    node = tl.load(ORDER+row, valid, 0)
    base = (node*HD + ELL*ELL)*C
    component = i % m
    j = tl.arange(0, TILE)
    acc = tl.full((16, TILE), 0., tl.float32)
    for step in range(tl.cdiv(C, 16)):
        k = step*16 + tl.arange(0, 16)
        if REVERSE:
            src = component[:, None] + k[None, :]*m
            index = k[:, None]*C + j[None, :]
        else:
            src = component[:, None]*C + k[None, :]
            index = k[:, None] + j[None, :]*C
        values = tl.load(FIELD+base[:, None]+src, valid[:, None] & (k[None, :] < C), 0.)
        weights = tl.load(Q+z*C*C+index, (k[:, None] < C) & (j[None, :] < C), 0.)
        acc = tl.dot(values, weights, acc, input_precision="ieee")
    # No other CTA visits these planes. All participating warps finish
    # reading their primal before the in-place m,c <-> c,m layout exchange.
    tl.debug_barrier()
    if REVERSE:
        dst = component[:, None]*C + j[None, :]
    else:
        dst = component[:, None] + j[None, :]*m
    tl.store(FIELD+base[:, None]+dst, acc, valid[:, None] & (j[None, :] < C))


@triton.jit
def _message(R, A, X, J, Y, PTR, ARCS, SENDERS, OUT, C: tl.constexpr, HD: tl.constexpr,
             ORDER: tl.constexpr, ELL: tl.constexpr):
    node = tl.program_id(0).to(tl.int64)
    channels = tl.program_id(1)*32 + tl.arange(0, 32)
    begin, end = tl.load(PTR+node), tl.load(PTR+node+1)
    relative = tl.arange(0, 16)
    m: tl.constexpr = 2*ELL+1
    nc: tl.constexpr = (1, 4, 8, 8)[ELL]
    components = tl.arange(0, nc)
    acc = tl.full((nc, 16, 32), 0., tl.float32)
    for offset in range(begin, end, 16):
        slot = offset+relative
        arc = tl.load(ARCS+slot, slot < end, 0)
        e = arc//2
        segment = tl.load(J+e, slot < end, -1)
        active = segment >= 0
        z = tl.load(SENDERS+slot, active, 0)
        r = tl.load(X+e, active, 0.)
        valid = active[:, None] & (channels[None, :] < C)
        factor = tl.load(A+z[:, None]*C+channels[None, :], valid, 0.)
        base = R+segment[:, None]*(ORDER+1)*C+channels[None, :]
        gate = tl.load(base+ORDER*C, valid, 0.)
        for p in tl.static_range(ORDER-1, -1, -1):
            gate = gate*r[:, None]+tl.load(base+p*C, valid, 0.)
        gate *= factor
        harmonic = tl.load(Y+e[None, :]*HD+ELL*ELL+components[:, None],
                           active[None, :] & (components[:, None] < m), 0.)
        if ELL % 2:
            harmonic *= tl.where(arc[None, :] % 2 != 0, -1., 1.)
        acc += harmonic[:, :, None]*gate[None, :, :]
    out = OUT+(node*HD + ELL*ELL+components[:, None])*C + channels[None, :]
    tl.store(out, tl.sum(acc, axis=1), (components[:, None] < m) & (channels[None, :] < C))


@triton.jit
def _adjoint(R, A, X, J, Y, S, T, TYPE, G, DH, DR, edges, C: tl.constexpr, HD: tl.constexpr,
              NS: tl.constexpr, INTERVALS: tl.constexpr, ORDER: tl.constexpr,
              L: tl.constexpr, BC: tl.constexpr):
    edge = tl.program_id(0).to(tl.int64)*4 + tl.arange(0, 4)
    channel = tl.arange(0, BC)
    segment = tl.load(J+edge, edge < edges, -1)
    active = segment >= 0
    s, t = tl.load(S+edge, active, 0), tl.load(T+edge, active, 0)
    zs, zt = tl.load(TYPE+s, active, 0), tl.load(TYPE+t, active, 0)
    coord = tl.load(X+edge, active, 0.)[:, None]
    valid = active[:, None] & (channel[None, :] < C)
    radial = tl.full((4, BC), 0., tl.float32)
    for ell in tl.static_range(L+1):
        af = tl.load(A+(ell*NS+zs[:, None])*C+channel[None, :], valid, 0.)
        ar = tl.load(A+(ell*NS+zt[:, None])*C+channel[None, :], valid, 0.)
        if ell % 2:
            ar = -ar
        p = R+(ell*INTERVALS+segment[:, None])*(ORDER+1)*C+channel[None, :]
        gate = tl.load(p+ORDER*C, valid, 0.)
        slope = tl.full((4, BC), 0., tl.float32)
        for k in tl.static_range(ORDER-1, -1, -1):
            slope = slope*coord+gate
            gate = gate*coord+tl.load(p+k*C, valid, 0.)
        for m in tl.static_range(2*ell+1):
            index = (ell*ell+m)*C+channel
            gt = tl.load(G+t[:, None]*C*HD+index[None, :], valid, 0.)
            gs = tl.load(G+s[:, None]*C*HD+index[None, :], valid, 0.)
            h = tl.load(Y+edge*HD+ell*ell+m, active, 0.)
            z = gt*af+gs*ar
            radial += z*slope*h[:, None]
            dh = tl.sum(z*gate, axis=1)
            tl.store(DH+edge*HD+ell*ell+m, dh, edge < edges)
    total = tl.sum(radial, axis=1)+tl.load(DR+edge, edge < edges, 0.)
    tl.store(DR+edge, total, edge < edges)


@torch.no_grad()
def prepare_factored(model, table, specs, odd, graph, *, page, budget, capacity_complete=False,
                     consume=False):
    """Full local only. A caller that owns the final cotangent can donate it."""
    if (type(consume) is not bool or graph is None or graph.device.type != "cuda"
            or not _full_receivers(graph, capacity_complete)
            or not 3 < len(graph._species) <= 65535 or not graph.num_atoms or not graph.num_bonds
            or not 1 <= model.channels <= 128
            or not _buffer(graph._node_type, graph.device, torch.int64, (graph.num_atoms,))
            or not _buffer(graph._source, graph.device, torch.int64, (graph.num_bonds,))
            or not _buffer(graph._receiver, graph.device, torch.int64, (graph.num_bonds,))):
        return None
    window = prepare_window(model, table, specs, odd, graph, graph.num_atoms, page=page, budget=budget)
    if window is None:
        return None
    blocks = sum((count+15)//16 for count in window.counts)
    size = factored_size(model.channels, model.ictd_fix_edge_lmax, table.intervals, table.degree,
                         len(graph._species), graph.num_atoms, blocks, consume=consume)
    if size.peak > budget or blocks*8 >= 2**31 or size.spline >= (1 << 31)*4:
        return None
    return _Factored(model, table, graph, window, size, consume)


class _Factored:
    backend = "factored_sender"
    folded = True
    blas_bytes = 0

    def __init__(self, model, table, graph, window, size, consume):
        from .frozen_first_factored_cuda import prepare as prepare_cuda
        from .frozen_first_selector_cuda import prepare as prepare_selector

        self._window = window
        self.consume_first = consume
        self.stream = window.stream
        self.elements, self.counts, self.species = window.elements, window.counts, window.species
        self.channels, self.degree, self.hd = window.channels, window.degree, window.hd
        self.radial_width, self.radial_degree = window.radial_width, window.radial_degree
        self.receivers = window.receivers
        self.page, self.budget_bytes = window.page, window.budget_bytes
        self.cap, self.sender_window = 16, 1
        self.intervals = table.intervals
        self.order_bytes = size.order+size.blocks
        self.weight_bytes = size.spline+size.factors+size.selector
        self.prepare_bytes, self.scratch_bytes = size.setup, size.scratch
        self.retained_bytes, self.planned_bytes = size.retained, size.peak
        self.order = graph._pointer.new_empty(self.receivers)
        self.blocks = graph._pointer.new_empty(size.blocks//24, 3)
        # Both the selectors and the incidence factors use graph-local IDs.
        # The lookup into model order happens only while folding constants.
        next(_receiver_tiles(graph, range(self.species), self.counts, self.order, self.blocks))
        ids = torch.tensor(self.elements, dtype=torch.int64, device=graph.device)
        d, c, k, s = self.degree+1, self.channels, self.radial_width, self.species
        rows = table.intervals*(table.degree+1)
        self.spline = table.first.new_empty(d, rows, c)
        self.factors = table.first.new_empty(d, s, c)
        self.selector = table.first.new_empty(d, s, c, c)
        layer, embedding = model.interactions[0], model.node_embedding.weight
        up = layer.linear_up.adapters["0"]
        normalizer = max(1.e-8, float(layer.avg_num_neighbors))
        for ell, path in enumerate(window.paths):
            _prefix_product[(triton.cdiv(rows, 16), triton.cdiv(c, 32))](
                table.first, layer.fc[-1].weight[path*c:(path+1)*c], self.spline[ell],
                rows, c, k, True, normalizer)
            _factors[(triton.cdiv(s, 16), triton.cdiv(c, 32))](
                embedding, up.weight, up.bias, layer.tp.weight[path], ids, self.factors[ell],
                s, len(model.atomic_numbers), embedding.size(0), c)
            _selectors[(triton.cdiv(c, 16), triton.cdiv(c, 32), s)](
                layer.message_selector.weights[str(ell)], layer.message_linear.weights[str(ell)],
                ids, self.selector[ell], c)
        self._cuda = prepare_cuda(self)
        self._cuda_selector = prepare_selector(self)

    @property
    def graph(self):
        return self._window.graph

    def matches(self, graph, stream):
        return self._window.matches(graph, stream)

    def _transform(self, field, ell, reverse):
        groups = (1, 4, 8, 8)[ell]
        tile = max(16, triton.next_power_of_2(self.channels))
        _transform[(self.blocks.size(0)*groups,)](field, self.selector[ell], self.order, self.blocks,
            self.channels, self.hd, ell, tile, reverse, num_warps=4)

    def _transform_all(self, field, reverse):
        if self._cuda_selector is not None and field.data_ptr() % 16 == 0:
            self._cuda_selector.transform(field, self.selector, self.order, self.blocks, reverse)
            return
        for ell in range(self.degree+1):
            self._transform(field, ell, reverse)

    def _cuda_message(self, graph, coordinate, interval, y, field, dy=None, dr=None):
        if self._cuda is None or field.data_ptr() % 8 or self.hd == 16 and y.data_ptr() % 16:
            return False
        self._cuda.factored(self.spline, self.factors, coordinate, interval, y, graph._pointer,
            graph._incidences, graph._sender_type, graph._source, graph._receiver, graph._node_type,
            field, y if dy is None else dy, coordinate if dr is None else dr, dy is not None)
        return True

    @torch.no_grad()
    def forward(self, coordinate, interval, y, flat):
        graph, _, _ = self._window._check(coordinate, interval, y, flat, None, None)
        if self._cuda_message(graph, coordinate, interval, y, flat):
            self._transform_all(flat, False)
            return
        for ell in range(self.degree+1):
            _message[(self.receivers, triton.cdiv(self.channels, 32))](
                self.spline[ell], self.factors[ell], coordinate, interval, y, graph._pointer,
                graph._incidences, graph._sender_type, flat, self.channels, self.hd,
                self.radial_degree, ell, num_warps=4)
            self._transform(flat, ell, False)

    @torch.no_grad()
    def adjoint(self, coordinate, interval, y, flat, dy, dr, *, consume=False):
        if dy is None or dr is None or consume is not self.consume_first:
            raise ValueError("The cotangent ownership must match the admitted first-message budget")
        graph, _, _ = self._window._check(coordinate, interval, y, flat, dy, dr)
        field = flat if consume else flat.clone()
        self._transform_all(field, True)
        if self._cuda_message(graph, coordinate, interval, y, field, dy, dr):
            return
        _adjoint[(triton.cdiv(graph.num_bonds, 4),)](
            self.spline, self.factors, coordinate, interval, y, graph._source, graph._receiver,
            graph._node_type, field, dy, dr, graph.num_bonds, self.channels, self.hd, self.species,
            self.intervals, self.radial_degree, self.degree, triton.next_power_of_2(self.channels),
            num_warps=4)
