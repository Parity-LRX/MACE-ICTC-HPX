# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""First OMat moments with the receiver selector folded into the projection.

For degree l and receiver element z, the channel matrix is S[l,z] @ W[l].
Both factors commute with the angular map. The node executor still computes
the fixed average and learned density normalizations, including their VJP.
Composition changes FP32 rounding, so comparisons use the physical outputs.
"""

from __future__ import annotations

import copy
from .frozen_policy import automatic, explicit, getenv
import weakref

import torch
import triton
import triton.language as tl

from ..models.indexing import wide_offsets
from ..models.periodic.moments import _moment_adjoint, _moments, fold_selector_weights
from ..models.periodic.polynomial import value_and_slope
from .omat_moments import _adjoint_edge_pages


def _order(rows):
    return rows[0][1] if len(rows) == 1 else torch.cat([index for _, index in rows])


@triton.jit
def _component(row, m, n):
    # Each degree occupies a contiguous [N * (2*l+1), Z * 64] matrix.
    # Within that matrix, row is the receiver's rank in species order.
    ell = tl.where(m < 1, 0, tl.where(m < 4, 1, tl.where(m < 9, 2, 3)))
    start = ell * ell
    return start * n + row * (2 * ell + 1) + (m - start)


@triton.jit
def _packed_moments(H, Y, PTR, ARCS, TYPE, ORDER, V, R, IDX, START, N,
                    Z: tl.constexpr, ODD: tl.constexpr, DEG: tl.constexpr):
    row, species = tl.program_id(0).to(tl.int64), tl.program_id(1)
    node = tl.load(ORDER + row) + START
    begin, end = tl.load(PTR + node), tl.load(PTR + node + 1)
    q, m, k = tl.arange(0, 64), tl.arange(0, 16), tl.arange(0, 16)
    acc = tl.full((16, 64), 0., tl.float32)
    parity = (ODD >> m) & 1
    # Preserve the incidence traversal and IEEE dot order of _moments.
    for offset in range(begin, end, 16):
        i = offset + k
        code = tl.load(ARCS + i, i < end, 0)
        e = code // 2
        active = (i < end) & (tl.load(TYPE + i, i < end, -1) == species)
        r = tl.load(R + e, active, 0.)
        index = tl.load(IDX + e, active, -1)
        h, _ = value_and_slope(H, r, index, q, 64, DEG, False)
        y = tl.load(Y + e[None, :] * 16 + m[:, None], active[None, :], 0.)
        y *= tl.where((parity[:, None] != 0) & (code[None, :] % 2 != 0), -1., 1.)
        acc = tl.dot(y, h, acc, input_precision="ieee")
    offset = (_component(row, m, N) * Z + species) * 64
    tl.store(V + offset[:, None] + q[None, :], acc)


@triton.jit
def _packed_adjoint(H, Y, V, SRC, DST, TYPE, RANK, R, IDX, DR, DY, E, START, N, IDS, COUNT,
                     Z: tl.constexpr, ODD: tl.constexpr, DEG: tl.constexpr):
    work = tl.program_id(0).to(tl.int64) * 4 + tl.arange(0, 4)
    e = work if IDS is None else tl.load(IDS + work, work < COUNT, E)
    valid = e < E
    s, t = tl.load(SRC + e, valid, 0), tl.load(DST + e, valid, 0)
    zs, zt = tl.load(TYPE + s, valid, 0), tl.load(TYPE + t, valid, 0)
    # An endpoint outside this page has no cotangent here. Its source
    # species still selects the column used by the in-page receiver.
    has_s = valid & (s >= START) & (s - START < N)
    has_t = valid & (t >= START) & (t - START < N)
    sr = tl.load(RANK + (s - START), has_s, 0)
    tr = tl.load(RANK + (t - START), has_t, 0)
    q, m = tl.arange(0, 64), tl.arange(0, 16)
    vi = (_component(tr[:, None], m[None, :], N) * Z + zs[:, None]) * 64
    ui = (_component(sr[:, None], m[None, :], N) * Z + zt[:, None]) * 64
    v = tl.load(V + vi[:, :, None] + q[None, None, :], has_t[:, None, None], 0.)
    u = tl.load(V + ui[:, :, None] + q[None, None, :], has_s[:, None, None], 0.)
    grad = v + u * tl.where(((ODD >> m) & 1)[None, :, None] != 0, -1., 1.)
    r, index = tl.load(R + e, valid, 0.), tl.load(IDX + e, valid, -1)
    h, slope = value_and_slope(H, r, index, q, 64, DEG, True)
    address = Y + e[:, None] * 16 + m[None, :]
    y = tl.load(address, valid[:, None], 0.)
    dh = tl.sum(grad * y[:, :, None], 1)
    dr = tl.sum(dh * slope, 1)
    dy = tl.sum(grad * h[:, None, :], 2)
    target = DY + e[:, None] * 16 + m[None, :]
    tl.store(DR + e, dr + tl.load(DR + e, valid, 0.), valid)
    tl.store(target, dy + tl.load(target, valid[:, None], 0.), valid[:, None])


@triton.jit
def _moment_rows(MOMENTS, ORDER, PACKED, N, WIDTH: tl.constexpr, ANGULAR: tl.constexpr,
                 START: tl.constexpr, M: tl.constexpr, REVERSE: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    row = i // (WIDTH * M)
    node = tl.load(ORDER + row, row < N, 0)
    j = (node * ANGULAR + START) * WIDTH + i % (WIDTH * M)
    if REVERSE:
        tl.store(MOMENTS + j, tl.load(PACKED + i, row < N, 0.), row < N)
    else:
        tl.store(PACKED + i, tl.load(MOMENTS + j, row < N, 0.), row < N)


@triton.jit
def _rotate_rows(PACKED, ORDER, Q, FLAT, RANK, WIDTH: tl.constexpr, START: tl.constexpr,
                 C: tl.constexpr, M: tl.constexpr, REVERSE: tl.constexpr, BC: tl.constexpr):
    # The receiver permutation is page-local. Keep the angular projection
    # dense, with the same orientation as (block.transpose(1, 2) @ Q).
    row = tl.program_id(0).to(tl.int64)
    node = tl.load(ORDER + row)
    if RANK is not None:
        tl.store(RANK + node, row)
    c = tl.arange(0, BC)
    packed = PACKED + row * (M * C) + c
    flat = FLAT + node * WIDTH + START * C + c * M
    for j in tl.static_range(M):
        acc = tl.full((BC,), 0., tl.float32)
        for k in tl.static_range(M):
            if REVERSE:
                x = tl.load(flat + k, c < C, 0.)
                q = tl.load(Q + j * M + k)
            else:
                x = tl.load(packed + k * C, c < C, 0.)
                q = tl.load(Q + k * M + j)
            acc += x * q
        if REVERSE:
            tl.store(packed + j * C, acc, c < C)
        else:
            tl.store(flat + j, acc, c < C)


class _FoldedMoments(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coordinate, interval, harmonics, plan):
        graph, bank = plan.graph, plan.bank
        out = harmonics.new_empty(plan.output_rows, plan.angular * plan.channels)
        out[plan.stage.owned_nodes:].zero_()
        for sl, rows in plan.stage.pages.values():
            n = sl.stop - sl.start
            values = harmonics.new_empty(n, plan.angular, plan.species, 64)
            order = _order(rows)
            if plan.direct_forward:
                plan.direct.moments(bank.first, harmonics, graph._pointer, graph._incidences,
                    graph._sender_type, order, values, coordinate, interval, coordinate, harmonics,
                    sl.start, False)
            elif plan.grouped:
                from .omat_grouped_moments import grouped_moments

                grouped_moments(plan, harmonics, coordinate, interval, order, values, sl)
            elif plan.packed:
                _packed_moments[n, plan.species](bank.first, harmonics, graph._pointer,
                    graph._incidences, graph._sender_type, order, values, coordinate, interval,
                    sl.start, n, plan.species, plan.odd, bank.degree, num_warps=4)
            else:
                _moments[n, plan.species](bank.first, harmonics, graph._pointer, graph._incidences,
                    graph._sender_type, values, plan.species, plan.angular, plan.odd,
                    coordinate, interval, bank.degree, node_start=sl.start,
                    WIDE=wide_offsets(values, harmonics), num_warps=4)
            plan.project(values, out[sl], rows, order, reverse=False)
            del values, order
        ctx.save_for_backward(coordinate, interval, harmonics,
                              graph._source, graph._receiver, graph._node_type)
        # Build the existing edge-page index before later layers allocate
        # their workspaces. A single page needs no index.
        ctx.pages = (_adjoint_edge_pages(graph, plan.page, plan.stage.owned_nodes)
                     if not plan.receiver_reverse and plan.indexed and plan.page < plan.stage.owned_nodes else None)
        ctx.plan = plan
        return out

    @staticmethod
    def backward(ctx, gradient):
        if torch.is_grad_enabled():
            raise RuntimeError("Frozen OMat moments support first derivatives")
        coordinate, interval, harmonics, src, dst, node_type = ctx.saved_tensors
        plan = ctx.plan
        graph, bank = plan.graph, plan.bank
        dr, dy = torch.zeros_like(coordinate), torch.zeros_like(harmonics)
        # Cross-page bonds receive one update per endpoint.
        pages = ctx.pages
        for i, (sl, rows) in enumerate(plan.stage.pages.values()):
            n = sl.stop - sl.start
            values = harmonics.new_empty(n, plan.angular, plan.species, 64)
            order = _order(rows)
            rank = plan.project(values, gradient[sl].contiguous(), rows, order, reverse=True)
            ids = None if pages is None else pages[i]
            work = src.numel() if ids is None else ids.numel()
            if work and plan.grouped_reverse:
                from .omat_grouped_moments import grouped_reverse

                grouped_reverse(plan, harmonics, coordinate, interval, order, values, sl, dr, dy)
            elif work and plan.direct_reverse:
                plan.direct.moments(bank.first, harmonics, graph._pointer, graph._incidences,
                    graph._sender_type, order, values, coordinate, interval, dr, dy, sl.start, True)
            elif work and plan.packed:
                _packed_adjoint[(triton.cdiv(work, 4),)](
                    bank.first, harmonics, values, src, dst, node_type, rank, coordinate, interval,
                    dr, dy, src.numel(), sl.start, n, ids, work, plan.species, plan.odd,
                    bank.degree, num_warps=4)
            elif work:
                _moment_adjoint[(triton.cdiv(work, 4),)](
                    bank.first, harmonics, values, src, dst, node_type, dr, dy,
                    src.numel(), graph.num_atoms, plan.species, plan.angular, plan.odd,
                    True, True, coordinate, interval, bank.degree,
                    node_start=sl.start, node_size=n, accumulate=True,
                    edge_ids=ids, edge_count=work, WIDE=wide_offsets(values, harmonics), num_warps=4)
            del values, rank, order
        return dr, None, dy, None


class FoldedFirstMessage:
    """Immutable first projection for standalone OMat tables and owner prefixes.

    Keep the ordinary stage separate for feature exchange, including deferred
    checkpoints. Both stages share topology and frozen weights. No invocation's
    moments, receiver permutation or force buffers survive on the plan.
    """

    @torch.no_grad()
    def __init__(self, table, owner):
        original = table.stages[0]
        if not original.frozen_vjp.linear:
            raise ValueError("Expected a frozen first OMat selector")
        self.stage = copy.copy(original)
        self.stage.frozen_vjp = copy.copy(original.frozen_vjp)
        self.stage.frozen_vjp.stage = weakref.proxy(self.stage)
        self.stage.frozen_vjp.selector_folded = True
        self.graph, self.bank, self.odd = table.graph, table.bank, table.odd
        self.channels = original.layer.channels
        self.species = len(self.graph._species)
        self.page = owner.options["node_page"]
        self.output_rows = (self.graph.num_atoms if table.layer_atoms is None
                            else table.layer_atoms[0])
        self.indexed = (table.indexed_moment_edges and
                        (owner.options["bounded_workspace"] or table.layer_atoms is not None))
        self.projections = tuple(q.contiguous() for _, _, q in table.first_specs)
        self.angular = sum(q.size(0) for q in self.projections)
        self.packed = self.angular == 16 and getenv("HPX_OMAT_PACKED_MOMENTS", "0") == "1"
        self.vector_forward = getenv("HPX_OMAT_FIRST_VECTOR", "0") == "1"
        self.vector_reverse = getenv("HPX_OMAT_FIRST_VECTOR_REVERSE", "0") == "1"
        self.windows = getattr(table, "first_windows", None)
        self.grouped = self.packed and getenv("HPX_OMAT_FIRST_GROUPED", "0") == "1"
        use_direct = (self.packed and 1 <= self.species <= 3 and self.bank.degree in (3, 5, 7)
                      and self.graph._sender_type is not None and self.graph._sender_type.dtype == torch.int32)
        self.direct_forward = use_direct and getenv("HPX_OMAT_FIRST_DIRECT", "0") == "1"
        self.direct_reverse = use_direct and getenv("HPX_OMAT_FIRST_DIRECT_REVERSE", "0") == "1"
        self.grouped_reverse = self.packed and getenv("HPX_OMAT_FIRST_GROUPED_REVERSE", "0") == "1"
        self.receiver_reverse = self.direct_reverse or self.grouped_reverse
        if automatic():
            if self.direct_forward and not explicit("HPX_OMAT_FIRST_GROUPED"):
                self.grouped = False
            if self.direct_reverse and not explicit("HPX_OMAT_FIRST_GROUPED_REVERSE"):
                self.grouped_reverse = False
        if self.direct_forward and self.grouped:
            raise ValueError("Choose one first OMat moment traversal")
        if self.direct_reverse and self.grouped_reverse:
            raise ValueError("Choose one first OMat moment transpose")
        if self.direct_forward or self.direct_reverse:
            from .omat_direct_moments import extension

            self.direct = extension(self.species, self.bank.degree, self.odd)
        if (self.angular != original.frozen_vjp.plan["input_size"]
                or any(q.shape != (2*l+1, 2*l+1) or q.dtype != torch.float32
                       for l, q in enumerate(self.projections))
                or any(w.shape != (self.channels, self.species * 64) or w.dtype != torch.float32
                       for w in table.weights)):
            raise ValueError("Unsupported first OMat projection layout")
        if self.windows is not None:
            # The first node executor still expects the selector to have
            # been applied. Only its association with the GEMMs changes.
            self.grouped = self.grouped_reverse = self.receiver_reverse = True
            return
        folded = fold_selector_weights(table.weights, original.layer.message_selector, owner.rows, 1.)
        # A page can omit arbitrary elements. Its local species ordering is
        # not an index into the full active-element bank.
        self.weights = tuple({z: weight for (z, _), weight in zip(owner.rows, group, strict=True)}
                             for group in folded)

    def __call__(self, harmonics, coordinate, index):
        if harmonics.ndim != 2 or harmonics.size(1) != self.angular:
            raise ValueError("Incompatible first OMat harmonics")
        if self.windows is not None:
            out = self.windows(harmonics, coordinate, index, self.bank,
                active=self.stage.owned_nodes, output_rows=self.output_rows, folded=self)
            return out, self.output_rows
        return _FoldedMoments.apply(coordinate, index, harmonics, self), self.output_rows

    def project(self, values, flat, rows, order, *, reverse):
        n, c, width = len(values), self.channels, self.species * 64
        rank = torch.empty_like(order) if self.packed and reverse and not self.receiver_reverse else None
        largest = n * (2 * len(self.projections) - 1)
        scratch = None if self.packed else values.new_empty(largest, width)
        target = values.new_empty(largest, c)
        for degree, (q, bank) in enumerate(zip(self.projections, self.weights, strict=True)):
            m, start = 2 * degree + 1, degree * degree
            source = (values.view(-1, width).narrow(0, n * start, n * m)
                      if self.packed else scratch)
            pack = (values, order, source, n, width, self.angular, start, m, reverse, 256)
            rotate = (target, order, q, flat, rank if degree == 0 else None,
                      flat.size(1), start, c, m, reverse, triton.next_power_of_2(c))
            grid = (triton.cdiv(n * width * m, 256),)
            if reverse:
                _rotate_rows[(n,)](*rotate, num_warps=4)
            elif not self.packed:
                _moment_rows[grid](*pack, num_warps=4)
            begin = 0
            for z, index in rows:
                end = begin + index.numel() * m
                if reverse:
                    torch.mm(target[begin:end], bank[z], out=source[begin:end])
                else:
                    torch.mm(source[begin:end], bank[z].T, out=target[begin:end])
                begin = end
            if not reverse:
                _rotate_rows[(n,)](*rotate, num_warps=4)
            elif not self.packed:
                _moment_rows[grid](*pack, num_warps=4)
        return rank
