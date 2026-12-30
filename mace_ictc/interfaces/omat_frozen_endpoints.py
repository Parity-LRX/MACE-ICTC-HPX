# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Narrow OMat reductions on the full physical half-bond graph.

Each CSR row accumulates the two density channels or the half ZBL energies
in FP64. Reverse visits each half bond once, summing both endpoint seeds.
No per-incidence field, derivative table or autograd replay is retained.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..models.periodic.polynomial import value_and_slope


@triton.jit
def _density_forward(X, J, TABLE, PTR, ARCS, OUT, DEG: tl.constexpr, B: tl.constexpr):
    node = tl.program_id(0).to(tl.int64)
    begin, end = tl.load(PTR + node), tl.load(PTR + node + 1)
    i, c = tl.arange(0, B), tl.arange(0, 2)
    acc = tl.full((B, 2), 0., tl.float64)
    for first in range(begin, end, B):
        j = first + i
        e = tl.load(ARCS + j, j < end, 0) // 2
        x = tl.load(X + e, j < end, 0.)
        index = tl.load(J + e, j < end, -1)
        value, _ = value_and_slope(TABLE, x, index, c, 2, DEG, False)
        acc += value.to(tl.float64)
    tl.store(OUT + node * 2 + c, tl.sum(acc, 0).to(tl.float32))


@triton.jit
def _density_reverse(X, J, TABLE, SRC, DST, G, DX, E, NS, CS, DEG: tl.constexpr, B: tl.constexpr):
    e = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    s, t = tl.load(SRC + e, e < E, 0), tl.load(DST + e, e < E, 0)
    x = tl.load(X + e, e < E, 0.)
    index = tl.load(J + e, e < E, -1)
    c = tl.arange(0, 2)
    _, slope = value_and_slope(TABLE, x, index, c, 2, DEG, True)
    gs = tl.load(G + s[:, None] * NS + c[None, :] * CS, e[:, None] < E, 0.)
    gt = tl.load(G + t[:, None] * NS + c[None, :] * CS, e[:, None] < E, 0.)
    seed = (gs.to(tl.float64) + gt.to(tl.float64)).to(tl.float32)
    tl.store(DX + e, tl.sum(seed * slope, 1), e < E)


class _Density(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coordinate, index, table, degree, graph):
        ctx.save_for_backward(coordinate, index, table, graph._source, graph._receiver)
        ctx.degree = degree
        out = coordinate.new_empty((graph.num_atoms, 2))
        if len(out):
            _density_forward[(len(out),)](coordinate, index, table, graph._pointer,
                graph._incidences, out, degree, 64, num_warps=2)
        return out

    @staticmethod
    def backward(ctx, gradient):
        if torch.is_grad_enabled():
            raise RuntimeError("Frozen OMat density supports first derivatives")
        coordinate, index, table, source, receiver = ctx.saved_tensors
        out = torch.empty_like(coordinate)
        if out.numel():
            _density_reverse[(triton.cdiv(out.numel(), 128),)](coordinate, index, table,
                source, receiver, gradient, out, out.numel(), *gradient.stride(),
                ctx.degree, 128, num_warps=4)
        return out, None, None, None, None


@triton.jit
def _zbl_term(r, a, prefactor, cutoff, C, seed, P: tl.constexpr,
              REVERSE: tl.constexpr, B: tl.constexpr):
    # Follow the original ZBLBasis operation order in FP32. In particular
    # do not replace the three powers by a factored cutoff near u=1.
    ratio = libdevice.div_rn(r, a)
    c0, c1, c2, c3 = tl.load(C), tl.load(C + 1), tl.load(C + 2), tl.load(C + 3)
    e0 = libdevice.exp(-3.2 * ratio)
    e1 = libdevice.exp(-.9423 * ratio)
    e2 = libdevice.exp(-.4028 * ratio)
    e3 = libdevice.exp(-.2016 * ratio)
    screen = c0 * e0 + c1 * e1 + c2 * e2 + c3 * e3
    u = libdevice.div_rn(r, cutoff)
    p = tl.full((B,), P, tl.float32)
    v0 = libdevice.pow(u, p)
    v1 = libdevice.pow(u, p + 1.)
    v2 = libdevice.pow(u, p + 2.)
    k0 = .5 * (P + 1) * (P + 2)
    k1 = 1. * P * (P + 2)
    k2 = .5 * P * (P + 1)
    envelope = 1. - k0 * v0 + k1 * v1 - k2 * v2
    coulomb = libdevice.div_rn(prefactor, r)
    half = .5 * (coulomb * screen)
    if REVERSE:
        # The upstream adjoint is for the half-energy at both endpoints.
        # Differentiate the staged cutoff, screening and 1/r separately.
        denv = seed * half
        du = (-denv * k2) * ((p + 2.) * v1) + (denv * k1) * ((p + 1.) * v0)
        du += (-denv * k0) * (p * libdevice.pow(u, p - 1.))
        dh = (seed * envelope) * .5
        ds = dh * coulomb
        dratio = (ds * c3) * e3 * -.2016 + (ds * c2) * e2 * -.4028
        dratio += (ds * c1) * e1 * -.9423
        dratio += (ds * c0) * e0 * -3.2
        result = libdevice.div_rn(du, cutoff) - (dh * screen) * libdevice.div_rn(coulomb, r)
        result += libdevice.div_rn(dratio, a)
    else:
        result = half * envelope
    return tl.where(r < cutoff, result, 0.)


@triton.jit
def _zbl_forward(R, TYPES, OTHER, PTR, ARCS, K, C, OUT, Z: tl.constexpr, P: tl.constexpr,
                 B: tl.constexpr):
    node = tl.program_id(0).to(tl.int64)
    own = tl.load(TYPES + node)
    first, end = tl.load(PTR + node), tl.load(PTR + node + 1)
    i = tl.arange(0, B)
    acc = tl.full((B,), 0., tl.float64)
    for start in range(first, end, B):
        j = start + i
        arc = tl.load(ARCS + j, j < end, 0)
        other = tl.load(OTHER + j, j < end, 0)
        # Keep the physical source first in (14.3996 * Zs) * Zt even
        # when this row represents the reversed incidence.
        pair = tl.where(arc % 2 == 0, other * Z + own, own * Z + other)
        cutoff = tl.load(K + pair * 3 + 2)
        r = tl.load(R + arc // 2, j < end, float("inf"))
        if tl.sum((r < cutoff).to(tl.int32), 0) != 0:
            a, prefactor = tl.load(K + pair * 3), tl.load(K + pair * 3 + 1)
            value = _zbl_term(r, a, prefactor, cutoff, C, 0., P, False, B)
            acc += value.to(tl.float64)
    tl.store(OUT + node, tl.sum(acc, 0))


@triton.jit
def _zbl_reverse(R, TYPES, SRC, DST, K, C, G, DR, E, GS, Z: tl.constexpr,
                 P: tl.constexpr, B: tl.constexpr):
    e = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    s, t = tl.load(SRC + e, e < E, 0), tl.load(DST + e, e < E, 0)
    pair = tl.load(TYPES + s) * Z + tl.load(TYPES + t)
    cutoff = tl.load(K + pair * 3 + 2)
    r = tl.load(R + e, e < E, float("inf"))
    dr = tl.full((B,), 0., tl.float32)
    if tl.sum((r < cutoff).to(tl.int32), 0) != 0:
        seed = (tl.load(G + s * GS) + tl.load(G + t * GS)).to(tl.float32)
        a, prefactor = tl.load(K + pair * 3), tl.load(K + pair * 3 + 1)
        dr = _zbl_term(r, a, prefactor, cutoff, C, seed, P, True, B)
    tl.store(DR + e, dr, e < E)


class _Repulsion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, radius, bank, c, p, graph):
        ctx.save_for_backward(radius, bank, c, graph._node_type, graph._source, graph._receiver)
        ctx.p = p
        out = radius.new_empty(graph.num_atoms, dtype=torch.float64)
        if len(out):
            _zbl_forward[(len(out),)](radius, graph._node_type, graph._sender_type,
                graph._pointer, graph._incidences, bank, c, out, bank.size(0), p, 64,
                num_warps=2, enable_fp_fusion=False)
        return out

    @staticmethod
    def backward(ctx, gradient):
        if torch.is_grad_enabled():
            raise RuntimeError("Frozen OMat ZBL supports first derivatives")
        radius, bank, c, types, src, dst = ctx.saved_tensors
        out = torch.empty_like(radius)
        if out.numel():
            _zbl_reverse[(triton.cdiv(out.numel(), 128),)](radius, types, src, dst,
                bank, c, gradient, out, out.numel(), gradient.stride(0), bank.size(0),
                ctx.p, 128, num_warps=4, enable_fp_fusion=False)
        return out, None, None, None, None


class FrozenEndpoints:
    """Graph-specific immutable constants for the two frozen reductions."""

    @torch.no_grad()
    def __init__(self, owner):
        self.graph, self.model = owner.graph, owner.model
        self.has_csr = self.graph._pointer is not None and self.graph._incidences is not None
        self.bank = None
        zbl = self.model.pair_repulsion
        if (not self.has_csr or self.graph._sender_type is None
                or type(zbl).__name__ != "ZBLBasis" or zbl.training
                or any(t.requires_grad for t in zbl.parameters())
                or zbl.c.numel() != 4 or not all(t.dtype == torch.float32 for t in (
                    zbl.c, zbl.a_exp, zbl.a_prefactor, zbl.covalent_radii))
                or torch.get_default_dtype() != torch.float32):
            return
        self.p = int(zbl.p)
        if self.p < 1:
            return
        self.c = zbl.c.contiguous()
        numbers = self.graph._numbers.new_tensor(self.graph._species)
        powers = numbers.pow(zbl.a_exp)
        length = (zbl.a_prefactor * .529) / (powers[:, None] + powers[None, :])
        prefactor = (14.3996 * numbers[:, None]) * numbers[None, :]
        radii = zbl.covalent_radii[numbers]
        self.bank = torch.stack((length, prefactor, radii[:, None] + radii[None, :]), -1)

    def repulsion(self, radius):
        if (self.bank is None or radius.dtype != torch.float32 or not radius.is_contiguous()
                or torch.get_default_dtype() != torch.float32):
            from .omat_inference import _repulsion

            return _repulsion(self.model, radius, self.graph)
        return _Repulsion.apply(radius, self.bank, self.c, self.p, self.graph)

    def density(self, coordinate, index, bank):
        if (not self.has_csr or bank.density.size(-1) != 2 or not bank.density.is_contiguous()
                or not coordinate.is_contiguous() or not index.is_contiguous()
                or coordinate.dtype != torch.float32 or bank.density.dtype != torch.float32):
            from .omat_inference import _both_endpoints
            from .omat_table import _Values

            return _both_endpoints(_Values.apply(coordinate, index, bank.density, bank.degree), self.graph)
        return _Density.apply(coordinate, index, bank.density, bank.degree, self.graph)
