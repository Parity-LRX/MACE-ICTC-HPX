# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Differentiable radial interpolation with fresh coefficients on each step."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F
import triton
import triton.language as tl

from mace_ictc._defaults import DEFAULT_RADIAL_LOWER_A
from mace_ictc.models.adjoint_requirements import required_gradients
from mace_ictc.models.radial_basis import mace_radial_embedding
from ..indexing import wide_offsets
from .polynomial import coordinates, value_and_slope, _values


@dataclass(frozen=True)
class Knots:
    lower: float
    cutoff: float
    scale: float
    intervals: int
    values: torch.Tensor
    slopes: torch.Tensor
    curvatures: torch.Tensor | None
    inverse: torch.Tensor


def prepare(core, *, lower=DEFAULT_RADIAL_LOWER_A, intervals=192, degree=5, bessel_basis=None, fp64=False):
    cutoff = float(core.max_radius)
    if not 0. < lower < cutoff or intervals < 4 or degree not in (3, 5) or core.function_type != "bessel":
        raise ValueError("Expected Bessel interpolation over a positive radial interval")
    if core.polynomial_cutoff_p is None or any(len(layer.fc) != 7 or
            any(layer.fc[i].bias is not None or layer.fc[i].out_features != 64 for i in (0, 2, 4))
            for layer in core.interactions):
        raise ValueError("Expected a polynomial cutoff and three normalized-SiLU layers of width 64")
    sample = next(core.parameters())
    radius = torch.linspace(lower, cutoff, intervals + 1, dtype=torch.float64, device=sample.device)
    dtype = radius.dtype if fp64 else sample.dtype
    half_step = (cutoff - lower) / (2 * intervals)

    def basis(r):
        return mace_radial_embedding(r, r_max=cutoff, number_of_basis=core.number_of_basis,
            function_type="bessel", polynomial_cutoff_p=core.polynomial_cutoff_p,
            sqrt_num_basis_norm=core.radial_sqrt_num_basis, bessel_basis=bessel_basis)

    def slope(r):
        return torch.func.jvp(basis, (r,), (torch.ones_like(r),))[1]

    values, slopes = torch.func.jvp(basis, (radius,), (torch.ones_like(radius),))
    if degree == 5:
        _, curvatures = torch.func.jvp(slope, (radius,), (torch.ones_like(radius),))
        curvatures = (curvatures * half_step**2).to(dtype)
    else:
        curvatures = None
    # The unknowns are ascending powers in the local coordinate [-1, 1].
    equations = radius.new_tensor([
        [1, -1, 1, -1, 1, -1], [1, 1, 1, 1, 1, 1],
        [0, 1, -2, 3, -4, 5], [0, 1, 2, 3, 4, 5],
        [0, 0, 2, -6, 12, -20], [0, 0, 2, 6, 12, 20],
    ])[:degree+1, :degree+1]
    return Knots(lower, cutoff, .5/half_step, intervals, values.to(dtype),
                 (slopes*half_step).to(dtype), curvatures, torch.linalg.inv(equations).to(dtype))


def coefficients(fc, knots):
    """Propagate the knot derivatives needed by the live interpolant."""
    h, dh, ddh = knots.values, knots.slopes, knots.curvatures
    for index in (0, 2, 4):
        weight, scale = fc[index].weight.to(h), fc[index+1]._scale
        inputs = (h, dh) if ddh is None else (h, dh, ddh)
        x, dx, *curvature = F.linear(torch.cat(inputs), weight).chunk(len(inputs))
        s = x.sigmoid()
        product = s * (1 - s)
        first = s + x * product
        h = (x * s) * scale
        dh = (first * dx) * scale
        if curvature:
            second = product * (2 + x * (1 - 2 * s))
            ddh = (first * curvature[0] + second * dx.square()) * scale
    samples = (h[:-1], h[1:], dh[:-1], dh[1:])
    if ddh is not None:
        samples += ddh[:-1], ddh[1:]
    return (knots.inverse @ torch.stack(samples, dim=1)).contiguous()


def projected_coefficients(fc, knots, weight):
    """Apply the live final linear to the polynomial coefficients."""
    hidden = coefficients(fc, knots)
    return F.linear(hidden, weight.to(hidden)).to(weight).contiguous()


@triton.jit
def _derivatives(T, R, I, G, TR, TT, DR, DT, DG, E,
                 INTERVALS: tl.constexpr, SHARDS: tl.constexpr, B: tl.constexpr, DEG: tl.constexpr,
                 MIXED: tl.constexpr, TR_PRESENT: tl.constexpr, TT_PRESENT: tl.constexpr,
                 NEED_R: tl.constexpr, NEED_T: tl.constexpr, NEED_G: tl.constexpr,
                 WIDE: tl.constexpr=False):
    block = tl.program_id(0)
    if WIDE:
        block = block.to(tl.int64)
    edge = block * B + tl.arange(0, B)
    col = tl.arange(0, 64)
    interval = tl.load(I + edge, edge < E, -1)
    if WIDE:
        interval = interval.to(tl.int64)
    r = tl.load(R + edge, edge < E, 0.)
    valid = interval[:, None] >= 0
    g = tl.load(G + edge[:, None]*64 + col[None, :], edge[:, None] < E, 0.)
    tr = tl.load(TR + edge, edge < E, 0.) if TR_PRESENT else tl.full((B,), 0., tl.float32)
    if MIXED:
        if NEED_R or NEED_G:
            value, slope = value_and_slope(T, r, interval, col, 64, DEG, True)
        if NEED_G:
            grad = tr[:, None] * slope
            if TT_PRESENT:
                tangent, _ = value_and_slope(TT, r, interval, col, 64, DEG, False)
                grad += tangent
            tl.store(DG + edge[:, None]*64 + col[None, :], grad, edge[:, None] < E)
        if NEED_R:
            base = T + interval[:, None]*((DEG+1)*64) + col[None, :]
            curvature = (DEG*(DEG-1)) * tl.load(base + DEG*64, valid, 0.)
            for k in tl.static_range(DEG-1, 1, -1):
                curvature = curvature*r[:, None] + k*(k-1) * tl.load(base + k*64, valid, 0.)
            derivative = tr[:, None] * curvature
            if TT_PRESENT:
                _, tangent_slope = value_and_slope(TT, r, interval, col, 64, DEG, True)
                derivative += tangent_slope
            tl.store(DR + edge, tl.sum(g * derivative, axis=1), edge < E)
    elif NEED_R:
        _, slope = value_and_slope(T, r, interval, col, 64, DEG, True)
        tl.store(DR + edge, tl.sum(g * slope, axis=1), edge < E)
    if NEED_T:
        shard = block % SHARDS
        offset = DT + (shard * INTERVALS + interval[:, None])*((DEG+1)*64) + col[None, :]
        power = tl.full((B,), 1., tl.float32)
        if MIXED:
            for k in tl.static_range(1, DEG+1):
                contribution = g * (k * power * tr)[:, None]
                tl.atomic_add(offset + k*64, contribution, valid, sem="relaxed")
                power *= r
        else:
            for k in tl.static_range(DEG+1):
                tl.atomic_add(offset + k*64, g * power[:, None], valid, sem="relaxed")
                power *= r


def _run(r, interval, table, g, *, need_r, need_table, need_g=False, mixed=False,
         tangent_r=None, tangent_table=None):
    dr = torch.empty_like(r) if need_r else None
    dg = table.new_empty(r.numel(), table.size(-1)) if need_g else None
    shards = min(32, max(1, triton.cdiv(r.numel(), 1024)))
    partial = table.new_zeros(shards, *table.shape) if need_table else None
    if r.numel() and (need_r or need_table or need_g):
        _derivatives[(triton.cdiv(r.numel(), 16),)](
            table, r, interval, g.contiguous(),
            r if tangent_r is None else tangent_r.contiguous(),
            table if tangent_table is None else tangent_table.contiguous(),
            r if dr is None else dr, table if partial is None else partial,
            table if dg is None else dg, r.numel(), table.size(0), shards, 16, table.size(1)-1,
            mixed, tangent_r is not None, tangent_table is not None, need_r, need_table, need_g,
            WIDE=wide_offsets(g,partial,dg), num_warps=4)
    return dr, partial.sum(0) if partial is not None else None, dg


class _Adjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, interval, table, grad, need_r, need_table):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(r, interval, table, grad)
        return _run(r, interval, table, grad, need_r=need_r, need_table=need_table)[:2]

    @staticmethod
    def backward(ctx, tangent_r, tangent_table):
        if torch.is_grad_enabled():
            raise RuntimeError("Live interpolation supports second derivatives")
        r, interval, table, grad = ctx.saved_tensors
        nr, nt, ng = required_gradients((r, table, grad),
                                      tuple(ctx.needs_input_grad[i] for i in (0, 2, 3)))
        dr, dt, dg = _run(r, interval, table, grad, mixed=True, tangent_r=tangent_r,
                          tangent_table=tangent_table, need_r=nr, need_table=nt and tangent_r is not None, need_g=ng)
        return dr, None, dt, dg, None, None


class _LiveValues(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, interval, table):
        ctx.save_for_backward(r, interval, table)
        out = table.new_empty(r.numel(), table.size(-1))
        if r.numel():
            _values[(triton.cdiv(r.numel(), 16),)](table, r, interval, out, out,
                                                  r.numel(), 64, table.size(1)-1, False, 16,
                                                  WIDE=wide_offsets(out), num_warps=4)
        return out

    @staticmethod
    def backward(ctx, grad):
        r, interval, table = ctx.saved_tensors
        nr, nt = required_gradients((r, table), (ctx.needs_input_grad[0], ctx.needs_input_grad[2]))
        if torch.is_grad_enabled():
            dr, dt = _Adjoint.apply(r, interval, table, grad, nr, nt)
        else:
            dr, dt, _ = _run(r, interval, table, grad, need_r=nr, need_table=nt)
        return dr, None, dt
