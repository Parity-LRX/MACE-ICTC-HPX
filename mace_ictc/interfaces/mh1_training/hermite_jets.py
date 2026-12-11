"""Build occupied Hermite rows and their fixed-envelope pullback directly."""

import torch
import triton
import triton.language as tl


@triton.jit
def _coefficients(V, S, Q, C0, C1, C2, LO, HI, INV, OUT, cells,
                  width: tl.constexpr, constant: tl.constexpr, block: tl.constexpr):
    total: tl.constexpr = width + constant
    i = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    cell, col = i // total, i % total
    valid = cell < cells
    lo = tl.load(LO+cell, valid, 0)
    hi = tl.load(HI+cell, valid, 0)
    x0 = tl.load(V+lo*width+col, valid & (col < width), 0.)
    x1 = tl.load(V+hi*width+col, valid & (col < width), 0.)
    if constant:
        x0, x1 = tl.where(col == width, 1.0, x0), tl.where(col == width, 1.0, x1)
    s0 = tl.load(S+lo*width+col, valid & (col < width), 0.)
    s1 = tl.load(S+hi*width+col, valid & (col < width), 0.)
    q0 = tl.load(Q+lo*width+col, valid & (col < width), 0.)
    q1 = tl.load(Q+hi*width+col, valid & (col < width), 0.)
    c00, c01 = tl.load(C0+lo, valid, 0.), tl.load(C0+hi, valid, 0.)
    c10, c11 = tl.load(C1+lo, valid, 0.), tl.load(C1+hi, valid, 0.)
    c20, c21 = tl.load(C2+lo, valid, 0.), tl.load(C2+hi, valid, 0.)
    d0, d1 = x0*c00, x1*c01
    d2, d3 = s0*c00+x0*c10, s1*c01+x1*c11
    d4, d5 = q0*c00+2.0*s0*c10+x0*c20, q1*c01+2.0*s1*c11+x1*c21
    for k in tl.static_range(6):
        y = (tl.load(INV+k*6)*d0 + tl.load(INV+k*6+1)*d1
             + tl.load(INV+k*6+2)*d2 + tl.load(INV+k*6+3)*d3
             + tl.load(INV+k*6+4)*d4 + tl.load(INV+k*6+5)*d5)
        tl.store(OUT+(cell*6+k)*total+col, y, valid)


@triton.jit
def _pullback(G, C0, C1, C2, LOW_CELL, HIGH_CELL, INV, DV, DS, DQ, nodes,
              width: tl.constexpr, total: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    node, col = i // width, i % width
    valid = node < nodes
    c0 = tl.load(C0+node, valid, 0.)
    c1 = tl.load(C1+node, valid, 0.)
    c2 = tl.load(C2+node, valid, 0.)
    dv = tl.full((block,), 0., tl.float64)
    ds = tl.full((block,), 0., tl.float64)
    dq = tl.full((block,), 0., tl.float64)
    # A knot occurs in at most one occupied cell on either side. Gather both
    # pullbacks directly, avoiding repeated FP64 scatter reductions.
    for side in tl.static_range(2):
        cell = tl.load(LOW_CELL+node, valid, -1) if side == 0 else tl.load(HIGH_CELL+node, valid, -1)
        active = valid & (cell >= 0)
        a0 = tl.full((block,), 0., tl.float64)
        a1 = tl.full((block,), 0., tl.float64)
        a2 = tl.full((block,), 0., tl.float64)
        for k in tl.static_range(6):
            g = tl.load(G+(cell*6+k)*total+col, active, 0.).to(tl.float64)
            a0 += g*tl.load(INV+k*6+side)
            a1 += g*tl.load(INV+k*6+2+side)
            a2 += g*tl.load(INV+k*6+4+side)
        dv += a0*c0 + a1*c1 + a2*c2
        ds += a1*c0 + a2*2.0*c1
        dq += a2*c0
    tl.store(DV+i, dv, valid)
    tl.store(DS+i, ds, valid)
    tl.store(DQ+i, dq, valid)


class ProductCoefficients(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, slope, curve, c0, c1, c2, lower, upper, lower_cell, upper_cell, inverse, constant):
        xs = tuple(x.contiguous() for x in (value, slope, curve))
        inverse = inverse.contiguous()
        nodes, width = value.shape
        cells, total = lower.numel(), width+int(constant)
        result = torch.empty((cells, 6, total), device=value.device, dtype=torch.float32)
        _coefficients[(triton.cdiv(cells*total, 128),)](*xs, c0, c1, c2, lower, upper, inverse,
                                                       result, cells, width, constant, 128)
        # The fixed envelope makes this operation linear in the live jets.
        # Its backward therefore needs no saved learned values.
        ctx.save_for_backward(c0, c1, c2, lower_cell, upper_cell, inverse)
        ctx.shape, ctx.dtype, ctx.total = (nodes, width), value.dtype, total
        return result

    @staticmethod
    def backward(ctx, gradient):
        c0, c1, c2, lower_cell, upper_cell, inverse = ctx.saved_tensors
        result = tuple(torch.empty(ctx.shape, device=gradient.device, dtype=ctx.dtype) for _ in range(3))
        nodes, width = ctx.shape
        _pullback[(triton.cdiv(nodes*width, 128),)](gradient.contiguous(), c0, c1, c2, lower_cell, upper_cell,
                                                 inverse, *result, nodes, width, ctx.total, 128)
        return *result, *(None,) * 9
