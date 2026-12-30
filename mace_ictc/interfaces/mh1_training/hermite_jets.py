"""Build occupied Hermite rows and their fixed-envelope pullback directly."""

import math
from typing import NamedTuple

import torch
import triton
import triton.language as tl


@triton.jit
def _coefficients(V, S, Q, C0, C1, C2, LO, HI, INV, OUT, cells, CODE, SIGN,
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
    if CODE is not None:
        encoded = tl.load(CODE+cell, valid, 0)
        shared = encoded & 1
        base = (encoded // 2) * 3
        INV = INV + 36 * tl.load(SIGN+cell, valid, 0)
    for k in tl.static_range(6):
        y = (tl.load(INV+k*6)*d0 + tl.load(INV+k*6+1)*d1
             + tl.load(INV+k*6+2)*d2 + tl.load(INV+k*6+3)*d3
             + tl.load(INV+k*6+4)*d4 + tl.load(INV+k*6+5)*d5)
        if CODE is None:
            tl.store(OUT+(cell*6+k)*total+col, y, valid)
        else:
            row = base+k+(3*shared if k>=3 else 0)
            tl.store(OUT+row*total+col, y, valid & ((shared==0) | (k>=3)))


@triton.jit
def _pullback(G, C0, C1, C2, LOW_CELL, HIGH_CELL, INV, DV, DS, DQ, nodes, CODE, SIGN,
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
        if CODE is None:
            inv = INV
        else:
            encoded = tl.load(CODE+cell, active, 0)
            shared = encoded & 1
            base = (encoded // 2) * 3
            inv = INV + 36 * tl.load(SIGN+cell, active, 0)
        for k in tl.static_range(6):
            if CODE is None:
                g = tl.load(G+(cell*6+k)*total+col, active, 0.).to(tl.float64)
            else:
                # The even cell owns the cotangent of the three shared rows.
                row = base+k+(3*shared if k>=3 else 0)
                g = tl.load(G+row*total+col, active & ((shared==0) | (k>=3)), 0.).to(tl.float64)
            a0 += g*tl.load(inv+k*6+side)
            a1 += g*tl.load(inv+k*6+2+side)
            a2 += g*tl.load(inv+k*6+4+side)
        dv += a0*c0 + a1*c1 + a2*c2
        ds += a1*c0 + a2*2.0*c1
        dq += a2*c0
    tl.store(DV+i, dv, valid)
    tl.store(DS+i, ds, valid)
    tl.store(DQ+i, dq, valid)


class ProductCoefficients(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, slope, curve, c0, c1, c2, lower, upper, lower_cell, upper_cell, inverse, constant,
                adjacent=None):
        xs = tuple(x.contiguous() for x in (value, slope, curve))
        inverse = inverse.contiguous()
        nodes, width = value.shape
        cells, total = lower.numel(), width+int(constant)
        if adjacent is None:
            code = sign = None
            result = torch.empty((cells, 6, total), device=value.device, dtype=torch.float32)
        else:
            code, sign, inverse = adjacent.code, adjacent.sign, adjacent.inverse
            # A trailing half-cell of padding is allowed. Its gradient is zero.
            result = torch.zeros((adjacent.size, 6, total), device=value.device, dtype=torch.float32)
        _coefficients[(triton.cdiv(cells*total, 128),)](*xs, c0, c1, c2, lower, upper, inverse,
                                                       result, cells, code, sign, width, constant, 128)
        # The fixed envelope makes this operation linear in the live jets.
        # Its backward therefore needs no saved learned values.
        ctx.save_for_backward(c0, c1, c2, lower_cell, upper_cell, inverse, code, sign)
        ctx.shape, ctx.dtype, ctx.total = (nodes, width), value.dtype, total
        return result

    @staticmethod
    def backward(ctx, gradient):
        c0, c1, c2, lower_cell, upper_cell, inverse, code, sign = ctx.saved_tensors
        result = tuple(torch.empty(ctx.shape, device=gradient.device, dtype=ctx.dtype) for _ in range(3))
        nodes, width = ctx.shape
        _pullback[(triton.cdiv(nodes*width, 128),)](gradient.contiguous(), c0, c1, c2, lower_cell, upper_cell,
                                                 inverse, *result, nodes, code, sign, width, ctx.total, 128)
        return *result, *(None,) * (len(ctx.needs_input_grad)-3)


class AdjacentLayout(NamedTuple):
    coordinate: torch.Tensor
    index: torch.Tensor
    inverse: torch.Tensor
    code: torch.Tensor
    sign: torch.Tensor
    size: int


def adjacent_layout(grid, width):
    """Select paired quintics only for large, sufficiently contiguous tables.

    Even intervals use u=x-1 and odd intervals u=x+1, with du/dx=1.
    Neighboring cells of the same ordered pair then share their value, slope
    and half-curvature at u=0. The two independent tails retain degrees 3–5.
    Code units are three rows. Its low bit skips the even cell's tail.
    """
    count = grid.cell_count
    if (not 0 < count < (1 << 28) or count * 6 * width * 4 <= (48 << 20)
            or any(t.requires_grad for t in grid.envelope)):
        return None
    if hasattr(grid, "_adjacent_layout"):
        return grid._adjacent_layout
    cells = grid.cells
    sign = (cells % grid.intervals) & 1
    shared = sign * ((cells - cells.roll(1)) == 1)
    removed = int(shared.sum()) // 2
    if 10 * removed < count:
        grid._adjacent_layout = None
        return None
    base = 2 * torch.arange(count, device=cells.device) - shared.cumsum(0) - shared
    code = 2 * base + shared
    transform = grid.inverse.new_tensor([
        [[0 if j < k else math.comb(j, k) * offset ** (j-k) for j in range(6)] for k in range(6)]
        for offset in (1, -1)])
    inverse = (transform @ grid.inverse).contiguous()
    old = grid.index.long()
    address = old.clamp_min(0)
    index = torch.where(old < 0, -1, code.index_select(0, address)).int()
    coordinate = grid.coordinate + (2 * sign.index_select(0, address) - 1).float()
    # The occupied view belongs to this forward only and is never rebound.
    grid._adjacent_layout = AdjacentLayout(coordinate, index, inverse, code, sign, count - removed)
    return grid._adjacent_layout
