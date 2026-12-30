"""Value, tangent and curvature of live radial activations on the knot grid."""

import torch
from torch.nn import functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


def split_linear_jets(jet, module):
    """Share one promoted live weight without retaining a copied jet stack."""
    weight = module.weight.double()
    bias = None if module.bias is None else module.bias.double()
    return tuple(F.linear(value, weight, bias if index == 0 else None)
                 for index, value in enumerate(jet))


@triton.jit
def _pointwise(X, S, Q, A, B, C, O, P, R, n,
               kind: tl.constexpr, reverse: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    valid = i < n
    x = tl.load(X + i, valid, 0.)
    dx = tl.load(S + i, valid, 0.)
    ddx = tl.load(Q + i, valid, 0.)
    if kind == 0:
        probability = 1.0 / (1.0 + libdevice.exp(-x))
        product = probability * (1.0 - probability)
        symmetry = 1.0 - 2.0 * probability
        y = x * probability
        first = probability + x * product
        second = product * (2.0 + x * symmetry)
        third = product * (3.0 * symmetry + x * (symmetry * symmetry - 2.0 * product))
    else:
        square = x * x
        y = libdevice.tanh(square)
        complement = 1.0 - y * y
        first = 2.0 * x * complement
        second = (2.0 - 8.0 * y * square) * complement
        third = complement * (-24.0 * x * y - 16.0 * x * square * (1.0 - 3.0 * y * y))
    if reverse:
        g0 = tl.load(A + i, valid, 0.)
        g1 = tl.load(B + i, valid, 0.)
        g2 = tl.load(C + i, valid, 0.)
        y = g0*first + g1*second*dx + g2*(third*dx*dx + second*ddx)
        p = g1*first + g2*2.0*second*dx
        q = g2*first
    else:
        p = first*dx
        q = first*ddx + second*dx*dx
    tl.store(O+i, y, valid)
    tl.store(P+i, p, valid)
    tl.store(R+i, q, valid)


@triton.jit
def _normalized(X, S, Q, W, BIAS, V, T, QV, O, P, R, DW, DB,
                width: tl.constexpr, eps: tl.constexpr, has_bias: tl.constexpr,
                reverse: tl.constexpr, block: tl.constexpr, fused_silu: tl.constexpr = False):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    valid = col < width
    i = row * width + col
    x = tl.load(X+i, valid, 0.)
    s = tl.load(S+i, valid, 0.)
    q = tl.load(Q+i, valid, 0.)
    x = tl.where(valid, x-tl.sum(x,0)/width, 0.)
    s = tl.where(valid, s-tl.sum(s,0)/width, 0.)
    q = tl.where(valid, q-tl.sum(q,0)/width, 0.)
    variance = tl.sum(x*x,0)/width + eps
    slope = 2.0*tl.sum(x*s,0)/width
    curve = 2.0*tl.sum(s*s+x*q,0)/width
    inv = libdevice.rsqrt(variance)
    first = -0.5*inv*inv*inv
    second = -1.5*first*inv*inv
    inv_slope = first*slope
    inv_curve = first*curve + second*slope*slope

    y0 = x*inv
    y1 = s*inv + x*inv_slope
    y2 = q*inv + 2.0*s*inv_slope + x*inv_curve
    w = tl.load(W+col, valid, 0.)
    if reverse:
        g0 = tl.load(V+i, valid, 0.)
        g1 = tl.load(T+i, valid, 0.)
        g2 = tl.load(QV+i, valid, 0.)
        if fused_silu:
            bias = tl.load(BIAS+col, valid, 0.) if has_bias else 0.0
            z0, z1, z2 = y0*w+bias, y1*w, y2*w
            probability = 1.0 / (1.0 + libdevice.exp(-z0))
            product = probability * (1.0 - probability)
            symmetry = 1.0 - 2.0 * probability
            first_phi = probability + z0*product
            second_phi = product*(2.0 + z0*symmetry)
            third_phi = product*(3.0*symmetry + z0*(symmetry*symmetry - 2.0*product))
            g0, g1, g2 = (g0*first_phi + g1*second_phi*z1 + g2*(third_phi*z1*z1 + second_phi*z2),
                          g1*first_phi + g2*2.0*second_phi*z1, g2*first_phi)
        tl.store(DW+i, g0*y0+g1*y1+g2*y2, valid)
        if has_bias:
            tl.store(DB+i, g0, valid)
        u0, u1, u2 = g0*w, g1*w, g2*w
        a0 = tl.sum(u0*x+u1*s+u2*q,0)
        a1 = tl.sum(u1*x+2.0*u2*s,0)
        a2 = tl.sum(u2*x,0)
        third = -2.5*second*inv*inv
        v0 = a0*first + a1*second*slope + a2*(second*curve+third*slope*slope)
        v1 = a1*first + a2*2.0*second*slope
        v2 = a2*first
        d0 = (u0*inv + u1*inv_slope + u2*inv_curve) + 2.0*(v0*x+v1*s+v2*q)/width
        d1 = (u1*inv + 2.0*u2*inv_slope) + 2.0*(v1*x+2.0*v2*s)/width
        d2 = u2*inv + 2.0*v2*x/width
        y0 = d0-tl.sum(d0,0)/width
        y1 = d1-tl.sum(d1,0)/width
        y2 = d2-tl.sum(d2,0)/width
    else:
        bias = tl.load(BIAS+col, valid, 0.) if has_bias else 0.0
        y0, y1, y2 = y0*w+bias, y1*w, y2*w
        if fused_silu:
            probability = 1.0 / (1.0 + libdevice.exp(-y0))
            product = probability*(1.0 - probability)
            first_phi = probability + y0*product
            second_phi = product*(2.0 + y0*(1.0 - 2.0*probability))
            y0, y1, y2 = y0*probability, first_phi*y1, first_phi*y2 + second_phi*y1*y1
    tl.store(O+i, y0, valid)
    tl.store(P+i, y1, valid)
    tl.store(R+i, y2, valid)


def _tensors(xs):
    return tuple(torch.empty_like(x) for x in xs)


def _cotangents(xs, gradients):
    return tuple(torch.zeros_like(x) if grad is None else grad.contiguous()
                 for x, grad in zip(xs, gradients, strict=True))


class Pointwise(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, slope, curve, kind):
        xs = tuple(x.contiguous() for x in (value, slope, curve))
        ys = _tensors(xs)
        _pointwise[(triton.cdiv(value.numel(), 128),)](*xs, *xs, *ys, value.numel(), kind, False, 128)
        ctx.save_for_backward(*xs)
        ctx.kind = kind
        ctx.set_materialize_grads(False)
        return ys

    @staticmethod
    def backward(ctx, *gradients):
        xs = ctx.saved_tensors
        result = _tensors(xs)
        _pointwise[(triton.cdiv(xs[0].numel(), 128),)](*xs, *_cotangents(xs, gradients), *result,
                                                     xs[0].numel(), ctx.kind, True, 128)
        return *result, None


class LayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, slope, curve, weight, bias, eps):
        xs = tuple(x.contiguous() for x in (value, slope, curve))
        ys = _tensors(xs)
        rows, width = value.shape
        shift = weight if bias is None else bias
        _normalized[(rows,)](*xs, weight, shift, *xs, *ys, shift, shift, width, eps,
                              bias is not None, False, triton.next_power_of_2(width))
        ctx.save_for_backward(*xs, weight)
        ctx.has_bias, ctx.eps = bias is not None, eps
        ctx.set_materialize_grads(False)
        return ys

    @staticmethod
    def backward(ctx, *gradients):
        x, s, q, weight = ctx.saved_tensors
        xs = x, s, q
        result = _tensors(xs)
        rows, width = x.shape
        dw = torch.empty_like(x)
        db = torch.empty_like(x) if ctx.has_bias else dw
        _normalized[(rows,)](*xs, weight, weight, *_cotangents(xs, gradients), *result, dw, db, width,
                              ctx.eps, ctx.has_bias, True, triton.next_power_of_2(width))
        return *result, dw.sum(0), db.sum(0) if ctx.has_bias else None, None


class NormalizedSiLU(torch.autograd.Function):
    """Keep only normalization inputs for the unchanged affine-LN/SiLU jets."""

    @staticmethod
    def forward(ctx, value, slope, curve, weight, bias, eps, single_warp=False):
        xs = tuple(x.contiguous() for x in (value, slope, curve))
        ys = _tensors(xs)
        rows, width = value.shape
        shift = weight if bias is None else bias
        ctx.warps = 1 if single_warp and width == 64 else 4
        _normalized[(rows,)](*xs, weight, shift, *xs, *ys, shift, shift, width, eps,
                            bias is not None, False, triton.next_power_of_2(width), True, num_warps=ctx.warps)
        ctx.save_for_backward(*xs, weight, shift)
        ctx.has_bias, ctx.eps = bias is not None, eps
        ctx.set_materialize_grads(False)
        return ys

    @staticmethod
    def backward(ctx, *gradients):
        x, s, q, weight, shift = ctx.saved_tensors
        xs = x, s, q
        result = _tensors(xs)
        rows, width = x.shape
        dw = torch.empty_like(x)
        db = torch.empty_like(x) if ctx.has_bias else dw
        _normalized[(rows,)](*xs, weight, shift, *_cotangents(xs, gradients), *result, dw, db, width,
                            ctx.eps, ctx.has_bias, True, triton.next_power_of_2(width), True, num_warps=ctx.warps)
        grads = (*result, dw.sum(0), db.sum(0) if ctx.has_bias else None, None)
        return (*grads, None) if len(ctx.needs_input_grad) == 7 else grads
