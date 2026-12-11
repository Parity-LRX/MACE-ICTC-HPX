"""Density-normalized messages with explicit first and mixed pullbacks.

The denominator is computed by the caller from the live density, beta and
alpha. Only the broad message operations are fused; canonical parameter
ownership and the scalar denominator's autograd graph remain unchanged.
"""

import torch
import triton
import triton.language as tl

from mace_ictc.models.indexing import wide_offsets


@triton.jit
def _divide(x, y):
    if x.dtype == tl.float32:
        return tl.div_rn(x, y)
    return x / y


@triton.jit
def _forward(X, D, R, O, count, width: tl.constexpr, block: tl.constexpr, wide: tl.constexpr):
    task = tl.program_id(0)
    if wide:
        task = task.to(tl.int64)
    index = task * block + tl.arange(0, block)
    valid = index < count
    x = tl.load(X + index, valid, 0.)
    d = tl.load(D + index // width, valid, 1.)
    r = tl.load(R + index, valid, 0.)
    tl.store(O + index, _divide(x, d) + r, valid)


@triton.jit
def _first(X, D, V, DX, PARTIAL, width: tl.constexpr, tiles: tl.constexpr,
           block: tl.constexpr, wide: tl.constexpr):
    task = tl.program_id(0)
    if wide:
        task = task.to(tl.int64)
    row = task // tiles
    col = task % tiles * block + tl.arange(0, block)
    index = row * width + col
    valid = col < width
    x = tl.load(X + index, valid, 0.)
    v = tl.load(V + index, valid, 0.)
    d = tl.load(D + row)
    dx = _divide(v, d)
    dd = _divide(-v * _divide(x, d), d)
    tl.store(DX + index, dx, valid)
    tl.store(PARTIAL + task, tl.sum(tl.where(valid, dd, 0.), 0))


@triton.jit
def _mixed(X, D, V, TX, TD, DX, DD, DV, width: tl.constexpr, tiles: tl.constexpr,
           has_tx: tl.constexpr, has_td: tl.constexpr, block: tl.constexpr, wide: tl.constexpr):
    task = tl.program_id(0)
    if wide:
        task = task.to(tl.int64)
    row = task // tiles
    col = task % tiles * block + tl.arange(0, block)
    index = row * width + col
    valid = col < width
    x = tl.load(X + index, valid, 0.)
    v = tl.load(V + index, valid, 0.)
    d = tl.load(D + row)
    tx = tl.load(TX + index, valid, 0.) if has_tx else 0.
    td = tl.load(TD + row) if has_td else 0.
    vd, xd = _divide(v, d), _divide(x, d)
    dx = _divide(-vd * td, d)
    dv = _divide(tx - xd * td, d)
    dd = _divide(vd * (2. * xd * td - tx), d)
    tl.store(DX + index, dx, valid)
    tl.store(DV + index, dv, valid)
    tl.store(DD + task, tl.sum(tl.where(valid, dd, 0.), 0))


class _NormalizationAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, message, denominator, gradient):
        ctx.save_for_backward(message, denominator, gradient)
        ctx.set_materialize_grads(False)
        rows, width = message.shape
        tiles = triton.cdiv(width, 1024)
        dx = torch.empty_like(message)
        partial = message.new_empty((rows, tiles))
        _first[(rows * tiles,)](message, denominator, gradient, dx, partial, width, tiles, 1024,
                                wide_offsets(message, denominator, gradient, dx), enable_fp_fusion=False)
        return dx, partial.sum(1, keepdim=True)

    @staticmethod
    def backward(ctx, tangent_message, tangent_denominator):
        message, denominator, gradient = ctx.saved_tensors
        # Ordinary expressions retain higher-order differentiation on request;
        # the training force-loss backward uses the fused mixed pullback below.
        if torch.is_grad_enabled():
            tm = torch.zeros_like(message) if tangent_message is None else tangent_message
            td = torch.zeros_like(denominator) if tangent_denominator is None else tangent_denominator
            vd, xd = gradient / denominator, message / denominator
            return (-vd * td / denominator,
                    (vd * (2 * xd * td - tm) / denominator).sum(1, keepdim=True),
                    (tm - xd * td) / denominator)
        rows, width = message.shape
        tiles = triton.cdiv(width, 1024)
        dx, dv = torch.empty_like(message), torch.empty_like(gradient)
        partial = message.new_empty((rows, tiles))
        tm = message if tangent_message is None else tangent_message.contiguous()
        td = denominator if tangent_denominator is None else tangent_denominator.contiguous()
        _mixed[(rows * tiles,)](message, denominator, gradient, tm, td, dx, partial, dv, width, tiles,
                                tangent_message is not None, tangent_denominator is not None, 1024,
                                wide_offsets(message, denominator, gradient, tm, td, dx, dv),
                                enable_fp_fusion=False)
        return dx, partial.sum(1, keepdim=True), dv


class _Normalization(torch.autograd.Function):
    @staticmethod
    def forward(ctx, message, denominator, residual):
        ctx.save_for_backward(message, denominator)
        output = torch.empty_like(message)
        _forward[(triton.cdiv(message.numel(), 256),)](
            message, denominator, residual, output, message.numel(), message.size(1), 256,
            wide_offsets(message, denominator, residual, output), enable_fp_fusion=False)
        return output

    @staticmethod
    def backward(ctx, gradient):
        message, denominator = ctx.saved_tensors
        gradient = gradient.contiguous()
        dx, dd = _NormalizationAdjoint.apply(message, denominator, gradient)
        return dx, dd, gradient


def normalize_message(message, denominator, residual):
    """Evaluate message / denominator + residual with live mixed derivatives."""
    if (message.ndim != 2 or denominator.shape != (len(message), 1)
            or residual.shape != message.shape or not message.is_cuda
            or denominator.device != message.device or residual.device != message.device
            or message.dtype not in (torch.float32, torch.float64)
            or denominator.dtype != message.dtype or residual.dtype != message.dtype):
        raise ValueError("Expected CUDA messages/residuals [nodes, features] and denominators [nodes, 1] with one floating dtype")
    return _Normalization.apply(message.contiguous(), denominator.contiguous(), residual.contiguous())
