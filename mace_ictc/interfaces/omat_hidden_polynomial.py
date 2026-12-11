# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""FP64 hidden-polynomial evaluation with FP32 per-bond neural consumers.

Coefficients stay FP64 through ordinary and mixed pullbacks. Horner values are
cast once, at the hidden output, so a live FP32 final projection can use the
existing paired Message. Coordinates are already local interval coordinates;
no radial half-width factor belongs in this primitive. Production supports
through second derivatives; the explicit Torch backend remains differentiable.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from ..models.adjoint_requirements import required_gradients


@triton.jit
def _jets(C, r, cell, channel, active, WIDTH: tl.constexpr,
          SLOPE: tl.constexpr, CURVE: tl.constexpr):
    address = C + cell[:, None].to(tl.int64)*6*WIDTH + channel[None, :]
    value = tl.load(address+5*WIDTH, active, 0.)
    slope = tl.full(value.shape, 0., tl.float64)
    curve = tl.full(value.shape, 0., tl.float64)
    for degree in tl.static_range(4, -1, -1):
        if CURVE:
            curve = curve*r[:, None] + 2.*slope
        if SLOPE or CURVE:
            slope = slope*r[:, None] + value
        value = value*r[:, None] + tl.load(address+degree*WIDTH, active, 0.)
    return value, slope, curve


@triton.jit
def _evaluate(C, X, INDEX, GH, OUT, E, CELLS, WIDTH: tl.constexpr,
              GEOMETRY: tl.constexpr, B: tl.constexpr, H: tl.constexpr):
    edge = tl.program_id(0).to(tl.int64)*B + tl.arange(0, B)
    channel = tl.arange(0, H)
    cell = tl.load(INDEX+edge, edge < E, -1).to(tl.int64)
    inside = (edge < E) & (cell >= 0) & (cell < CELLS)
    active = inside[:, None] & (channel[None, :] < WIDTH)
    r = tl.load(X+edge, inside, 0.).to(tl.float64)
    value, slope, _ = _jets(C, r, tl.maximum(cell, 0), channel, active, WIDTH, GEOMETRY, False)
    if GEOMETRY:
        gradient = tl.load(GH+edge[:, None]*WIDTH+channel[None, :], active, 0.).to(tl.float64)
        tl.store(OUT+edge, tl.sum(gradient*slope, 1), edge < E)
    else:
        tl.store(OUT+edge[:, None]*WIDTH+channel[None, :], value,
                 (edge[:, None] < E) & (channel[None, :] < WIDTH))


@triton.jit
def _scatter(X, INDEX, GH, DC, E, CELLS, WIDTH: tl.constexpr, B: tl.constexpr):
    offset = tl.program_id(0).to(tl.int64)*B + tl.arange(0, B)
    edge, channel = offset // WIDTH, offset % WIDTH
    cell = tl.load(INDEX+edge, edge < E, -1).to(tl.int64)
    active = (edge < E) & (cell >= 0) & (cell < CELLS)
    r = tl.load(X+edge, active, 0.).to(tl.float64)
    gradient = tl.load(GH+offset, active, 0.).to(tl.float64)
    power = tl.full((B,), 1., tl.float64)
    address = DC + tl.maximum(cell, 0)*6*WIDTH + channel
    for degree in tl.static_range(6):
        tl.atomic_add(address+degree*WIDTH, gradient*power, active, sem="relaxed")
        power *= r


@triton.jit
def _mixed(C, X, INDEX, GH, TX, DC, DX, DGH, E, CELLS, WIDTH: tl.constexpr,
           NEED_C: tl.constexpr, NEED_X: tl.constexpr, NEED_GH: tl.constexpr,
           B: tl.constexpr, H: tl.constexpr):
    edge = tl.program_id(0).to(tl.int64)*B + tl.arange(0, B)
    channel = tl.arange(0, H)
    cell = tl.load(INDEX+edge, edge < E, -1).to(tl.int64)
    inside = (edge < E) & (cell >= 0) & (cell < CELLS)
    active = inside[:, None] & (channel[None, :] < WIDTH)
    r = tl.load(X+edge, inside, 0.).to(tl.float64)
    tangent = tl.load(TX+edge, inside, 0.).to(tl.float64)
    gradient = tl.load(GH+edge[:, None]*WIDTH+channel[None, :], active, 0.).to(tl.float64)
    if NEED_GH or NEED_X:
        _, slope, curve = _jets(C, r, tl.maximum(cell, 0), channel, active, WIDTH, True, NEED_X)
        if NEED_GH:
            tl.store(DGH+edge[:, None]*WIDTH+channel[None, :], tangent[:, None]*slope,
                     (edge[:, None] < E) & (channel[None, :] < WIDTH))
        if NEED_X:
            tl.store(DX+edge, tangent*tl.sum(gradient*curve, 1), edge < E)
    if NEED_C:
        address = DC + tl.maximum(cell, 0)[:, None]*6*WIDTH + channel[None, :]
        weighted = tangent[:, None]*gradient
        power = tl.full((B,), 1., tl.float64)
        for degree in tl.static_range(1, 6):
            tl.atomic_add(address+degree*WIDTH, (weighted*degree)*power[:, None], active, sem="relaxed")
            power *= r


def _launch_shape(width):
    padded = triton.next_power_of_2(width)
    block = 4 if padded <= 256 else 1
    return block, padded


def _values(coefficients, coordinate, index):
    edges, width = coordinate.numel(), coefficients.size(2)
    output = coordinate.new_empty((edges, width))
    if edges:
        block, padded = _launch_shape(width)
        _evaluate[(triton.cdiv(edges, block),)](coefficients, coordinate, index, output, output,
            edges, coefficients.size(0), width, False, block, padded, enable_fp_fusion=False)
    return output


def _geometry_gradient(coefficients, coordinate, index, gradient):
    output = torch.empty_like(coordinate)
    if coordinate.numel():
        block, padded = _launch_shape(coefficients.size(2))
        _evaluate[(triton.cdiv(coordinate.numel(), block),)](coefficients, coordinate, index, gradient, output,
            coordinate.numel(), coefficients.size(0), coefficients.size(2), True, block, padded,
            enable_fp_fusion=False)
    return output


def _coefficient_gradient(coordinate, index, gradient, cells):
    width = gradient.size(1)
    output = torch.zeros((cells, 6, width), dtype=torch.float64, device=coordinate.device)
    if coordinate.numel():
        _scatter[(triton.cdiv(coordinate.numel()*width, 256),)](coordinate, index, gradient, output,
            coordinate.numel(), cells, width, 256, enable_fp_fusion=False)
    return output


def _geometry_mixed(coefficients, coordinate, index, gradient, tangent, needed):
    nc, nx, ng = needed
    dc = torch.zeros_like(coefficients) if nc else None
    dx = torch.empty_like(coordinate) if nx else None
    dg = torch.empty_like(gradient) if ng else None
    if coordinate.numel() and any(needed):
        block, padded = _launch_shape(coefficients.size(2))
        _mixed[(triton.cdiv(coordinate.numel(), block),)](coefficients, coordinate, index, gradient, tangent,
            coefficients if dc is None else dc, coordinate if dx is None else dx, gradient if dg is None else dg,
            coordinate.numel(), coefficients.size(0), coefficients.size(2), nc, nx, ng, block, padded,
            enable_fp_fusion=False)
    return dc, dx, dg


class _GeometryAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coefficients, coordinate, index, gradient):
        ctx.set_materialize_grads(False)
        # Save the live incoming hidden gradient: its graph carries the paired
        # mixed contribution, separately from the direct FP64 coefficient term.
        ctx.save_for_backward(coefficients, coordinate, index, gradient)
        return _geometry_gradient(coefficients, coordinate, index, gradient)

    @staticmethod
    def backward(ctx, tangent):
        if torch.is_grad_enabled():
            raise RuntimeError("Hidden polynomial production supports through second derivatives")
        if tangent is None:
            return (None,)*4
        coefficients, coordinate, index, gradient = ctx.saved_tensors
        needed = required_gradients((coefficients, coordinate, gradient),
                                    tuple(ctx.needs_input_grad[i] for i in (0, 1, 3)))
        dc, dx, dg = _geometry_mixed(coefficients, coordinate, index, gradient, tangent.contiguous(), needed)
        return dc, dx, None, dg


class _CoefficientAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coordinate, index, gradient, cells):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(coordinate, index, gradient)
        return _coefficient_gradient(coordinate, index, gradient, cells)

    @staticmethod
    def backward(ctx, tangent):
        if torch.is_grad_enabled():
            raise RuntimeError("Hidden polynomial production supports through second derivatives")
        if tangent is None:
            return (None,)*4
        coordinate, index, gradient = ctx.saved_tensors
        nx, ng = required_gradients((coordinate, gradient), (ctx.needs_input_grad[0], ctx.needs_input_grad[2]))
        tangent = tangent.contiguous()
        dx = _geometry_gradient(tangent, coordinate, index, gradient) if nx else None
        dg = _values(tangent, coordinate, index) if ng else None
        return dx, None, dg, None


class _HiddenPolynomial(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coefficients, coordinate, index):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(coefficients, coordinate, index)
        return _values(coefficients, coordinate, index)

    @staticmethod
    def backward(ctx, gradient):
        if gradient is None:
            return (None,)*3
        coefficients, coordinate, index = ctx.saved_tensors
        nc, nx = required_gradients((coefficients, coordinate), ctx.needs_input_grad[:2])
        gradient = gradient.contiguous()
        if torch.is_grad_enabled():
            dc = _CoefficientAdjoint.apply(coordinate, index, gradient, coefficients.size(0)) if nc else None
            dx = _GeometryAdjoint.apply(coefficients, coordinate, index, gradient) if nx else None
        else:
            dc = _coefficient_gradient(coordinate, index, gradient, coefficients.size(0)) if nc else None
            dx = _geometry_gradient(coefficients, coordinate, index, gradient) if nx else None
        return dc, dx, None


def _torch_values(coefficients, coordinate, index):
    cells = coefficients.size(0)
    valid = (index >= 0) & (index < cells)
    radius = torch.where(valid, coordinate.double(), 0.)[:, None]
    if not cells:
        # Keep both empty-bank and coordinate gradients defined in the oracle.
        return (coefficients.sum()*0. + radius.expand(-1, coefficients.size(2))*0.).float()
    rows = coefficients.index_select(0, index.long().clamp(0, cells-1))
    value = rows[:, 5]
    for degree in range(4, -1, -1):
        value = value*radius + rows[:, degree]
    return torch.where(valid[:, None], value, 0.).float()


def hidden_polynomial(coefficients, coordinate, index, *, backend="triton"):
    """Evaluate ``C64[cells,6,H]`` at local ``x32[E]`` as ``h32[E,H]``.

    Negative cell indices mask the complete value and both derivative orders
    to zero. Out-of-bank indices are masked as well. Index storage may be
    int32/int64; all device address arithmetic is int64. No interpolation,
    projection, learned activation or optimizer state is cached here.
    ``backend='torch'`` provides the same FP64-Horner/FP32-hidden arithmetic
    using ordinary differentiable Torch operators for primitive verification.
    """
    if coefficients.ndim != 3 or coefficients.size(1) != 6 or coefficients.size(2) < 1:
        raise ValueError("Expected hidden coefficients [cells,6,H] with H positive")
    if coefficients.dtype != torch.float64 or coordinate.dtype != torch.float32:
        raise ValueError("Hidden polynomial requires FP64 coefficients and FP32 coordinates")
    if coordinate.ndim != 1 or index.ndim != 1 or index.shape != coordinate.shape:
        raise ValueError("Expected equally sized coordinate and cell-index vectors")
    if index.dtype not in (torch.int32, torch.int64):
        raise ValueError("Hidden polynomial indices must be int32 or int64")
    if coefficients.device != coordinate.device or index.device != coordinate.device:
        raise ValueError("Hidden polynomial inputs must share a device")
    if backend == "torch":
        return _torch_values(coefficients, coordinate, index)
    if backend != "triton":
        raise ValueError("Hidden polynomial backend must be triton or torch")
    if not coefficients.is_cuda:
        raise ValueError("Production hidden polynomial requires CUDA")
    return _HiddenPolynomial.apply(coefficients.contiguous(), coordinate.contiguous(), index.contiguous())


__all__ = ["hidden_polynomial"]
