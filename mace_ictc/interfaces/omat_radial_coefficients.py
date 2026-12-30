# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""FP64 Hermite construction and bounded live canonical projection.

Narrow hidden coefficients remain FP64. The projected consumer receives FP32
coefficients by default, without a complete wide FP64 output bank. Construction
and six-term cotangent cancellation stay FP64. Nothing learned is retained
beyond the current autograd graph.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F
import triton
import triton.language as tl


DEFAULT_CHUNK_BYTES = 256 << 20


@triton.jit
def _hermite_rows(V, S, Q, LOWER, UPPER, INVERSE, OUT, cells,
                  WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    cell, col = i // WIDTH, i % WIDTH
    valid = cell < cells
    lo = tl.load(LOWER + cell, valid, 0)
    hi = tl.load(UPPER + cell, valid, 0)
    v0, v1 = tl.load(V + lo*WIDTH + col, valid, 0.), tl.load(V + hi*WIDTH + col, valid, 0.)
    s0, s1 = tl.load(S + lo*WIDTH + col, valid, 0.), tl.load(S + hi*WIDTH + col, valid, 0.)
    q0, q1 = tl.load(Q + lo*WIDTH + col, valid, 0.), tl.load(Q + hi*WIDTH + col, valid, 0.)
    for degree in tl.static_range(6):
        value = (tl.load(INVERSE+degree*6)*v0 + tl.load(INVERSE+degree*6+1)*v1
                 + tl.load(INVERSE+degree*6+2)*s0 + tl.load(INVERSE+degree*6+3)*s1
                 + tl.load(INVERSE+degree*6+4)*q0 + tl.load(INVERSE+degree*6+5)*q1)
        tl.store(OUT + (cell*6+degree)*WIDTH + col, value, valid)


@triton.jit
def _jet_pullback(G, LOWER_CELL, UPPER_CELL, INVERSE, DV, DS, DQ, nodes,
                   WIDTH: tl.constexpr, NEED_V: tl.constexpr, NEED_S: tl.constexpr,
                   NEED_Q: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    node, col = i // WIDTH, i % WIDTH
    valid = node < nodes
    dv = tl.full((BLOCK,), 0., tl.float64)
    ds = tl.full((BLOCK,), 0., tl.float64)
    dq = tl.full((BLOCK,), 0., tl.float64)
    for side in tl.static_range(2):
        cell = tl.load(LOWER_CELL+node, valid, -1) if side == 0 else tl.load(UPPER_CELL+node, valid, -1)
        active = valid & (cell >= 0)
        for degree in tl.static_range(6):
            gradient = tl.load(G+(cell*6+degree)*WIDTH+col, active, 0.)
            if NEED_V:
                dv += gradient * tl.load(INVERSE+degree*6+side)
            if NEED_S:
                ds += gradient * tl.load(INVERSE+degree*6+2+side)
            if NEED_Q:
                dq += gradient * tl.load(INVERSE+degree*6+4+side)
    if NEED_V:
        tl.store(DV+i, dv, valid)
    if NEED_S:
        tl.store(DS+i, ds, valid)
    if NEED_Q:
        tl.store(DQ+i, dq, valid)


def _endpoints(jets, lower, upper):
    return torch.stack(tuple(value.index_select(0, side)
                             for value in jets for side in (lower, upper)), dim=1)


def _coefficients(jets, lower, upper, inverse):
    if not jets[0].is_cuda:
        return inverse @ _endpoints(jets, lower, upper)
    width, cells = jets[0].size(1), lower.numel()
    output = torch.empty((cells, 6, width), dtype=torch.float64, device=jets[0].device)
    if cells:
        _hermite_rows[(triton.cdiv(cells*width, 128),)](
            *(x.contiguous() for x in jets), lower, upper, inverse.contiguous(), output, cells, width, 128)
    return output


class _HermiteCoefficients(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, slope, curve, lower, upper, inverse):
        ctx.set_materialize_grads(False)
        # This map is linear in the jets. Its pullback needs only fixed knot
        # metadata and shape, rather than any saved learned jet activation.
        ctx.save_for_backward(lower, upper, inverse)
        ctx.shape = value.shape
        return _coefficients((value, slope, curve), lower, upper, inverse)

    @staticmethod
    def backward(ctx, gradient):
        if gradient is None:
            return (None,)*6
        lower, upper, inverse = ctx.saved_tensors
        needed = ctx.needs_input_grad[:3]
        if torch.is_grad_enabled() or not gradient.is_cuda:
            # A differentiable FP64 VJP also supplies primitive gradgrad and
            # live nonlinear-consumer checks without detaching the cotangent.
            endpoints = inverse.T @ gradient
            results = tuple((gradient.new_zeros(ctx.shape)
                .index_add(0, lower, endpoints[:, 2*part])
                .index_add(0, upper, endpoints[:, 2*part+1])) if need else None
                for part, need in enumerate(needed))
        else:
            nodes, width = ctx.shape
            results = tuple(gradient.new_empty(ctx.shape) if need else None for need in needed)
            if nodes and any(needed):
                # Each knot owns at most one lower-cell and one upper-cell
                # contribution. Only metadata is scattered; six-degree FP64
                # cotangent cancellation is gathered directly to the jets.
                cells = lower.numel()
                maps = lower.new_full((2, nodes), -1)
                if cells:
                    rows = torch.arange(cells, device=lower.device)
                    maps[0].index_copy_(0, lower, rows)
                    maps[1].index_copy_(0, upper, rows)
                _jet_pullback[(triton.cdiv(nodes*width, 128),)](gradient.contiguous(), maps[0], maps[1], inverse,
                    *(gradient if result is None else result for result in results), nodes, width, *needed, 128)
        return *results, None, None, None


def hermite_coefficients(jets, lower, upper, inverse):
    """Build live FP64 hidden coefficients ``[cells,6,H]`` from three FP64 jets.

    ``lower`` and ``upper`` are prevalidated, in-range int64 knot vectors.
    Each vector must contain unique indices; the two vectors may overlap, so
    a knot can border at most one cell on each side. This is the occupied-grid
    contract, not a general scatter for repeated same-side endpoints. No
    per-call device synchronization or uniqueness sort is performed here.

    The inverse is fixed FP64 grid metadata, with no gradient of its own.
    Jets/inverse and index vectors may be noncontiguous. Ordinary CUDA VJPs
    keep the complete six-term cancellation in FP64 and save no learned jet
    values. Differentiable Torch VJPs support higher-order primitive checks.
    This helper does not change the projected-message route or cache values.
    """
    if len(jets) != 3 or any(value.ndim != 2 or value.shape != jets[0].shape for value in jets):
        raise ValueError("Expected three equally shaped knot/hidden jet matrices")
    if jets[0].size(1) < 1:
        raise ValueError("Hermite hidden width must be positive")
    if any(value.dtype != torch.float64 for value in jets) or inverse.dtype != torch.float64:
        raise ValueError("OMat Hermite construction requires FP64 jets and inverse")
    if lower.ndim != 1 or lower.shape != upper.shape or lower.dtype != torch.long or upper.dtype != torch.long:
        raise ValueError("Expected equal-length int64 lower/upper knot indices")
    if inverse.shape != (6, 6) or inverse.requires_grad:
        raise ValueError("Expected a fixed FP64 six-condition Hermite inverse")
    if any(value.device != jets[0].device for value in (*jets, lower, upper, inverse)):
        raise ValueError("Hermite inputs must share a device")
    if lower.numel() > jets[0].size(0):
        raise ValueError("Unique endpoint vectors cannot outnumber knots")
    return _HermiteCoefficients.apply(*jets, lower.contiguous(), upper.contiguous(), inverse.contiguous())


def _bounded_pullback(jets, weight, lower, upper, inverse, gradient, chunk_cells, needs, tiles=None):
    # This is the original FP64 autograd chain order, with the wide gradient
    # promoted a page at a time. The inverse acts on the narrow hidden width.
    cells, width = lower.numel(), jets[0].size(1)
    coefficient_gradient = (torch.empty((cells, 6, width), dtype=torch.float64, device=weight.device)
                            if any(needs[:3]) else None)
    coefficients = _coefficients(jets, lower, upper, inverse) if needs[3] else None
    weight_gradient = torch.zeros_like(weight, dtype=torch.float64) if needs[3] else None
    promoted_weight = weight.double() if any(needs[:3]) else None
    if tiles is not None and gradient.is_contiguous():
        g = gradient.flatten(0,1)
        if coefficient_gradient is not None:
            tiles.gemm(g, promoted_weight.T.contiguous(), coefficient_gradient.flatten(0,1), 1)
        if weight_gradient is not None:
            partial = weight_gradient.new_empty(128, weight.size(0), width)
            tiles.gemm(g, coefficients.flatten(0,1), partial, 2)
            torch.sum(partial, dim=0, out=weight_gradient)
            del partial
        cells_for_pages = 0
    else:
        cells_for_pages = cells
    for start in range(0, cells_for_pages, chunk_cells):
        stop = min(start+chunk_cells, cells)
        g = gradient[start:stop].double().flatten(0, 1)
        if coefficient_gradient is not None:
            torch.mm(g, promoted_weight, out=coefficient_gradient[start:stop].flatten(0, 1))
        if weight_gradient is not None:
            weight_gradient.addmm_(g.T, coefficients[start:stop].flatten(0, 1))
        del g
    results = [torch.empty(x.shape, device=x.device, dtype=x.dtype) if needed else None
               for x, needed in zip(jets, needs[:3], strict=True)]
    if coefficient_gradient is not None:
        nodes = jets[0].size(0)
        lower_cell = torch.full((nodes,), -1, device=lower.device, dtype=torch.long)
        upper_cell = torch.full_like(lower_cell, -1)
        indices = torch.arange(cells, device=lower.device)
        lower_cell.index_copy_(0, lower, indices)
        upper_cell.index_copy_(0, upper, indices)
        _jet_pullback[(triton.cdiv(nodes*width, 128),)](coefficient_gradient, lower_cell, upper_cell, inverse.contiguous(),
            *(x if x is not None else jets[0] for x in results), nodes, width, *needs[:3], 128)
    return (*results, None if weight_gradient is None else weight_gradient.to(weight.dtype))


def _pullback(jets, weight, lower, upper, inverse, gradient, chunk_cells, needs, *, differentiable):
    # The order matters: resolve the correlated degree cotangents in FP64
    # before reducing their contributions through the wide final projection.
    jet_gradients = [torch.zeros_like(value) if needed else None
                     for value, needed in zip(jets, needs[:3], strict=True)]
    weight_gradient = torch.zeros_like(weight, dtype=torch.float64) if needs[3] else None
    promoted_weight = weight.double() if any(needs[:3]) else None
    transpose = inverse.T
    for start in range(0, lower.numel(), chunk_cells):
        stop = min(start + chunk_cells, lower.numel())
        lo, hi = lower[start:stop], upper[start:stop]
        # Only this page is promoted. A complete gradient.double() would
        # recreate the wide temporary that the projection avoids.
        g = gradient[start:stop].double()
        endpoint_cotangent = transpose @ g
        del g
        if any(needs[:3]):
            contribution = endpoint_cotangent @ promoted_weight
            for component in range(3):
                if needs[component]:
                    left, right = contribution[:, 2*component], contribution[:, 2*component+1]
                    if differentiable:
                        jet_gradients[component] = jet_gradients[component].index_add(0, lo, left).index_add(0, hi, right)
                    else:
                        jet_gradients[component].index_add_(0, lo, left).index_add_(0, hi, right)
            del contribution
        if needs[3]:
            data = _endpoints(jets, lo, hi)
            a = endpoint_cotangent.flatten(0, 1).T
            b = data.flatten(0, 1)
            if differentiable:
                weight_gradient = weight_gradient + a @ b
            else:
                weight_gradient.addmm_(a, b)
            del a, b, data
        del endpoint_cotangent
    return (*jet_gradients, None if weight_gradient is None else weight_gradient.to(weight.dtype))


class _HermiteProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, slope, curve, weight, lower, upper, inverse, chunk_cells, accelerated=False):
        jets = value, slope, curve
        cells, width = lower.numel(), value.size(1)
        # Original live inputs are saved, not casts created inside no-grad
        # forward. This also permits a differentiable primitive VJP fallback.
        ctx.save_for_backward(*jets, weight, lower, upper, inverse)
        ctx.chunk_cells = chunk_cells
        ctx.set_materialize_grads(False)
        output = torch.empty((cells, 6, weight.size(0)), device=value.device, dtype=weight.dtype)
        promoted_weight = weight.double()
        coefficients = _coefficients(jets, lower, upper, inverse)
        ctx.tiles = None
        if accelerated:
            from .omat_projection_tiles import supported, extension
            if supported(weight, cells, chunk_cells):
                ctx.tiles = extension()
                ctx.tiles.gemm(coefficients.flatten(0,1), promoted_weight.contiguous(), output.flatten(0,1), 0)
                return output
        for start in range(0, cells, chunk_cells):
            stop = min(start + chunk_cells, cells)
            projected = F.linear(coefficients[start:stop], promoted_weight)
            output[start:stop].copy_(projected)
            del projected
        return output

    @staticmethod
    def backward(ctx, gradient):
        if gradient is None:
            return (None,) * len(ctx.needs_input_grad)
        value, slope, curve, weight, lower, upper, inverse = ctx.saved_tensors
        if not torch.is_grad_enabled() and value.is_cuda:
            result = _bounded_pullback((value, slope, curve), weight, lower, upper, inverse,
                gradient, ctx.chunk_cells, ctx.needs_input_grad[:4], ctx.tiles)
        else:
            result = _pullback((value, slope, curve), weight, lower, upper, inverse,
                gradient, ctx.chunk_cells, ctx.needs_input_grad[:4], differentiable=torch.is_grad_enabled())
        return (*result,) + (None,)*(len(ctx.needs_input_grad)-4)


def hermite_project(jets, weight, lower, upper, inverse, *, chunk_bytes=DEFAULT_CHUNK_BYTES, accelerated=False):
    """Construct current-forward projected coefficients with bounded scratch.

    FP64 jets and inverse preserve the existing OMat fitting arithmetic. The
    live folded weight is FP32 in production. Knot indices identify unique
    occupied cells, with at most one cell on either side of a knot. FP64 weights/output are also
    supported for primitive derivative checks, without changing the network's
    FP32 execution policy. The byte budget bounds wide FP64 page scratch,
    excluding the returned FP32 bank and narrow jet/coefficient state.
    """
    if len(jets) != 3 or any(value.ndim != 2 or value.shape != jets[0].shape for value in jets):
        raise ValueError("Expected three equally shaped knot/hidden jet matrices")
    if any(value.dtype != torch.float64 for value in jets) or inverse.dtype != torch.float64:
        raise ValueError("OMat Hermite construction requires FP64 jets and inverse")
    if (weight.ndim != 2 or weight.size(1) != jets[0].size(1)
            or weight.dtype not in (torch.float32, torch.float64)):
        raise ValueError("Expected a live FP32/FP64 output/hidden weight matrix")
    if lower.ndim != 1 or lower.shape != upper.shape or lower.dtype != torch.long or upper.dtype != torch.long:
        raise ValueError("Expected equal-length int64 lower/upper knot indices")
    if inverse.shape != (6, 6):
        raise ValueError("Expected the six-condition quintic Hermite inverse")
    if any(value.device != weight.device for value in (*jets, lower, upper, inverse)):
        raise ValueError("Hermite inputs must share a device")
    if type(chunk_bytes) is not int or chunk_bytes < 1:
        raise ValueError("chunk_bytes must be a positive integer")
    chunk_cells = max(1, chunk_bytes // max(1, 6 * weight.size(0) * 8))
    return _HermiteProjection.apply(*jets, weight, lower, upper, inverse, chunk_cells, accelerated)
