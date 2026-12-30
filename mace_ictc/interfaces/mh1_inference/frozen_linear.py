# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Layout-aware linear maps for the frozen MH-1 node executor."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ...models.indexing import wide_offsets
from .packed_node import PackedLinear


@triton.jit
def _degree_mm(X, W, Y, N, SX, SY, SRC, DST,
               X_CHANNEL: tl.constexpr, X_COMPONENT: tl.constexpr,
               Y_CHANNEL: tl.constexpr, Y_COMPONENT: tl.constexpr, MAG: tl.constexpr,
               CIN: tl.constexpr, COUT: tl.constexpr,
               TRANSPOSE: tl.constexpr, WIDE: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # The logical rows of X and Y are (node, magnetic component). Neither
    # the input nor the result needs to exist in that packed memory layout.
    tile = tl.program_id(0)
    if WIDE:
        tile = tile.to(tl.int64)
    row = tile * BM + tl.arange(0, BM)
    node = row // MAG
    component = row % MAG
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    x_base = node * SX + SRC + component * X_COMPONENT
    y_base = node * SY + DST + component * Y_COMPONENT
    acc = tl.full((BM, BN), 0., tl.float32)
    for start in range(0, CIN, BK):
        k = start + tl.arange(0, BK)
        x = tl.load(X + x_base[:, None] + k[None, :] * X_CHANNEL,
                    (node[:, None] < N) & (k[None, :] < CIN), 0.)
        if TRANSPOSE:
            wi = col[None, :] * CIN + k[:, None]
        else:
            wi = k[:, None] * COUT + col[None, :]
        w = tl.load(W + wi, (k[:, None] < CIN) & (col[None, :] < COUT), 0.)
        acc = tl.dot(x, w, acc, input_precision="ieee")
    tl.store(Y + y_base[:, None] + col[None, :] * Y_CHANNEL, acc,
             (node[:, None] < N) & (col[None, :] < COUT))


class FrozenLinear:
    """Reuse a PackedLinear's frozen weights without modifying the module."""

    def __init__(self, original: PackedLinear):
        self.original = original
        self.rows = original.rows
        self.input_width = original.input_width
        self.output_width = original.output_width
        self.biased = original.biased
        self._device = original.bias.device
        self._supported = all(
            weight.dtype == torch.float32 and weight.device == self._device
            and weight.is_contiguous()
            for *_, weight in self.rows
        )

    def _can_run(self, values):
        return (self._supported and values.is_cuda and values.dtype == torch.float32
                and values.device == self._device)

    def apply_linear(self, values, transpose=False):
        if not self._can_run(values):
            return self.original.apply_linear(values, transpose=transpose)
        return self._apply(values, transpose, None)

    def apply_native(self, values, description, transpose=False):
        """Fuse PackedReshape after the map or its inverse before the VJP.

        Forward returns logical [N, channels, angular] with contiguous channels
        so factorized_circuit._pack_inputs can use the transpose as a view.
        """
        channels, angular, groups = description
        if channels * angular != self.output_width:
            raise ValueError("Packed reshape width does not match the linear map")
        if transpose and values.shape[1:] != (channels, angular):
            raise ValueError("Expected a [nodes, channels, angular] cotangent")
        # Simplifying irreps can merge adjacent groups. Only use one direct
        # GEMM per degree if the native and linear group boundaries agree.
        offsets = {offset: (a, dim) for offset, a, dim in groups}
        if self._can_run(values) and not self.biased and all(
            cout == channels and target in offsets and offsets[target][1] == mag
            for _, target, _, cout, mag, _ in self.rows
        ):
            return self._apply(values, transpose, (channels, angular, offsets))
        if transpose:
            flat = values.new_empty((len(values), self.output_width))
            for off, a, dim in groups:
                flat[:, off:off+channels*dim].view(-1, channels, dim).copy_(values[:, :, a:a+dim])
            return self.original.apply_linear(flat, transpose=True)
        flat = self.original.apply_linear(values)
        out = flat.new_empty((len(flat), angular, channels)).transpose(1, 2)
        for off, a, dim in groups:
            out[:, :, a:a+dim].copy_(flat[:, off:off+channels*dim].view(-1, channels, dim))
        return out

    def _apply(self, values, transpose, native):
        n = len(values)
        if native is not None:
            channels, angular, offsets = native
        if native is None or not transpose:
            width = self.output_width if transpose else self.input_width
            if values.ndim != 2 or values.size(1) < width:
                raise ValueError("Invalid input width for frozen linear map")
        absent = self.original.missing_input if transpose else self.original.missing_output
        if native is not None and not transpose:
            out = values.new_empty((n, angular, channels)).transpose(1, 2)
            if absent:
                out.zero_()
        else:
            out = values.new_empty((n, self.input_width if transpose else self.output_width))
            for offset, count, mag in absent:
                out.narrow(1, offset, count * mag).zero_()
        if not n:
            return out
        wide = wide_offsets(values, out, block_rows=512)
        for source, target, cin, cout, mag, weight in self.rows:
            if native is not None:
                target = offsets[target][0]
            if transpose:
                source, target, cin, cout = target, source, cout, cin
            if native is not None and transpose:
                x_channel, x_component = values.stride()[1:]
            else:
                x_component = values.stride(1)
                x_channel = mag * x_component
            if native is not None and not transpose:
                y_channel, y_component = out.stride()[1:]
            else:
                y_channel, y_component = mag, 1
            if mag == 1 and x_channel == 1 and values.stride(0):
                # The scalar block already has a direct cuBLAS path.
                x = values[:, :, source] if values.ndim == 3 else values.narrow(1, source, cin)
                y = out[:, :, target] if out.ndim == 3 else out.narrow(1, target, cout)
                torch.mm(x, weight.T if transpose else weight, out=y)
                continue
            bm, bn, bk = 64, 64, 16
            grid = (triton.cdiv(n * mag, bm), triton.cdiv(cout, bn))
            _degree_mm[grid](values, weight, out, n, values.stride(0), out.stride(0),
                             source * x_component, target * y_component, x_channel,
                             x_component, y_channel, y_component, mag, cin, cout, transpose, wide,
                             bm, bn, bk, num_warps=4)
        if self.biased and not transpose:
            out.add_(self.original.bias)
        return out
