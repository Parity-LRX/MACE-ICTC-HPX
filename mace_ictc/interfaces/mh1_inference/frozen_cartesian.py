# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Pack frozen scalar and vector features directly into the spline layout."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _cartesian(X, Q0, Q1, Y, STRIDE: tl.constexpr, C: tl.constexpr,
               VECTOR: tl.constexpr, TRANSPOSE: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, C)
    src = X + n * STRIDE
    dst = Y + n * (4 * C if VECTOR else C)
    tl.store(dst + c, tl.load(src + c) * tl.load(Q0))
    if VECTOR:
        xs = ()
        for k in tl.static_range(3):
            if TRANSPOSE:
                xs += (tl.load(src + C + k*C + c),)
            else:
                xs += (tl.load(src + C + 3*c + k),)
        for j in tl.static_range(3):
            value = tl.full((C,), 0., tl.float32)
            for k in tl.static_range(3):
                if TRANSPOSE:
                    value += xs[k] * tl.load(Q1 + k*3 + j)
                else:
                    value += xs[k] * tl.load(Q1 + j*3 + k)
            if TRANSPOSE:
                tl.store(dst + C + 3*c + j, value)
            else:
                tl.store(dst + C + j*C + c, value)


class CartesianPack:
    """All basis entries are retained, including small off-diagonal terms."""

    def __init__(self, convolution, vector):
        self.vector = vector
        self.q0 = convolution.q_0.contiguous()
        self.q1 = convolution.q_1.contiguous() if vector else self.q0

    @classmethod
    def make(cls, layer):
        conv = layer.convolution
        degrees = tuple(conv.input_degrees.items())
        if (degrees not in (((0, 128),), ((0, 128), (1, 128)))
                or layer.plan["c"] != 128 or layer.receiver_prefix
                or layer.plan["xdim"] != (512 if len(degrees) == 2 else 128)):
            return None
        for degree, _ in degrees:
            q = getattr(conv, f"q_{degree}")
            if (q.shape != (2*degree + 1, 2*degree + 1) or q.dtype != torch.float32
                    or not q.is_cuda or q.requires_grad):
                return None
        return cls(conv, len(degrees) == 2)

    def __call__(self, x, *, transpose=False):
        if (x.ndim != 2 or x.size(1) != (512 if self.vector else 128)
                or x.dtype != torch.float32 or x.device != self.q0.device):
            raise ValueError("Unexpected frozen spline input")
        if x.stride(1) != 1:
            x = x.contiguous()
        out = x.new_empty(x.shape)
        if len(x):
            _cartesian[(len(x),)](x, self.q0, self.q1, out, x.stride(0), 128,
                                 self.vector, transpose, num_warps=4, enable_fp_fusion=True)
        return out
