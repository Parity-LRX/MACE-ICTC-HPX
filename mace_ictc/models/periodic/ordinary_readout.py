# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Mixed readout precision for the frozen ordinary periodic executor.

Only the hidden projection, SiLU and its local derivative run in FP32.
Both heads use FP64 for energy, and the transpose uses the original FP64
matrices before writing compact FP32 feature cotangents. Ownership weights
seed the transpose only. The caller reduces the unmasked atomic energies.
"""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _activation(hidden):
    e = libdevice.exp(-tl.abs(hidden))
    sigmoid = tl.where(hidden >= 0., 1./(1.+e), e/(1.+e))
    value = hidden*sigmoid
    derivative = sigmoid*(1.+hidden*(1.-sigmoid))
    return value.to(tl.float64), derivative.to(tl.float64)


@triton.jit
def energy_readouts(A, B, IDX, OWNED, W1, W2, WS, BIAS, LIN, LIN_BIAS, OUT, D_A, D_B, nodes,
                    C: tl.constexpr, H: tl.constexpr, BC: tl.constexpr, BH: tl.constexpr,
                    D1: tl.constexpr, ENERGY_SCALE: tl.constexpr, ENERGY_SHIFT: tl.constexpr,
                    HEAD1: tl.constexpr, HEAD2: tl.constexpr, SILU_SCALE: tl.constexpr,
                    HAS_MASK: tl.constexpr, WIDE: tl.constexpr=False):
    """Two interactions, with both products folded into the readout weights."""
    node = tl.program_id(0)
    if WIDE:
        node = node.to(tl.int64)
    species = tl.load(IDX+node)
    i, j = tl.arange(0, BC), tl.arange(0, BH)
    a = tl.load(A+node*D1+i, i < C, 0.).to(tl.float32)
    b = tl.load(B+node*C+i, i < C, 0.).to(tl.float32)
    ok = (j[:, None] < H) & (i[None, :] < C)
    offset = j[:, None]*C+i[None, :]
    skip = tl.load(W1+species*H*C+offset, ok, 0.).to(tl.float64)
    product = tl.load(W2+offset, ok, 0.).to(tl.float64)
    hidden = tl.sum(skip.to(tl.float32)*a[None, :]+product.to(tl.float32)*b[None, :], axis=1)
    hidden += tl.load(BIAS+species*H+j, j < H, 0.).to(tl.float32)
    value, derivative = _activation(hidden)

    tail = tl.load(WS+j, j < H, 0.).to(tl.float64)
    activation = tl.full((), SILU_SCALE, tl.float64)
    last = tl.sum(tail*value, axis=0)*activation
    linear = tl.load(LIN+i, i < C, 0.).to(tl.float64)
    first = tl.sum(linear*a.to(tl.float64), axis=0)+tl.load(LIN_BIAS+species).to(tl.float64)
    head1, head2 = tl.full((), HEAD1, tl.float64), tl.full((), HEAD2, tl.float64)
    scale = tl.full((), ENERGY_SCALE, tl.float64)
    energy = (head1*first+head2*last)*scale+tl.full((), ENERGY_SHIFT, tl.float64)
    tl.store(OUT+node, energy)

    if HAS_MASK:
        scale *= tl.load(OWNED+node).to(tl.float64)
    dh = head2*scale*activation*tail*derivative
    da = head1*scale*linear+tl.sum(dh[:, None]*skip, axis=0)
    db = tl.sum(dh[:, None]*product, axis=0)
    tl.store(D_A+node*C+i, da.to(tl.float32), i < C)
    tl.store(D_B+node*C+i, db.to(tl.float32), i < C)


@triton.jit
def final_readout(X, W, LAST, OWNED, ENERGY, DX, C: tl.constexpr, H: tl.constexpr,
                  BC: tl.constexpr, BH: tl.constexpr, HEAD: tl.constexpr,
                  SCALE: tl.constexpr, SHIFT: tl.constexpr, ACTIVATION: tl.constexpr,
                  MASK: tl.constexpr, WIDE: tl.constexpr=False):
    """Append the last head to the unscaled FP64 sum of earlier linear heads."""
    node = tl.program_id(0)
    if WIDE:
        node = node.to(tl.int64)
    i, j = tl.arange(0, BC), tl.arange(0, BH)
    x = tl.load(X+node*C+i, i < C, 0.).to(tl.float32)
    ok = (j[:, None] < H) & (i[None, :] < C)
    w = tl.load(W+j[:, None]*C+i[None, :], ok, 0.).to(tl.float64)
    hidden = tl.sum(w.to(tl.float32)*x[None, :], axis=1)
    value, derivative = _activation(hidden)
    tail = tl.load(LAST+j, j < H, 0.).to(tl.float64)
    factor = tl.full((), HEAD*ACTIVATION, tl.float64)
    total = tl.sum(tail*value, axis=0)*factor+tl.load(ENERGY+node).to(tl.float64)
    scale = tl.full((), SCALE, tl.float64)
    tl.store(ENERGY+node, total*scale+tl.full((), SHIFT, tl.float64))
    if MASK:
        scale *= tl.load(OWNED+node).to(tl.float64)
    dh = tail*derivative*(factor*scale)
    tl.store(DX+node*C+i, tl.sum(dh[:, None]*w, axis=0).to(tl.float32), i < C)
