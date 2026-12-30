# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""FP32 hidden activation with the frozen OMat FP64 energy tail and VJP.

This kernel is selected per qualified frozen node, never by replacing the
training readout or a process-wide dispatcher. The original FP64 composed
matrices remain available for the input transpose.
"""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def last_readout(PREV, SC, SPECIES, SKIP, PRODUCT, TAIL, SEED, ENERGY, DPREV, DSC,
                 STRIDE: tl.constexpr, C: tl.constexpr, H: tl.constexpr,
                 BC: tl.constexpr, BH: tl.constexpr, ACTIVATION: tl.constexpr,
                 SEEDED: tl.constexpr, NEED_PREV: tl.constexpr, NEED_SC: tl.constexpr,
                 BIAS=None, COMPACT: tl.constexpr = False):
    n = tl.program_id(0).to(tl.int64)
    z = tl.load(SPECIES+n)
    i = tl.arange(0, BC)
    j = tl.arange(0, BH)
    offset = j[:, None]*C+i[None, :]
    ok = (j[:, None]<H) & (i[None, :]<C)
    skip = tl.load(SKIP+z*H*C+offset, ok, 0.).to(tl.float64)
    product = tl.load(PRODUCT+offset, ok, 0.).to(tl.float64)
    a = tl.load(PREV+n*STRIDE+i, i<C, 0.).to(tl.float32)
    b = tl.load(SC+n*C+i, i<C, 0.).to(tl.float32)
    hidden = tl.sum(skip.to(tl.float32)*a[None, :] + product.to(tl.float32)*b[None, :], 1)
    if BIAS is not None:
        hidden += tl.load(BIAS+z*H+j, j<H, 0.).to(tl.float32)
    e = libdevice.exp(-tl.abs(hidden))
    sigmoid = tl.where(hidden >= 0., 1./(1.+e), e/(1.+e))
    silu = hidden*sigmoid
    scale = tl.full((), ACTIVATION, tl.float64)
    tail = tl.load(TAIL+j, j<H, 0.).to(tl.float64)
    tl.store(ENERGY+n, tl.sum(tail*silu.to(tl.float64), 0)*scale)
    if SEEDED:
        scale *= tl.load(SEED+n).to(tl.float64)
    derivative = sigmoid*(1.+hidden*(1.-sigmoid))
    dh = tail*derivative.to(tl.float64)*scale
    if NEED_PREV:
        pitch = C if COMPACT else STRIDE
        tl.store(DPREV+n*pitch+i, tl.sum(dh[:, None]*skip, 0).to(tl.float32), i<C)
    if NEED_SC:
        tl.store(DSC+n*C+i, tl.sum(dh[:, None]*product, 0).to(tl.float32), i<C)
