# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Transient interval compaction inside a complete MH-1 projection arena."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mark(Half, Pair, Span, Mask, edges, B: tl.constexpr):
    e = tl.program_id(0).to(tl.int64)*B + tl.arange(0, B)
    m = e < edges
    half = tl.load(Half + e, m, other=0)
    k = tl.load(Span + half, m, other=-1)
    pair = tl.load(Pair + e, m, other=0)
    tl.atomic_or(Mask + pair*192 + k, 1, mask=k >= 0, sem="relaxed")


@triton.jit
def _count(Mask, Perm, Counts):
    i = tl.program_id(0)
    pair = tl.load(Perm + i)
    k = tl.arange(0, 256)
    live = tl.load(Mask + pair*192 + k, k < 192, other=0)
    tl.store(Counts + i, tl.sum(live, 0))


@triton.jit
def _prefix(Counts, n, N: tl.constexpr):
    i = tl.arange(0, N)
    x = tl.load(Counts + i, i < n, other=0)
    tl.store(Counts + i, tl.cumsum(x, 0), i < n)


@triton.jit
def _pack(Mask, Perm, Prefix, Cells):
    i = tl.program_id(0)
    pair = tl.load(Perm + i)
    start = tl.load(Prefix + i)
    k = tl.arange(0, 256)
    addr = pair*192 + k
    live = tl.load(Mask + addr, k < 192, other=0)
    rank = start + tl.cumsum(live, 0) - 1
    tl.store(Cells + rank, addr.to(tl.int32), live != 0)
    tl.store(Mask + addr, rank, live != 0)


def occupied(arena, sweep, half, pair, span, stride):
    """Return a sweep-local interval map, its inverse and CPU window offsets."""
    with torch.cuda.device(arena.device):
        return _occupied(arena, sweep, half, pair, span, stride)


def _occupied(arena, sweep, half, pair, span, stride):
    n = sweep.permutation.numel()
    if (n == 0 or n != sweep.slots.numel() or n > 8192 or not pair.numel()
            or not all(t.is_contiguous() for t in (half, pair, span))):
        return None
    cells = n*192
    size = ((2*cells + n + 1 + 63)//64)*64
    if size >= arena.numel():
        return None
    meta = arena[:size].view(torch.int32)
    inverse = meta[:cells].zero_()
    active = meta[cells:2*cells]
    prefix = meta[2*cells:2*cells+n+1]
    prefix[:1].zero_()
    _mark[(triton.cdiv(pair.numel(), 256),)](half, pair, span, inverse, pair.numel(), 256)
    _count[(n,)](inverse, sweep.permutation, prefix[1:])
    _prefix[(1,)](prefix[1:], n, triton.next_power_of_2(n))
    # One host synchronization per sweep. Keep the original pair boundaries
    # and dense fallback when metadata would exceed the existing allocation.
    offsets = prefix.tolist()
    peak = max(offsets[b] - offsets[a] for a, b, _, _ in sweep.blocks)
    if size + peak*stride > arena.numel() or offsets[-1] >= cells*.90:
        return None
    _pack[(n,)](inverse, sweep.permutation, prefix, active)
    return inverse, active, offsets, arena[size:], peak
