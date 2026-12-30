# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Optional per-cell reduction of the frozen OMat second-interaction bank.

Both paths use the original FP32 cell coordinate. The certificate compares
the two stored polynomials, including FP32 Horner rounding, at that same
coordinate. It does not bound the original radial fit or end-to-end forces.
"""
from __future__ import annotations

from math import comb

import torch
import triton
import triton.language as tl


def _gamma(n):
    u = n * 2.**-24
    return u / (1.-u)


def _qualified(page, degree, powers, residuals, scale):
    """Require both pointwise bounds on every one of the 1280 gates."""
    a = page.double()
    a0, a1, a2, a3, a4, a5, a6, a7 = a.unbind(1)
    if degree == 4:
        q = torch.stack((a0, a1-a5-2*a7, a2-a6, a3+2*a5+3*a7, a4+2*a6), 1)
    else:
        q = torch.stack((a0, a1, a2-a6, a3-a7, a4+2*a6, a5+2*a7), 1)
    stored = q.float().double()
    reduced = powers[:, :degree+1]
    residual = residuals @ a[:, degree+1:].abs() + reduced @ (stored-q).abs()
    reference_mag = powers @ a.abs()
    proposed_mag = reduced @ stored.abs()
    # The simultaneous value/slope Horner recurrence has at most d rounded
    # FMAs along any coefficient path. Include two roundings for the scale.
    reference_round = _gamma(9)*reference_mag
    proposed_round = _gamma(degree+2)*proposed_mag
    # Overestimate the small FP64 reductions and the FP32 subnormal floor.
    margin = 1.e-12*(reference_mag+proposed_mag) + 1.e-30*max(1., scale)
    upper = (residual+reference_round+proposed_round+margin)*(1.+1.e-12)
    leading = torch.stack((a0.abs(), scale*a1.abs()), 1)
    lower = (2.*leading-reference_mag-reference_round-margin).clamp_min(1.)
    # Relative rounding bounds require finite intermediates. The absolute
    # coefficient sum bounds every value recurrence, and seven times that
    # sum bounds every unscaled slope recurrence.
    fp32 = torch.finfo(torch.float32)
    safe = torch.maximum(reference_mag, proposed_mag).amax((1, 2)) < fp32.max/16.
    return safe & ((upper/lower).amax((1, 2)) <= 32*fp32.eps)


@torch.no_grad()
def plan(bank, degree, cubic_planes=0, thirds=False):
    """Return signed plane offsets and the number of planes in each bank.

    Negative entries encode the bitwise complement of a reduced cell's
    plane offset. Bit 30 of nonnegative offsets denotes cubic cells.
    When enabled, bit 29 distinguishes three segments from two.
    Work is proportional only to a fixed-size model page and a cell map.
    """
    if (degree not in (4, 5) or bank.degree != 7 or cubic_planes not in (0, 6, 8)
            or (cubic_planes and degree!=4) or (thirds and cubic_planes!=6)):
        raise ValueError("Expected a frozen seventh-degree bank and target degree 4 or 5")
    table = bank.second.flatten(0, 1)
    if (table.dtype != torch.float32 or not table.is_contiguous()
            or table.shape[1:] != (8, 1280)
            or table.size(0)*8 >= 2**(29 if thirds else 30 if cubic_planes else 31)):
        return None
    # Rounding can send the rightmost coordinate slightly above 1. The
    # cutoff itself bounds all active distances by monotonicity. All other
    # cells have x in [-1,1] after subtracting the integer cell index.
    x, s = 1.001, 2.*bank.scale
    u = (table.new_tensor(bank.cutoff)-bank.lower)*bank.scale
    if not (0. < s < torch.finfo(torch.float32).max and float((u-(bank.intervals-1))*2-1) <= x):
        return None
    powers = torch.tensor([[x**k for k in range(8)], [s*k*x**(k-1) for k in range(8)]],
                          device=table.device, dtype=torch.float64)
    # Let R=(x²-1)². Subtracting the quartic leaves the three terms
    # a5*xR, a6*x²R and a7*x(x²+2)R. The quintic leaves a6*x²R and
    # a7*x³R. All preserve endpoint values and slopes before FP32 storage.
    # The rows bound each residual and its physical derivative on |x|<=1.001.
    bounds = ([[1., 1., 2.], [s, 1.55*s, 2.*s]] if degree == 4
              else [[1., 1.], [1.55*s, s]])
    residuals = powers.new_tensor(bounds)
    ok = torch.cat([_qualified(page, degree, powers, residuals, s) for page in table.split(32)])
    widths = torch.where(ok, degree+1, 8).int()
    if cubic_planes:
        split = _cubic_cells(table, powers, s)
        widths = torch.where(split, cubic_planes, widths)
        ok = ok & ~split
    triple = None
    if thirds:
        eligible = _third_cells(table, powers, s) & ~split
        proposal = torch.where(eligible, 12, widths)
        # An additional branch must fit the original bank, including the
        # signed offset map. Otherwise retain only the two-way selection.
        if (8*len(table)-int(proposal.sum()))*table.size(2)>len(table):
            triple, widths = eligible, proposal
            ok = ok & ~triple
    saved = 8*len(table) - int(widths.sum())
    if saved*table.size(2) <= len(table):
        # Even the map must fit in the original coefficient storage bound.
        return None
    offsets = widths.cumsum(0, dtype=torch.int32)-widths
    if cubic_planes:
        offsets = torch.where(split, offsets | (1<<30), offsets)
    if triple is not None:
        offsets = torch.where(triple, offsets | (3<<29), offsets)
    return torch.where(ok, ~offsets, offsets), 8*len(table)-saved


def _cubic_cells(table, powers, s):
    """Bound both halves in the original coordinate, including FP32 rounding.

    The left and right cubics interpolate the value and slope at x=0
    and at their respective outer endpoints. The change t=2x±1 is only
    for bounding Hermite residuals, never for evaluating either cubic.
    """
    t = 1.003
    tp = powers.new_tensor([[t**k for k in range(8)], [2*s*k*t**(k-1) for k in range(8)]])
    # Residuals on t^4..t^7 are R, tR, (t²+2)R, t(t²+2)R for R=(t²-1)².
    residual = powers.new_tensor([[1., 1., 2., 2.], [3.10*s, 2.*s, 6.50*s, 4.*s]])
    maps = []
    for side in (-1, 1):
        shift = powers.new_tensor([[comb(k,j)*side**(k-j)*2.**(-k) if k>=j else 0.
                                    for k in range(8)] for j in range(8)])
        maps.append((side, shift, tp @ shift.abs()))
    fp32 = torch.finfo(torch.float32)
    qualified = []
    for page in table.split(32):
        a = page.double()
        a0, a1, a2, a3, a4, a5, a6, a7 = a.unbind(1)
        reference = powers @ a.abs()
        leading = torch.stack((a0.abs(), s*a1.abs()), 1)
        accepted = reference.amax((1, 2)) < fp32.max/16.
        for side, shift, transform_bound in maps:
            q = torch.stack((a0, a1, a2-a4-side*2*a5-3*a6-side*4*a7,
                             a3+side*2*a4+3*a5+side*4*a6+5*a7), 1)
            stored = q.float().double()
            proposed = powers[:, :4] @ stored.abs()
            high = (shift @ a)[:, 4:]
            error = residual @ high.abs() + powers[:, :4] @ (stored-q).abs()
            margin = 1.e-12*(reference+proposed+transform_bound @ a.abs()) + 1.e-30*max(1., 2.*s)
            upper = (error+_gamma(9)*reference+_gamma(5)*proposed+margin)*(1.+1.e-12)
            lower = (2.*leading-reference-_gamma(9)*reference-margin).clamp_min(1.)
            accepted &= proposed.amax((1, 2)) < fp32.max/16.
            accepted &= (upper/lower).amax((1, 2)) <= 32*fp32.eps
        qualified.append(accepted)
    return torch.cat(qualified)


def _third_maps(table):
    """Endpoint Hermite projection on t=3*x-k, expressed back in x."""
    h = table.new_tensor([[1,0,0,0,-1,0,-2,0], [0,1,0,0,0,-1,0,-2],
                          [0,0,1,0,2,0,3,0], [0,0,0,1,0,2,0,3]],dtype=torch.float64)
    for k in (-2,0,2):
        forward = h.new_tensor([[comb(i,j)*k**(i-j)/3**i if i>=j else 0.
                                 for i in range(8)] for j in range(8)])
        reverse = h.new_tensor([[comb(i,j)*(-k)**(i-j)*3**j if i>=j else 0.
                                 for i in range(4)] for j in range(4)])
        yield forward, reverse@h, reverse.abs()@h.abs()


def _third_cells(table, powers, s):
    """Require three simultaneous bounds against the unsplit seventh degree.

    The split points are ±1/3 rounded to FP32. The bounds below cover
    |t|<=1.005, including rounding there and the original cutoff margin.
    Runtime evaluation uses the unmodified x for value and derivative.
    """
    residual = powers.new_tensor([[1.,1.,2.,2.],[4.65*s,3*s,9.75*s,6*s]])
    maps = list(_third_maps(table))
    fp32 = torch.finfo(torch.float32)
    qualified = []
    for page in table.split(32):
        a = page.double()
        reference = powers@a.abs()
        leading = torch.stack((a[:,0].abs(),s*a[:,1].abs()),1)
        accepted = reference.amax((1,2)) < fp32.max/16.
        for forward, cubic, transform_mag in maps:
            b = forward@a
            q = cubic@b
            stored = q.float().double()
            proposed = powers[:,:4]@stored.abs()
            error = residual@b[:,4:].abs()+powers[:,:4]@(stored-q).abs()
            growth = (powers[:,:4]@transform_mag+torch.nn.functional.pad(residual,(4,0)))@forward.abs()
            margin = 1.e-12*(reference+proposed+growth@a.abs())+1.e-30*max(1.,3.*s)
            upper = (error+_gamma(9)*reference+_gamma(5)*proposed+margin)*(1.+1.e-12)
            lower = (2.*leading-reference-_gamma(9)*reference-margin).clamp_min(1.)
            accepted &= proposed.amax((1,2)) < fp32.max/16.
            accepted &= (upper/lower).amax((1,2)) <= 32*fp32.eps
        qualified.append(accepted)
    return torch.cat(qualified)


@triton.jit
def _pack_thirds(A, CELLS, PATHS, OFFSETS, OUT, PLANES, WIDTH: tl.constexpr, GROUP: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    path = tl.program_id(1)
    channel = tl.arange(0,128)
    cell = tl.load(CELLS+row)
    plane = (tl.load(OFFSETS+cell)&0x1fffffff).to(tl.int64)
    src = tl.load(PATHS+path)*128+channel
    base = (plane+(channel//GROUP).to(tl.int64)*PLANES)*WIDTH
    dst = (path*GROUP+channel%GROUP)*4
    for tile in tl.static_range(3):
        for k in tl.static_range(4):
            q = tl.load(A+(row*12+tile*4+k)*1280+src)
            tl.store(OUT+base+(tile*4)*WIDTH+dst+k,q)


@triton.jit
def _pack(TABLE, PATHS, OFFSETS, OUT, PLANES, WIDTH: tl.constexpr, DEG: tl.constexpr, B: tl.constexpr,
          CUBIC: tl.constexpr, GROUP: tl.constexpr, PAIRED: tl.constexpr, UNIFIED: tl.constexpr,
          THIRDS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1)*B + tl.arange(0, B)
    path = tl.load(PATHS + col // 128)
    address = TABLE + row*8*1280 + path*128 + col%128
    signed = tl.load(OFFSETS + row).to(tl.int64)
    plane = tl.where(signed < 0, -1-signed, signed)
    if THIRDS:
        if signed>=0x60000000:
            return
    if CUBIC != 0:
        plane = plane & 0x3fffffff
    # Adjacent warps visit the same channels on different cells. Keep all
    # paths of those channels in their own contiguous coefficient slab.
    slab = col % 128 // GROUP
    col = col // 128 * GROUP + col % GROUP
    start = (plane + slab.to(tl.int64)*PLANES)*WIDTH
    a0 = tl.load(address)
    a1 = tl.load(address + 1280)
    a2 = tl.load(address + 2*1280)
    a3 = tl.load(address + 3*1280)
    a4 = tl.load(address + 4*1280)
    a5 = tl.load(address + 5*1280)
    a6 = tl.load(address + 6*1280)
    a7 = tl.load(address + 7*1280)
    lo = OUT + start + col*4
    hi = OUT + start + WIDTH*4
    if signed < 0:
        tl.store(lo, a0)
        # Mirror _qualified, narrowing only once on store. No projected
        # full-size bank or reordered FP64 coefficient array is retained.
        u, v = a6.to(tl.float64), a7.to(tl.float64)
        q2 = a2.to(tl.float64)-u
        q4 = a4.to(tl.float64)+2.*u
        tl.store(lo+2, q2)
        if DEG == 4:
            w = a5.to(tl.float64)
            tl.store(lo+1, a1.to(tl.float64)-w-2.*v)
            tl.store(lo+3, a3.to(tl.float64)+2.*w+3.*v)
            tail = col
            if PAIRED:
                if UNIFIED:
                    # All ten paths for this channel. Two float4 tails
                    # followed by a float2 require exactly ten words.
                    block = col // (4*GROUP) * (4*GROUP)
                    tail = tl.where(col<8*GROUP, block+4*(col%GROUP)+col//GROUP%4,
                                    block+2*(col%GROUP)+col//GROUP%2)
                else:
                    tail = tl.where(col<2*GROUP, 2*(col%GROUP)+col//GROUP, col)
            tl.store(hi+tail, q4)
        else:
            tl.store(lo+1, a1)
            tl.store(lo+3, a3.to(tl.float64)-v)
            tl.store(hi+2*col, q4)
            tl.store(hi+2*col+1, a5.to(tl.float64)+2.*v)
    elif (signed >= 0x40000000) & (CUBIC != 0):
        u, v, w = a2.to(tl.float64), a3.to(tl.float64), a4.to(tl.float64)
        x, y, z = a5.to(tl.float64), a6.to(tl.float64), a7.to(tl.float64)
        l2, l3 = u-w+2.*x-3.*y+4.*z, v-2.*w+3.*x-4.*y+5.*z
        r2, r3 = u-w-2.*x-3.*y-4.*z, v+2.*w+3.*x+4.*y+5.*z
        if CUBIC == 6:
            head = OUT + start + col*2
            tl.store(head, a0)
            tl.store(head+1, a1)
            tl.store(head+2*WIDTH, l2)
            tl.store(head+2*WIDTH+1, l3)
            tl.store(head+4*WIDTH, r2)
            tl.store(head+4*WIDTH+1, r3)
        else:
            tl.store(lo, a0)
            tl.store(lo+1, a1)
            tl.store(lo+2, l2)
            tl.store(lo+3, l3)
            tl.store(hi+4*col, a0)
            tl.store(hi+4*col+1, a1)
            tl.store(hi+4*col+2, r2)
            tl.store(hi+4*col+3, r3)
    else:
        tl.store(lo, a0)
        tl.store(lo+1, a1)
        tl.store(lo+2, a2)
        tl.store(lo+3, a3)
        tl.store(hi+4*col, a4)
        tl.store(hi+4*col+1, a5)
        tl.store(hi+4*col+2, a6)
        tl.store(hi+4*col+3, a7)


def pack(table, indices, offsets, planes, degree, cubic_planes=0, group=128, paired=False,
         unified=False, thirds=False):
    width = indices.numel()*128
    if unified and width!=1280:
        raise ValueError("Unified OMat coefficients require all ten paths")
    result = table.new_empty(planes, width)
    _pack[(table.size(0), width//128)](table, indices, offsets, result, planes, indices.numel()*group,
                                      degree, 128, cubic_planes, group, paired, unified, thirds,
                                      enable_fp_fusion=False)
    if thirds:
        cells = (offsets>=0x60000000).nonzero().flatten()
        maps = list(_third_maps(table))
        for rows in cells.split(32):
            if not rows.numel():
                continue
            a = table.index_select(0,rows).view(-1,8,1280).double()
            q = torch.cat([(cubic@(forward@a)).float() for forward,cubic,_ in maps],1).contiguous()
            _pack_thirds[(rows.numel(),indices.numel())](q,rows,indices,offsets,result,planes,
                                                         indices.numel()*group,group)
    return result
