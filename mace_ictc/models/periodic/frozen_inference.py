# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Explicit forward and first derivative of the frozen periodic backbone."""

from functools import partial
from os import getenv
from threading import RLock
from types import SimpleNamespace
from weakref import ref

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..species_linear import grouped_species_linear
from ..indexing import wide_offsets
from .native_launch import Launches, launch, supported as native_launch_supported
from .ordinary_zbl import radial_term as ordinary_zbl_radial


@triton.jit
def _zero_bytes(P, count, BLOCK: tl.constexpr, WIDE: tl.constexpr):
    block = tl.program_id(0)
    if WIDE:
        block = block.to(tl.int64)
    i = block * BLOCK + tl.arange(0, BLOCK)
    tl.store(P+i, 0, i < count)


@triton.jit
def _add_scalar(OUT, VALUE, nodes, C: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr,
                WIDE: tl.constexpr=False):
    block = tl.program_id(0)
    if WIDE:
        block = block.to(tl.int64)
        nodes = tl.cast(nodes, tl.int64)
    i = block*BLOCK+tl.arange(0, BLOCK)
    valid = i < nodes*C
    ptr = OUT+(i//C)*WIDTH+i%C
    tl.store(ptr, tl.load(ptr, valid, 0.)+tl.load(VALUE+i, valid, 0.), valid)


@triton.jit
def _add_species_scalar(STATE, BIAS, IDX, nodes, C: tl.constexpr, STRIDE: tl.constexpr, BLOCK: tl.constexpr,
                        WIDE: tl.constexpr=False):
    block = tl.program_id(0)
    if WIDE:
        block = block.to(tl.int64)
    i = block*BLOCK+tl.arange(0, BLOCK)
    node, channel = i//C, i%C
    species = tl.load(IDX+node, node < nodes, 0)
    index = node*STRIDE+channel
    value = tl.load(STATE+index, node < nodes, 0.)
    tl.store(STATE+index, value+tl.load(BIAS+species*C+channel), node < nodes)


@triton.jit
def _edge_geometry(P, CELL, S, T, L, V, R, U, X, J, SHORT, edges,
                   LOWER: tl.constexpr, CUTOFF: tl.constexpr, SCALE: tl.constexpr,
                   INTERVALS: tl.constexpr, BLOCK: tl.constexpr, WIDE: tl.constexpr=False):
    block = tl.program_id(0)
    if WIDE:
        block = block.to(tl.int64)
    edge = block*BLOCK + tl.arange(0, BLOCK)
    valid = edge < edges
    source = tl.load(S+edge, valid, 0)
    target = tl.load(T+edge, valid, 0)
    i = tl.load(L+edge*3, valid, 0).to(tl.float64)
    j = tl.load(L+edge*3+1, valid, 0).to(tl.float64)
    k = tl.load(L+edge*3+2, valid, 0).to(tl.float64)
    squared = tl.full((BLOCK,), 0., tl.float64)
    vx, vy, vz = tl.full((BLOCK,), 0., tl.float64), tl.full((BLOCK,), 0., tl.float64), tl.full((BLOCK,), 0., tl.float64)
    for axis in tl.static_range(3):
        start = tl.load(P+3*source+axis, valid, 0.).to(tl.float64)
        end = tl.load(P+3*target+axis, valid, 0.).to(tl.float64)
        shift = i*tl.load(CELL+axis).to(tl.float64)
        shift += j*tl.load(CELL+3+axis).to(tl.float64)
        shift += k*tl.load(CELL+6+axis).to(tl.float64)
        vector = (end-start)+shift
        squared += vector*vector
        if axis == 0:
            vx = vector
        elif axis == 1:
            vy = vector
        else:
            vz = vector
        tl.store(V+3*edge+axis, vector, valid)
    radius = libdevice.sqrt_rn(squared)
    denominator = tl.maximum(radius, tl.full((), 1e-8, tl.float64))
    tl.store(U+3*edge, libdevice.div_rn(vx, denominator), valid)
    tl.store(U+3*edge+1, libdevice.div_rn(vy, denominator), valid)
    tl.store(U+3*edge+2, libdevice.div_rn(vz, denominator), valid)
    tl.store(R+edge, radius, valid)
    fit = radius >= tl.full((), LOWER, tl.float64)
    inside = fit & (radius < tl.full((), CUTOFF, tl.float64))
    bad = valid & ~(fit & (radius < float("inf")))
    if tl.sum(bad.to(tl.int32), axis=0) != 0:
        tl.atomic_or(SHORT, 1, sem="relaxed")
    coordinate = tl.where(inside, (radius-tl.full((), LOWER, tl.float64))*tl.full((), SCALE, tl.float64), 0.)
    segment = tl.minimum(coordinate.to(tl.int32), INTERVALS-1)
    tl.store(J+edge, tl.where(inside, segment, -1), valid)
    tl.store(X+edge, (coordinate-segment)*2.-1., valid)


@triton.jit
def _first_message(TABLE, X, J, Y, PTR, ARCS, S, T, TYPE, OUT, C: tl.constexpr,
                   HDIM: tl.constexpr, SPECIES: tl.constexpr, INTERVALS: tl.constexpr,
                   ORDER: tl.constexpr, L: tl.constexpr, BLOCK: tl.constexpr, REDUCE: tl.constexpr,
                   WIDE: tl.constexpr=False, SENDER_ONLY: tl.constexpr=False):
    node, tile, degree = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if WIDE:
        node = node.to(tl.int64)
    channels = tile*BLOCK + tl.arange(0, BLOCK)
    relative = tl.arange(0, 16)
    begin, end = tl.load(PTR+node), tl.load(PTR+node+1)
    receiver_type = 0 if SPECIES == 1 or SENDER_ONLY else tl.load(TYPE+node)
    for ell in tl.static_range(L+1):
        if degree == ell:
            width: tl.constexpr = 2*ell+1
            start = ell*ell
            if REDUCE:
                block_components: tl.constexpr = (1, 4, 8, 8)[ell]
                components = tl.arange(0, block_components)
                acc = tl.full((block_components, 16, BLOCK), 0., tl.float32)
            else:
                components = tl.arange(0, 16)
                acc = tl.full((16, BLOCK), 0., tl.float32)
            for offset in range(begin, end, 16):
                incidence = offset+relative
                valid = incidence < end
                arc = tl.load(ARCS+incidence, valid, 0)
                bond = arc//2
                bin_id = tl.load(J+bond, valid, -1)
                active = valid & (bin_id >= 0)
                if SPECIES == 1:
                    sender_type = 0
                else:
                    sender = tl.where(arc%2 == 0, tl.load(S+bond, active, 0), tl.load(T+bond, active, 0))
                    sender_type = tl.load(TYPE+sender, active, 0)
                r = tl.load(X+bond, active, 0.)
                bank = ((receiver_type*SPECIES+sender_type)*INTERVALS+bin_id)*(ORDER+1)*(L+1)*C
                base = TABLE+bank[:, None]+ell*C+channels[None, :]
                gate = tl.load(base+ORDER*(L+1)*C, active[:, None] & (channels[None, :] < C), 0.)
                for p in tl.static_range(ORDER-1, -1, -1):
                    w = tl.load(base+p*(L+1)*C, active[:, None] & (channels[None, :] < C), 0.)
                    gate = gate*r[:, None]+w
                harmonic = tl.load(Y+bond[None, :]*HDIM+start+components[:, None],
                                   active[None, :] & (components[:, None] < width), 0.)
                if ell % 2:
                    harmonic *= tl.where(arc[None, :]%2 != 0, -1., 1.)
                if REDUCE:
                    acc += harmonic[:, :, None]*gate[None, :, :]
                else:
                    acc = tl.dot(harmonic, gate, acc, input_precision="ieee")
            result = tl.sum(acc, axis=1) if REDUCE else acc
            if SENDER_ONLY:
                index = channels[None, :] + components[:, None]*C
            else:
                index = channels[None, :]*width + components[:, None]
            tl.store(OUT+node*C*HDIM+start*C+index, result,
                     (components[:, None] < width) & (channels[None, :] < C))


@triton.jit
def _first_adjoint(TABLE, X, J, Y, S, T, TYPE, G, DH, DR, edges, receivers, C: tl.constexpr,
                   HDIM: tl.constexpr, SPECIES: tl.constexpr, INTERVALS: tl.constexpr,
                   ORDER: tl.constexpr, L: tl.constexpr, BC: tl.constexpr, BONDS: tl.constexpr,
                   ADD_RADIAL: tl.constexpr, COMPACT: tl.constexpr, WIDE: tl.constexpr=False,
                   SENDER_ONLY: tl.constexpr=False):
    block = tl.program_id(0)
    if WIDE:
        block = block.to(tl.int64)
    edge = block*BONDS+tl.arange(0, BONDS)
    channel = tl.arange(0, BC)
    bin_id = tl.load(J+edge, edge < edges, -1)
    active = bin_id >= 0
    source, target = tl.load(S+edge, active, 0), tl.load(T+edge, active, 0)
    zs = 0 if SPECIES == 1 else tl.load(TYPE+source, active, 0)
    zt = 0 if SPECIES == 1 else tl.load(TYPE+target, active, 0)
    coordinate = tl.load(X+edge, active, 0.)[:, None]
    stride: tl.constexpr = (L+1)*C
    if SENDER_ONLY:
        first = (zs*INTERVALS+bin_id)[:, None]*(ORDER+1)*stride
        second = (zt*INTERVALS+bin_id)[:, None]*(ORDER+1)*stride
    else:
        first = ((zt*SPECIES+zs)*INTERVALS+bin_id)[:, None]*(ORDER+1)*stride
        second = ((zs*SPECIES+zt)*INTERVALS+bin_id)[:, None]*(ORDER+1)*stride
    valid = active[:, None] & (channel[None, :] < C)
    valid_target = valid & (target[:, None] < receivers) if COMPACT else valid
    valid_source = valid & (source[:, None] < receivers) if COMPACT else valid
    radial = tl.full((BONDS, BC), 0., tl.float32)
    for ell in tl.static_range(L+1):
        p = TABLE+first+ell*C+channel
        q = TABLE+second+ell*C+channel
        a = tl.load(p+ORDER*stride, valid, 0.)
        da = tl.full((BONDS, BC), 0., tl.float32)
        if SPECIES == 1:
            for k in tl.static_range(ORDER-1, -1, -1):
                da = da*coordinate+a
                a = a*coordinate+tl.load(p+k*stride, valid, 0.)
            b, db = a, da
        else:
            b = tl.load(q+ORDER*stride, valid, 0.)
            db = tl.full((BONDS, BC), 0., tl.float32)
            for k in tl.static_range(ORDER-1, -1, -1):
                da, db = da*coordinate+a, db*coordinate+b
                a = a*coordinate+tl.load(p+k*stride, valid, 0.)
                b = b*coordinate+tl.load(q+k*stride, valid, 0.)
        if ell % 2:
            b, db = -b, -db
        for m in tl.static_range(2*ell+1):
            if SENDER_ONLY:
                index = (ell*ell+m)*C+channel
            else:
                index = ell*ell*C+channel*(2*ell+1)+m
            gt = tl.load(G+target[:, None]*C*HDIM+index[None, :], valid_target, 0.)
            gs = tl.load(G+source[:, None]*C*HDIM+index[None, :], valid_source, 0.)
            h = tl.load(Y+edge*HDIM+ell*ell+m, active, 0.)
            radial += (gt*da+gs*db)*h[:, None]
            dh = tl.sum(gt*a+gs*b, axis=1)
            tl.store(DH+edge*HDIM+ell*ell+m, dh, edge < edges)
    total = tl.sum(radial, axis=1)
    if ADD_RADIAL:
        total += tl.load(DR+edge, edge < edges, 0.)
    tl.store(DR+edge, total, edge < edges)


@triton.jit
def _project_first_harmonics(Y, Q, O, edges, L: tl.constexpr, ADJOINT: tl.constexpr, BLOCK: tl.constexpr,
                             WIDE: tl.constexpr=False):
    block = tl.program_id(0)
    if WIDE:
        block = block.to(tl.int64)
    e = block*BLOCK + tl.arange(0, BLOCK)
    hd: tl.constexpr = (L+1)**2
    for ell in tl.static_range(L+1):
        width = 2*ell+1
        offset = ell*(4*ell*ell-1)//3
        for m in tl.static_range(2*ell+1):
            value = tl.full((BLOCK,), 0., tl.float32)
            for k in tl.static_range(2*ell+1):
                if ADJOINT:
                    weight = tl.load(Q+offset+m*width+k)
                else:
                    weight = tl.load(Q+offset+k*width+m)
                value += tl.load(Y+e*hd+ell*ell+k, e < edges, 0.)*weight
            tl.store(O+e*hd+ell*ell+m, value, e < edges)


@triton.jit
def _channel_map(X, W, BIAS, IDX, Y, N, ACTIVE, PARTS: tl.constexpr, DEGREES: tl.constexpr,
                 XDIM: tl.constexpr, YDIM: tl.constexpr, XORDER: tl.constexpr, YORDER: tl.constexpr,
                 HAS_BIAS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                 WIDE: tl.constexpr=False):
    row_block, col_block, degree = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if WIDE:
        row_block = row_block.to(tl.int64)
        N = tl.cast(N, tl.int64)
        ACTIVE = tl.cast(ACTIVE, tl.int64)
    row = row_block*BM+tl.arange(0, BM)
    col = col_block*BN+tl.arange(0, BN)
    k = tl.arange(0, BK)
    for layout in tl.static_range(DEGREES):
        if degree == layout:
            xi = PARTS.value[layout*6]
            yi = PARTS.value[layout*6+1]
            inner = PARTS.value[layout*6+2]
            outer = PARTS.value[layout*6+3]
            width = PARTS.value[layout*6+4]
            wi = PARTS.value[layout*6+5]
            if row_block*BM < ACTIVE*width and col_block*BN < outer:
                node, m = row//width, row%width
                total = tl.full((BM, BN), 0., tl.float32)
                for block in range(tl.cdiv(inner, BK)):
                    word = block*BK+k
                    if XORDER == 0:
                        ax = node[:, None]*XDIM+xi+word[None, :]*width+m[:, None]
                    elif XORDER == 1:
                        ax = node[:, None]*XDIM+xi+m[:, None]*inner+word[None, :]
                    else:
                        ax = N*xi+row[:, None]*inner+word[None, :]
                    a = tl.load(X+ax, (node[:, None] < ACTIVE) & (word[None, :] < inner), 0.)
                    b = tl.load(W+wi+col[None, :]*inner+word[:, None],
                                (col[None, :] < outer) & (word[:, None] < inner), 0.)
                    total = tl.dot(a, b, total, input_precision="ieee")
                if HAS_BIAS and layout == 0:
                    species = tl.load(IDX+node, node < ACTIVE, 0)
                    total += tl.load(BIAS+species[:, None]*outer+col[None, :],
                                     (node[:, None] < ACTIVE) & (col[None, :] < outer), 0.)
                if YORDER == 0:
                    dst = node[:, None]*YDIM+yi+col[None, :]*width+m[:, None]
                elif YORDER == 1:
                    dst = node[:, None]*YDIM+yi+m[:, None]*outer+col[None, :]
                else:
                    dst = N*yi+row[:, None]*outer+col[None, :]
                tl.store(Y+dst, total, (node[:, None] < ACTIVE) & (col[None, :] < outer))


@triton.jit
def _energy_readouts(A, B, IDX, OWNED, W1, W2, WS, BIAS, LIN, LIN_BIAS, OUT, D_A, D_B, nodes,
                     C: tl.constexpr, H: tl.constexpr, BC: tl.constexpr, BH: tl.constexpr,
                     D1: tl.constexpr, ENERGY_SCALE: tl.constexpr, ENERGY_SHIFT: tl.constexpr,
                     HEAD1: tl.constexpr, HEAD2: tl.constexpr, SILU_SCALE: tl.constexpr,
                     HAS_MASK: tl.constexpr, WIDE: tl.constexpr=False):
    node = tl.program_id(0)
    if WIDE:
        node = node.to(tl.int64)
    species = tl.load(IDX+node)
    i, j = tl.arange(0, BC), tl.arange(0, BH)
    a = tl.load(A+node*D1+i, i < C, 0.).to(tl.float64)
    b = tl.load(B+node*C+i, i < C, 0.).to(tl.float64)
    weights = tl.load(W1+(species*H+j[:, None])*C+i[None, :], (j[:, None] < H) & (i[None, :] < C), 0.)
    final = tl.load(W2+j[:, None]*C+i[None, :], (j[:, None] < H) & (i[None, :] < C), 0.)
    hidden = tl.sum(weights*a[None, :]+final*b[None, :], axis=1)
    hidden += tl.load(BIAS+species*H+j, j < H, 0.)
    e = libdevice.exp(-tl.abs(hidden))
    sigmoid = tl.where(hidden >= 0., 1./(1.+e), e/(1.+e))
    last_weight = tl.load(WS+j, j < H, 0.)
    last = tl.sum(last_weight * hidden * sigmoid, axis=0)*tl.full((), SILU_SCALE, tl.float64)
    first_weight = tl.load(LIN+i, i < C, 0.)
    first = tl.sum(first_weight*a, axis=0)+tl.load(LIN_BIAS+species)
    head1, head2 = tl.full((), HEAD1, tl.float64), tl.full((), HEAD2, tl.float64)
    scale = tl.full((), ENERGY_SCALE, tl.float64)
    energy = (head1*first+head2*last)*scale+tl.full((), ENERGY_SHIFT, tl.float64)
    tl.store(OUT+node, energy)
    if HAS_MASK:
        scale *= tl.load(OWNED+node).to(tl.float64)
    d_hidden = head2*scale*tl.full((), SILU_SCALE, tl.float64) * last_weight * (sigmoid*(1.+hidden*(1.-sigmoid)))
    da = head1*scale*first_weight+tl.sum(d_hidden[:, None]*weights, axis=0)
    db = tl.sum(d_hidden[:, None]*final, axis=0)
    tl.store(D_A+node*C+i, da, i < C)
    tl.store(D_B+node*C+i, db, i < C)


@triton.jit
def _batched_readout_epilogue(Z, OWNED, WS, BIAS, LINEAR_BIAS, OUT, nodes,
                             H: tl.constexpr, BH: tl.constexpr, BN: tl.constexpr,
                             ENERGY_SCALE: tl.constexpr, ENERGY_SHIFT: tl.constexpr,
                             HEAD1: tl.constexpr, HEAD2: tl.constexpr, SILU_SCALE: tl.constexpr,
                             HAS_MASK: tl.constexpr, WIDE: tl.constexpr=False):
    block = tl.program_id(0)
    if WIDE:
        block = block.to(tl.int64)
    atom = block * BN + tl.arange(0, BN)
    h = tl.arange(0, BH)
    valid = atom < nodes
    valid_hidden = valid[:, None] & (h[None, :] < H)
    row = atom * (H + 1)
    index = row[:, None] + h[None, :]
    hidden = tl.load(Z + index, valid_hidden, 0.) + tl.load(BIAS + h, h < H, 0.)[None, :]
    e = libdevice.exp(-tl.abs(hidden))
    sigmoid = tl.where(hidden >= 0., 1., e) / (1. + e)
    last_weight = tl.load(WS + h, h < H, 0.)
    silu_scale = tl.full((), SILU_SCALE, tl.float64)
    last = tl.sum(last_weight[None, :] * hidden * sigmoid, axis=1) * silu_scale
    first = tl.load(Z + row + H, valid, 0.) + tl.load(LINEAR_BIAS)
    head1, head2 = tl.full((), HEAD1, tl.float64), tl.full((), HEAD2, tl.float64)
    scale = tl.full((BN,), ENERGY_SCALE, tl.float64)
    energy = (head1 * first + head2 * last) * scale + tl.full((), ENERGY_SHIFT, tl.float64)
    tl.store(OUT + atom, energy, valid)
    if HAS_MASK:
        scale *= tl.load(OWNED + atom, valid, 0).to(tl.float64)
    d_hidden = (head2 * scale[:, None] * silu_scale * last_weight[None, :]
                * (sigmoid * (1. + hidden * (1. - sigmoid))))
    tl.store(Z + index, d_hidden, valid_hidden)
    tl.store(Z + row + H, head1 * scale, valid)


@triton.jit
def _linear_readout(X, W, ENERGY, C: tl.constexpr, STRIDE: tl.constexpr, BLOCK: tl.constexpr,
                    HEAD: tl.constexpr, FIRST: tl.constexpr, WIDE: tl.constexpr=False):
    node = tl.program_id(0)
    if WIDE:
        node = node.to(tl.int64)
    i = tl.arange(0, BLOCK)
    x = tl.load(X+node*STRIDE+i, i < C, 0.).to(tl.float64)
    w = tl.load(W+i, i < C, 0.)
    value = tl.sum(x*w, axis=0)*tl.full((), HEAD, tl.float64)
    if not FIRST:
        value += tl.load(ENERGY+node)
    tl.store(ENERGY+node, value)


@triton.jit
def _final_readout(X, W, LAST, OWNED, ENERGY, DX, C: tl.constexpr, H: tl.constexpr,
                   BC: tl.constexpr, BH: tl.constexpr, HEAD: tl.constexpr,
                   SCALE: tl.constexpr, SHIFT: tl.constexpr, ACTIVATION: tl.constexpr, MASK: tl.constexpr,
                   WIDE: tl.constexpr=False):
    node = tl.program_id(0)
    if WIDE:
        node = node.to(tl.int64)
    i, j = tl.arange(0, BC), tl.arange(0, BH)
    x = tl.load(X+node*C+i, i < C, 0.).to(tl.float64)
    w = tl.load(W+j[:, None]*C+i[None, :], (j[:, None] < H) & (i[None, :] < C), 0.)
    last = tl.load(LAST+j, j < H, 0.)
    h = tl.sum(w*x[None, :], axis=1)
    e = libdevice.exp(-tl.abs(h))
    sigmoid = tl.where(h >= 0., 1./(1.+e), e/(1.+e))
    factor = tl.full((), HEAD*ACTIVATION, tl.float64)
    value = tl.sum(last*h*sigmoid, axis=0)*factor + tl.load(ENERGY+node)
    scale = tl.full((), SCALE, tl.float64)
    tl.store(ENERGY+node, value*scale+tl.full((), SHIFT, tl.float64))
    if MASK:
        scale *= tl.load(OWNED+node).to(tl.float64)
    dh = last*sigmoid*(1.+h*(1.-sigmoid))*(factor*scale)
    tl.store(DX+node*C+i, tl.sum(dh[:, None]*w, axis=0), i < C)


@triton.jit
def _linear_readout_adjoint(DX, W, OWNED, nodes, C: tl.constexpr, STRIDE: tl.constexpr,
                            SCALE: tl.constexpr, MASK: tl.constexpr, BLOCK: tl.constexpr,
                            WIDE: tl.constexpr=False):
    block = tl.program_id(0)
    if WIDE:
        block = block.to(tl.int64)
    i = block*BLOCK+tl.arange(0, BLOCK)
    node, channel = i//C, i%C
    index = node*STRIDE+channel
    update = tl.load(W+channel)*tl.full((), SCALE, tl.float64)
    if MASK:
        update *= tl.load(OWNED+node, node < nodes, 0).to(tl.float64)
    value = tl.load(DX+index, node < nodes, 0)
    tl.store(DX+index, value+update.to(tl.float32), node < nodes)


@triton.jit
def _edge_adjoint(V, R, A, B, G, H, J, OUT, edges, SCALE: tl.constexpr, BLOCK: tl.constexpr,
                  COMBINED: tl.constexpr, WIDE: tl.constexpr=False,
                  ZPAIR=None, ZTYPES=None, ZSRC=None, ZDST=None, ZMASK=None, ZROWS=None,
                  ZSPECIES: tl.constexpr=0, ZINNER: tl.constexpr=0., ZOUTER: tl.constexpr=0.):
    block = tl.program_id(0)
    if WIDE:
        block = block.to(tl.int64)
    e = block*BLOCK + tl.arange(0, BLOCK)
    valid = e < edges
    r = tl.load(R+e, valid, 1.)
    active = tl.load(J+e, valid, -1) >= 0
    radius_gradient = tl.load(A+e, active, 0.)
    if not COMBINED:
        radius_gradient += tl.load(B+e, active, 0.)
    radius_gradient = radius_gradient.to(tl.float64)
    radius_gradient *= tl.full((), SCALE*2., tl.float64)
    if ZPAIR is not None:
        source = tl.load(ZSRC+e, valid, 0)
        target = tl.load(ZDST+e, valid, 0)
        zs = tl.load(ZTYPES+source, valid, 0)
        zt = tl.load(ZTYPES+target, valid, 0)
        if ZMASK is not None:
            ms = tl.load(ZMASK+source, valid & (source<ZROWS), 0).to(tl.float64)
            mt = tl.load(ZMASK+target, valid & (target<ZROWS), 0).to(tl.float64)
        else:
            ms = (valid & (source<ZROWS)).to(tl.float64)
            mt = (valid & (target<ZROWS)).to(tl.float64)
        radius_gradient += ordinary_zbl_radial(r, zs, zt, ZPAIR, ZSPECIES, ZINNER, ZOUTER)*(ms+mt)
    dot = tl.full((BLOCK,), 0., tl.float64)
    ux, uy, uz = tl.full((BLOCK,), 0., tl.float64), tl.full((BLOCK,), 0., tl.float64), tl.full((BLOCK,), 0., tl.float64)
    gx, gy, gz = ux, uy, uz
    for axis in tl.static_range(3):
        vector = tl.load(V+3*e+axis, active, 0.)
        grad = tl.load(G+3*e+axis, active, 0.)
        if not COMBINED:
            grad += tl.load(H+3*e+axis, active, 0.)
        grad = grad.to(tl.float64)
        unit = libdevice.div_rn(vector, tl.where(active, r, 1.))
        dot += grad*unit
        if axis == 0:
            ux, gx = unit, grad
        elif axis == 1:
            uy, gy = unit, grad
        else:
            uz, gz = unit, grad
    denominator = tl.where(active, r, 1.)
    tl.store(OUT+3*e, libdevice.div_rn(gx-ux*dot, denominator)+ux*radius_gradient, valid)
    tl.store(OUT+3*e+1, libdevice.div_rn(gy-uy*dot, denominator)+uy*radius_gradient, valid)
    tl.store(OUT+3*e+2, libdevice.div_rn(gz-uz*dot, denominator)+uz*radius_gradient, valid)


@triton.jit
def _node_forces(PTR, ARCS, GRAD, OUT, BLOCK: tl.constexpr, WIDE: tl.constexpr=False):
    node, axis = tl.program_id(0), tl.program_id(1)
    if WIDE:
        node = node.to(tl.int64)
    begin, end = tl.load(PTR+node), tl.load(PTR+node+1)
    lane = tl.arange(0, BLOCK)
    force = tl.full((BLOCK,), 0., tl.float64)
    for start in range(begin, end, BLOCK):
        ix = start+lane
        arc = tl.load(ARCS+ix, ix < end, 0)
        g = tl.load(GRAD+3*(arc//2)+axis, ix < end, 0.)
        force += tl.where(arc%2 != 0, g, -g)
    tl.store(OUT+3*node+axis, tl.sum(force, axis=0))


@triton.jit
def _virial(V, G, O, edges, BLOCK: tl.constexpr, WIDE: tl.constexpr=False):
    block = tl.program_id(0)
    if WIDE:
        block = block.to(tl.int64)
    e = block*BLOCK+tl.arange(0, BLOCK)
    for i in tl.static_range(3):
        x = tl.load(V+e*3+i, e < edges, 0.).to(tl.float64)
        for j in tl.static_range(3):
            y = tl.load(G+e*3+j, e < edges, 0.).to(tl.float64)
            tl.store(O+block*9+i*3+j, tl.sum(x*y, axis=0))


@triton.jit
def _finish(ATOMIC, OWNED, PARTIAL, CELL, ENERGY, STRESS, nodes, blocks,
            MASK: tl.constexpr, HAS_STRESS: tl.constexpr, BLOCK: tl.constexpr, WIDE: tl.constexpr=False):
    group = tl.program_id(0)
    k = tl.arange(0, BLOCK)
    if WIDE:
        nodes = tl.cast(nodes, tl.int64)
        blocks = tl.cast(blocks, tl.int64)
    if group == 0:
        energy = tl.full((BLOCK,), 0., tl.float64)
        for start in range(0, nodes, BLOCK):
            ix = start+k
            value = tl.load(ATOMIC+ix, ix < nodes, 0.)
            if MASK:
                value *= tl.load(OWNED+ix, ix < nodes, 0.).to(tl.float64)
            energy += value
        tl.store(ENERGY, tl.sum(energy, axis=0))
    elif HAS_STRESS:
        i, j = (group-1)//3, (group-1)%3
        subtotal = tl.full((BLOCK,), 0., tl.float64)
        for start in range(0, blocks, BLOCK):
            row = start+k
            a = tl.load(PARTIAL+row*9+i*3+j, row < blocks, 0.)
            b = tl.load(PARTIAL+row*9+j*3+i, row < blocks, 0.)
            subtotal += (a+b)*.5
        xx, xy, xz = tl.load(CELL).to(tl.float64), tl.load(CELL+1).to(tl.float64), tl.load(CELL+2).to(tl.float64)
        yx, yy, yz = tl.load(CELL+3).to(tl.float64), tl.load(CELL+4).to(tl.float64), tl.load(CELL+5).to(tl.float64)
        zx, zy, zz = tl.load(CELL+6).to(tl.float64), tl.load(CELL+7).to(tl.float64), tl.load(CELL+8).to(tl.float64)
        volume = tl.abs(xx*(yy*zz-yz*zy) - xy*(yx*zz-yz*zx) + xz*(yx*zy-yy*zx))
        volume = tl.maximum(volume, tl.full((), 1e-10, tl.float64))
        tl.store(STRESS+group-1, tl.sum(subtotal, axis=0)/volume)


@triton.jit
def _energy_partials(ATOMIC, OWNED, PARTIAL, nodes, MASK: tl.constexpr, BLOCK: tl.constexpr,
                     WIDE: tl.constexpr=False):
    block = tl.program_id(0)
    if WIDE:
        block = block.to(tl.int64)
    index = block*BLOCK + tl.arange(0, BLOCK)
    value = tl.load(ATOMIC+index, index < nodes, 0.)
    if MASK:
        value *= tl.load(OWNED+index, index < nodes, 0.).to(tl.float64)
    tl.store(PARTIAL+tl.program_id(0), tl.sum(value, axis=0))


class _ChannelMap:
    """Frozen degree-wise matrix maps between message and node layouts."""

    def __init__(self, matrices, *, bias=None, input_order=0, output_order=0, implementation="auto",
                 hidden_lmax=None):
        self.channels = matrices[0].size(0)
        self.implementation = "auto" if implementation == "legacy" else implementation
        self.schedule = ("legacy" if implementation == "legacy" else
                         getenv("ICTC_HP_CHANNEL_MAP_SCHEDULE", "stable"))
        if self.schedule not in ("legacy", "stable"):
            raise ValueError("ICTC_HP_CHANNEL_MAP_SCHEDULE must be legacy or stable")
        self.hidden_lmax = len(matrices)-1 if hidden_lmax is None else hidden_lmax
        # Domain decomposition changes receiver counts, not the channel maps.
        # Keep high-degree maps on one implementation across those domains.
        self.metadata_gemm = (self.schedule == "stable" and self.hidden_lmax >= 2
                              and self.channels >= 64)
        self.forward_parts = self._parts(matrices)
        self.adjoint_parts = self._parts(tuple(w.T for w in matrices))
        self.input_size = sum((2*l+1)*w.size(1) for l, w in enumerate(matrices))
        self.output_size = sum((2*l+1)*w.size(0) for l, w in enumerate(matrices))
        self.input_order = input_order
        self.output_order = output_order
        self.bias = bias
        if self.implementation == "cublas" or (self.implementation == "auto" and
                                              (self.channels >= 192 or self.metadata_gemm)):
            self.matrices = tuple(w.contiguous() for w in matrices)
            self.forward_weight = self.adjoint_weight = None
        else:
            self.forward_weight = torch.cat(tuple(w.reshape(-1) for w in matrices))
            self.adjoint_weight = torch.cat(tuple(w.T.reshape(-1) for w in matrices))
            # Alias the packed forward weights so shape dispatch needs no
            # resident copy of the matrices for the library kernels.
            self.matrices = tuple(self.forward_weight[wi:wi+inner*outer].view(outer, inner)
                                  for _, _, inner, outer, _, wi in self.forward_parts)

    @staticmethod
    def _parts(matrices):
        parts = []
        xi = yi = wi = 0
        for ell, weight in enumerate(matrices):
            outer, inner = weight.shape
            width = 2*ell+1
            parts.append((xi, yi, inner, outer, width, wi))
            xi += inner*width
            yi += outer*width
            wi += inner*outer
        return tuple(parts)

    def uses_gemm(self, nodes):
        if self.implementation != "auto":
            return self.implementation == "cublas"
        return self.metadata_gemm or self.channels >= 192 or (self.channels >= 64 and nodes >= 4096)

    def apply(self, x, types, *, adjoint=False, out=None, recorder=None, owned_nodes=None):
        if adjoint:
            weights, parts = self.adjoint_weight, self.adjoint_parts
            in_size, out_size = self.output_size, self.input_size
            in_order, out_order = self.output_order, self.input_order
        else:
            weights, parts = self.forward_weight, self.forward_parts
            in_size, out_size = self.input_size, self.output_size
            in_order, out_order = self.input_order, self.output_order
        bias = None if adjoint else self.bias
        nodes = x.size(0)
        active = nodes if owned_nodes is None else owned_nodes
        if not 0 <= active <= nodes:
            raise ValueError("Owned channel-map prefix is outside the node field")
        if active < nodes and recorder is not None:
            raise ValueError("Distributed channel maps use ordinary dynamic launches")
        if out is None:
            out = x.new_empty(nodes, out_size)
        if not active:
            return out.zero_()
        if self.uses_gemm(nodes):
            if recorder is not None:
                raise RuntimeError("Library GEMMs use the direct explicit launch path")
            self._gemm(x, types, adjoint, out, parts, in_order, out_order, active)
        else:
            grid = (triton.cdiv(active*parts[-1][4], 16),
                    triton.cdiv(max(part[3] for part in parts), 32), len(parts))
            launch(_channel_map, grid, x, weights, x if bias is None else bias, types, out, nodes, active,
                   tuple(v for part in parts for v in part), len(parts), in_size, out_size,
                   in_order, out_order, bias is not None, 16, 32, 32, WIDE=wide_offsets(x, out),
                   num_warps=4, recorder=recorder)
        # Clear only after computing the owned prefix: explicit adjoints can
        # reuse an input buffer. Degree-plane strides still use the full N.
        if active < nodes:
            if out_order == 2:
                for _, yi, _, outer, width, _ in parts:
                    out.view(-1).narrow(0, nodes*yi+active*width*outer,
                                        (nodes-active)*width*outer).zero_()
            else:
                out[active:].zero_()
        return out

    def _gemm(self, x, types, adjoint, out, parts, in_order, out_order, active):
        nodes = x.size(0)
        for ell, (xi, yi, inner, outer, width, _) in enumerate(parts):
            if in_order == 2:
                value = x.view(-1).narrow(0, nodes*xi, active*width*inner).view(active*width, inner)
            else:
                value = x[:active].narrow(1, xi, width*inner)
                if in_order == 0:
                    value = value.view(active, inner, width).transpose(1, 2).reshape(active*width, inner)
                elif width != 1:
                    value = value.reshape(active*width, inner)
            weight = self.matrices[ell]
            if out_order == 2:
                target = out.view(-1).narrow(0, nodes*yi, active*width*outer).view(active*width, outer)
                torch.mm(value, weight if adjoint else weight.T, out=target)
            else:
                part = torch.mm(value, weight if adjoint else weight.T).view(active, width, outer)
                if self.bias is not None and not adjoint and ell == 0:
                    part.add_(self.bias.index_select(0, types[:active])[:, None, :])
                if out_order == 0:
                    part = part.transpose(1, 2)
                out[:active].narrow(1, yi, width*outer).view(part.shape).copy_(part)
        return out


def _product_matrices(product):
    channels = product.channels
    linear = product.linear
    instructions = linear.instructions
    if (getattr(linear, "bias", None) is not None and linear.bias.numel()) or len(instructions) != product.target_lmax+1:
        return None
    result = []
    offset = 0
    for ell, instruction in enumerate(instructions):
        if instruction.i_in != ell or instruction.i_out != ell or instruction.path_shape != (channels, channels):
            return None
        raw = linear.weight[offset:offset+channels*channels]
        result.append(raw.reshape(channels, channels).T * instruction.path_weight)
        offset += channels*channels
    return tuple(result)


class _Circuit:
    def __init__(self, owner, exemplar):
        from ..factorized_circuit import _kernel
        from ..factorized_contraction import _plan, _projected_bank

        values = exemplar.new_empty(1, owner.channels, (owner.lmax+1)**2)
        plan = _plan(owner, values)
        if plan is None:
            raise ValueError("The frozen contraction does not reconstruct the source coupling tensors")
        self.kernel = _kernel(plan, True, True)
        self.bank = _projected_bank(owner, plan, values)
        self.channels = owner.channels
        self.input_size = owner.channels * (owner.lmax+1)**2
        self.output_size = owner.channels * (owner.target_lmax+1)**2

    def apply(self, x, types, grad=None, *, out=None, recorder=None, owned_nodes=None):
        mode = int(grad is not None)
        if owned_nodes is not None and owned_nodes < x.size(0):
            if recorder is not None:
                raise ValueError("Distributed node circuits use ordinary dynamic launches")
            if out is None:
                out = x.new_zeros(x.size(0), self.input_size if mode else self.output_size)
            # Preserve an aliased primal until the same per-node adjoint has
            # consumed its owned prefix. Ghost derivatives stay exactly zero.
            self.apply(x[:owned_nodes], types[:owned_nodes], None if grad is None else grad[:owned_nodes],
                       out=out[:owned_nodes])
            out[owned_nodes:].zero_()
            return out
        if out is None:
            out = x.new_empty(x.size(0), self.input_size if mode else self.output_size)
        launch(self.kernel, (triton.cdiv(x.size(0)*self.channels, 128),),
            x, self.bank, x if grad is None else grad, x, self.bank, types, out, x.size(0),
            self.channels, mode, False, False, 128, False, num_warps=4, enable_fp_fusion=True, recorder=recorder)
        return out


def _add_species_skip(output, features, weights, rows, *, adjoint=False):
    nodes = features.size(0)
    offset = 0
    for ell, weight in enumerate(weights):
        channels, magnetic = weight.size(1), 2*ell+1
        width = channels*magnetic
        block = features[:, offset:offset+width].view(nodes, channels, magnetic)
        target = output[:, offset:offset+width].view_as(block)
        target.add_(grouped_species_linear(block, weight.mT if adjoint else weight, rows))
        offset += width


def _prepared_radial(table, model, specs):
    from .moments import first_weights

    sample = model.node_embedding.weight
    species = len(model.atomic_numbers)
    elements = torch.arange(species, device=sample.device)
    first = model.interactions[0]
    base = first_weights(first, model.node_embedding, elements, specs, fp64=True)
    bank = table.first.double().flatten(0, 1)
    channels = model.channels
    packed = sample.new_empty(species, species, table.intervals, table.degree+1, len(specs)*channels)
    for receiver in range(species):
        for (_, ell, _), w in zip(specs, base, strict=True):
            selector = first.message_selector.weights[str(ell)][receiver].double()
            weights = (selector @ w).view(channels, species, 64).permute(1, 0, 2)
            value = bank @ (weights / max(1e-8, first.avg_num_neighbors)).mT
            target = packed[receiver, ..., ell*channels:(ell+1)*channels]
            target.copy_(value.view_as(target))
    return packed


class FrozenInference:
    """Frozen CUDA execution with explicit coordinate adjoints and live shapes."""

    _ordinary_zbl = None
    _first_basis = None
    _vector_angular = None
    _ordinary_readouts = None
    _c64_spec = None
    _c64_mode = "off"
    _c64_capacity_guard = False
    _auto_messages_enabled = False
    _auto_message_scope = None
    _c64_first = None
    _c64_first_page = 0
    _c64_model_ref = None
    _first_factored = False
    _general_first_moments = False
    _general_receiver_message = False
    _receiver_grouping = "original"
    _shared_forward_enabled = False

    @torch.no_grad()
    def __init__(self, plan, matrices, channel_projection):
        from ..generated_direction_harmonics import _plan as angular_plan
        from ..pure_cartesian_ictd_layers import _fp64_readout_weight

        model, table = plan.model, plan._radial
        c = model.channels
        self.table, self.spec = table, plan._spec
        self.channels, self.degree = c, model.ictd_fix_edge_lmax
        self.species = len(model.atomic_numbers)
        self._atomic_numbers = model.atomic_numbers
        self._element_indices = {number: index for index, number in enumerate(model.atomic_numbers)}
        sample = model.node_embedding.weight
        self.angular = angular_plan(sample, self.degree)
        self.angular_add = angular_plan(sample, self.degree, accumulate_adjoint=True)
        self.first_q = torch.cat(tuple(q.flatten() for _, _, q in plan._first_specs))
        from .frozen_first_windows import FirstArena, fallback_bytes

        self.first_arena_bytes = fallback_bytes(model, table)
        self._first_arena = FirstArena(sample, self.first_arena_bytes) if self.first_arena_bytes else None
        self.first_table = (_prepared_radial(table, model, plan._first_specs)
                            if self._first_arena is None else None)
        self.circuits = tuple(_Circuit(p.symmetric_contractions, sample) for p in model.products)
        self._first_basis = self._vector_angular = None
        if getenv("HPX_ORDINARY_FIRST_BASIS_FUSION", "1") == "1":
            from .frozen_first_basis import prepare_first_basis

            self._first_basis = prepare_first_basis(
                self.circuits[0], model.products[0].symmetric_contractions, self.first_q)
        if getenv("HPX_ORDINARY_VECTOR_HARMONICS", "1") == "1":
            from .frozen_first_basis import vector_harmonics_kernel

            self._vector_angular = vector_harmonics_kernel(self.angular)
        self.specs = plan._message_specs
        self._degree_workspaces = {}
        self._receiver_specs = None
        self.receiver_workspace = "auto"
        self._native_extension = None
        self._host_schedule = None
        self._host_lock = RLock()
        self._c64_spec = None
        self._c64_first = None
        self._ordinary_receiver_specs = {}
        self._ordinary_forward_specs = {}
        frozen_default = (sample.is_cuda and sample.dtype == torch.float32 and not torch.version.hip
                          and torch.cuda.get_device_capability(sample.device) == (8, 0)
                          and self.degree in (1, 2, 3) and len(model.interactions) >= 2
                          and table.degree == 3 and not model.training
                          and not any(p.requires_grad for p in model.parameters()))
        c64_family = (c == 64 and model.lmax == 1 and self.degree == 3
                      and len(model.interactions) == 2 and table.degree == 3)
        c64_default = frozen_default and c64_family
        shared_default = (frozen_default and c >= 64 and self.degree == 3
                          and not (c64_family and getenv("HPX_ORDINARY_C64_MESSAGE") is not None))
        shared_policy = getenv("HPX_ORDINARY_SHARED_FORWARD", "1" if shared_default else "0")
        if shared_policy not in ("0", "1"):
            raise ValueError("HPX_ORDINARY_SHARED_FORWARD must be 0 or 1")
        self._shared_forward_enabled = shared_policy == "1"
        self._shared_forward_options = (64 if c <= 64 else 128, 56, 16)
        if self._shared_forward_enabled:
            self._shared_forward_options = (
                int(getenv("HPX_ORDINARY_SHARED_FORWARD_TILE", str(self._shared_forward_options[0]))),
                int(getenv("HPX_ORDINARY_SHARED_FORWARD_FIELDS", "56")),
                int(getenv("HPX_ORDINARY_SHARED_FORWARD_WINDOW", "16")))
            tile, fields, window = self._shared_forward_options
            if tile not in (32, 64, 128) or fields not in (32, 48, 56, 64) or window not in (8, 16):
                raise ValueError("Shared forward requires tile 32/64/128, fields 32/48/56/64 and window 8/16")
        self._c64_first_page = 0
        first_factored = getenv("HPX_ORDINARY_FIRST_FACTORED", "1")
        if first_factored not in ("0", "1"):
            raise ValueError("HPX_ORDINARY_FIRST_FACTORED must be 0 or 1")
        self._first_factored = first_factored == "1"
        general_first = getenv("HPX_ORDINARY_FIRST_MOMENTS")
        general_receiver = getenv("HPX_ORDINARY_RECEIVER_MESSAGE")
        for name, policy in (("HPX_ORDINARY_FIRST_MOMENTS", general_first),
                             ("HPX_ORDINARY_RECEIVER_MESSAGE", general_receiver)):
            if policy not in (None, "0", "1"):
                raise ValueError(f"{name} must be 0 or 1")
        # Keep legacy C64 opt-outs and explicit development schedules. A new
        # common flag takes precedence; absent flags use the validated family.
        if general_first is None and not (c64_family and getenv("HPX_ORDINARY_C64_FIRST_MOMENTS") is not None):
            general_first = "1" if frozen_default else None
        if general_receiver is None and not (c64_family and getenv("HPX_ORDINARY_C64_MESSAGE") is not None):
            general_receiver = "1" if frozen_default else None
        self._general_first_moments = general_first == "1"
        self._general_receiver_message = general_receiver == "1"
        self._receiver_grouping = (getenv("HPX_ORDINARY_RECEIVER_GROUPS", "input" if frozen_default else "original")
                                   if self._general_receiver_message else "original")
        if self._receiver_grouping not in ("original", "input"):
            raise ValueError("HPX_ORDINARY_RECEIVER_GROUPS must be original or input")
        first_policy = (general_first if general_first is not None else
                        getenv("HPX_ORDINARY_C64_FIRST_MOMENTS", "1" if c64_default else "0"))
        if first_policy not in ("0", "1"):
            raise ValueError("HPX_ORDINARY_C64_FIRST_MOMENTS must be 0 or 1")
        if first_policy == "1":
            first_page = int(getenv("HPX_ORDINARY_FIRST_MOMENTS_TILE",
                                   getenv("HPX_ORDINARY_C64_FIRST_TILE", "32768")))
            if not 1 <= first_page <= 32768:
                raise ValueError("Frozen first-moment tile must be in [1, 32768]")
            self._c64_first_page = first_page
        self._c64_model_ref = ref(model)
        self._c64_first_specs, self._c64_first_odd = plan._first_specs, plan._odd
        self._c64_mode = getenv("HPX_ORDINARY_C64_MESSAGE", "receiver48" if c64_default else "off")
        if general_receiver == "0":
            self._c64_mode = "off"
        if self._c64_mode != "off":
            from .frozen_c64_message import _MODES

            if self._c64_mode not in _MODES:
                raise ValueError(f"HPX_ORDINARY_C64_MESSAGE must be one of {', '.join(_MODES)}")
        self.scale = float(model.energy_output_scale) if model.energy_output_scale is not None else 1.
        self.shift = float(model.energy_output_shift) if model.energy_output_shift is not None else 0.
        self._ordinary_zbl = getattr(plan, "_ordinary_zbl", None)
        self._ordinary_readouts = None
        if getenv("HPX_ORDINARY_FP32_HIDDEN_READOUT", "1") == "1":
            from .ordinary_readout import energy_readouts, final_readout

            self._ordinary_readouts = energy_readouts, final_readout
        self.head1, self.head2 = tuple(float(model._readout_head_scale(i, sample.double())) for i in (0, 1))
        readout = model.last_layer_energy_readout
        w2, final = (_fp64_readout_weight(layer) for layer in (readout.linear_1, readout.linear_2))
        self.energy2_output = final.contiguous()
        self.hidden = w2.size(0)
        self.silu_scale = readout.activation._scale
        self.first_sc = model.mace_first_layer_sc0
        channel_map = partial(_ChannelMap, implementation=channel_projection,
                              hidden_lmax=max(len(weights)-1 for weights in matrices))
        if len(self.circuits) > 2:
            self.product_maps = tuple(channel_map(weights) for weights in matrices)
            self.linear_ups = tuple(channel_map(tuple(layer.weight.detach() for layer in block.linear_up.adapters.values()),
                                                output_order=1) for block in model.interactions[1:])
            self.message_maps = tuple(channel_map(tuple(w.detach() / max(1e-8, block.avg_num_neighbors)
                                                        for w in spec["message_weights"]), input_order=2)
                                      for block, spec in zip(model.interactions[1:], self.specs, strict=True))
            self.skips = tuple(tuple(block.self_connection.weights[str(l)].detach()
                                     for l in range(block.sc_lmax+1)) for block in model.interactions[1:])
            self.linear_readouts = tuple(_fp64_readout_weight(layer.readout).contiguous()
                                         for layer in model.layer_energy_readouts)
            self.final_readout = w2.contiguous()
            return

        second = model.interactions[1]
        p1, p2 = matrices
        post = tuple(layer.weight.detach() @ product for layer, product in zip(second.linear_up.adapters.values(), p1, strict=True))
        if self.first_sc is None:
            self.first_sc = sample.new_zeros(self.species, c)
        first_bias = self.first_sc.double() @ second.linear_up.adapters["0"].weight.T.double()
        self.first_map = channel_map(post, output_order=1, bias=first_bias.float())
        normalized = tuple(w.detach() / max(1e-8, second.avg_num_neighbors) for w in self.spec["message_weights"])
        self.second_map = channel_map(normalized, input_order=2)
        skip = second.self_connection.weights["0"].detach()
        readout_first = model.layer_energy_readouts[0].readout
        w1 = _fp64_readout_weight(readout_first)
        self.energy1 = (w1 @ p1[0].double()).contiguous()
        self.energy_bias1 = (self.first_sc.double() @ w1.T).contiguous()
        self.energy2_first = (w2[None] @ skip.double() @ p1[0].double()).contiguous()
        self.energy_bias2 = (w2[None] @ skip.double() @ self.first_sc.double()[..., None]).squeeze(-1).contiguous()
        self.energy2_second = (w2 @ p2[0].double()).contiguous()
        self._batched_readout_weights = None
        if getenv("ICTC_HP_BATCHED_FP64_READOUT") == "1":
            # Include the independent first-layer linear readout as the last column.
            linear = self.energy1.reshape(1, 1, c).expand(self.species, 1, c)
            first = torch.cat((self.energy2_first, linear), dim=1)
            second = torch.cat((self.energy2_second, self.energy2_second.new_zeros((1, c))))
            self._batched_readout_weights = first, second

    @staticmethod
    def _physical_terms(feature_exchange):
        return feature_exchange is None or getattr(feature_exchange, "capacity_physical_terms", True)

    def _local_c64_message(self, graph, complete_local, recorder):
        qualified = (self._c64_mode != "off" and complete_local and recorder is None
                     and not self._degree_workspaces and len(self.circuits) == 2
                     and self.channels == 64 and self.degree == 3 and self.table.degree == 3
                     and self.spec["plan"].get("xdim") == 256
                     and graph.num_atoms >= 4096 and graph.num_bonds >= 16384)
        if not qualified:
            self._c64_spec = None
            return None
        # Capacity admission is sized for the original coefficient bank.
        # Single traversal shares it; packed variants need an extra bank.
        scope = self._auto_context(graph, recorder)
        admitted = scope is not None and scope.complete
        mode = (self._c64_mode if not self._c64_capacity_guard
                or admitted and self._c64_mode in ("single", "receiver0", "receiver48") else "single")
        stream = torch.cuda.current_stream(self.spec["radial_table"].device)
        if (self._c64_spec is None or self._c64_spec.get("_c64_stream") != stream
                or self._c64_spec.get("_c64_mode") != mode):
            self._c64_spec = None
            from .frozen_c64_message import prepare

            local = prepare(self.spec, self.table.degree, mode=mode)
            if local is not None:
                local.update(_c64_stream=stream, _c64_mode=mode)
            self._c64_spec = local
        return self._c64_spec

    def _local_c64_first(self, graph, complete_local, recorder, folded_first):
        scope = self._auto_context(graph, recorder)
        admitted = scope is not None and scope.complete
        qualified = (self._c64_first_page > 0 and complete_local and folded_first
                     and recorder is None and (not self._c64_capacity_guard or admitted)
                     and graph.num_atoms >= 4096 and graph.num_bonds >= 16384
                     and not torch.is_inference_mode_enabled() and not torch.is_autocast_enabled("cuda")
                     and not torch.backends.cuda.matmul.allow_tf32)
        if not self._general_first_moments:
            qualified = (qualified and not self._degree_workspaces and len(self.circuits) == 2
                         and self.channels == 64 and self.degree == 3 and self.table.degree == 3
                         and self.spec["plan"].get("xdim") == 256)
        window_bytes = scope.first_budget if admitted else 1 << 30
        if qualified and self._c64_capacity_guard:
            from .frozen_first_moments import full_workspace_bytes

            model = None if self._c64_model_ref is None else self._c64_model_ref()
            required = (None if model is None else
                        full_workspace_bytes(model, self.table, graph, self._c64_first_page,
                                             window_bytes=window_bytes))
            qualified = required is not None and required <= scope.first_budget
            self._auto_message_diagnostics.update(first_required_bytes=required,
                                                  first_admitted=qualified)
        if not qualified:
            self._c64_first = None
            return None
        stream = torch.cuda.current_stream(graph.device)
        if (self._c64_first is None or not self._c64_first.matches(graph, stream)
                or getattr(self._c64_first, "planned_bytes", 0) > window_bytes):
            self._c64_first = None
            model = None if self._c64_model_ref is None else self._c64_model_ref()
            if model is not None and len(graph._species) > 3:
                from .frozen_c64_first import _full_receivers
                from .frozen_first_sender import prepare_sender

                if self._first_factored:
                    from .frozen_first_factored import prepare_factored

                    self._c64_first = prepare_factored(model, self.table, self._c64_first_specs,
                        self._c64_first_odd, graph, page=self._c64_first_page, budget=window_bytes,
                        capacity_complete=admitted, consume=True)
                if self._c64_first is None and _full_receivers(graph, admitted):
                    self._c64_first = prepare_sender(model, self.table, self._c64_first_specs,
                        self._c64_first_odd, graph, graph.num_atoms, page=self._c64_first_page,
                        budget=window_bytes)
            if model is not None and self._c64_first is None:
                if self._general_first_moments:
                    from .frozen_first_moments import prepare
                else:
                    from .frozen_c64_first import prepare

                self._c64_first = prepare(model, self.table, self._c64_first_specs,
                                          self._c64_first_odd, graph, self._c64_first_page,
                                          capacity_complete=admitted, window_bytes=window_bytes)
        if admitted and len(graph._species) > 3:
            self._auto_message_diagnostics.update(
                first_admitted=self._c64_first is not None,
                first_required_bytes=getattr(self._c64_first, "planned_bytes", None))
        return self._c64_first

    def _auto_context(self, graph, recorder=None):
        scope = self._auto_message_scope
        return (scope if self._auto_messages_enabled and self._c64_capacity_guard
                and recorder is None and scope is not None and scope.graph_ref() is graph else None)

    def _bounded_first(self, graph, receivers, rows=None):
        """Replay the ordinary first message with the caller's chosen basis."""
        from .frozen_first_windows import prepare_window

        model = self._c64_model_ref()
        if model is None:
            raise RuntimeError("Rebind the ordinary first message to a live frozen model")
        helper = prepare_window(model, self.table, self._c64_first_specs, self._c64_first_odd,
            graph, receivers, rows=rows, page=self._c64_first_page or 32768,
            arena=self._first_arena, budget=self.first_arena_bytes)
        if helper is None:
            raise RuntimeError("Invalid ordinary first-message window metadata or workspace")
        return helper

    def _auto_prefix_first(self, graph, feature_exchange, recorder=None):
        from ...interfaces.layer_prefix import DependencyPrefix

        scope = self._auto_context(graph, recorder)
        if (scope is None or scope.complete or len(self.circuits) != 2
                or not isinstance(feature_exchange, DependencyPrefix)
                or not self.compact_receivers_enabled(graph, feature_exchange)
                or not self._c64_first_page or self._first_basis is None):
            return None
        model = None if self._c64_model_ref is None else self._c64_model_ref()
        if model is None:
            return None
        from .frozen_first_moments import prepare_prefix

        rows = feature_exchange.owned_nodes
        # Neither the first state nor its projected field exists during the
        # first message. They are also dead after the bilayer VJP returns.
        # Borrow only their existing byte allowance, without changing a page.
        budget = 4*rows*(self.first_map.input_size+self.first_map.output_size)
        helper = prepare_prefix(model, self.table, self._c64_first_specs,
            self._c64_first_odd, graph, rows, page=self._c64_first_page, scratch_bytes=budget)
        self._auto_message_diagnostics.update(first_prefix_admitted=helper is not None,
            first_prefix_budget_bytes=budget,
            first_prefix_planned_bytes=0 if helper is None else helper.planned_bytes)
        return helper

    def _receiver_message_allowed(self, graph, complete_local, recorder=None):
        return (self._general_receiver_message and recorder is None
                and (complete_local and not self._c64_capacity_guard
                     or self._auto_context(graph, recorder) is not None) and graph.num_atoms >= 4096
                and graph.num_bonds >= 16384)

    def _shared_forward_allowed(self, graph, complete_local, recorder=None):
        return (self._shared_forward_enabled and recorder is None
                and (complete_local and not self._c64_capacity_guard
                     or self._auto_context(graph, recorder) is not None) and graph.num_atoms >= 4096
                and graph.num_bonds >= 16384)

    def _shared_message(self, graph, spec, x, y, coordinate, interval, out, *, recorder=None):
        # Cache compiled modules only. Dynamic C64 specs may carry packed GPU
        # coefficient banks which must not survive graph or stream retirement.
        key = "c64" if spec is self._c64_spec else id(spec)
        signature = id(spec["plan"]), id(spec["projection"]), bool(spec.get("receiver_compact"))
        cached = self._ordinary_forward_specs.get(key)
        if cached is None or cached[0] != signature:
            from .frozen_shared_forward import prepare

            tile, fields, window = self._shared_forward_options
            local = prepare(spec, self.table.degree, tile=tile, fields=fields, window=window)
            cached = signature, None if local is None else local["forward_extension"]
            self._ordinary_forward_specs[key] = cached
        local = spec if cached[1] is None else dict(spec, forward_extension=cached[1])
        return self._message(graph, local, x, y, coordinate, interval, out, recorder=recorder)

    def _receiver_message_adjoint(self, graph, spec, x, y, coordinate, interval, v, dx, dy, dr,
                                  *, recorder=None):
        # Degree workspaces pass each original part spec through this callback.
        # Do not replace the parent spec: its identity selects bounded storage.
        if spec is not self._c64_spec and spec.get("receiver_extension") is None:
            stream = torch.cuda.current_stream(x.device)
            key = id(spec)
            cached = self._ordinary_receiver_specs.get(key)
            if cached is None or cached[0] is not spec or cached[1] != stream:
                from .frozen_receiver_message import prepare

                local = prepare(spec, self.table.degree, grouping=self._receiver_grouping)
                cached = spec, stream, spec if local is None else local
                self._ordinary_receiver_specs[key] = cached
            spec = cached[2]
        return self._message_adjoint(graph, spec, x, y, coordinate, interval, v, dx, dy, dr,
                                     recorder=recorder)

    def _zbl_arguments(self, graph, types, mask, rows, *, enabled=True):
        zbl = self._ordinary_zbl if enabled else None
        if zbl is None:
            return (None, None, None, None, None, None), {}
        return ((zbl.pair_params, types, graph._source, graph._receiver, mask, rows),
                dict(ZSPECIES=zbl.species, ZINNER=zbl.inner, ZOUTER=zbl.outer))

    def _physical_rows(self, graph, feature_exchange):
        prefix = getattr(graph, "_capacity_layer_atoms", None)
        if prefix is not None:
            return prefix[-1]
        if self.compact_receivers_enabled(graph, feature_exchange):
            return feature_exchange.owned_nodes
        return graph.num_atoms

    @staticmethod
    def _complete_local(graph, stress, owned_mask, feature_exchange, recorder=None):
        return (not stress and owned_mask is None and feature_exchange is None
                and getattr(graph, "_frozen_local", True) is True
                and getattr(graph, "_capacity_layer_atoms", None) is None
                and getattr(graph, "_owned_nodes", graph.num_atoms) == graph.num_atoms)

    def _batched_readouts(self, a, b, element, mask, atomic):
        first_by_element, second = self._batched_readout_weights
        first = first_by_element[element]
        hidden = torch.mm(a[:, :self.channels].double(), first.T)
        hidden.addmm_(b.double(), second.T)
        nodes = a.size(0)
        launch(_batched_readout_epilogue, (triton.cdiv(nodes, 16),),
               hidden, atomic if mask is None else mask, self.energy2_output, self.energy_bias2[element],
               self.energy_bias1[element], atomic, nodes, self.hidden, triton.next_power_of_2(self.hidden), 16,
               self.scale, self.shift, self.head1, self.head2, self.silu_scale, mask is not None,
               WIDE=wide_offsets(hidden), num_warps=4)
        # The epilogue replaces the projections by their cotangents.
        return (hidden @ first).float(), (hidden @ second).float()

    @staticmethod
    def _clear(tensor, recorder):
        if recorder is None:
            tensor.zero_()
        else:
            flat = tensor.view(torch.uint8).reshape(-1)
            count = flat.numel()
            # Byte offsets can exceed int32 even when element offsets fit.
            launch(_zero_bytes, (triton.cdiv(count, 1024),), flat, count, 1024, count >= 2**31,
                   recorder=recorder, num_warps=4)

    def _record_polynomial(self, recorder, graph, x, y, coordinate, interval, result, dx=None, dy=None, dr=None):
        from .polynomial import prepare

        c = self.channels
        tile = self.spec["channel_tile"]
        interleave = tile == 64
        if self._native_extension is None:
            self._native_extension = prepare(self.spec, 1, tile, self.table.degree,
                                             interleave_bonds=interleave, native_launch=True)
        extension = self._native_extension
        edges, nodes = graph.num_bonds, graph.num_atoms
        source, target = graph._source, graph._receiver
        table = self.spec["radial_table"]
        if dx is None:
            blocks = triton.cdiv(nodes*extension.forward_grid_stride(), 4)
            recorder.cuda(extension.forward_kernel(), blocks,
                          (x, y, self.spec["unit"], table, coordinate, interval, source, target, 0,
                           graph._pointer, graph._incidences, 0, result, nodes, edges, 0, edges, 0))
        else:
            tiles = triton.cdiv(c, tile)
            blocks = triton.cdiv(edges, 4)*tiles if interleave else triton.cdiv(edges*tiles, 4)
            recorder.cuda(extension.adjoint_kernel(), blocks,
                          (x, y, table, coordinate, interval, source, target, result, dx, dy, dr, nodes, edges))

    def _message(self, graph, spec, x, y, coordinate, interval, out, *, recorder=None):
        forward = spec.get("forward_extension")
        if forward is None:
            self._clear(out, recorder)
        if recorder is not None:
            if forward is not None:
                raise RuntimeError("Shared message forward cannot enter a recorded launch")
            self._record_polynomial(recorder, graph, x, y, coordinate, interval, out)
            return
        extension = spec["polynomial_extension"] if forward is None else forward
        extension.polynomial_forward(
            x, y, spec["unit"], spec["radial_table"], coordinate, interval, graph._source, graph._receiver,
            x.new_empty(0), getattr(graph, "_message_pointer", graph._pointer), graph._incidences,
            graph._source.new_empty(0), out, 0, True)

    def _message_adjoint(self, graph, spec, x, y, coordinate, interval, v, dx, dy, dr, *, recorder=None):
        if recorder is not None:
            self._record_polynomial(recorder, graph, x, y, coordinate, interval, v, dx, dy, dr)
            return
        receiver = spec.get("receiver_extension")
        if receiver is not None:
            receiver.receiver_adjoint(x, y, spec["radial_table"], coordinate, interval,
                graph._source, graph._receiver, getattr(graph, "_message_pointer", graph._pointer),
                graph._incidences, v, dx, dy, dr)
            return
        spec["polynomial_extension"].polynomial_adjoint(
            x, y, spec["radial_table"], coordinate, interval, graph._source, graph._receiver, v, dx, dy, dr)

    @torch.no_grad()
    def prepare_degree_workspaces(self, groups):
        """Compile an alternative message workspace for frozen inference benchmarks."""
        from .degree_workspace import DegreeWorkspace

        self._receiver_specs = None
        self._c64_spec = None
        self._c64_first = None
        self._ordinary_receiver_specs = {}
        self._ordinary_forward_specs = {}
        if groups < 2:
            self._degree_workspaces = {}
            return
        maps = (self.second_map,) if len(self.circuits) == 2 else self.message_maps
        self._degree_workspaces = {
            id(spec): DegreeWorkspace(spec, mapping, self.table.degree, groups)
            for spec, mapping in zip(self.specs, maps, strict=True)
        }
        self._host_schedule = None

    def compact_receivers_enabled(self, graph, feature_exchange):
        if self.receiver_workspace not in ("auto", "compact", "full"):
            raise ValueError("receiver_workspace must be auto, compact or full")
        return (feature_exchange is not None and self.receiver_workspace != "full"
                and getattr(feature_exchange, "owned_nodes", graph.num_atoms) < graph.num_atoms)

    def _compact_specs(self):
        if self._receiver_specs is None:
            from .polynomial import compact_receivers

            specs = tuple(compact_receivers(spec) for spec in self.specs)
            for original, compact in zip(self.specs, specs, strict=True):
                workspace = self._degree_workspaces.get(id(original))
                if workspace is not None:
                    self._degree_workspaces[id(compact)] = workspace.compact_receivers()
            self._receiver_specs = specs
        return self._receiver_specs

    @staticmethod
    def _receiver_rows(graph, rows, receivers):
        cached = getattr(graph, "_receiver_species_cache", None)
        if cached is None or cached[0] != receivers or cached[1] is not rows:
            cached = (receivers, rows,
                      tuple((element, indices[indices < receivers]) for element, indices in rows))
            graph._receiver_species_cache = cached
        return cached[2]

    @staticmethod
    def _feature_field(values, nodes):
        """Expand only the field which actually crosses the ownership boundary."""
        if values.size(0) == nodes:
            return values
        if not 0 <= values.size(0) < nodes:
            raise ValueError("Receiver field exceeds the distributed feature graph")
        return torch.nn.functional.pad(values, (0, 0, 0, nodes-values.size(0)))

    def _path_width(self, spec):
        workspace = self._degree_workspaces.get(id(spec))
        return spec["plan"]["odim"] if workspace is None else workspace.width

    def _project_message(self, graph, spec, mapping, types, x, y, coordinate, interval, storage, *, recorder=None,
                         owned_nodes=None, shared_forward=False):
        message = self._shared_message if shared_forward else self._message
        workspace = self._degree_workspaces.get(id(spec))
        if workspace is not None:
            return workspace.project(message, graph, x, y, coordinate, interval, storage,
                                     owned_nodes=owned_nodes)
        width = spec["plan"]["odim"]
        receivers = owned_nodes if spec.get("receiver_compact", False) else x.size(0)
        paths = storage[:receivers*width].view(receivers, width)
        message(graph, spec, x, y, coordinate, interval, paths, recorder=recorder)
        return mapping.apply(paths, types, recorder=recorder, owned_nodes=owned_nodes)

    def _projected_message_adjoint(self, graph, spec, mapping, types, x, y, coordinate, interval, gradient,
                                   storage, dx, dy, dr, *, recorder=None, owned_nodes=None,
                                   receiver_message=False):
        adjoint = self._receiver_message_adjoint if receiver_message else self._message_adjoint
        workspace = self._degree_workspaces.get(id(spec))
        if workspace is not None:
            workspace.adjoint(adjoint, graph, x, y, coordinate, interval, gradient, storage, dx, dy, dr)
            return
        width = spec["plan"]["odim"]
        receivers = gradient.size(0) if spec.get("receiver_compact", False) else x.size(0)
        paths = storage[:receivers*width].view(receivers, width)
        mapping.apply(gradient, types, adjoint=True, out=paths, recorder=recorder, owned_nodes=owned_nodes)
        adjoint(graph, spec, x, y, coordinate, interval, paths, dx, dy, dr, recorder=recorder)

    def capacity_geometry(self, graph, positions, cell, types, owned_nodes):
        """Prepare one page for an explicit single-layer checkpoint sweep.

        This experimental interface has no graph capture or MPI side effects.
        The caller owns its lifetime and must release it before a rank-wide
        exchange. Only owner receiver rows enter the node kernels; the full
        page CSR remains available for collecting owner and halo forces.
        """
        self._c64_spec = None
        self._c64_first = None
        self._ordinary_receiver_specs = {}
        self._ordinary_forward_specs = {}
        if (len(self.circuits) < 3 or not graph.num_bonds
                or not 0 < owned_nodes <= graph.num_atoms or cell.shape != (1, 3, 3)):
            raise ValueError("Single-layer capacity requires a nonempty ordinary owner page and one cell")
        positions, cell = positions.contiguous(), cell.contiguous()
        edges, table = graph.num_bonds, self.table
        vector = positions.new_empty(edges, 3, dtype=torch.float64)
        radius = vector.new_empty(edges)
        unit = positions.new_empty(edges, 3, dtype=torch.float32)
        coordinate = positions.new_empty(edges, dtype=torch.float32)
        interval = graph._source.new_empty(edges, dtype=torch.int32)
        flag = graph._source.new_zeros((), dtype=torch.int32)
        launch(_edge_geometry, (triton.cdiv(edges, 128),), positions, cell,
               graph._source, graph._receiver, graph._lattice, vector, radius, unit,
               coordinate, interval, flag, edges, table.lower, table.cutoff, table.scale,
               table.intervals, 128, WIDE=wide_offsets(positions, vector, graph._lattice),
               num_warps=4, enable_fp_fusion=False)
        if flag.item():
            # The enclosing scheduler checks the complete rank before F1.
            # A page may never silently switch the collective schedule.
            raise RuntimeError("Page geometry changed after the capacity fallback check")
        y = unit.new_empty(edges, (self.degree+1)**2)
        launch(self.angular["kernel"], (triton.cdiv(edges, 256),), unit, unit, unit, y,
               unit, unit, edges, 0, True, True, 256, num_warps=4, enable_fp_fusion=True)
        _, rows = graph._model_species(self._atomic_numbers)
        page = SimpleNamespace(graph=graph, cell=cell, types=types, owned=owned_nodes,
            vector=vector, radius=radius, unit=unit, coordinate=coordinate, interval=interval,
            y=y, rows=self._receiver_rows(graph, rows, owned_nodes))
        page.first_moments = None
        if (self._page_messages_allowed(page) and self._general_first_moments
                and self._c64_first_page and self._first_basis is not None):
            from .frozen_first_moments import prepare_prefix

            model = None if self._c64_model_ref is None else self._c64_model_ref()
            if model is not None:
                page.first_moments = prepare_prefix(model, self.table, self._c64_first_specs,
                    self._c64_first_odd, graph, owned_nodes, rows=page.rows, page=self._c64_first_page)
        if page.first_moments is None and self.first_table is None:
            page.first_fallback = self._bounded_first(graph, owned_nodes, page.rows)
        return page

    def _page_messages_allowed(self, page):
        return (self._auto_messages_enabled and self._c64_capacity_guard
                and page.graph.num_atoms >= 4096 and page.graph.num_bonds >= 16384)

    def _capacity_first_basis(self, page):
        edges, hd = page.graph.num_bonds, (self.degree+1)**2
        y_first = page.y.new_empty(edges, hd)
        launch(_project_first_harmonics, (triton.cdiv(edges, 128),), page.y, self.first_q,
               y_first, edges, self.degree, False, 128, WIDE=wide_offsets(page.y, y_first))
        reduce_neighbors = edges >= 16384
        first_table, first_species = self.first_table, self.species
        if first_table is not None and reduce_neighbors and len(page.graph._species) == 1:
            element = self._element_indices[page.graph._species[0]]
            first_table, first_species = first_table[element, element], 1
        return y_first, first_table, first_species, reduce_neighbors

    def capacity_message_forward(self, page, index, *, imported=None):
        """Replay one original message, without product, skip, readout or MPI."""
        graph, types, owned = page.graph, page.types, page.owned
        if not 0 <= index < len(self.circuits):
            raise ValueError("Invalid owner layer for a capacity message")
        if index == 0:
            if imported is not None:
                raise ValueError("The first message has no imported feature input")
            hd = (self.degree+1)**2
            message = page.y.new_empty(owned, self.channels*hd)
            if getattr(page, "first_moments", None) is not None:
                page.first_moments.forward(page.coordinate, page.interval, page.y, message)
            elif getattr(page, "first_fallback", None) is not None:
                y_first, _, _, _ = self._capacity_first_basis(page)
                page.first_fallback.forward(page.coordinate, page.interval, y_first, message)
            else:
                y_first, first_table, first_species, reduce_neighbors = self._capacity_first_basis(page)
                launch(_first_message, (owned, triton.cdiv(self.channels, 32), self.degree+1),
                       first_table, page.coordinate, page.interval, y_first, graph._pointer,
                       graph._incidences, graph._source, graph._receiver, types, message,
                       self.channels, hd, first_species, self.table.intervals, self.table.degree,
                       self.degree, 32, reduce_neighbors,
                       WIDE=wide_offsets(message, first_table, y_first), num_warps=4)
        else:
            if (imported is None or imported.dtype != torch.float32
                    or imported.shape != (graph.num_atoms, self.linear_ups[index-1].output_size)):
                raise ValueError("A later message requires its original full-page FP32 imported primal")
            spec = self._compact_specs()[index-1]
            storage = imported.new_empty(owned*self._path_width(spec))
            message = self._project_message(graph, spec, self.message_maps[index-1], types,
                imported, page.y, page.coordinate, page.interval, storage, owned_nodes=owned,
                shared_forward=self._page_messages_allowed(page) and self._shared_forward_enabled)
        return message

    def capacity_layer_forward(self, page, index, atomic, *, previous=None, imported=None,
                               return_projection=True):
        """Run exactly one original message/product/skip/readout stage.

        ``atomic`` contains only owner rows and stays FP64. Intermediate
        readouts remain unscaled until the original final-readout kernel;
        its returned gradient already includes scale and head2. E0 belongs
        to the adapter, outside this backbone API. Disabling return_projection
        leaves the tuple's projected field None; the node/readout stages run
        unchanged. The default retains the original projected-field behavior.
        """
        graph, types, owned = page.graph, page.types, page.owned
        if (not 0 <= index < len(self.circuits) or atomic.shape != (owned,)
                or atomic.dtype != torch.float64):
            raise ValueError("Invalid owner layer or atomic-energy field")
        if index == 0:
            if previous is not None or imported is not None:
                raise ValueError("The first message has no imported feature or residual input")
        elif (previous is None or imported is None
                or previous.shape != (owned, self.product_maps[index-1].output_size)
                or imported.shape != (graph.num_atoms, self.linear_ups[index-1].output_size)
                or previous.dtype != torch.float32 or imported.dtype != torch.float32):
            raise ValueError("The owner residual or imported layer field has an invalid shape/dtype")
        message = self.capacity_message_forward(page, index, imported=imported)
        circuit = (self._first_basis if index == 0 and getattr(page, "first_moments", None) is not None
                   else self.circuits[index])
        product = circuit.apply(message, types)
        state = self.product_maps[index].apply(product, types)
        if index == 0:
            if self.first_sc is not None:
                launch(_add_species_scalar, (triton.cdiv(owned*self.channels, 128),), state,
                       self.first_sc, types, owned, self.channels, state.size(1), 128,
                       WIDE=wide_offsets(state))
        else:
            _add_species_skip(state, previous, self.skips[index-1], page.rows)
        if index+1 < len(self.circuits):
            launch(_linear_readout, (owned,), state, self.linear_readouts[index], atomic,
                   self.channels, state.size(1), triton.next_power_of_2(self.channels),
                   self.head1, index == 0, WIDE=wide_offsets(state), num_warps=4)
            projected = self.linear_ups[index].apply(state, types) if return_projection else None
            return message, state, projected, None
        gradient = torch.empty_like(state)
        launch(_final_readout, (owned,), state, self.final_readout, self.energy2_output,
               types, atomic, gradient, self.channels, self.hidden,
               triton.next_power_of_2(self.channels), triton.next_power_of_2(self.hidden),
               self.head2, self.scale, self.shift, self.silu_scale, False,
               WIDE=wide_offsets(state, gradient), num_warps=4)
        if self._ordinary_zbl is not None:
            self._ordinary_zbl.atomic_add(graph, page.radius, types, atomic, owned_nodes=owned)
        return message, state, None, gradient

    def _capacity_geometry_vjp(self, page, dy, dr, *, stress, physical_terms=False):
        """Return FP64 forces and normalized symmetric stress, as in evaluate."""
        graph, edges = page.graph, page.graph.num_bonds
        angular = torch.empty_like(page.unit)
        launch(self.angular["kernel"], (triton.cdiv(edges, 256),), page.unit, dy,
               page.unit, page.y, angular, page.unit, edges, 1, True, True, 256,
               num_warps=4, enable_fp_fusion=True)
        edge_grad = torch.empty_like(page.vector)
        zargs, zoptions = self._zbl_arguments(graph, page.types, None, page.owned, enabled=physical_terms)
        launch(_edge_adjoint, (triton.cdiv(edges, 128),), page.vector, page.radius,
               dr, dr, angular, angular, page.interval, edge_grad, edges, self.table.scale,
               128, True, wide_offsets(page.vector, edge_grad), *zargs, num_warps=4, **zoptions)
        forces = page.vector.new_empty(graph.num_atoms, 3)
        launch(_node_forces, (graph.num_atoms, 3), graph._pointer, graph._incidences,
               edge_grad, forces, 128, WIDE=wide_offsets(forces), num_warps=4)
        result = dict(forces=forces)
        if stress:
            blocks = triton.cdiv(edges, 512)
            partial = page.vector.new_empty(blocks, 9)
            launch(_virial, (blocks,), page.vector, edge_grad, partial, edges, 512,
                   WIDE=wide_offsets(page.vector, edge_grad, partial, block_rows=512), num_warps=4)
            energy, tensor = page.vector.new_empty(1), page.vector.new_empty(1, 3, 3)
            launch(_finish, (10,), energy, page.types, partial, page.cell, energy, tensor,
                   0, blocks, False, True, 128, WIDE=wide_offsets(partial), num_warps=4)
            result["stress"] = tensor
        return result

    def capacity_layer_vjp(self, page, index, message, gradient, *, imported=None, stress=False,
                           need_skip=True):
        """Differentiate one saved owner message, with no prefix replay or MPI.

        A later layer returns skip_gradient=None when need_skip=False. Its
        message/geometry derivatives are unchanged. The first layer retains
        its geometry-only return, since it has no residual skip.
        """
        graph, types, owned = page.graph, page.types, page.owned
        if (not 0 <= index < len(self.circuits)
                or message.shape != (owned, self.circuits[index].input_size)
                or gradient.shape != (owned, self.product_maps[index].output_size)
                or message.dtype != torch.float32 or gradient.dtype != torch.float32):
            raise ValueError("Invalid owner message or node cotangent for the requested layer")
        dp = self.product_maps[index].apply(gradient, types, adjoint=True)
        circuit = (self._first_basis if index == 0 and getattr(page, "first_moments", None) is not None
                   else self.circuits[index])
        dm = circuit.apply(message, types, dp, out=message)
        if index == 0:
            if getattr(page, "first_moments", None) is not None:
                dy, dr = torch.empty_like(page.y), torch.zeros_like(page.coordinate)
                page.first_moments.adjoint(page.coordinate, page.interval, page.y, dm, dy, dr)
                return self._capacity_geometry_vjp(page, dy, dr, stress=stress, physical_terms=True)
            y_first, first_table, first_species, _ = self._capacity_first_basis(page)
            dy, dr = torch.empty_like(page.y), torch.empty_like(page.coordinate)
            if getattr(page, "first_fallback", None) is not None:
                page.first_fallback.adjoint(page.coordinate, page.interval, y_first, dm, dy, dr.zero_())
            else:
                launch(_first_adjoint, (triton.cdiv(graph.num_bonds, 4),), first_table,
                       page.coordinate, page.interval, y_first, graph._source, graph._receiver,
                       types, dm, dy, dr, graph.num_bonds, owned, self.channels,
                       (self.degree+1)**2, first_species, self.table.intervals, self.table.degree,
                       self.degree, triton.next_power_of_2(self.channels), 4, False, True,
                       WIDE=wide_offsets(dm, dy, first_table), num_warps=4)
            projected_dy = torch.empty_like(dy)
            launch(_project_first_harmonics, (triton.cdiv(graph.num_bonds, 128),), dy,
                   self.first_q, projected_dy, graph.num_bonds, self.degree, True, 128,
                   WIDE=wide_offsets(dy, projected_dy))
            return self._capacity_geometry_vjp(page, projected_dy, dr, stress=stress, physical_terms=True)
        if (imported is None or imported.dtype != torch.float32
                or imported.shape != (graph.num_atoms, self.linear_ups[index-1].output_size)):
            raise ValueError("A message VJP requires its original full-page FP32 imported primal")
        spec = self._compact_specs()[index-1]
        storage = imported.new_empty(owned*self._path_width(spec))
        dx = torch.zeros_like(imported)
        dy, dr = torch.zeros_like(page.y), torch.zeros_like(page.coordinate)
        self._projected_message_adjoint(graph, spec, self.message_maps[index-1], types,
            imported, page.y, page.coordinate, page.interval, dm, storage, dx, dy, dr,
            owned_nodes=owned,
            receiver_message=self._page_messages_allowed(page) and self._general_receiver_message)
        skip = None
        if need_skip:
            skip = gradient.new_zeros(owned, self.product_maps[index-1].output_size)
            _add_species_skip(skip, gradient, self.skips[index-1], page.rows, adjoint=True)
        result = self._capacity_geometry_vjp(page, dy, dr, stress=stress)
        result.update(projection_gradient=dx, skip_gradient=skip)
        return result

    def capacity_previous_gradient(self, boundary, returned, skip, types):
        """Apply U^T after R, then the local skip and original linear readout seed."""
        prior = self.linear_ups[boundary].apply(returned, types, adjoint=True)
        prior.add_(skip)
        launch(_linear_readout_adjoint, (triton.cdiv(prior.size(0)*self.channels, 128),),
               prior, self.linear_readouts[boundary], types, prior.size(0), self.channels,
               prior.size(1), self.scale*self.head1, False, 128, WIDE=wide_offsets(prior))
        return prior

    def capacity_skip_vjp(self, boundary, gradient, types):
        """Replay only the original species-linear skip on an owner chunk.

        Rows are chunk-local; the last scalar node gradient still needs a
        full-width previous-state output with untouched degrees left zero.
        This does not add U^T or a readout seed; their ordering stays in
        capacity_previous_gradient.
        """
        if (not 0 <= boundary < len(self.skips) or gradient.dtype != torch.float32 or types.dtype != torch.long
                or gradient.shape != (types.numel(), self.product_maps[boundary+1].output_size)
                or types.shape != (gradient.size(0),) or types.device != gradient.device):
            raise ValueError("Invalid owner chunk for a capacity skip VJP")
        rows = tuple((element, (types == element).nonzero().flatten())
                     for element in range(self.species))
        skip = gradient.new_zeros(gradient.size(0), self.product_maps[boundary].output_size)
        _add_species_skip(skip, gradient, self.skips[boundary], rows, adjoint=True)
        return skip

    def capacity_owner_energy(self, atomic, cell):
        """Use the same FP64 energy reduction on an owner-only atomic field."""
        nodes = atomic.numel()
        energy = atomic.new_empty(1)
        partial, tensor = atomic.new_empty(0, 9), atomic.new_empty(0)
        if nodes >= 4096:
            blocks = triton.cdiv(nodes, 256)
            values = atomic.new_empty(blocks)
            launch(_energy_partials, (blocks,), atomic, atomic, values, nodes, False, 256,
                   WIDE=wide_offsets(atomic), num_warps=4)
        else:
            values, blocks = atomic, nodes
        launch(_finish, (1,), values, values, partial, cell, energy, tensor, blocks, 0,
               False, False, 128, WIDE=wide_offsets(values), num_warps=4)
        return energy

    def _multilayer_adjoint(self, graph, types, first, y, coordinate, interval, atomic, mask, feature_exchange=None,
                            first_circuit=None, ordinary_readouts=None, receiver_message=False,
                            shared_forward=False):
        from ...interfaces.ghost_features import FeatureVJP

        nodes, c = graph.num_atoms, self.channels
        release_scratch = (feature_exchange is not None and
                           getenv("ICTC_HP_RELEASE_ADJOINT_SCRATCH", "1") == "1")
        circuits = self.circuits if first_circuit is None else (first_circuit, *self.circuits[1:])
        owned_nodes = getattr(feature_exchange, "owned_nodes", None)
        compact = self.compact_receivers_enabled(graph, feature_exchange)
        receivers = owned_nodes if compact else nodes
        specs = self._compact_specs() if compact else self.specs
        scalar_grid = (triton.cdiv(receivers*c, 128),)
        _, rows = graph._model_species(self._atomic_numbers)
        if compact:
            rows = self._receiver_rows(graph, rows, receivers)
        project = self.product_maps
        state = project[0].apply(circuits[0].apply(first, types, owned_nodes=owned_nodes), types,
                                 owned_nodes=owned_nodes)
        if self.first_sc is not None:
            launch(_add_species_scalar, scalar_grid, state, self.first_sc, types, receivers, c, state.size(1), 128,
                   WIDE=wide_offsets(state))
        features = [state]
        messages = []
        exchanged = []
        indexed_exchange = getattr(feature_exchange, "capacity_exchange", None)
        def exchange(values, adjoint, index):
            return (feature_exchange(values, adjoint) if indexed_exchange is None else
                    indexed_exchange(values, adjoint, index))
        prefix_seeded, reverse_layers = False, len(specs)
        path_buffer = first.new_empty(receivers*max(self._path_width(spec) for spec in specs))
        for index, spec in enumerate(specs):
            launch(_linear_readout, (receivers,), state, self.linear_readouts[index], atomic,
                   c, state.size(1), triton.next_power_of_2(c), self.head1, index == 0,
                   WIDE=wide_offsets(state), num_warps=4)
            x = self.linear_ups[index].apply(state, types, owned_nodes=owned_nodes)
            if feature_exchange is not None:
                if compact:
                    x = self._feature_field(x, nodes)
                try:
                    x = exchange(x, False, index)
                except FeatureVJP as boundary:
                    # Differentiate only this projected prefix objective.
                    # Earlier imported projections remain independent inputs;
                    # local residual/skip derivatives are still propagated.
                    grad = self.linear_ups[index].apply(boundary.gradient, types,
                        adjoint=True, owned_nodes=owned_nodes)
                    prefix_seeded, reverse_layers = True, index
                    features.pop()  # state at the seeded boundary is grad's target
                    atomic.zero_()
                    del x
                    break
                exchanged.append(x)
            message = self._project_message(graph, spec, self.message_maps[index], types, x, y,
                                            coordinate, interval, path_buffer, owned_nodes=owned_nodes,
                                            shared_forward=shared_forward)
            messages.append(message)
            product = circuits[index+1].apply(message, types, owned_nodes=owned_nodes)
            previous = state
            state = project[index+1].apply(product, types, owned_nodes=owned_nodes)
            _add_species_skip(state, previous, self.skips[index], rows)
            if index+1 < len(specs):
                features.append(state)

        owned = types if mask is None else mask
        if not prefix_seeded:
            grad = torch.empty_like(state)
            readout = _final_readout if ordinary_readouts is None else ordinary_readouts[1]
            launch(readout, (receivers,), state, self.final_readout, self.energy2_output, owned, atomic, grad,
                   c, self.hidden, triton.next_power_of_2(c), triton.next_power_of_2(self.hidden),
                   self.head2, self.scale, self.shift, self.silu_scale, mask is not None,
                   WIDE=wide_offsets(state, grad), num_warps=4)
        dy, dr = torch.zeros_like(y), torch.zeros_like(coordinate)
        for index in range(reverse_layers-1, -1, -1):
            spec = specs[index]
            message = messages.pop()
            dp = project[index+1].apply(grad, types, adjoint=True, owned_nodes=owned_nodes)
            dm = circuits[index+1].apply(message, types, dp, out=message, owned_nodes=owned_nodes)
            previous = features.pop()
            # Forward replay must use the imported ghost primal without
            # repeating an MPI forward during the reverse schedule.
            x = (self.linear_ups[index].apply(previous, types) if feature_exchange is None else exchanged.pop())
            dx = torch.zeros_like(x)
            self._projected_message_adjoint(graph, spec, self.message_maps[index], types, x, y, coordinate,
                                            interval, dm, path_buffer, dx, dy, dr, owned_nodes=owned_nodes,
                                            receiver_message=receiver_message)
            if feature_exchange is not None:
                if release_scratch:
                    # These final readers are queued on the current Torch
                    # stream. The exchange synchronizes it before allocating
                    # Kokkos/MPI packets, so its scratch can reuse these blocks.
                    # The circuit may reuse message as dm. Release both dead
                    # names; previous and grad remain needed after exchange.
                    del message, dm, dp, x
                    if index == 0:
                        del path_buffer
                dx = exchange(dx, True, index)
            local_dx = dx[:receivers] if compact else dx
            prior = self.linear_ups[index].apply(local_dx, types, adjoint=True, out=previous, owned_nodes=owned_nodes)
            _add_species_skip(prior, grad, self.skips[index], rows, adjoint=True)
            if not prefix_seeded:
                launch(_linear_readout_adjoint, scalar_grid, prior, self.linear_readouts[index], owned,
                       receivers, c, prior.size(1), self.scale*self.head1, mask is not None, 128,
                       WIDE=wide_offsets(prior))
            grad = prior
        da = project[0].apply(grad, types, adjoint=True, owned_nodes=owned_nodes)
        return circuits[0].apply(first, types, da, out=first, owned_nodes=owned_nodes), dy, dr

    def _bilayer_adjoint(self, graph, types, first, y, y_first, coordinate, interval, atomic, mask,
                         reduce_neighbors, angular, recorder, feature_exchange=None,
                         first_circuit=None, folded_first=False, ordinary_readouts=None, message_spec=None,
                         receiver_message=False, shared_forward=False):
        nodes, edges, c = graph.num_atoms, graph.num_bonds, self.channels
        release_scratch = (feature_exchange is not None and recorder is None and
                           getenv("ICTC_HP_RELEASE_ADJOINT_SCRATCH", "1") == "1")
        degree, spec = self.degree, self.spec if message_spec is None else message_spec
        owned_nodes = getattr(feature_exchange, "owned_nodes", None)
        compact = self.compact_receivers_enabled(graph, feature_exchange)
        receivers = owned_nodes if compact else nodes
        if compact:
            spec = self._compact_specs()[0]
        second_circuit = self.circuits[1]
        first_circuit = self.circuits[0] if first_circuit is None else first_circuit
        if getattr(feature_exchange, "capacity_vjp", False):
            # The rank-wide projected cotangent has already completed its
            # single reverse exchange. Recompute only this owner's first
            # message/circuit VJP, without adding physical readouts again.
            da = self.first_map.apply(feature_exchange.capacity_gradient(), types,
                adjoint=True, owned_nodes=owned_nodes)
            scalar_reader = getattr(feature_exchange, "capacity_scalar_gradient", None)
            scalar_gradient = None if scalar_reader is None else scalar_reader()
            if scalar_gradient is not None:
                launch(_add_scalar, (triton.cdiv(receivers*c, 128),), da, scalar_gradient,
                       receivers, c, da.size(1), 128, WIDE=wide_offsets(da, scalar_gradient),
                       num_warps=4, recorder=recorder)
            derivative = first_circuit.apply(first, types, da, out=first,
                                               owned_nodes=owned_nodes)
            atomic.zero_()
            dy = torch.zeros_like(y)
            return derivative, dy, torch.zeros_like(coordinate), angular(1,dy) if reduce_neighbors else None
        final_receivers, final_owned = receivers, owned_nodes
        prefixes = getattr(graph, "_capacity_layer_atoms", None)
        if prefixes is not None:
            if (feature_exchange is None or prefixes[0] != owned_nodes
                    or not 0 < prefixes[1] <= prefixes[0] <= nodes):
                raise ValueError("Invalid ordinary two-layer dependency domain")
            final_receivers = final_owned = prefixes[1]
            if final_receivers < receivers:
                spec = self._compact_specs()[0]
                atomic[final_receivers:].zero_()
        deferred_last = getattr(feature_exchange, "capacity_last_only", False)
        if deferred_last:
            a = feature_exchange.capacity_scalar()
            x = feature_exchange(a, False)
        else:
            a = first_circuit.apply(first, types, recorder=recorder, owned_nodes=owned_nodes)
            capture = getattr(feature_exchange, "capacity_capture_scalar", None)
            if capture is not None:
                capture(a)
            x = self.first_map.apply(a, types, recorder=recorder, owned_nodes=owned_nodes)
            if feature_exchange is not None:
                if compact:
                    x = self._feature_field(x, nodes)
                x = feature_exchange(x, False)
        path_buffer = x.new_empty(final_receivers*self._path_width(spec))
        second = self._project_message(graph, spec, self.second_map, types, x, y, coordinate, interval,
                                       path_buffer, recorder=recorder, owned_nodes=final_owned,
                                       shared_forward=shared_forward)
        b = second_circuit.apply(second, types, recorder=recorder, owned_nodes=final_owned)
        if (self._batched_readout_weights is not None and recorder is None
                and final_receivers >= 4096 and len(graph._species) == 1):
            if final_receivers == receivers:
                da, db = self._batched_readouts(a, b, self._element_indices[graph._species[0]], mask, atomic)
            else:
                head_mask = None if mask is None else mask[:final_receivers]
                local_da, db = self._batched_readouts(a[:final_receivers], b,
                    self._element_indices[graph._species[0]], head_mask, atomic[:final_receivers])
                da = a.new_zeros(receivers, c)
                da[:final_receivers].copy_(local_da)
        else:
            da = a.new_zeros(receivers, c) if final_receivers < receivers else a.new_empty(receivers, c)
            db = torch.empty_like(b)
            readout = _energy_readouts if ordinary_readouts is None else ordinary_readouts[0]
            launch(readout, (final_receivers,),
                a, b, types, types if mask is None else mask, self.energy2_first, self.energy2_second,
                self.energy2_output, self.energy_bias2, self.energy1, self.energy_bias1, atomic, da, db, final_receivers,
                c, self.hidden, triton.next_power_of_2(c), triton.next_power_of_2(self.hidden), a.size(1),
                self.scale, self.shift, self.head1, self.head2, self.silu_scale, mask is not None,
                WIDE=wide_offsets(a, b, da, db), num_warps=4,
                recorder=recorder)
        if deferred_last:
            feature_exchange.capacity_store_scalar_adjoint(da)
        # Reverse kernels can reuse storage whose forward values are dead.
        d_second = second_circuit.apply(second, types, db, out=second, recorder=recorder, owned_nodes=final_owned)
        same_width = self.first_map.input_size == self.first_map.output_size
        if compact:
            # Their final consumers are queued on this Torch stream. Release
            # dead owner tensors before reserving the full feature cotangent.
            del a, b, db
        dx = a if same_width and not compact and not deferred_last else torch.empty_like(x)
        # Regenerating the first projection avoids a full-size edge buffer.
        dy = y_first if reduce_neighbors else torch.empty_like(y)
        dr = torch.empty_like(coordinate)
        for value in (dx, dy, dr):
            self._clear(value, recorder)
        self._projected_message_adjoint(graph, spec, self.second_map, types, x, y, coordinate, interval,
                                        d_second, path_buffer, dx, dy, dr, recorder=recorder, owned_nodes=final_owned,
                                        receiver_message=receiver_message)
        if feature_exchange is not None:
            if release_scratch:
                # The circuit may reuse second as d_second. Neither aliases
                # path_buffer or x, retained for the later first-map output.
                # Release both names before the synchronized reverse exchange.
                del path_buffer, d_second, second
            dx = feature_exchange(dx, True)
        if deferred_last:
            return None, dy, dr, angular(1, dy) if reduce_neighbors else None
        angular_second = None
        if reduce_neighbors:
            angular_second = angular(1, dy)
            if not folded_first:
                launch(_project_first_harmonics, (triton.cdiv(edges, 128),), y, self.first_q, y_first, edges, degree,
                       False, 128, WIDE=wide_offsets(y, y_first), recorder=recorder)
        local_dx = dx[:receivers] if compact else dx
        target = (x[:receivers] if compact else x) if same_width else None
        d_a = self.first_map.apply(local_dx, types, adjoint=True, out=target, recorder=recorder,
                                  owned_nodes=owned_nodes)
        launch(_add_scalar, (triton.cdiv(receivers*c, 128),), d_a, da, receivers, c, d_a.size(1), 128,
               WIDE=wide_offsets(d_a, da), recorder=recorder)
        return first_circuit.apply(first, types, d_a, out=first, recorder=recorder, owned_nodes=owned_nodes), dy, dr, angular_second

    @staticmethod
    def _launch_buffers(graph, positions, cell, types, output, owned_mask=None):
        buffers = (positions, cell, output, graph._source, graph._receiver, graph._lattice,
                   graph._pointer, graph._incidences, types)
        return buffers if owned_mask is None else (*buffers, owned_mask)

    @torch.no_grad()
    def evaluate(self, graph, positions, cell, types, *, stress, owned_mask, host=False, recorder=None,
                 feature_exchange=None):
        edges, nodes, c = graph.num_bonds, graph.num_atoms, self.channels
        degree, table = self.degree, self.table
        hd = (degree+1)**2
        source, target = graph._source, graph._receiver
        ptr, arcs = graph._pointer, graph._incidences
        if not edges:
            self._c64_spec = None
            self._c64_first = None
            self._ordinary_receiver_specs = {}
            self._ordinary_forward_specs = {}
            return None
        positions, cell = positions.contiguous(), cell.contiguous()
        complete_local = self._complete_local(graph, stress, owned_mask, feature_exchange, recorder)
        scope = self._auto_context(graph, recorder)
        if scope is not None and scope.matches(graph, feature_exchange, stress, recorder):
            complete_local = complete_local or scope.complete
        prefix_first = self._auto_prefix_first(graph, feature_exchange, recorder)
        first_circuit = self._first_basis if complete_local or prefix_first is not None else None
        folded_first = first_circuit is not None
        ordinary_readouts = self._ordinary_readouts if complete_local else None
        output = None
        if recorder is not None:
            output = source.new_empty(16+nodes*20+(36 if stress else 0), dtype=torch.uint8)
            recorder.bindings = self._launch_buffers(graph, positions, cell, types, output, owned_mask)
            flag = output[:4].view(torch.int32).reshape(())
            launch(_zero_bytes, (1,), output[:8], 8, 64, False, recorder=recorder, num_warps=1)
        else:
            flag = source.new_zeros((), dtype=torch.int32)
        vector = positions.new_empty(edges, 3, dtype=torch.float64)
        radius = vector.new_empty(edges)
        unit = positions.new_empty(edges, 3, dtype=torch.float32)
        coordinate = positions.new_empty(edges, dtype=torch.float32)
        interval = source.new_empty(edges, dtype=torch.int32)
        launch(_edge_geometry, (triton.cdiv(edges, 128),),
            positions, cell, source, target, graph._lattice, vector, radius, unit, coordinate, interval, flag, edges,
            table.lower, table.cutoff, table.scale, table.intervals, 128,
            WIDE=wide_offsets(positions, vector, graph._lattice),
            num_warps=4, enable_fp_fusion=False, recorder=recorder)
        if recorder is None and flag.item():
            self._c64_spec = None
            self._c64_first = None
            self._ordinary_receiver_specs = {}
            self._ordinary_forward_specs = {}
            return None
        message_spec = self._local_c64_message(graph, complete_local, recorder)
        first_moments = self._local_c64_first(graph, complete_local, recorder, folded_first)
        if prefix_first is not None:
            first_moments = prefix_first
        receiver_message = self._receiver_message_allowed(graph, complete_local, recorder)
        if not receiver_message:
            self._ordinary_receiver_specs = {}
        shared_forward = self._shared_forward_allowed(graph, complete_local, recorder)
        if not shared_forward:
            self._ordinary_forward_specs = {}

        def angular(mode=0, gradient=None, accum=None):
            y = unit.new_empty(edges, hd) if mode == 0 else unit
            if mode == 0 and complete_local and self._vector_angular is not None:
                launch(self._vector_angular, (triton.cdiv(edges, 256),), unit, y, edges, 256,
                       num_warps=4, enable_fp_fusion=True, recorder=recorder)
                return y
            d = (torch.empty_like(unit) if mode else unit) if accum is None else accum
            kernel = (self.angular if accum is None else self.angular_add)["kernel"]
            launch(kernel, (triton.cdiv(edges, 256),), unit, unit if gradient is None else gradient,
                   unit, y, d, unit, edges, mode, True, True, 256, num_warps=4, enable_fp_fusion=True, recorder=recorder)
            return d if mode else y

        y = angular()
        y_first = torch.empty_like(y)
        deferred_last = getattr(feature_exchange, "capacity_last_only", False)
        if not deferred_last and not folded_first:
            launch(_project_first_harmonics, (triton.cdiv(edges, 128),), y, self.first_q, y_first, edges, degree, False,
                   128, WIDE=wide_offsets(y, y_first), recorder=recorder)
        compact = self.compact_receivers_enabled(graph, feature_exchange)
        active_nodes = getattr(feature_exchange, "owned_nodes", nodes)
        receiver_nodes = active_nodes if compact else nodes
        first_cache = getattr(feature_exchange, "capacity_first_message", None)
        cached_first = (first_cache() if compact and first_cache is not None
                        and getattr(feature_exchange, "capacity_vjp", False) else None)
        first = (None if deferred_last else cached_first if cached_first is not None
                 else y.new_empty(receiver_nodes, c*hd))
        reduce_neighbors = edges >= 16384
        first_table, first_species = self.first_table, self.species
        private_stress = False
        if not deferred_last and first_moments is None and first_table is None:
            if (stress and self._first_factored and self._c64_first_page and not folded_first
                    and recorder is None and owned_mask is None and feature_exchange is None
                    and not compact and first_cache is None and cached_first is None):
                from .frozen_first_stress import prepare_stress

                first_moments = prepare_stress(self._c64_model_ref(), self.table, self._c64_first_specs,
                    self._c64_first_odd, graph, page=self._c64_first_page, arena=self._first_arena)
                private_stress = first_moments is not None
            if (feature_exchange is not None and recorder is None and not folded_first
                    and len(self.circuits) == 2):
                from .frozen_first_exchange import prepare_exchange

                first_moments = prepare_exchange(self, graph, receiver_nodes, feature_exchange)
            if first_moments is None:
                first_moments = self._bounded_first(graph, receiver_nodes)
        if first_table is not None and reduce_neighbors and len(graph._species) == 1:
            # Both endpoints use the same radial gate in a one-element graph.
            element = self._element_indices[graph._species[0]]
            first_table = first_table[element, element]
            first_species = 1
        if not deferred_last and cached_first is None:
            if first_moments is not None:
                first_moments.forward(coordinate, interval, y if folded_first else y_first, first)
            else:
                launch(_first_message, (active_nodes, triton.cdiv(c, 32), degree+1),
                    first_table, coordinate, interval, y if folded_first else y_first, ptr, arcs, source, target, types,
                    first, c, hd, first_species, table.intervals, table.degree, degree, 32, reduce_neighbors,
                    WIDE=wide_offsets(first, first_table, y_first), num_warps=4, recorder=recorder)
            if compact and first_cache is not None:
                first_cache(first)
        atomic = vector.new_empty(nodes) if output is None else output[16:16+nodes*8].view(torch.float64)
        if compact:
            # Only owner readouts contribute locally. Keep the full energy
            # field defined for the existing masked FP64 sum and interface.
            atomic[receiver_nodes:].zero_()
        mask = None if owned_mask is None else owned_mask.contiguous()
        if len(self.circuits) == 2:
            d_first, dy, dr, angular_second = self._bilayer_adjoint(
                graph, types, first, y, y_first, coordinate, interval, atomic, mask, reduce_neighbors,
                angular, recorder, feature_exchange, first_circuit=first_circuit, folded_first=folded_first,
                ordinary_readouts=ordinary_readouts, message_spec=message_spec,
                receiver_message=receiver_message, shared_forward=shared_forward)
        else:
            d_first, dy, dr = self._multilayer_adjoint(graph, types, first, y, coordinate, interval, atomic, mask,
                                                      feature_exchange, first_circuit=first_circuit,
                                                      ordinary_readouts=ordinary_readouts,
                                                      receiver_message=receiver_message,
                                                      shared_forward=shared_forward)
            angular_second = angular(1, dy) if reduce_neighbors else None
        if d_first is None:
            d_radius = dr if reduce_neighbors else torch.zeros_like(coordinate)
            angular_first = (angular_second if reduce_neighbors else torch.zeros_like(unit))
            if not reduce_neighbors:
                angular_second = angular(1, dy)
        else:
            dp, d_radius = y_first if folded_first else y, dr if reduce_neighbors else coordinate
            if first_moments is not None:
                # A window visits an edge more than once. Keep its input
                # coordinate and the independent small-edge radial VJP apart.
                if not reduce_neighbors:
                    d_radius = torch.zeros_like(coordinate)
                if getattr(first_moments, "consume_first", False):
                    # Both full-local adjoints above return out=first. This is
                    # its last use. A checkpoint, owner prefix or recorder must
                    # never donate a saved activation to an in-place transpose.
                    if (not (private_stress or complete_local and folded_first and not stress)
                            or compact or recorder is not None or first_cache is not None
                            or cached_first is not None or d_first is not first):
                        raise RuntimeError("The factored first adjoint requires a private final cotangent")
                    # Stress still consumes the explicitly rotated first basis.
                    # Its transpose below and the FP64 virial are unchanged.
                    first_moments.adjoint(coordinate, interval, y if folded_first else y_first,
                                          d_first, dp, d_radius, consume=True)
                else:
                    first_moments.adjoint(coordinate, interval, y if folded_first else y_first, d_first, dp, d_radius)
                if (not reduce_neighbors and feature_exchange is not None and recorder is None
                        and len(self.circuits) == 2):
                    # The window's last reader is queued. Its independent
                    # d_radius now takes the coordinate's place in the force tail.
                    del coordinate
            else:
                launch(_first_adjoint, (triton.cdiv(edges, 4),),
                    first_table, coordinate, interval, y if folded_first else y_first,
                    source, target, types, d_first, dp, d_radius,
                    edges, receiver_nodes, c, hd, first_species, table.intervals, table.degree, degree, triton.next_power_of_2(c), 4,
                    reduce_neighbors, compact, WIDE=wide_offsets(d_first, dp, first_table), num_warps=4, recorder=recorder)
            dy_first = dp if folded_first else y_first
            if not folded_first:
                launch(_project_first_harmonics, (triton.cdiv(edges, 128),), dp, self.first_q, dy_first, edges, degree, True,
                       128, WIDE=wide_offsets(dp, dy_first), recorder=recorder)
            if reduce_neighbors:
                angular_first = angular(1, dy_first, accum=angular_second)
            else:
                angular_first = angular(1, dy_first)
                angular_second = angular(1, dy)
        edge_grad = vector if reduce_neighbors and not stress else torch.empty_like(vector)
        zargs, zoptions = self._zbl_arguments(graph, types, mask, self._physical_rows(graph, feature_exchange),
                                              enabled=self._physical_terms(feature_exchange))
        launch(_edge_adjoint, (triton.cdiv(edges, 128),),
            vector, radius, d_radius, dr, angular_first, angular_second, interval, edge_grad,
            edges, table.scale, 128, reduce_neighbors, wide_offsets(vector, edge_grad), *zargs,
            num_warps=4, recorder=recorder, **zoptions)
        if self._ordinary_zbl is not None and self._physical_terms(feature_exchange):
            self._ordinary_zbl.atomic_add(graph, radius, types, atomic,
                owned_nodes=self._physical_rows(graph, feature_exchange), recorder=recorder)
        forces = (positions.new_empty(nodes, 3, dtype=torch.float32) if output is None
                  else output[16+nodes*8:16+nodes*20].view(torch.float32).view(nodes, 3))
        launch(_node_forces, (nodes, 3), ptr, arcs, edge_grad, forces, 128,
               WIDE=wide_offsets(forces), num_warps=4, recorder=recorder)
        energy = vector.new_empty(1) if output is None else output[8:16].view(torch.float64)
        result = {"energy": energy, "atomic_energy": atomic, "forces": forces}
        blocks = triton.cdiv(edges, 512) if stress else 0
        partial = vector.new_empty(blocks, 9, dtype=torch.float64)
        if output is None:
            stress_tensor = cell.new_empty(1, 3, 3, dtype=torch.float32)
        elif stress:
            stress_tensor = output[16+nodes*20:].view(torch.float32)
        else:
            # Use a bound, nonempty placeholder. An empty tail view would
            # keep the recording frame alive as an unbound tensor argument.
            stress_tensor = output[:4].view(torch.float32)
        if stress:
            launch(_virial, (blocks,), vector, edge_grad, partial, edges, 512,
                   WIDE=wide_offsets(vector, edge_grad, partial, block_rows=512), num_warps=4, recorder=recorder)
            result["stress"] = stress_tensor
        if nodes >= 4096:
            energy_blocks = triton.cdiv(nodes, 256)
            energy_partial = vector.new_empty(energy_blocks)
            launch(_energy_partials, (energy_blocks,), atomic, types if mask is None else mask, energy_partial,
                   nodes, mask is not None, 256, WIDE=wide_offsets(atomic), num_warps=4, recorder=recorder)
            launch(_finish, (10 if stress else 1,), energy_partial, types, partial, cell,
                   energy, stress_tensor, energy_blocks, blocks, False, stress, 128,
                   WIDE=wide_offsets(energy_partial, partial), num_warps=4, recorder=recorder)
        else:
            launch(_finish, (10 if stress else 1,), atomic, types if mask is None else mask, partial, cell,
                   energy, stress_tensor, nodes, blocks, mask is not None, stress, 128,
                   WIDE=wide_offsets(atomic, partial), num_warps=4, recorder=recorder)
        if recorder is not None:
            return output
        return _copy_outputs(result) if host else result

    @torch.no_grad()
    def evaluate_host(self, graph, positions, cell, types, *, stress, owned_mask):
        if owned_mask is not None:
            return self.evaluate(graph, positions, cell, types, stress=stress, owned_mask=owned_mask, host=True)
        with self._host_lock, torch.cuda.device(positions.device):
            return self._evaluate_batched(graph, positions, cell, types, stress, host=True)

    @torch.no_grad()
    def evaluate_device(self, graph, positions, cell, types, *, stress, owned_mask=None, feature_exchange=None):
        """Submit ordinary launches and return independently owned frame outputs."""
        if owned_mask is not None:
            if (owned_mask.shape != (graph.num_atoms,) or owned_mask.device != positions.device
                    or owned_mask.requires_grad):
                raise ValueError("owned_mask must be a fixed [N] tensor on the graph device")
            owned_mask = owned_mask.contiguous()
        with self._host_lock, torch.cuda.device(positions.device):
            if feature_exchange is not None:
                return self.evaluate(graph, positions, cell, types, stress=stress, owned_mask=owned_mask,
                                     feature_exchange=feature_exchange)
            return self._evaluate_batched(graph, positions, cell, types, stress, host=False, owned_mask=owned_mask)

    def _evaluate_batched(self, graph, positions, cell, types, stress, *, host, owned_mask=None):
        if not graph.num_bonds:
            self._c64_spec = None
            self._c64_first = None
            self._ordinary_receiver_specs = {}
            self._ordinary_forward_specs = {}
            return None
        complete_local = self._complete_local(graph, stress, owned_mask, None)
        first_local = (self._general_first_moments and self._first_basis is not None
                       and bool(graph._species) and self.table.degree in (3, 5, 7)
                       and not torch.is_inference_mode_enabled()
                       and not torch.is_autocast_enabled("cuda")
                       and not torch.backends.cuda.matmul.allow_tf32)
        local_ordinary = ((not self._c64_capacity_guard or self._auto_context(graph) is not None) and complete_local
                          and graph.num_atoms >= 4096 and graph.num_bonds >= 16384
                          and (first_local or self._general_receiver_message or self._shared_forward_enabled))
        if (self.first_table is None or local_ordinary or self._degree_workspaces or len(self.circuits) > 2
                or self.first_map.uses_gemm(graph.num_atoms)
                or not native_launch_supported()):
            self._host_schedule = None
            result = self.evaluate(graph, positions, cell, types, stress=stress, owned_mask=owned_mask, host=host)
            if not host and result is not None:
                torch.cuda.current_stream(positions.device).synchronize()
            return result
        self._c64_spec = None
        self._c64_first = None
        self._ordinary_receiver_specs = {}
        self._ordinary_forward_specs = {}
        positions, cell = positions.contiguous(), cell.contiguous()
        stream = torch.cuda.current_stream(positions.device)
        species = graph._species if graph.num_bonds >= 16384 and len(graph._species) == 1 else None
        key = (graph.num_atoms, graph.num_bonds, positions.dtype, cell.dtype, stream, stress, species,
               None if owned_mask is None else (owned_mask.dtype, owned_mask.stride()),
               self._complete_local(graph, stress, owned_mask, None))
        cached = self._host_schedule
        output = None
        if cached is None or cached[0] != key:
            self._host_schedule = None
            del cached
            recorder = Launches()
            output = self.evaluate(graph, positions, cell, types, stress=stress, owned_mask=owned_mask, recorder=recorder)
            cached = key, recorder.compile(), (*recorder.tensors, *recorder.kernels), output.numel()
            self._host_schedule = cached
        _, sequence, _, output_bytes = cached
        # Output is a rebound launch argument. Give each returned frame its
        # own storage instead of overwriting tensors retained by its caller.
        if output is None:
            output = torch.empty(output_bytes, device=positions.device, dtype=torch.uint8)
        buffers = self._launch_buffers(graph, positions, cell, types, output, owned_mask)
        if host:
            try:
                sequence.submit(tuple(buffer.data_ptr() for buffer in buffers), stream.cuda_stream)
                output = torch.empty_like(output, device="cpu", pin_memory=True).copy_(output, non_blocking=True)
            finally:
                stream.synchronize()
        else:
            sequence.submit(tuple(buffer.data_ptr() for buffer in buffers), stream.cuda_stream)
        if output[:4].view(torch.int32).item():
            self._host_schedule = None
            return None
        nodes = graph.num_atoms
        result = {"energy": output[8:16].view(torch.float64),
                  "atomic_energy": output[16:16+nodes*8].view(torch.float64),
                  "forces": output[16+nodes*8:16+nodes*20].view(torch.float32).view(nodes, 3)}
        if stress:
            result["stress"] = output[16+nodes*20:].view(torch.float32).view(1, 3, 3)
        return result


def _copy_outputs(result):
    """Copy host-facing outputs on one stream, then wait for them together."""
    outputs = {name: torch.empty_like(value, device="cpu", pin_memory=True).copy_(value, non_blocking=True)
               for name, value in result.items()}
    torch.cuda.current_stream(next(iter(result.values())).device).synchronize()
    return outputs


def host_outputs(plan, graph, positions, cell, *, stress, owned_mask):
    """Transfer live inputs and evaluate on the plan's device."""
    if owned_mask is not None:
        owned_mask = owned_mask.to(plan._device, non_blocking=True)
    positions = positions.to(plan._device, non_blocking=True).contiguous()
    cell = cell.to(plan._device, non_blocking=True).contiguous()
    if plan._native_inference is not None and cell.ndim == 3 and cell.size(0) == 1 and graph.num_bonds:
        elements, _ = plan._validate(graph, positions, cell)
        if owned_mask is not None and (owned_mask.shape != (graph.num_atoms,) or owned_mask.requires_grad):
            raise ValueError("owned_mask must be a fixed [N] tensor")
        result = plan._native_inference.evaluate_host(graph, positions, cell, graph._native_model_types(elements),
                                                      stress=stress, owned_mask=owned_mask)
        if result is not None:
            return result
        plan = plan._direct_inference()
    return _copy_outputs(plan.energy_and_forces(graph, positions, cell, stress=stress, owned_mask=owned_mask))


def prepare(plan, *, channel_projection="auto"):
    from torch import nn

    from ..pure_cartesian_ictd_fix import ElementConditionedLinearSO3, MACEStyleScalarReadoutSO3
    from ..pure_cartesian_ictd_layers import EquivariantScalarReadoutSO3

    model = plan.model
    first = model.interactions[0]
    if (first.use_self_connection or type(first.message_selector) is not ElementConditionedLinearSO3
            or first.message_selector.bias is not None
            or model.products[-1].target_lmax != 0 or type(model.last_layer_energy_readout) is not MACEStyleScalarReadoutSO3
            or any(type(layer) is not EquivariantScalarReadoutSO3 or layer.readout.bias is not None
                   for layer in model.layer_energy_readouts)
            or any(type(layer) is not nn.Identity for layer in
                   (first.message_norm, first.message_output_scale))
            or any(layer.bias is not None for layer in
                   (model.last_layer_energy_readout.linear_1, model.last_layer_energy_readout.linear_2))):
        return None
    for index, layer in enumerate(model.interactions[1:]):
        if (type(layer.self_connection) is not ElementConditionedLinearSO3 or layer.self_connection.bias is not None
                or layer.sc_lmax != model.products[index+1].target_lmax
                or layer.target_lmax != model.ictd_fix_edge_lmax
                or model.products[index].target_lmax != layer.input_lmax
                or any(type(module) is not nn.Identity for module in
                       (layer.message_norm, layer.message_output_scale, layer.sc_norm, layer.sc_output_scale))
                or any(adapter.bias is not None for adapter in layer.linear_up.adapters.values())):
            return None
    matrices = tuple(_product_matrices(product) for product in model.products)
    if any(value is None for value in matrices):
        return None
    return FrozenInference(plan, matrices, channel_projection)
