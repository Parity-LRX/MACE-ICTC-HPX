# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""First-layer radial moments and their derivatives on periodic bonds."""
import torch
from torch.nn import functional as F
import triton
import triton.language as tl

from ..adjoint_requirements import required_gradients
from ..indexing import wide_offsets
from . import live_radial
from .polynomial import value_and_slope


@triton.jit
def _incidence_bound(arcs, begin, end, code):
    while begin < end:
        middle = begin + (end - begin) // 2
        if tl.load(arcs + middle) < code:
            begin = middle + 1
        else:
            end = middle
    return begin


@triton.jit
def _moments(H, Y, PTR, ARCS, TYPE, S, Z: tl.constexpr, M: tl.constexpr,
             ODD: tl.constexpr, R=None, IDX=None, DEG: tl.constexpr=0, page_start=None, page_size=None,
             node_start=None, WIDE: tl.constexpr=False):
    receiver, species = tl.program_id(0), tl.program_id(1)
    if WIDE:
        receiver = receiver.to(tl.int64)
        if page_start is not None:
            page_start = tl.cast(page_start, tl.int64)
    row = receiver if node_start is None else receiver + node_start
    begin, end = tl.load(PTR + row), tl.load(PTR + row + 1)
    q, m, k = tl.arange(0, 64), tl.arange(0, 16), tl.arange(0, 16)
    output = S + ((receiver * M + m[:, None]) * Z + species) * 64 + q[None, :]
    acc = tl.full((16, 64), 0., tl.float32)
    if page_start is not None:
        # Incidence codes are sorted by bond ID within each receiver.
        end = _incidence_bound(ARCS, begin, end, 2 * (page_start + page_size))
        begin = _incidence_bound(ARCS, begin, end, 2 * page_start)
        acc = tl.load(output, (begin < end) & (m[:, None] < M), 0.)
    parity = (ODD >> m) & 1
    for offset in range(begin, end, 16):
        e = offset + k
        code = tl.load(ARCS + e, e < end, 0)
        bond = code // 2
        if page_start is not None:
            bond -= page_start
        active = (e < end) & (tl.load(TYPE + e, e < end, -1) == species)
        if DEG:
            r = tl.load(R + bond, active, 0.)
            index = tl.load(IDX + bond, active, -1)
            h, _ = value_and_slope(H, r, index, q, 64, DEG, False)
        else:
            h = tl.load(H + bond[:, None] * 64 + q[None, :], active[:, None], 0.)
        y = tl.load(Y + bond[None, :] * M + m[:, None], active[None, :] & (m[:, None] < M), 0.)
        y *= tl.where((parity[:, None] != 0) & (code[None, :] % 2 != 0), -1., 1.)
        acc = tl.dot(y, h, acc, input_precision="ieee")
    valid = m[:, None] < M
    if page_start is not None:
        valid &= begin < end
    tl.store(output, acc, valid)


@triton.jit
def _moment_adjoint(H, Y, V, SRC, DST, TYPE, DH, DY, E, N, Z: tl.constexpr,
                    M: tl.constexpr, ODD: tl.constexpr, NEED_H: tl.constexpr, NEED_Y: tl.constexpr,
                    R=None, IDX=None, DEG: tl.constexpr=0, node_start=None, node_size=None,
                    accumulate: tl.constexpr=False, edge_ids=None, edge_count=None,
                    WIDE: tl.constexpr=False):
    block = tl.program_id(0)
    if WIDE:
        block = block.to(tl.int64)
    work = block * 4 + tl.arange(0, 4)
    e = work if edge_ids is None else tl.load(edge_ids + work, work < edge_count, E)
    q, m = tl.arange(0, 64), tl.arange(0, 16)
    src, dst = tl.load(SRC + e, e < E, 0), tl.load(DST + e, e < E, 0)
    st, dt = tl.load(TYPE + src, src < N, 0), tl.load(TYPE + dst, dst < N, 0)
    ok = (e[:, None, None] < E) & (m[None, :, None] < M)
    if node_start is None:
        local_src, local_dst = src, dst
        valid_src, valid_dst = e < E, e < E
    else:
        local_src, local_dst = src-node_start, dst-node_start
        valid_src = (e < E) & (local_src >= 0) & (local_src < node_size)
        valid_dst = (e < E) & (local_dst >= 0) & (local_dst < node_size)
    vi = ((local_dst[:, None, None] * M + m[None, :, None]) * Z + st[:, None, None]) * 64
    ui = ((local_src[:, None, None] * M + m[None, :, None]) * Z + dt[:, None, None]) * 64
    v = tl.load(V + vi + q[None, None, :], ok & valid_dst[:, None, None], 0.)
    u = tl.load(V + ui + q[None, None, :], ok & valid_src[:, None, None], 0.)
    grad = v + u * tl.where(((ODD >> m) & 1)[None, :, None] != 0, -1., 1.)
    if DEG:
        r = tl.load(R + e, e < E, 0.)
        index = tl.load(IDX + e, e < E, -1)
        h, slope = value_and_slope(H, r, index, q, 64, DEG, NEED_H)
    if NEED_H:
        y = tl.load(Y + e[:, None] * M + m[None, :], (e[:, None] < E) & (m[None, :] < M), 0.)
        dh = tl.sum(grad * y[:, :, None], axis=1)
        if DEG:
            value = tl.sum(dh * slope, axis=1)
            if accumulate:
                value += tl.load(DH + e, e < E, 0.)
            tl.store(DH + e, value, e < E)
        else:
            if accumulate:
                dh += tl.load(DH + e[:, None]*64 + q[None, :], e[:, None] < E, 0.)
            tl.store(DH + e[:, None] * 64 + q[None, :], dh, e[:, None] < E)
    if NEED_Y:
        if not DEG:
            h = tl.load(H + e[:, None] * 64 + q[None, :], e[:, None] < E, 0.)
        dy = tl.sum(grad * h[:, None, :], axis=2)
        if accumulate:
            dy += tl.load(DY + e[:, None]*M + m[None, :], (e[:, None] < E) & (m[None, :] < M), 0.)
        tl.store(DY + e[:, None] * M + m[None, :], dy, (e[:, None] < E) & (m[None, :] < M))


def _raw(h, y, ptr, arcs, edge_type, z, odd):
    n, m = ptr.numel()-1, y.shape[1]
    out = h.new_empty(n, m, z, 64)
    if n:
        _moments[n, z](h.contiguous(), y.contiguous(), ptr, arcs, edge_type, out,
                        z, m, odd, WIDE=wide_offsets(h, y, out), num_warps=4)
    return out


def _vjp(h, y, v, src, dst, node_type, z, odd, need_h, need_y):
    dh = torch.empty_like(h, memory_format=torch.contiguous_format) if need_h else None
    dy = torch.empty_like(y, memory_format=torch.contiguous_format) if need_y else None
    if src.numel() and (need_h or need_y):
        _moment_adjoint[(triton.cdiv(src.numel(), 4),)](
            h.contiguous() if need_y else h, y.contiguous() if need_h else y, v.contiguous(),
            src, dst, node_type, h if dh is None else dh, y if dy is None else dy,
            src.numel(), node_type.numel(), z, y.shape[1], odd, need_h, need_y,
            WIDE=wide_offsets(h, y, v), num_warps=4)
    return dh, dy


@triton.jit
def _live_radial_adjoint(H, Y, TY, V, SRC, DST, TYPE, R, IDX, TR, DR, DT, DY, E, N,
                         Z: tl.constexpr, M: tl.constexpr, ODD: tl.constexpr,
                         INTERVALS: tl.constexpr, SHARDS: tl.constexpr,
                         RADIAL: tl.constexpr, TABLE: tl.constexpr, ANGULAR: tl.constexpr,
                         HAS_TR: tl.constexpr, HAS_TY: tl.constexpr,
                         DEG: tl.constexpr, WIDE: tl.constexpr=False):
    program = tl.program_id(0)
    if WIDE:
        program = program.to(tl.int64)
    e = program * 4 + tl.arange(0, 4)
    q, m = tl.arange(0, 64), tl.arange(0, 16)
    interval = tl.load(IDX + e, e < E, -1)
    active = (e < E) & (interval >= 0)
    r = tl.load(R + e, active, 0.)
    src = tl.load(SRC + e, active, 0)
    dst = tl.load(DST + e, active, 0)
    st, dt = tl.load(TYPE + src, src < N, 0), tl.load(TYPE + dst, dst < N, 0)
    mask = active[:, None, None] & (m[None, :, None] < M)
    vi = ((dst[:, None, None] * M + m[None, :, None]) * Z + st[:, None, None]) * 64
    ui = ((src[:, None, None] * M + m[None, :, None]) * Z + dt[:, None, None]) * 64
    sign = tl.where(((ODD >> m) & 1)[None, :, None] != 0, -1., 1.)
    grad = tl.load(V + vi + q[None, None, :], mask, 0.)
    grad += sign * tl.load(V + ui + q[None, None, :], mask, 0.)
    if RADIAL or (TABLE and (not HAS_TY or HAS_TR)):
        angular = tl.load(Y + e[:, None] * M + m[None, :], active[:, None] & (m[None, :] < M), 0.)
        radial = tl.sum(grad * angular[:, :, None], axis=1)
    if RADIAL or ANGULAR:
        value, slope = value_and_slope(H, r, interval, q, 64, DEG, RADIAL)
        if RADIAL:
            tl.store(DR + e, tl.sum(radial * slope, axis=1), e < E)
        if ANGULAR:
            dy = tl.sum(grad * value[:, None, :], axis=2)
            tl.store(DY + e[:, None] * M + m[None, :], dy, (e[:, None] < E) & (m[None, :] < M))
    if TABLE:
        offset = DT + ((program % SHARDS) * INTERVALS + interval[:, None]) * ((DEG+1)*64) + q[None, :]
        power = tl.full((4,), 1., tl.float32)
        if HAS_TY:
            ty = tl.load(TY + e[:, None] * M + m[None, :], active[:, None] & (m[None, :] < M), 0.)
            value_grad = tl.sum(grad * ty[:, :, None], axis=1)
        elif not HAS_TR:
            value_grad = radial
        else:
            value_grad = tl.full((4, 64), 0., tl.float32)
        if HAS_TR:
            slope_grad = radial * tl.load(TR + e, active, 0.)[:, None]
        previous = tl.full((4,), 0., tl.float32)
        for k in tl.static_range(DEG+1):
            contribution = value_grad * power[:, None]
            if HAS_TR and k > 0:
                contribution += slope_grad * (k * previous[:, None])
            tl.atomic_add(offset + k*64, contribution, active[:, None], sem="relaxed")
            previous = power
            power *= r


@triton.jit
def _live_radial_tangent(H, Y, TY, R, IDX, TR, PTR, ARCS, TYPE, OUT,
                         Z: tl.constexpr, M: tl.constexpr, ODD: tl.constexpr,
                         HAS_TR: tl.constexpr, HAS_TY: tl.constexpr, DEG: tl.constexpr,
                         WIDE: tl.constexpr=False):
    receiver, species = tl.program_id(0), tl.program_id(1)
    if WIDE:
        receiver = receiver.to(tl.int64)
    begin, end = tl.load(PTR + receiver), tl.load(PTR + receiver + 1)
    q, m, k = tl.arange(0, 64), tl.arange(0, 16), tl.arange(0, 16)
    acc = tl.full((16, 64), 0., tl.float32)
    for offset in range(begin, end, 16):
        edge = offset + k
        code = tl.load(ARCS + edge, edge < end, 0)
        bond = code // 2
        active = (edge < end) & (tl.load(TYPE + edge, edge < end, -1) == species)
        r = tl.load(R + bond, active, 0.)
        interval = tl.load(IDX + bond, active, -1)
        value, slope = value_and_slope(H, r, interval, q, 64, DEG, HAS_TR)
        angular = bond[None, :] * M + m[:, None]
        mask = active[None, :] & (m[:, None] < M)
        sign = tl.where(((ODD >> m) & 1)[:, None] != 0,
                        tl.where(code[None, :] % 2 != 0, -1., 1.), 1.)
        if HAS_TR:
            tr = tl.load(TR + bond, active, 0.)
            y = tl.load(Y + angular, mask, 0.) * sign
            acc = tl.dot(y, slope * tr[:, None], acc, input_precision="ieee")
        if HAS_TY:
            ty = tl.load(TY + angular, mask, 0.) * sign
            acc = tl.dot(ty, value, acc, input_precision="ieee")
    output = OUT + ((receiver * M + m[:, None]) * Z + species) * 64 + q[None, :]
    tl.store(output, acc, m[:, None] < M)


def _live_vjp(r, interval, table, y, v, src, dst, node_type, z, odd, *,
              radial=False, angular=False, coefficients=False, tr=None, ty=None):
    dr = torch.empty_like(r) if radial else None
    dy = torch.empty_like(y) if angular else None
    shards = min(32, max(1, triton.cdiv(r.numel(), 1024)))
    partial = table.new_zeros(shards, *table.shape) if coefficients else None
    if r.numel() and (radial or angular or coefficients):
        _live_radial_adjoint[(triton.cdiv(r.numel(), 4),)](
            table, y, y if ty is None else ty.contiguous(), v.contiguous(), src, dst,
            node_type, r, interval, r if tr is None else tr.contiguous(),
            r if dr is None else dr, table if partial is None else partial, y if dy is None else dy,
            r.numel(), node_type.numel(), z, y.size(1), odd, table.size(0), shards,
            radial, coefficients, angular, tr is not None, ty is not None, table.size(1)-1,
            WIDE=wide_offsets(y, v, partial), num_warps=4)
    return dr, dy, partial.sum(0) if coefficients else None


class _LiveMomentAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, interval, table, y, v, ptr, arcs, src, dst, node_type, edge_type, z, odd, needs):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(r, interval, table, y, v, ptr, arcs, src, dst, node_type, edge_type)
        ctx.z, ctx.odd = z, odd
        nr, ny = needs
        return _live_vjp(r, interval, table, y, v, src, dst, node_type, z, odd, radial=nr, angular=ny)[:2]

    @staticmethod
    def backward(ctx, tr, ty):
        r, interval, table, y, v, ptr, arcs, src, dst, node_type, edge_type = ctx.saved_tensors
        if torch.is_grad_enabled() or any(required_gradients((r, y), (ctx.needs_input_grad[0], ctx.needs_input_grad[3]))):
            raise RuntimeError("Live moment adjoints require parameter-only training backward")
        need_table, need_v = required_gradients((table, v), (ctx.needs_input_grad[2], ctx.needs_input_grad[4]))
        z, odd = ctx.z, ctx.odd
        dt = None
        if need_table and (tr is not None or ty is not None):
            dt = _live_vjp(r, interval, table, y, v, src, dst, node_type, z, odd,
                           coefficients=True, tr=tr, ty=ty)[2]
        dv = None
        if need_v and (tr is not None or ty is not None):
            dv = torch.empty_like(v)
            n = ptr.numel()-1
            if n:
                _live_radial_tangent[n, z](table, y, y if ty is None else ty.contiguous(), r, interval,
                    r if tr is None else tr.contiguous(), ptr, arcs, edge_type, dv, z, y.size(1), odd,
                    tr is not None, ty is not None, table.size(1)-1,
                    WIDE=wide_offsets(y, dv), num_warps=4)
        return None, None, dt, None, dv, *(None,) * 9


class _LivePolynomialMoments(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, interval, table, y, ptr, arcs, src, dst, node_type, edge_type, z, odd):
        ctx.save_for_backward(r, interval, table, y, ptr, arcs, src, dst, node_type, edge_type)
        ctx.z, ctx.odd = z, odd
        n, m = ptr.numel()-1, y.shape[1]
        out = y.new_empty(n, m, z, 64)
        if n:
            _moments[n, z](table, y, ptr, arcs, edge_type, out, z, m, odd,
                           r, interval, table.size(1)-1, WIDE=wide_offsets(y, out), num_warps=4)
        return out

    @staticmethod
    def backward(ctx, v):
        r, interval, table, y, ptr, arcs, src, dst, node_type, edge_type = ctx.saved_tensors
        nr, nt, ny = required_gradients((r, table, y), tuple(ctx.needs_input_grad[i] for i in (0, 2, 3)))
        if torch.is_grad_enabled() and not nt and (nr or ny):
            dr, dy = _LiveMomentAdjoint.apply(r, interval, table, y, v, ptr, arcs, src, dst,
                                               node_type, edge_type, ctx.z, ctx.odd, (nr, ny))
            dt = None
        elif torch.is_grad_enabled():
            h = live_radial._LiveValues.apply(r, interval, table)
            dh, dy = _Adjoint.apply(h, y, v, ptr, arcs, src, dst, node_type, edge_type,
                                    ctx.z, ctx.odd, True, ny)
            dr, dt = live_radial._Adjoint.apply(r, interval, table, dh, nr, nt)
        else:
            dr, dy, dt = _live_vjp(r, interval, table, y, v, src, dst, node_type, ctx.z, ctx.odd,
                                   radial=nr, angular=ny, coefficients=nt)
        return dr, None, dt, dy, *(None,) * 8


class _Adjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, y, v, ptr, arcs, src, dst, node_type, edge_type, z, odd, nh, ny):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(h, y, v, ptr, arcs, src, dst, node_type, edge_type)
        ctx.z, ctx.odd = z, odd
        return _vjp(h, y, v, src, dst, node_type, z, odd, nh, ny)

    @staticmethod
    def backward(ctx, th, ty):
        h, y, v, ptr, arcs, src, dst, node_type, edge_type = ctx.saved_tensors
        nh, ny, nv = required_gradients((h, y, v), ctx.needs_input_grad[:3])
        if torch.is_grad_enabled():
            raise RuntimeError("Periodic moments support second derivatives")
        dh, dy = _vjp(th if th is not None else h, ty if ty is not None else y, v,
                      src, dst, node_type, ctx.z, ctx.odd, nh and ty is not None, ny and th is not None)
        dv = None
        if nv and th is not None:
            dv = _raw(th, y, ptr, arcs, edge_type, ctx.z, ctx.odd)
        if nv and ty is not None:
            angular = _raw(h, ty, ptr, arcs, edge_type, ctx.z, ctx.odd)
            dv = angular if dv is None else dv.add_(angular)
        return dh, dy, dv, *(None,) * 10


class _Moments(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, y, ptr, arcs, src, dst, node_type, edge_type, z, odd):
        ctx.save_for_backward(h, y, ptr, arcs, src, dst, node_type, edge_type)
        ctx.z, ctx.odd = z, odd
        return _raw(h, y, ptr, arcs, edge_type, z, odd)

    @staticmethod
    def backward(ctx, v):
        h, y, ptr, arcs, src, dst, node_type, edge_type = ctx.saved_tensors
        nh, ny = required_gradients((h, y), ctx.needs_input_grad[:2])
        if torch.is_grad_enabled():
            dh, dy = _Adjoint.apply(h, y, v, ptr, arcs, src, dst, node_type, edge_type,
                                    ctx.z, ctx.odd, nh, ny)
        else:
            dh, dy = _vjp(h, y, v, src, dst, node_type, ctx.z, ctx.odd, nh, ny)
        return dh, dy, *(None,) * 8


class _PolynomialMoments(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, interval, table, degree, y, ptr, arcs, src, dst, node_type, edge_type, z, odd):
        ctx.save_for_backward(r, interval, table, y, src, dst, node_type)
        ctx.degree, ctx.z, ctx.odd = degree, z, odd
        n, m = ptr.numel()-1, y.shape[1]
        out = y.new_empty(n, m, z, 64)
        if n:
            _moments[n, z](table, y, ptr, arcs, edge_type, out, z, m, odd,
                           r, interval, degree, WIDE=wide_offsets(y, out), num_warps=4)
        return out

    @staticmethod
    def backward(ctx, v):
        if torch.is_grad_enabled():
            raise RuntimeError("Polynomial moments support first derivatives")
        r, interval, table, y, src, dst, node_type = ctx.saved_tensors
        dr, dy = torch.empty_like(r), torch.empty_like(y)
        if r.numel():
            _moment_adjoint[(triton.cdiv(r.numel(), 4),)](
                table, y, v.contiguous(), src, dst, node_type, dr, dy,
                r.numel(), node_type.numel(), ctx.z, y.shape[1], ctx.odd, True, True,
                r, interval, ctx.degree, WIDE=wide_offsets(y, v), num_warps=4)
        return dr, None, None, None, dy, *(None,) * 8


def first_weights(layer, embedding, elements, specs, *, fp64=False):
    """Combine channel maps before applying them to the narrow node moments."""
    features = embedding.weight.T.index_select(0, elements).contiguous()
    if fp64:
        up = layer.linear_up.adapters["0"]
        bias = None if up.bias is None else up.bias.double()
        bank = F.linear(features.double(), up.weight.double(), bias)
    else:
        bank = layer.linear_up(features)
    channels = layer.channels
    gates = layer.fc[-1].weight.to(bank).reshape(layer.tp.num_paths, channels, 64)
    path_weights = layer.tp.weight.to(bank)
    weights = []
    for path, degree, _ in specs:
        scale = (bank * path_weights[path]).T
        gate = (gates[path, :, None, :] * scale[:, :, None]).flatten(1)
        weights.append(layer.message_linear.weights[str(degree)].to(bank) @ gate)
    return tuple(weights)


def _selector_project(part, weight, selector, rows, normalizer):
    """Apply the receiver species channel map to the moment projection."""
    part = part.to(weight)
    output = part.new_zeros(part.size(0), part.size(1), weight.size(0))
    for species, indices in rows:
        combined = selector[species].to(weight) @ weight * normalizer
        if len(rows) == 1:
            return F.linear(part, combined)
        values = F.linear(part.index_select(0, indices), combined)
        output.index_copy_(0, indices, values)
    return output


def _frozen_projection(part, weights, rows):
    if len(rows) == 1:
        return F.linear(part.to(weights[0]), weights[0])
    result = weights[0].new_empty(part.size(0), part.size(1), weights[0].size(0))
    for weight, (_, indices) in zip(weights, rows, strict=True):
        result.index_copy_(0, indices, F.linear(part.index_select(0, indices).to(weight), weight))
    return result


def fold_selector_weights(weights, selector, rows, normalizer):
    """Fold the frozen receiver channel maps into the FP64 first projection."""
    return tuple(tuple((selector.weights[str(degree)][element].to(weight) @ weight) * normalizer
                       for element, _ in rows) for degree, weight in enumerate(weights))


@triton.jit
def _angular_projection(X, Q, O, N, CHANNELS: tl.constexpr, WIDTH: tl.constexpr,
                        ADJOINT: tl.constexpr, BLOCK: tl.constexpr, WIDE: tl.constexpr=False):
    block = tl.program_id(0)
    if WIDE:
        block = block.to(tl.int64)
    index = block * BLOCK + tl.arange(0, BLOCK)
    node = index // (WIDTH*CHANNELS)
    channel = index % CHANNELS
    component = index // CHANNELS % WIDTH
    valid = node < N
    acc = tl.full((BLOCK,), 0., tl.float64)
    for k in tl.static_range(WIDTH):
        if ADJOINT:
            value = tl.load(X + (node*CHANNELS+channel)*WIDTH+k, valid, 0.)
            coefficient = tl.load(Q + component*WIDTH + k).to(tl.float64)
        else:
            value = tl.load(X + (node*WIDTH+k)*CHANNELS+channel, valid, 0.)
            coefficient = tl.load(Q + k*WIDTH + component).to(tl.float64)
        acc += value.to(tl.float64) * coefficient
    target = index if ADJOINT else (node*CHANNELS+channel)*WIDTH+component
    tl.store(O + target, acc, valid)


class _AngularProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, projection):
        nodes, width, channels = values.shape
        output = projection.new_empty(nodes, channels, width)
        if output.numel():
            _angular_projection[(triton.cdiv(output.numel(), 128),)](
                values.contiguous(), projection, output, nodes, channels, width, False, 128,
                WIDE=wide_offsets(values, output), num_warps=4)
        ctx.save_for_backward(projection)
        return output

    @staticmethod
    def backward(ctx, gradient):
        if torch.is_grad_enabled():
            raise RuntimeError("Frozen angular projection supports first derivatives")
        projection, = ctx.saved_tensors
        nodes, channels, width = gradient.shape
        output = gradient.new_empty(nodes, width, channels, dtype=torch.float64)
        if output.numel():
            _angular_projection[(triton.cdiv(output.numel(), 128),)](
                gradient.contiguous(), projection, output, nodes, channels, width, True, 128,
                WIDE=wide_offsets(gradient, output), num_warps=4)
        return output, None


def _project_moments(graph, moments, specs, weights, selector, rows, normalizer, *, fuse_angular=False):
    output = []
    parts = moments.split([p.size(0) for _, _, p in specs], dim=1)
    for (_, degree, projection), part, weight in zip(specs, parts, weights):
        width = projection.size(0)
        values = part.flatten(-2)
        if isinstance(weight, tuple):
            values = _frozen_projection(values, weight, rows)
            output_channels = weight[0].size(0)
        elif selector is not None:
            values = _selector_project(values, weight, selector[degree], rows, normalizer)
            output_channels = weight.size(0)
        else:
            if weight.requires_grad:
                values = F.linear(values.to(weight), weight)
            else:
                # Split magnetic blocks are strided across nodes. Explicitly
                # fold those axes so frozen weights use one GEMM, rather than
                # broadcasting the same matrix across thousands of tiny BMMs.
                values = F.linear(values.to(weight).reshape(-1, values.size(-1)), weight)
                values = values.reshape(graph.num_atoms, width, weight.size(0))
            output_channels = weight.size(0)
        if fuse_angular and values.dtype == torch.float64:
            projected = _AngularProjection.apply(values, projection.contiguous())
        else:
            block = values.transpose(1, 2)
            projected = (block @ projection.to(block)).to(projection)
        output.append(projected.reshape(graph.num_atoms, output_channels * width))
    return torch.cat(output, dim=-1)


def _checkpointed_moments(r, interval, table, y, topology, graph, specs, weights, selector, rows, normalizer):
    from torch.utils.checkpoint import checkpoint

    def apply(r, interval, table, y, *live_weights):
        moments = _LivePolynomialMoments.apply(r, interval, table, y, *topology)
        return _project_moments(graph, moments, specs, live_weights[:len(weights)],
                                live_weights[len(weights):] if selector is not None else None, rows, normalizer)

    return checkpoint(apply, r, interval, table, y, *weights, *(selector or ()),
                      use_reentrant=False, preserve_rng_state=False)


def first_message(graph, harmonics, specs, odd, weights, radial, *, polynomial=None, live=None,
                  selector=None, rows=None, normalizer=1., checkpoint_projection=False, fuse_angular=False):
    """Sum narrow moments by receiver/species before applying the gates."""
    species = len(graph._species)
    topology = (graph._pointer, graph._incidences, graph._source, graph._receiver,
                graph._node_type, graph._sender_type, species, odd)
    if selector is not None:
        selector = tuple(selector.weights[str(degree)] for _, degree, _ in specs)
    if checkpoint_projection and live is not None:
        return _checkpointed_moments(*live, harmonics, topology, graph, specs, weights, selector, rows, normalizer)
    if live is not None:
        moments = _LivePolynomialMoments.apply(*live, harmonics, *topology)
    elif polynomial is None:
        moments = _Moments.apply(radial, harmonics, *topology)
    else:
        coordinate, interval, table = polynomial
        moments = _PolynomialMoments.apply(coordinate, interval, table.first, table.degree, harmonics, *topology)
    return _project_moments(graph, moments, specs, weights, selector, rows, normalizer, fuse_angular=fuse_angular)
