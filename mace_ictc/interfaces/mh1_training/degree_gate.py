# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Live, degree-major gate and density normalization with force-loss VJPs.

For a rotated input x, residual r and scalar denominator d, z=x/d+r.
The first pullback gives dx=dz/d, dr=dz and dd=-sum(dz*(x/d)/d).
In the mixed pullback the gate receives tz=(tx-(x/d)*td)/d+tr.
Applying its Hessian yields a new dz term while differentiating the
quotient adds -dx*td/d to dx and dx*(2*(x/d)*td-tx)/d to dd.
The original linear_2 path weight scales the gate output before GEMM.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _degree(X0, X, R0, R, D, Q0, Q, Y, V, DX0, DX, DR0, DR, DD, TX0, TX, TR0, TR, TD,
            MODE: tl.constexpr, L: tl.constexpr, SCALE: tl.constexpr, PRE: tl.constexpr, C: tl.constexpr,
            B: tl.constexpr):
    # Group zero is the scalar SiLU. Each other group combines its own
    # scalar sigmoid with one complete irrep. All tensors are row-major.
    task = tl.program_id(0).to(tl.int64)
    n = task // (C // B)
    channel = task % (C // B) * B + tl.arange(0, B)
    scalar = (4 * n + L) * C + channel
    q0 = tl.load(Q0)
    d = tl.load(D + n)
    s = tl.div_rn(tl.load(X0 + scalar) * q0, tl.full((B,), 1., tl.float32) * d)
    z = s + tl.load(R0 + scalar)
    p = tl.sigmoid(z)
    if MODE == 2:
        td = tl.load(TD + n) if TD is not None else 0.
        ts = tl.load(TX0 + scalar) * q0 if TX0 is not None else tl.full((B,), 0., tl.float32)
        tz = tl.div_rn(ts - s * td, tl.full((B,), 1., tl.float32) * d)
        if TR0 is not None:
            tz += tl.load(TR0 + scalar)
    if L == 0:
        out = n * C + channel
        if MODE == 0:
            tl.store(Y + out, z * p * SCALE * PRE)
        else:
            v = tl.load(V + out) * PRE
            ds = v * (p + z * p * (1. - p)) * SCALE
            if MODE == 2:
                slope = p * (1. - p)
                ds2 = v * tz * (slope * (2. + z * (1. - 2. * p)) * SCALE)
                tl.store(Y + out, tz * ((p + z * slope) * SCALE) * PRE)
            dd = tl.full((B,), 0., tl.float32)
    else:
        M: tl.constexpr = 2 * L + 1
        offset = n * M * C + channel
        g = p * SCALE
        if MODE != 0:
            dg = p * (1. - p) * SCALE
            ds = tl.full((B,), 0., tl.float32)
            dd = tl.full((B,), 0., tl.float32)
            rx = ()
            if MODE == 2:
                ds2 = tl.full((B,), 0., tl.float32)
                d2g = dg * (1. - 2. * p)
        for j in tl.static_range(M):
            value = tl.full((B,), 0., tl.float32)
            if MODE == 2:
                tangent = tl.full((B,), 0., tl.float32)
            for k in tl.static_range(M):
                q = tl.load(Q + k * M + j)
                value = tl.fma(tl.load(X + offset + k * C), q, value)
                if MODE == 2 and TX is not None:
                    tangent = tl.fma(tl.load(TX + offset + k * C), q, tangent)
            pos = offset + j * C
            u = tl.div_rn(value, tl.full((B,), 1., tl.float32) * d)
            a = u + tl.load(R + pos) if R is not None else u
            if MODE == 0:
                tl.store(Y + pos, a * g * PRE)
            else:
                v = tl.load(V + pos) * PRE
                ds = tl.fma(v, a, ds)
                da = v * g
                if MODE == 2:
                    ta = tl.div_rn(tangent - u * td, tl.full((B,), 1., tl.float32) * d)
                    if TR is not None:
                        ta += tl.load(TR + pos)
                    ds2 += v * (ta * dg + a * tz * d2g)
                    da2 = v * dg * tz
                    tl.store(Y + pos, (ta * g + tz * dg * a) * PRE)
                    old = tl.div_rn(da, tl.full((B,), 1., tl.float32) * d)
                    dx = tl.div_rn(-old * td, tl.full((B,), 1., tl.float32) * d)
                    dd += tl.div_rn(old * (2. * u * td - tangent), tl.full((B,), 1., tl.float32) * d)
                    da = da2
                else:
                    dx = tl.full((B,), 0., tl.float32)
                if DR is not None:
                    tl.store(DR + pos, da)
                dx += tl.div_rn(da, tl.full((B,), 1., tl.float32) * d)
                dd += tl.div_rn(-da * u, tl.full((B,), 1., tl.float32) * d)
                rx += (dx,)
        if MODE != 0:
            ds *= dg
            for k in tl.static_range(M):
                adjoint = tl.full((B,), 0., tl.float32)
                for j in tl.static_range(M):
                    adjoint = tl.fma(rx[j], tl.load(Q + k * M + j), adjoint)
                tl.store(DX + offset + k * C, adjoint)
    if MODE != 0:
        if MODE == 2:
            old = tl.div_rn(ds, tl.full((B,), 1., tl.float32) * d)
            dxs = tl.div_rn(-old * td, tl.full((B,), 1., tl.float32) * d)
            dd += tl.div_rn(old * (2. * s * td - ts), tl.full((B,), 1., tl.float32) * d)
            ds = ds2
        else:
            dxs = tl.full((B,), 0., tl.float32)
        tl.store(DR0 + scalar, ds)
        dxs += tl.div_rn(ds, tl.full((B,), 1., tl.float32) * d)
        tl.store(DX0 + scalar, dxs * q0)
        dd += tl.div_rn(-ds * s, tl.full((B,), 1., tl.float32) * d)
        tl.store(DD + (4 * task + L), tl.sum(dd, 0))


def _run(spec, inputs, cotangent=None, tangent=None):
    matrices, scales, pre = spec
    x0, _, _, _, d, r0, r1 = inputs
    c, b = 512, 128
    n = len(d)
    mode = 2 if tangent is not None else int(cotangent is not None)
    ys = [x0.new_empty((n * (2 * l + 1), c)) for l in range(4)] if mode != 1 else [None]*4
    if mode:
        vs = [v.contiguous() for v in cotangent]
        dx = [torch.empty_like(x) for x in inputs[:4]]
        dr0 = torch.empty_like(r0)
        dr1 = torch.empty_like(r1) if r1 is not None else None
        dd = d.new_empty((n, 4 * (c // b)))
    else:
        vs, dx, dr0, dr1, dd = [None]*4, [None]*4, None, None, None
    t = [v.contiguous() if v is not None else None for v in tangent] if mode == 2 else [None]*7
    for l in range(4):
        _degree[(n * (c // b),)](
            x0, inputs[l], r0, r1 if l == 1 else None, d, matrices[0], matrices[l], ys[l], vs[l],
            dx[0], dx[l], dr0, dr1 if l == 1 else None, dd,
            t[0], t[l], t[5], t[6] if l == 1 else None, t[4],
            mode, l, scales[int(l > 0)], pre[l], c, b, enable_fp_fusion=False)
    if mode == 0:
        return tuple(ys)
    gradients = (*dx, dd.sum(1, keepdim=True), dr0, dr1)
    return (*gradients, *ys) if mode == 2 else gradients


class _Adjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, spec, *values):
        ctx.set_materialize_grads(False)
        ctx.spec = spec
        ctx.save_for_backward(*values)
        return _run(spec, values[:7], values[7:])

    @staticmethod
    def backward(ctx, *tangent):
        values = ctx.saved_tensors
        return None, *_run(ctx.spec, values[:7], values[7:], tangent)


class DegreeGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, spec, *values):
        n = len(values[4])
        expected = ((n, 2048), (3*n, 512), (5*n, 512), (7*n, 512), (n, 1), (n, 2048), (3*n, 512))
        if (not n or not values[0].is_cuda or any(
                value is None or value.shape != shape or not value.is_contiguous()
                or value.dtype != torch.float32 or value.device != values[0].device
                for i, (value, shape) in enumerate(zip(values, expected, strict=True))
                if i != 6 or value is not None)):
            raise ValueError("Expected contiguous CUDA FP32 degree blocks and one denominator per node")
        ctx.spec = spec
        ctx.save_for_backward(*values)
        return _run(spec, values)

    @staticmethod
    def backward(ctx, *cotangent):
        if torch.is_grad_enabled():
            return None, *_Adjoint.apply(ctx.spec, *ctx.saved_tensors, *cotangent)
        return None, *_run(ctx.spec, ctx.saved_tensors, cotangent)


def _single_path(plan, count, cin, cout):
    inputs, outputs = plan
    if len(inputs) != count or len(outputs) != 4:
        return False
    for i, (width, mag, paths) in enumerate(outputs):
        if mag != 2*i+1 or width != cout[i]:
            return False
        if i >= count:
            if paths:
                return False
        elif (inputs[i][:2] != (cin, mag) or len(paths) != 1 or paths[0][:2] != (i,i)
              or paths[0][3] != (cin, width)):
            return False
    return True


def degree_plan(layer, projection, offsets):
    """Decline unknown layouts before selecting an optimized live schedule."""
    try:
        return _match_degree_plan(layer, projection, offsets)
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def _match_degree_plan(layer, projection, offsets):
    from ...models.foundation_linear import linear_plan
    from ..mh1_inference.packed_node import _gate_layout

    reshape = layer.reshape
    if (type(reshape).__module__ != "mace.modules.irreps_tools"
            or type(reshape).__name__ != "reshape_irreps" or getattr(reshape, "cueq_config", None) is not None
            or tuple(getattr(reshape, "dims", ())) != (1,3,5,7)
            or tuple(getattr(reshape, "muls", ())) != (512,)*4
            or len(projection.blocks) != 4):
        return None
    start = 0
    for l, (degree, cout, cin, _, _, q) in enumerate(projection.blocks):
        if (degree != l or cout != (2048 if l == 0 else 512) or offsets[l] != start
                or q.shape != (2*l+1,2*l+1) or q.requires_grad or not q.is_contiguous()
                or q.dtype != torch.float32 or q.device != layer.linear_2.weight.device):
            return None
        start += (2*l+1)*cin
    inputs, outputs = linear_plan(layer.linear_res)
    if len(inputs) not in (1,2) or not _single_path((inputs,outputs),len(inputs),128,(2048,512,512,512)):
        return None
    linear = linear_plan(layer.linear_2)
    if not _single_path(linear,4,512,(512,)*4):
        return None
    scalar, groups = _gate_layout(layer.equivariant_nonlin)
    if (scalar[:2] != (0,512) or not scalar[3] or len(groups) != 3 or any(
            g[:5] != ((l*l+3)*512,l*512,l*l*512,512,2*l+1) or not g[6] or g[5] != groups[0][5]
            for l,g in enumerate(groups,1))):
        return None
    pre = tuple(p[2][0][-1] for p in linear[1])
    return ((tuple(p[-1] for p in projection.blocks),(scalar[2],groups[0][5]),pre),
            tuple(p[2][0][2:] for p in outputs[:len(inputs)]),
            tuple(p[2][0][2] for p in linear[1]))


class _JoinDegrees(torch.autograd.Function):
    """Use one split in the adjoint so its own pullback is a single cat."""

    @staticmethod
    def forward(ctx, *blocks):
        ctx.sizes = tuple(block.shape[1] for block in blocks)
        return torch.cat(blocks, 1)

    @staticmethod
    def backward(ctx, gradient):
        return gradient.split(ctx.sizes, 1)


def live_degrees(plan, layer, projected, raw, denominator):
    spec, residual, output = plan
    n = len(projected)
    rows = projected.split(tuple((2*l+1)*128 for l in range(len(residual))),dim=1)
    extras = [None,None]
    for l, (sl,shape,scale) in enumerate(residual):
        x = rows[l].view(n,128,2*l+1).transpose(1,2).reshape(-1,128)
        extras[l] = (x * scale) @ layer.linear_res.weight[sl].view(shape)
    gated = DegreeGate.apply(spec,*raw,denominator.contiguous(),*extras)
    blocks = [(x @ layer.linear_2.weight[sl].view(512,512)).view(n,-1,512)
              for x,sl in zip(gated,output,strict=True)]
    return _JoinDegrees.apply(*blocks).transpose(1,2)
