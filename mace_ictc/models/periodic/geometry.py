# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Cartesian bond geometry and its two derivative orders."""

import torch
import triton
import triton.language as tl

from ..adjoint_requirements import required_gradients


@triton.jit
def _divide(x, y):
    if y.dtype == tl.float64:
        return x / y
    else:
        return tl.div_rn(x, y)


@triton.jit
def _coordinates(X, U, R, E, B: tl.constexpr):
    edge = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    x = tl.load(X + edge*3, edge < E, 0.)
    y = tl.load(X + edge*3 + 1, edge < E, 0.)
    z = tl.load(X + edge*3 + 2, edge < E, 0.)
    radius = tl.sqrt(x*x + y*y + z*z)
    tl.store(R + edge, radius, edge < E)
    inverse = _divide(1., tl.maximum(radius, 1e-8))
    tl.store(U + edge*3, x*inverse, edge < E)
    tl.store(U + edge*3 + 1, y*inverse, edge < E)
    tl.store(U + edge*3 + 2, z*inverse, edge < E)


@triton.jit
def _adjoints(X, R, V, W, H, DX, DV, DW, E, B: tl.constexpr,
              HAS_V: tl.constexpr, HAS_W: tl.constexpr, MIXED: tl.constexpr,
              NEED_X: tl.constexpr, NEED_V: tl.constexpr, NEED_W: tl.constexpr):
    edge = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    ix = edge * 3
    valid = edge < E
    x, y, z = tl.load(X+ix, valid, 0.), tl.load(X+ix+1, valid, 0.), tl.load(X+ix+2, valid, 0.)
    r = tl.load(R+edge, valid, 0.)
    inverse = _divide(1., tl.maximum(r, 1e-8))
    ux, uy, uz = x*inverse, y*inverse, z*inverse
    active = r >= 1e-8
    positive = r > 0.
    radius_x = tl.where(positive, _divide(x, r), 0.)
    radius_y = tl.where(positive, _divide(y, r), 0.)
    radius_z = tl.where(positive, _divide(z, r), 0.)
    if HAS_V and (not MIXED or NEED_X):
        vx, vy, vz = tl.load(V+ix, valid, 0.), tl.load(V+ix+1, valid, 0.), tl.load(V+ix+2, valid, 0.)
        uv = ux*vx + uy*vy + uz*vz
    if HAS_W and (not MIXED or NEED_X):
        w = tl.load(W+edge, valid, 0.)
    if not MIXED:
        if HAS_V:
            radial = tl.where(active, uv, 0.)
            dx, dy, dz = (vx-ux*radial)*inverse, (vy-uy*radial)*inverse, (vz-uz*radial)*inverse
        else:
            dx, dy, dz = tl.full((B,), 0., tl.float32), tl.full((B,), 0., tl.float32), tl.full((B,), 0., tl.float32)
        if HAS_W:
            dx += w*radius_x
            dy += w*radius_y
            dz += w*radius_z
        tl.store(DX+ix, dx, valid)
        tl.store(DX+ix+1, dy, valid)
        tl.store(DX+ix+2, dz, valid)
    else:
        hx, hy, hz = tl.load(H+ix, valid, 0.), tl.load(H+ix+1, valid, 0.), tl.load(H+ix+2, valid, 0.)
        uh = ux*hx + uy*hy + uz*hz
        rh = radius_x*hx + radius_y*hy + radius_z*hz
        if NEED_V:
            projected = tl.where(active, uh, 0.)
            tl.store(DV+ix, (hx-ux*projected)*inverse, valid)
            tl.store(DV+ix+1, (hy-uy*projected)*inverse, valid)
            tl.store(DV+ix+2, (hz-uz*projected)*inverse, valid)
        if NEED_W:
            tl.store(DW+edge, rh, valid)
        if NEED_X:
            dx, dy, dz = tl.full((B,), 0., tl.float32), tl.full((B,), 0., tl.float32), tl.full((B,), 0., tl.float32)
            if HAS_V:
                vh = vx*hx + vy*hy + vz*hz
                normal = 3.*uv*uh-vh
                scale = tl.where(active, inverse*inverse, 0.)
                dx += (normal*ux - uv*hx - uh*vx)*scale
                dy += (normal*uy - uv*hy - uh*vy)*scale
                dz += (normal*uz - uv*hz - uh*vz)*scale
            if HAS_W:
                scale = tl.where(positive, _divide(w, r), 0.)
                dx += (hx-radius_x*rh)*scale
                dy += (hy-radius_y*rh)*scale
                dz += (hz-radius_z*rh)*scale
            tl.store(DX+ix, dx, valid)
            tl.store(DX+ix+1, dy, valid)
            tl.store(DX+ix+2, dz, valid)


@triton.jit
def _stress(VIRIAL, CELL, OUT, B: tl.constexpr):
    b = tl.program_id(0)
    cell = CELL + b*9
    xx, xy, xz = tl.load(cell).to(tl.float64), tl.load(cell+1).to(tl.float64), tl.load(cell+2).to(tl.float64)
    yx, yy, yz = tl.load(cell+3).to(tl.float64), tl.load(cell+4).to(tl.float64), tl.load(cell+5).to(tl.float64)
    zx, zy, zz = tl.load(cell+6).to(tl.float64), tl.load(cell+7).to(tl.float64), tl.load(cell+8).to(tl.float64)
    volume = tl.abs(xx*(yy*zz-yz*zy) - xy*(yx*zz-yz*zx) + xz*(yx*zy-yy*zx))
    volume = tl.maximum(volume, tl.full((), 1e-10, tl.float64))
    k = tl.arange(0, B)
    virial = tl.load(VIRIAL + b*9 + k, k < 9, 0.)
    transposed = tl.load(VIRIAL + b*9 + k%3*3 + k//3, k < 9, 0.)
    valid_cell = (tl.abs(xx) < float("inf")) & (tl.abs(xy) < float("inf")) & (tl.abs(xz) < float("inf"))
    valid_cell &= (tl.abs(yx) < float("inf")) & (tl.abs(yy) < float("inf")) & (tl.abs(yz) < float("inf"))
    valid_cell &= (tl.abs(zx) < float("inf")) & (tl.abs(zy) < float("inf")) & (tl.abs(zz) < float("inf"))
    value = ((virial + transposed) * .5) / volume
    tl.store(OUT + b*9 + k, tl.where(valid_cell, value, float("nan")), k < 9)


def inference_stress(virial, cell):
    out = torch.empty_like(cell, memory_format=torch.contiguous_format)
    _stress[(cell.size(0),)](virial.contiguous(), cell.contiguous(), out, 16, num_warps=1, enable_fp_fusion=False)
    return out


def _adjoint(x, radius, angular, radial, *, tangent=None, needed=(True, False, False)):
    nx, nv, nr = needed
    dx = torch.empty_like(x) if nx else None
    dv = torch.empty_like(x) if nv else None
    dr = torch.empty_like(radius) if nr else None
    if x.size(0) and any(needed):
        _adjoints[(triton.cdiv(x.size(0), 256),)](
            x, radius, x if angular is None else angular.contiguous(), radius if radial is None else radial.contiguous(),
            x if tangent is None else tangent.contiguous(), x if dx is None else dx, x if dv is None else dv,
            radius if dr is None else dr, x.size(0), 256, angular is not None, radial is not None,
            tangent is not None, nx, nv, nr, num_warps=4)
    return dx, dv, dr


class _Adjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, radius, angular, radial):
        ctx.save_for_backward(x, radius, angular, radial)
        return _adjoint(x, radius, angular, radial)[0]

    @staticmethod
    def backward(ctx, grad):
        x, radius, angular, radial = ctx.saved_tensors
        need_x, need_angular, need_radial = required_gradients(
            (x, angular, radial), tuple(ctx.needs_input_grad[i] for i in (0, 2, 3)))
        if torch.is_grad_enabled():
            raise RuntimeError("Periodic geometry supports second derivatives")
        dx, dv, dw = _adjoint(x, radius, angular, radial, tangent=grad,
                              needed=(need_x, need_angular, need_radial))
        return dx, None, dv, dw


class BondGeometry(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x = x.contiguous()
        direction, radius = torch.empty_like(x), x.new_empty(x.size(0))
        if x.size(0):
            _coordinates[(triton.cdiv(x.size(0), 256),)](x, direction, radius, x.size(0), 256, num_warps=4)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, radius)
        return direction, radius

    @staticmethod
    def backward(ctx, angular, radial):
        x, radius = ctx.saved_tensors
        if torch.is_grad_enabled():
            return _Adjoint.apply(x, radius.detach(), angular, radial)
        return _adjoint(x, radius, angular, radial)[0]
