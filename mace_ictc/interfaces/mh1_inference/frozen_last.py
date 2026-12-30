# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Single-use compact terminal adjoint for a complete local frozen MH-1 call.

A projected node page reads only its own rows from each degree. Those
source rows can hold the projected cotangent as soon as the page is done.
The entire path buffer lives inside this Function. No activation owned by
another autograd node, model input or checkpoint tensor is overwritten.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from .frozen_cartesian import CartesianPack
from .frozen_degree import _DegreeProjection, _DegreeVJP


@triton.jit
def _bridge_gradient(DX, DF, Q0, Q1, SEED, STRIDE):
    # Match CartesianPack's channel order and the separately rounded FP32
    # multiplication of each residual and hidden cotangent by its seed.
    n = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, 128)
    dx = DX + n * 512
    df = DF + n * 528
    seed = tl.load(SEED + n * STRIDE)
    scalar = tl.load(dx + i) * tl.load(Q0)
    tl.store(df + i, tl.load(df + i) * seed + scalar)
    v = ()
    for k in tl.static_range(3):
        v += (tl.load(dx + 128 + k*128 + i),)
    for j in tl.static_range(3):
        val = tl.full((128,), 0., tl.float32)
        for k in tl.static_range(3):
            val = tl.fma(v[k], tl.load(Q1 + k*3 + j), val)
        target = df + 128 + 3*i + j
        tl.store(target, tl.load(target) * seed + val)
    h = tl.load(df + 512 + i, i < 16, 0.)
    tl.store(df + 512 + i, h * seed, i < 16)


def _edge_gradient(layer, geom, x, dm, dd):
    graph = layer.graph
    dx = torch.empty_like(x)
    dv = x.new_zeros((len(geom.harmonics), 3), dtype=torch.float64)
    layer.edge_kernel.reverse(
        x, geom.harmonics, geom.jacobian, geom.directions, layer.edge_coefficients,
        graph.src, graph.half.gather, graph.half.parity, graph.pair_index,
        geom.span, geom.t, *graph.csr[:2], dm, dd, dx, dv, layer.radial.scale)
    return dx, dv


class _JointLast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, vectors, geometry, layer, stage):
        ctx.layer, ctx.geometry, ctx.used = layer, geometry, False
        ctx.projection = projection = stage.path_projection
        n = len(features)
        graph = layer.graph
        x = layer.cartesian_pack(features[:, :512])
        paths = x.new_empty((n, layer.plan["odim"]))
        density = x.new_empty((n, 1))
        layer.edge_kernel.forward(
            x, geometry.harmonics, layer.edge_coefficients,
            graph.src, graph.half.gather, graph.half.parity, graph.pair_index,
            geometry.span, geometry.t, *graph.csr[:2], paths, density)
        df = torch.empty_like(features)
        energy = x.new_empty(n, dtype=torch.float64)
        for sl in stage.slices():
            message = projection.forward(paths, sl)
            previous = features[sl]
            local, values = stage.frozen_vjp.vjp(
                message, density[sl], previous, previous[:, :512], sl,
                (True, True, True, True), last=True)
            dm, dd, dskip, dres = values
            projection.adjoint(paths, dm, sl)
            density[sl].copy_(dd)
            # The skip sees only the 16 hidden channels, and the residual
            # sees only the 512 projected scalar and vector channels.
            df[sl, :512].copy_(dres)
            df[sl, 512:].copy_(dskip[:, 512:])
            energy[sl].copy_(local)
            del message, local, values, dm, dd, dskip, dres
        ctx.save_for_backward(x, paths, density, df, layer.cartesian_pack.q0,
                              layer.cartesian_pack.q1, layer.edge_coefficients)
        return energy

    @staticmethod
    def backward(ctx, gradient):
        if torch.is_grad_enabled():
            raise RuntimeError("Frozen MH-1 terminal fusion supports only first derivatives")
        if ctx.used:
            raise RuntimeError("The private MH-1 terminal adjoint was already consumed")
        ctx.used = True
        x, dm, dd, df, q0, q1, bank = ctx.saved_tensors
        if bank.data_ptr() != ctx.layer.edge_coefficients.data_ptr():
            raise RuntimeError("Frozen MH-1 spline bank changed during a terminal VJP")
        n = len(dm)
        seed = gradient[:, None].to(dm)
        dd.mul_(seed)
        if getattr(ctx.layer, "seed_receiver", False):
            # Consume the seed while reading the 40 cotangents at a receiver.
            dd = torch.cat((dd, seed), dim=0)
        else:
            for mag, offset, _, matrix, _ in ctx.projection.rows:
                width = mag * matrix.size(1)
                dm.view(-1).narrow(0, n*offset, n*width).view(n, width).mul_(seed)
        dx, dv = _edge_gradient(ctx.layer, ctx.geometry, x, dm, dd)
        _bridge_gradient[(n,)](dx, df, q0, q1, seed, seed.stride(0),
                               num_warps=4, enable_fp_fusion=False)
        return df, dv, None, None, None


def joint_last(features, vectors, geometry, layer, stage):
    """Only the ordinary frozen bridge on a complete graph has this layout."""
    op = stage.frozen_vjp
    pack = getattr(layer, "cartesian_pack", None)
    if (not isinstance(op, _DegreeVJP) or not isinstance(stage.path_projection, _DegreeProjection)
            or not isinstance(pack, CartesianPack) or not pack.vector
            or not getattr(layer, "receiver_gradient", False) or layer.receiver_prefix
            or op.last_weight is None or op.last_skip is None or op.last_skip.shape != (16, 16)
            or (op.skip_start, op.skip_channels) != (512, 16)
            or features.shape != (len(features), 528) or not features.is_contiguous()
            or not features.requires_grad or not vectors.requires_grad
            or any(t.is_inference() for t in (pack.q0, pack.q1, layer.edge_coefficients))
            or features.dtype != torch.float32 or vectors.dtype != torch.float64
            or len(features) != stage.energy_nodes or stage.owned_nodes != len(features)):
        return None
    return _JointLast.apply(features, vectors, geometry, layer, stage)


def seed_source(source):
    """Multiply a receiver row by its FP32 energy seed as it enters registers.

    The ordinary N-element density adjoint remains valid for raw endpoint
    calls. A 2N-element field additionally supplies the N energy scales.
    """
    import re

    start = source.index("template<bool FeatureGradient>\n__global__ void spline_reverse(")
    end = source.index("void geometry(", start)
    body = source[start:end]
    header = "int64_t nodes, float scale)"
    anchor = "const float dst_v0_0 ="
    if body.count(header) != 1 or body.count(anchor) != 1:
        raise RuntimeError("Expected the MH-1 receiver adjoint")
    body = body.replace(header, "int64_t nodes, float scale, bool scaled)")
    body = body.replace(anchor, "const float seed = scaled ? density_adj[nodes + dst] : 1.0f;\n" + anchor)
    body, count = re.subn(r"active \? (message_adj\[[^\]]+\]) : 0.0f;",
                          r"active ? __fmul_rn(\1,seed) : 0.0f;", body)
    if count != 40:
        raise RuntimeError("Expected forty MH-1 receiver coefficients")
    host = source[end:]
    call = "nodes, static_cast<float>(scale))"
    if host.count(call) != 1:
        raise RuntimeError("Expected the MH-1 receiver launch")
    host = host.replace(call, "nodes, static_cast<float>(scale), density_grad.numel() == 2*nodes)")
    return source[:start] + body + host
