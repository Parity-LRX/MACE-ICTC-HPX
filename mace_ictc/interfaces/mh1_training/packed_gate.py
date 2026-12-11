"""Analytic forward, first and mixed adjoints for the canonical MH-1 activation."""

import torch
import triton
import triton.language as tl

from mace_ictc.interfaces.mh1_inference.packed_node import PackedGate


@triton.jit
def _mixed(X, V, T, DX, DV, META, n, input_width: tl.constexpr, output_width: tl.constexpr,
           channels: tl.constexpr, s_offset: tl.constexpr, s_count: tl.constexpr,
           s_scale: tl.constexpr, s_active: tl.constexpr, g_scale: tl.constexpr,
           g_active: tl.constexpr, max_magnetic: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    node = index // channels
    channel = index % channels
    group = tl.program_id(1)
    if group == 0:
        valid = (node < n) & (channel < s_count)
        xi = node * input_width + s_offset + channel
        vi = node * output_width + channel
        tangent = tl.load(T + xi, valid, 0.)
        if s_active:
            scalar = tl.load(X + xi, valid, 0.)
            v = tl.load(V + vi, valid, 0.)
            probability = tl.sigmoid(scalar)
            slope = probability * (1.0 - probability)
            d1 = (probability + scalar * slope) * s_scale
            d2 = slope * (2.0 + scalar * (1.0 - 2.0 * probability)) * s_scale
            tl.store(DX + xi, v * tangent * d2, valid)
            tl.store(DV + vi, tangent * d1, valid)
        else:
            tl.store(DX + xi, 0., valid)
            tl.store(DV + vi, tangent, valid)
    else:
        meta = META + (group - 1) * 5
        start = tl.load(meta)
        gate = tl.load(meta + 1)
        out_start = tl.load(meta + 2)
        count = tl.load(meta + 3)
        irrep_dim = tl.load(meta + 4)
        valid = (node < n) & (channel < count)
        gate_index = node * input_width + gate + channel
        value = tl.load(X + gate_index, valid, 0.)
        tangent_gate = tl.load(T + gate_index, valid, 0.)
        if g_active:
            probability = tl.sigmoid(value)
            dg = probability * (1.0 - probability) * g_scale
            ddg = dg * (1.0 - 2.0 * probability)
            value = probability * g_scale
        else:
            dg = 1.0
            ddg = 0.0
        d_gate = tl.full((block,), 0., tl.float32)
        for component in tl.static_range(max_magnetic):
            xi = node * input_width + start + channel * irrep_dim + component
            vi = node * output_width + out_start + channel * irrep_dim + component
            mask = valid & (component < irrep_dim)
            x = tl.load(X + xi, mask, 0.)
            v = tl.load(V + vi, mask, 0.)
            tangent = tl.load(T + xi, mask, 0.)
            d_gate += v * (tangent * dg + x * tangent_gate * ddg)
            tl.store(DX + xi, v * dg * tangent_gate, mask)
            tl.store(DV + vi, tangent * value + tangent_gate * dg * x, mask)
        tl.store(DX + gate_index, d_gate, valid)


class _GateAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gradient, gate):
        ctx.save_for_backward(x, gradient)
        ctx.gate = gate
        return gate.evaluate(x, gradient)

    @staticmethod
    def backward(ctx, tangent):
        x, gradient = ctx.saved_tensors
        gate = ctx.gate
        dx, dv = torch.empty_like(x), torch.empty_like(gradient)
        count = len(x)
        grid = (triton.cdiv(count * gate.constants[2], 128), len(gate.groups) + 1)
        _mixed[grid](x, gradient, tangent.contiguous(), dx, dv, gate.groups, count, *gate.constants)
        return dx, dv, None


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate):
        x = x.contiguous()
        ctx.save_for_backward(x)
        ctx.gate = gate
        return gate.evaluate(x)

    @staticmethod
    def backward(ctx, gradient):
        x, = ctx.saved_tensors
        gradient = gradient.contiguous()
        if torch.is_grad_enabled():
            return _GateAdjoint.apply(x, gradient, ctx.gate), None
        return ctx.gate.evaluate(x, gradient), None


class TrainingGate(PackedGate):
    def forward(self, features):
        return _Gate.apply(features, self)
