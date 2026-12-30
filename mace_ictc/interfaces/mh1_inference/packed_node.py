"""Packed frozen node operators for the MH-1 inference experiment."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
import triton
import triton.language as tl
from ...models.indexing import wide_offsets


def _blocks(irreps):
    offset = 0
    rows = {}
    for mul, irrep in irreps.simplify():
        if irrep in rows:
            raise ValueError("Packed linear requires contiguous copies of each irrep")
        rows[irrep] = (offset, mul, irrep.dim)
        offset += mul * irrep.dim
    return rows


class _PackedLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, operation):
        ctx.operation = operation
        return operation.apply_linear(features)

    @staticmethod
    def backward(ctx, gradient):
        return ctx.operation.apply_linear(gradient, transpose=True), None


class PackedLinear(nn.Module):
    def __init__(self, original, sample):
        super().__init__()
        source = _blocks(original.irreps_in)
        target = _blocks(original.irreps_out)
        self.input_width = original.irreps_in.dim
        self.output_width = original.irreps_out.dim
        self.bias = original(sample.new_zeros(1, self.input_width))[0]
        self.biased = bool(self.bias.ne(0).any())
        self.rows = []
        for irrep, (start, channels, magnetic) in source.items():
            if irrep not in target:
                continue
            end, output_channels, _ = target[irrep]
            eye = sample.new_zeros(channels, self.input_width)
            row = torch.arange(channels, device=sample.device)
            eye[row, start + row * magnetic] = 1.0
            weight = original(eye)[:, end:end + output_channels * magnetic:magnetic]
            if self.biased:
                weight = weight - self.bias[end:end + output_channels * magnetic:magnetic]
            self.rows.append((start, end, channels, output_channels, magnetic, weight.contiguous()))
        self.missing_output = [row for irrep, row in target.items() if irrep not in source]
        self.missing_input = [row for irrep, row in source.items() if irrep not in target]
        self.train(False)

    def apply_linear(self, values, *, transpose=False):
        rows = values.size(0)
        out = values.new_empty((rows, self.input_width if transpose else self.output_width))
        absent = self.missing_input if transpose else self.missing_output
        for start, channels, magnetic in absent:
            out.narrow(1, start, channels * magnetic).zero_()
        for source, target, cin, cout, magnetic, weight in self.rows:
            if transpose:
                source, target, cin, cout = target, source, cout, cin
                weight = weight.T
            x = values.narrow(1, source, cin * magnetic)
            y = out.narrow(1, target, cout * magnetic)
            if magnetic == 1:
                torch.mm(x, weight, out=y)
            else:
                packed = x.view(rows, cin, magnetic).transpose(1, 2).reshape(rows * magnetic, cin)
                y.copy_((packed @ weight).view(rows, magnetic, cout).transpose(1, 2).reshape_as(y))
        if self.biased and not transpose:
            out.add_(self.bias)
        return out

    def forward(self, features):
        return _PackedLinearFunction.apply(features, self)


@triton.jit
def _gate_forward(X, Y, META, n, input_width: tl.constexpr, output_width: tl.constexpr,
                  channels: tl.constexpr, s_offset: tl.constexpr, s_count: tl.constexpr,
                  s_scale: tl.constexpr, s_active: tl.constexpr, g_scale: tl.constexpr,
                  g_active: tl.constexpr, max_magnetic: tl.constexpr, block: tl.constexpr,
                  WIDE: tl.constexpr=False):
    program = tl.program_id(0)
    if WIDE:
        program = program.to(tl.int64)
    index = program * block + tl.arange(0, block)
    node = index // channels
    channel = index % channels
    group = tl.program_id(1)
    if group == 0:
        valid = (node < n) & (channel < s_count)
        value = tl.load(X + node * input_width + s_offset + channel, valid, 0.)
        if s_active:
            value = value * tl.sigmoid(value) * s_scale
        tl.store(Y + node * output_width + channel, value, valid)
    else:
        meta = META + (group - 1) * 5
        start = tl.load(meta)
        gate = tl.load(meta + 1)
        out_start = tl.load(meta + 2)
        count = tl.load(meta + 3)
        irrep_dim = tl.load(meta + 4)
        valid = (node < n) & (channel < count)
        g = tl.load(X + node * input_width + gate + channel, valid, 0.)
        if g_active:
            g = tl.sigmoid(g) * g_scale
        for component in tl.static_range(max_magnetic):
            x_index = node * input_width + start + channel * irrep_dim + component
            y_index = node * output_width + out_start + channel * irrep_dim + component
            mask = valid & (component < irrep_dim)
            a = tl.load(X + x_index, mask, 0.)
            tl.store(Y + y_index, a * g, mask)


@triton.jit
def _gate_backward(X, DY, DX, META, n, input_width: tl.constexpr, output_width: tl.constexpr,
                   channels: tl.constexpr, s_offset: tl.constexpr, s_count: tl.constexpr,
                   s_scale: tl.constexpr, s_active: tl.constexpr, g_scale: tl.constexpr,
                   g_active: tl.constexpr, max_magnetic: tl.constexpr, block: tl.constexpr,
                   WIDE: tl.constexpr=False):
    program = tl.program_id(0)
    if WIDE:
        program = program.to(tl.int64)
    index = program * block + tl.arange(0, block)
    node = index // channels
    channel = index % channels
    group = tl.program_id(1)
    if group == 0:
        valid = (node < n) & (channel < s_count)
        s_index = node * input_width + s_offset + channel
        dy = tl.load(DY + node * output_width + channel, valid, 0.)
        if s_active:
            s = tl.load(X + s_index, valid, 0.)
            sig = tl.sigmoid(s)
            dy = dy * (sig + s * sig * (1.0 - sig)) * s_scale
        tl.store(DX + s_index, dy, valid)
    else:
        meta = META + (group - 1) * 5
        start = tl.load(meta)
        gate = tl.load(meta + 1)
        out_start = tl.load(meta + 2)
        count = tl.load(meta + 3)
        irrep_dim = tl.load(meta + 4)
        valid = (node < n) & (channel < count)
        g_index = node * input_width + gate + channel
        gate_value = tl.load(X + g_index, valid, 0.)
        if g_active:
            probability = tl.sigmoid(gate_value)
            gate_value = probability * g_scale
        dg = tl.full((block,), 0., tl.float32)
        for component in tl.static_range(max_magnetic):
            x_index = node * input_width + start + channel * irrep_dim + component
            y_index = node * output_width + out_start + channel * irrep_dim + component
            mask = valid & (component < irrep_dim)
            x = tl.load(X + x_index, mask, 0.)
            dy_part = tl.load(DY + y_index, mask, 0.)
            tl.store(DX + x_index, dy_part * gate_value, mask)
            dg += dy_part * x
        if g_active:
            dg *= probability * (1.0 - probability) * g_scale
        tl.store(DX + g_index, dg, valid)


def _activation(activation, expected):
    scales = set()
    for part in activation.acts:
        if part is None:
            scales.add((1.0, False))
        elif getattr(part, "f", None) in expected:
            scales.add((1.0 if part._is_id else float(part.cst), True))
        else:
            raise ValueError("Unsupported e3nn gate activation")
    if len(scales) != 1:
        raise ValueError("Gate uses distinct activations for different scalar groups")
    return scales.pop()


def _gate_layout(original):
    if hasattr(original, "_gated_info"):
        if original._layout_is_ir_mul:
            raise ValueError("Packed gate requires multiplicity-major angular blocks")
        if (original._act_scalar not in (None, F.silu)
                or original._act_gate not in (None, torch.sigmoid, F.sigmoid)):
            raise ValueError("Unsupported checkpoint gate activation")
        scalar = (original._s_start, original._s_len, original._scalar_cst, original._act_scalar is not None)
        parts = [(offset, original._g_start + gate, count, magnetic)
                 for offset, _, magnetic, count, gate in original._gated_info]
        gate_scale = (original._gate_cst, original._act_gate is not None)
    else:
        scalar_irreps, gate_irreps, gated_irreps = original.sc.irreps_outs
        ordered, permutation, _ = (scalar_irreps + gate_irreps + gated_irreps).sort()
        offsets = [sl.start for sl in ordered.slices()]
        if len(scalar_irreps) != 1 or len(gate_irreps) != 1:
            raise ValueError("Expected one scalar group and one gate group")
        scalar = (offsets[permutation[0]], scalar_irreps.dim, *_activation(original.act_scalars, (F.silu,)))
        gate_begin = offsets[permutation[1]]
        gate_scale = _activation(original.act_gates, (torch.sigmoid, F.sigmoid))
        parts = []
        for k, (mul, irrep) in enumerate(gated_irreps):
            parts.append((offsets[permutation[2+k]], gate_begin, mul, irrep.dim))
            gate_begin += mul
    groups = []
    begin = scalar[1]
    for start, gate, count, magnetic in parts:
        groups.append((start, gate, begin, count, magnetic, *gate_scale))
        begin += count * magnetic
    if begin != original.irreps_out.dim:
        raise ValueError("Gate layout does not match its output irreps")
    return scalar, tuple(groups)


class _PackedGateFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, gate):
        x = features.contiguous()
        ctx.save_for_backward(x)
        ctx.operation = gate
        return gate.evaluate(x)

    @staticmethod
    def backward(ctx, gradient):
        x, = ctx.saved_tensors
        return ctx.operation.evaluate(x, gradient.contiguous()), None


class PackedGate(nn.Module):
    def __init__(self, original, sample):
        super().__init__()
        scalar, groups = _gate_layout(original)
        channels = max([scalar[1], *(part[3] for part in groups)])
        max_magnetic = max((part[4] for part in groups), default=0)
        gate_scale = groups[0][5:] if groups else (1.0, False)
        self.constants = (original.irreps_in.dim, original.irreps_out.dim, channels,
                          *scalar, *gate_scale, max_magnetic, 128)
        self.groups = torch.tensor([part[:5] for part in groups], dtype=torch.int32, device=sample.device)
        self.train(False)
        with torch.enable_grad():
            samples = torch.linspace(-2.0, 2.0, 3 * original.irreps_in.dim,
                                     device=sample.device, dtype=sample.dtype).view(3, -1)
            samples = samples.requires_grad_()
            native = original(samples)
            packed = self(samples)
            cotangent = torch.cos(packed.detach())
            expected, = torch.autograd.grad(native, samples, cotangent)
            actual, = torch.autograd.grad(packed, samples, cotangent)
        torch.testing.assert_close(packed, native, rtol=4e-6, atol=3e-7)
        torch.testing.assert_close(actual, expected, rtol=4e-6, atol=4e-7)

    def evaluate(self, features, gradient=None):
        count = len(features)
        grid = (triton.cdiv(count * self.constants[2], 128), len(self.groups) + 1)
        if gradient is None:
            output = features.new_empty((count, self.constants[1]))
            _gate_forward[grid](features, output, self.groups, count, *self.constants,
                                WIDE=wide_offsets(features, output))
        else:
            output = torch.empty_like(features)
            _gate_backward[grid](features, gradient, output, self.groups, count, *self.constants,
                                 WIDE=wide_offsets(features, gradient, output))
        return output

    def forward(self, features):
        return _PackedGateFunction.apply(features, self)


class _Reshape(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, description):
        ctx.description = description
        out = values.new_empty((len(values), description[0], description[1]))
        scalars = description[0]
        for offset, angular, count in description[2]:
            out[:, :, angular:angular+count].copy_(values[:, offset:offset+scalars*count].view(len(values), scalars, count))
        return out

    @staticmethod
    def backward(ctx, gradient):
        channels, width, groups = ctx.description
        result = gradient.new_empty((len(gradient), channels * width))
        for offset, angular, count in groups:
            result[:, offset:offset+channels*count].view(len(gradient), channels, count).copy_(gradient[:, :, angular:angular+count])
        return result, None


class PackedReshape(nn.Module):
    def __init__(self, irreps):
        super().__init__()
        rows = tuple(irreps)
        channels = rows[0][0]
        if any(mul != channels for mul, _ in rows):
            raise ValueError("Packed product requires uniform node channels")
        angular = 0
        groups = []
        for _, irrep in rows:
            groups.append((angular * channels, angular, irrep.dim))
            angular += irrep.dim
        self.description = (channels, angular, tuple(groups))

    def forward(self, x):
        return _Reshape.apply(x, self.description)


def pack_stages(plan):
    for stage, layer in zip(plan.node_stages, plan.layers, strict=True):
        sample = layer.gate
        part = stage.interaction
        if not isinstance(part.reshape, PackedReshape):
            part.reshape = PackedReshape(part.linear_2.irreps_out)
        if not isinstance(part.equivariant_nonlin, PackedGate):
            part.equivariant_nonlin = PackedGate(part.equivariant_nonlin, sample)
        for name in ("linear_up", "linear_res", "linear_2", "skip_tp"):
            if not isinstance(getattr(part, name), PackedLinear):
                setattr(part, name, PackedLinear(getattr(part, name), sample))
        if not isinstance(stage.product.linear, PackedLinear):
            stage.product.linear = PackedLinear(stage.product.linear, sample)
        for name in ("linear", "linear_1", "linear_2"):
            linear = getattr(stage.readout, name, None)
            if linear is not None and not isinstance(linear, PackedLinear):
                setattr(stage.readout, name, PackedLinear(linear, sample))
