"""Project each bounded node tile and retain compact path messages for VJPs."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from ..ghost_features import node_buffer
from ..layer_prefix import scale_adjoint
from ...models.indexing import wide_offsets


@triton.jit
def _rotate(X, Q, Y, nodes, stride: tl.constexpr, offset: tl.constexpr, width: tl.constexpr,
            magnetic: tl.constexpr, reverse: tl.constexpr, block: tl.constexpr,
            WIDE: tl.constexpr=False):
    program = tl.program_id(0)
    if WIDE:
        program = program.to(tl.int64)
    index = program * block + tl.arange(0, block)
    node = index // width
    channel = index % width
    valid = node < nodes
    for j in tl.static_range(magnetic):
        value = tl.full((block,), 0.0, tl.float32)
        for k in tl.static_range(magnetic):
            if reverse:
                entry = tl.load(X + node * stride + offset + channel * magnetic + k, valid, 0.)
                coupling = tl.load(Q + j * magnetic + k)
            else:
                entry = tl.load(X + (node * magnetic + k) * width + channel, valid, 0.)
                coupling = tl.load(Q + k * magnetic + j)
            value += entry * coupling
        if reverse:
            tl.store(Y + (node * magnetic + j) * width + channel, value, valid)
        else:
            tl.store(Y + node * stride + offset + channel * magnetic + j, value, valid)


class NodeProjection:
    def __init__(self, layer):
        rows = []
        offset = 0
        for degree in range(layer.plan["lmax"] + 1):
            magnetic = 2 * degree + 1
            matrix = getattr(layer.convolution, f"message_matrix_{degree}")
            q = getattr(layer.convolution, f"q_{degree}").contiguous()
            rows.append((magnetic, layer.plan["ooffset"][degree], offset, matrix, q))
            offset += magnetic * matrix.shape[0]
        self.rows = rows
        self.width = offset

    def forward(self, raw, sl):
        nodes = raw.size(0)
        count = sl.stop - sl.start
        result = raw.new_empty((count, self.width))
        for magnetic, path_offset, offset, matrix, q in self.rows:
            width, paths = matrix.shape
            span = magnetic * paths
            start = path_offset * nodes + sl.start * span
            data = raw.view(-1).narrow(0, start, count * span).view(count * magnetic, paths)
            block = torch.mm(data, matrix.T)
            _rotate[(triton.cdiv(count * width, 128),)](
                block, q, result, count, self.width, offset, width, magnetic, False, 128,
                WIDE=wide_offsets(block, result))
        return result

    def adjoint(self, destination, gradient, sl):
        nodes = destination.size(0)
        count = sl.stop - sl.start
        for magnetic, path_offset, offset, matrix, q in self.rows:
            width, paths = matrix.shape
            block = gradient.new_empty((count * magnetic, width))
            _rotate[(triton.cdiv(count * width, 128),)](
                gradient, q, block, count, self.width, offset, width, magnetic, True, 128,
                WIDE=wide_offsets(gradient, block))
            span = magnetic * paths
            start = path_offset * nodes + sl.start * span
            output = destination.view(-1).narrow(0, start, count * span).view(count * magnetic, paths)
            torch.mm(block, matrix, out=output)


def _write_gradients(destinations, local_gradients, stage, sl):
    values = iter(local_gradients)
    for index, dest in enumerate(destinations):
        if dest is None:
            continue
        gradient = next(values)
        if index == 0:
            if gradient is None:
                raise RuntimeError("A message is required by every MH-1 node update")
            stage.path_projection.adjoint(dest, gradient.contiguous(), sl)
        elif gradient is None:
            dest[sl].zero_()
        else:
            dest[sl].copy_(gradient)


def _local_inputs(inputs, stage, sl, needed):
    message = stage.path_projection.forward(inputs[0], sl)
    tile = [message, *(x[sl].detach() for x in inputs[1:])]
    return [x.detach().requires_grad_(flag) for x, flag in zip(tile, needed, strict=True)]


class ProjectedNodeUpdate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, paths, density, previous, projected, stage):
        ctx.set_materialize_grads(False)
        ctx.stage = stage
        inputs = paths, density, previous, projected
        ctx.save_for_backward(*inputs)
        features = None
        energies = node_buffer(paths, (paths.size(0),), stage, dtype=torch.float64)
        evaluator = getattr(stage, "frozen_vjp", stage).evaluate
        for sl in stage.slices():
            message = stage.path_projection.forward(paths, sl)
            feature, energy = evaluator(message, density[sl], previous[sl], projected[sl], sl)
            if features is None:
                features = node_buffer(feature, (len(paths), feature.size(1)), stage)
            features[sl].copy_(feature)
            energies[sl].copy_(energy)
        return features, energies

    @staticmethod
    def backward(ctx, feature_gradient, energy_gradient):
        inputs = ctx.saved_tensors
        stage = ctx.stage
        needed = ctx.needs_input_grad[:4]
        destinations = [node_buffer(x, x.shape, stage) if flag else None for x, flag in zip(inputs, needed, strict=True)]
        for sl in stage.slices():
            if hasattr(stage, "frozen_vjp"):
                if torch.is_grad_enabled():
                    raise RuntimeError("Frozen node fusion supports inference first derivatives")
                message = stage.path_projection.forward(inputs[0], sl)
                _, result = stage.frozen_vjp.vjp(message, *(x[sl] for x in inputs[1:]), sl, needed,
                    None if feature_gradient is None else feature_gradient[sl],
                    None if energy_gradient is None else energy_gradient[sl])
                _write_gradients(destinations, (g for g, flag in zip(result, needed) if flag), stage, sl)
                del message, result
                continue
            local = _local_inputs(inputs, stage, sl, needed)
            with torch.enable_grad():
                outputs = stage.evaluate(*local, sl)
                active = [(value, gradient[sl]) for value, gradient in zip(outputs, (feature_gradient, energy_gradient), strict=True)
                          if gradient is not None]
                gradients = torch.autograd.grad(tuple(value for value, _ in active),
                    [x for x, flag in zip(local, needed, strict=True) if flag],
                    tuple(gradient for _, gradient in active), allow_unused=True)
            _write_gradients(destinations, gradients, stage, sl)
            del local, outputs, active, gradients
        return *destinations, None


class ProjectedLastEnergy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, paths, density, previous, projected, stage):
        inputs = paths, density, previous, projected
        needed = ctx.needs_input_grad[:4]
        destinations = [node_buffer(x, x.shape, stage) if flag else None for x, flag in zip(inputs, needed, strict=True)]
        energies = node_buffer(paths, (paths.size(0),), stage, dtype=torch.float64)
        for sl in stage.slices():
            if hasattr(stage, "frozen_vjp"):
                message = stage.path_projection.forward(paths, sl)
                energy, result = stage.frozen_vjp.vjp(message, *(x[sl] for x in inputs[1:]), sl, needed, last=True)
                energies[sl].copy_(energy)
                _write_gradients(destinations, (g for g, flag in zip(result, needed) if flag), stage, sl)
                del message, energy, result
                continue
            local = _local_inputs(inputs, stage, sl, needed)
            with torch.enable_grad():
                feature, energy = stage.evaluate(*local, sl)
                gradients = torch.autograd.grad(energy.sum(),
                    [x for x, flag in zip(local, needed, strict=True) if flag], allow_unused=True)
            energies[sl].copy_(energy)
            _write_gradients(destinations, gradients, stage, sl)
            del local, feature, energy, gradients
        ctx.save_for_backward(*destinations)
        ctx.projection = stage.path_projection
        return energies

    @staticmethod
    def backward(ctx, grad):
        paths, *remaining = ctx.saved_tensors
        if paths is not None:
            # Multiply each feature row by its node's upstream energy scale.
            # Paths are stored by degree, then by node.
            scaled = torch.empty_like(paths)
            nodes = len(grad)
            for magnetic, path_offset, _, matrix, _ in ctx.projection.rows:
                size = magnetic * matrix.size(1)
                start = nodes * path_offset
                source = paths.view(-1).narrow(0, start, size * nodes).view(nodes, size)
                target = scaled.view(-1).narrow(0, start, size * nodes).view(nodes, size)
                torch.mul(source, grad[:, None].to(source), out=target)
        else:
            scaled = None
        return scaled, *(scale_adjoint(value, grad) for value in remaining), None
