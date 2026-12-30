# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Project degree-major messages without staging a cotangent per degree."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ..adjoint_requirements import required_gradients


def _blocks(paths, weights, plan):
    flat, nodes = paths.reshape(-1), paths.size(0)
    for degree, weight in enumerate(weights):
        magnetic = 2 * degree + 1
        start = nodes * plan["ooffset"][degree]
        width = nodes * magnetic * weight.size(1)
        yield flat[start:start + width].view(nodes * magnetic, weight.size(1))


def _components(values, weights, plan=None):
    offset = 0
    for degree, weight in enumerate(weights):
        channels, magnetic = weight.size(0), 2 * degree + 1
        width = channels * magnetic
        selected = values[:, offset:offset + width]
        if plan and plan.get("components"):
            start = offset*values.size(0)
            yield values.reshape(-1)[start:start+width*values.size(0)].view(-1,channels)
        else:
            block = selected.reshape(values.size(0), channels, magnetic)
            yield block.transpose(-2, -1).reshape(values.size(0) * magnetic, channels)
        offset += width


def project(paths, weights, plan):
    if plan.get("components"):
        if torch.is_grad_enabled():
            blocks = tuple(F.linear(block, weight).flatten()
                           for block, weight in zip(_blocks(paths, weights, plan), weights))
            return torch.cat(blocks).reshape(paths.size(0), -1)
        out = paths.new_empty(paths.size(0), sum((2*i+1)*w.size(0) for i,w in enumerate(weights)))
        for x,w,y in zip(_blocks(paths,weights,plan), weights, _components(out,weights,plan)):
            torch.mm(x,w.T,out=y)
        return out
    if plan.get("accelerated_training") and paths.is_cuda and paths.size(0) >= 8192 and not torch.is_grad_enabled():
        blocks = tuple(F.linear(block, weight)
                       for block, weight in zip(_blocks(paths, weights, plan), weights))
        return _join_projected(blocks, weights, paths.size(0))
    outputs = []
    for degree, (block, weight) in enumerate(zip(_blocks(paths, weights, plan), weights)):
        magnetic = 2 * degree + 1
        angular = F.linear(block, weight).view(paths.size(0), magnetic, weight.size(0))
        outputs.append(angular.transpose(-2, -1).reshape(paths.size(0), magnetic * weight.size(0)))
    return torch.cat(outputs, dim=-1)


def transpose(grad, weights, plan):
    result = grad.new_empty(grad.size(0), plan["odim"])
    for component, weight, target in zip(_components(grad, weights, plan), weights, _blocks(result, weights, plan)):
        torch.mm(component, weight, out=target)
    return result


def _weight_grads(paths, grad, weights, plan, needed):
    if not any(needed):
        return (None,) * len(weights)
    return tuple(component.T @ block if need else None for component, block, need in
                 zip(_components(grad, weights, plan), _blocks(paths, weights, plan), needed))


def _tiled_projection(x, y, r, interval, table, src, dst, ptr, arcs, weights, spec, *,
                      grad=None, needed=(), tangents=None):
    plan = spec["plan"]
    nodes, channels = x.size(0), plan["c"]
    scratch = x.new_empty(nodes, plan["odim"] // channels * 32)
    extension = spec["tiled_cotangent_extension"]
    components = tuple(_components(grad, weights)) if grad is not None else (None,) * len(weights)
    result = tuple(x.new_zeros(nodes*(2*l+1), w.size(0)) if grad is None or tangents is not None else None
                   for l, w in enumerate(weights))
    dw = tuple(torch.empty_like(w) if need else None for w, need in zip(weights, needed or (False,) * len(weights)))
    empty = table.new_empty(0)
    for channel in range(0, channels, 32):
        tile = min(32, channels - channel)
        if tangents is None:
            extension.primal(x, y, r, interval, table, src, dst, ptr, arcs, scratch, channel)
        else:
            tx, ty, tr = tangents
            extension.tangent(x, y, tx, ty, r, interval, tr, table, empty, src, dst, ptr, arcs, scratch, channel)
        for degree, (value, component, weight, weight_grad) in enumerate(zip(result, components, weights, dw)):
            paths, magnetic = plan["counts"][degree], 2*degree + 1
            if not paths:
                continue
            start = nodes * plan["ooffset"][degree] // channels * 32
            block = scratch.flatten().narrow(0, start, nodes*magnetic*paths*32).view(nodes*magnetic, paths*32)
            if tile != 32:
                block = block.view(nodes * magnetic, paths, 32)[:, :, :tile].reshape(nodes * magnetic, paths * tile)
            if value is not None:
                weights_tile = weight.reshape(weight.size(0), paths, channels)[:, :, channel:channel+tile]
                value.addmm_(block, weights_tile.reshape(weight.size(0), paths*tile).T)
            if weight_grad is not None:
                update = component.T @ block
                target = weight_grad.view(weight.size(0), paths, channels)[:, :, channel:channel+tile]
                target.copy_(update.view(weight.size(0), paths, tile))
    dv = None if result[0] is None else _join_projected(result, weights, nodes)
    return dv, dw


@triton.jit
def _store_projected(block, output, n, total: tl.constexpr, channels: tl.constexpr,
                     magnetic: tl.constexpr, offset: tl.constexpr, tile: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * tile + tl.arange(0, tile)
    node = index // (channels * magnetic)
    inner = index % (channels * magnetic)
    source = (node * magnetic + inner % magnetic) * channels + inner // magnetic
    value = tl.load(block + source, node < n, 0.)
    tl.store(output + node * total + offset + inner, value, node < n)


def _join_projected(blocks, weights, nodes):
    widths = [(2*l+1) * w.size(0) for l, w in enumerate(weights)]
    width = sum(widths)
    output = blocks[0].new_empty(nodes, width)
    offset = 0
    for degree, (block, weight, size) in enumerate(zip(blocks, weights, widths)):
        if nodes:
            _store_projected[(triton.cdiv(nodes*size, 512),)](
                block, output, nodes, width, weight.size(0), 2*degree+1, offset, 512, num_warps=4)
        offset += size
    return output


class _JoinDegrees(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *blocks):
        ctx.sizes = tuple(x.size(1) for x in blocks)
        return torch.cat(blocks, dim=1)

    @staticmethod
    def backward(ctx, grad):
        return grad.split(ctx.sizes, dim=1)


def linear_up_packed(x, layer, *, accelerated=False):
    """Apply live per-degree matrices directly into the TP's native layout."""
    if accelerated:
        return _linear_up_split(x, layer)
    nodes, offset = x.size(0), 0
    blocks = []
    for degree, adapter in enumerate(layer.adapters.values()):
        channels, magnetic = layer.channels, 2 * degree + 1
        width = channels * magnetic
        features = x[:, offset:offset+width].reshape(nodes, channels, magnetic).transpose(1, 2)
        flat = features.reshape(nodes*magnetic, channels)
        blocks.append(adapter(flat).reshape(nodes, width))
        offset += width
    return torch.cat(blocks, dim=-1)


def _linear_up_split(x, layer):
    nodes = x.size(0)
    blocks = []
    widths = tuple((2*i+1)*layer.channels for i in range(len(layer.adapters)))
    selected = x if x.size(1) == sum(widths) else x[:, :sum(widths)]
    for degree, (adapter, block) in enumerate(zip(layer.adapters.values(), selected.split(widths, dim=1))):
        channels, magnetic = layer.channels, 2 * degree + 1
        width = channels * magnetic
        features = block.reshape(nodes, channels, magnetic).transpose(1, 2)
        flat = features.reshape(nodes*magnetic, channels)
        blocks.append(adapter(flat).reshape(nodes, width))
    return _JoinDegrees.apply(*blocks)


def _tiled_parameters(x, y, r, interval, table, src, dst, grad, original, tx, ty, tr, weights, spec):
    from .live_message import _reorder

    plan = spec["plan"]
    nodes, channels = x.size(0), plan["c"]
    shape = nodes, plan["odim"] // channels * 32
    empty = table.new_empty(0)
    v, w = x.new_empty(shape), x.new_empty(shape) if grad is not None else empty
    dx, dt = torch.zeros_like(x), torch.zeros_like(table)
    extension = spec["tiled_cotangent_extension"]
    components = tuple(_components(original, weights))
    direct = (None,) * len(weights) if grad is None else tuple(_components(grad, weights))
    for channel in range(0, channels, 32):
        tile = min(32, channels - channel)
        for degree, (original_component, direct_component, weight) in enumerate(zip(components, direct, weights)):
            paths = plan["counts"][degree]
            magnetic = 2 * degree + 1
            size = nodes * paths * magnetic * 32
            if not size:
                continue
            select = weight.reshape(weight.size(0), paths, channels)[:, :, channel:channel+tile]
            if tile != 32:
                select = F.pad(select, (0, 32-tile))
            select = select.reshape(weight.size(0), paths * 32)
            offset = plan["ooffset"][degree] // channels * 32
            for component, out in ((original_component, v), (direct_component, w)):
                if component is not None:
                    block = component @ select
                    _reorder[(triton.cdiv(size, 512),)](block, out, nodes, shape[1], offset,
                        paths, 32, magnetic, False, 512, num_warps=4, DEGREE_LOCAL=True)
        extension.parameters(x, y, tx, ty, r, interval, tr, table, empty, src, dst, v, w, dx, dt, 1, channel)
    return dx, dt


class _Transpose(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad, plan, *weights):
        ctx.save_for_backward(grad, *weights)
        ctx.plan = plan
        return transpose(grad, weights, plan)

    @staticmethod
    def backward(ctx, tangent):
        grad, *weights = ctx.saved_tensors
        needed = required_gradients((grad, *weights), (ctx.needs_input_grad[0], *ctx.needs_input_grad[2:]))
        grad_grad = project(tangent, weights, ctx.plan) if needed[0] else None
        return grad_grad, None, *_weight_grads(tangent, grad, weights, ctx.plan, needed[1:])


class ProjectMessage(torch.autograd.Function):
    @staticmethod
    def forward(ctx, paths, plan, *weights):
        ctx.save_for_backward(paths, *weights)
        ctx.plan = plan
        return project(paths, weights, plan)

    @staticmethod
    def backward(ctx, grad):
        paths, *weights = ctx.saved_tensors
        needed = required_gradients((paths, *weights), (ctx.needs_input_grad[0], *ctx.needs_input_grad[2:]))
        dx = None
        if (ctx.plan.get("accelerated_training") and paths.is_cuda and paths.size(0) >= 8192 and not torch.is_grad_enabled()
                and needed[0] and any(needed[1:])):
            dx = grad.new_empty(grad.size(0), ctx.plan["odim"])
            dw = []
            for values, weight, x, target, need in zip(_components(grad, weights, ctx.plan), weights,
                    _blocks(paths, weights, ctx.plan), _blocks(dx, weights, ctx.plan), needed[1:]):
                torch.mm(values, weight, out=target)
                dw.append(values.T @ x if need else None)
            return dx, None, *dw
        if needed[0]:
            dx = (_Transpose.apply(grad, ctx.plan, *weights) if torch.is_grad_enabled()
                  else transpose(grad, weights, ctx.plan))
        return dx, None, *_weight_grads(paths, grad, weights, ctx.plan, needed[1:])


class ProjectJointMessage(torch.autograd.Function):
    """Save the compact message inputs and replay the paths for weight gradients."""

    @staticmethod
    def forward(ctx, x, y, r, interval, table, unit, src, dst, ptr, arcs, spec, *weights):
        ctx.save_for_backward(x, y, r, interval, table, unit, src, dst, ptr, arcs, *weights)
        ctx.spec = spec
        ctx.joint_state = {}
        return _tiled_projection(x, y, r, interval, table, src, dst, ptr, arcs, weights, spec)[0]

    @staticmethod
    def backward(ctx, grad):
        from . import joint_message, live_message

        x, y, r, interval, table, unit, src, dst, ptr, arcs, *weights = ctx.saved_tensors
        spec = ctx.spec
        plan = spec["plan"]
        needs = required_gradients((y, r, table, *weights),
                                   tuple(ctx.needs_input_grad[i] for i in (1, 2, 4))
                                   + ctx.needs_input_grad[11:])
        message_needs, weight_needs = needs[:3], needs[3:]
        higher = torch.is_grad_enabled()
        state = ctx.joint_state
        tangents = joint_message._take_mixed(state)
        if tangents is not None:
            if higher:
                raise RuntimeError("Periodic message interpolation supports second derivatives")
            tx, ty, tr, original_grad = tangents
            dx, dt = _tiled_parameters(x, y, r, interval, table, src, dst, grad, original_grad,
                                        tx, ty, tr, weights, spec)
            dy = dr = None
        elif higher and not message_needs[2] and any(message_needs[:2]):
            carry = (state, ctx) if grad.requires_grad else None
            dx, dy, dr = joint_message._GeometryAdjoint.apply(
                x, y, r, interval, table, src, dst, grad, ptr, arcs, spec, message_needs[:2], carry,
                *weights)
            dt = None
        else:
            v = _Transpose.apply(grad, plan, *weights) if higher else transpose(grad, weights, plan)
            args = x, y, r, interval, table, src, dst, v, spec, message_needs
            dx, dy, dr, dt = live_message._Adjoint.apply(*args) if higher else live_message._first(*args)
        if any(weight_needs):
            if higher:
                paths = live_message.Message.apply(x, y, r, interval, table, unit, src, dst, ptr, arcs, spec)
                dw = _weight_grads(paths, grad, weights, plan, weight_needs)
            else:
                _, dw = _tiled_projection(x, y, r, interval, table, src, dst, ptr, arcs, weights, spec,
                                          grad=grad, needed=weight_needs)
        else:
            dw = (None,) * len(weights)
        return dx, dy, dr, None, dt, *(None,) * 6, *dw
