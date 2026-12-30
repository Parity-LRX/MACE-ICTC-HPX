# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Compose adjacent live MH-1 linears before applying them to node rows.

Write the first scalar state as H = Y P + E S. Its three consumers are
the next convolution input, a linear readout, and the skip projected into
the final readout. For C = [U, R, S' L], the same outputs are obtained as
Y (P C) + E (S C). The final preactivation is Z (P' L) + H (S' L).
Only matrix products and additions are reassociated. All head channels,
the original nonlinearity, head mask and final readout remain intact.
"""
import torch

from ...models.foundation_linear import linear_plan


def _has_hooks(module):
    return (module._forward_hooks or module._forward_pre_hooks or module._backward_hooks
            or module._backward_pre_hooks)


def _matches(module, sources, targets):
    if (type(module).__module__ != "e3nn.o3._linear" or type(module).__name__ != "Linear"
            or module.weight.dtype != torch.float32 or not module.weight.is_cuda
            or _has_hooks(module)):
        return False
    inputs, outputs = linear_plan(module)
    if (len(outputs) != len(targets)
            or tuple(row[:2] for row in inputs) != sources):
        return False
    for i, ((width, magnetic, paths), expected) in enumerate(zip(outputs, targets, strict=True)):
        if expected != (width, magnetic):
            return False
        if i >= len(inputs):
            if paths:
                return False
        elif (inputs[i][1] != magnetic or len(paths) != 1 or paths[0][:2] != (i, i)
              or paths[0][3] != (inputs[i][0], width)):
            return False
    return True


def supported(native, prepared, config):
    """Reject unfamiliar contractions, skip paths or readout architectures."""
    if (config.training_execution != "auto" or config.training_message_linear_layout != "native"
            or len(native.interactions) != 2 or len(native.products) != 2
            or len(native.readouts) != 2 or not all(p.use_sc for p in native.products)
            or torch.is_autocast_enabled("cuda")):
        return False
    try:
        from mace.modules.blocks import LinearReadoutBlock, NonLinearReadoutBlock, mask_head
        first_layer, second_layer = native.interactions
        r0, r1 = native.readouts
        if (not callable(mask_head) or type(r0) is not LinearReadoutBlock
                or type(r1) is not NonLinearReadoutBlock
                or _has_hooks(r0) or _has_hooks(r1)
                or len(prepared.layers) != 2 or any(layer.degree is None for layer in prepared.layers)):
            return False
        scalar = ((512, 1),)
        both = (*scalar, (512, 3))
        heads = len(native.heads)
        hidden, = linear_plan(r1.linear_1)[1]
        width = hidden[0]
        return (heads > 0 and r1.num_heads == heads and width > 0 and width % heads == 0
                and _matches(first_layer.skip_tp, scalar, both)
                and _matches(second_layer.skip_tp, both, scalar)
                and _matches(second_layer.linear_up, both, ((128, 1), (128, 3)))
                and _matches(native.products[0].linear, both, both)
                and _matches(native.products[1].linear, scalar, scalar)
                and _matches(r0.linear, both, ((heads, 1),))
                and _matches(r1.linear_1, scalar, ((width, 1),)))
    except (AttributeError, ImportError, TypeError, ValueError):
        return False


def _matrix(layer, degree=0):
    path = linear_plan(layer)[1][degree][2][0]
    return layer.weight[path[2]].view(path[3]) * path[4]


def first(native, product, embedded):
    """Return the next projected features, first readout and final skip."""
    y, v = product.split((512, 1536), dim=1)
    layer, second_layer = native.interactions
    r0, r1 = native.readouts
    p0 = native.products[0]
    readout = _matrix(r1.linear_1)
    consumers = (_matrix(second_layer.linear_up), _matrix(r0.linear),
                 _matrix(second_layer.skip_tp) @ readout)
    combined = torch.cat(consumers, 1)
    scalar = y @ (_matrix(p0.linear) @ combined) + embedded @ (_matrix(layer.skip_tp) @ combined)
    up, energy, bias = scalar.split(tuple(x.size(1) for x in consumers), 1)
    # The first skip has no vector instruction. Only linear_up consumes
    # the product vector, so its two matrices can also be composed.
    matrix = _matrix(p0.linear, 1) @ _matrix(second_layer.linear_up, 1)
    vector = v.reshape(-1, 512, 3).transpose(1, 2) @ matrix
    projected = torch.cat((up, vector.transpose(1, 2).reshape(len(y), 384)), 1)
    return projected, energy, bias, readout


def second(native, product, heads, bias, readout):
    from mace.modules.blocks import mask_head
    layer = native.readouts[1]
    projected = product @ (_matrix(native.products[1].linear) @ readout)
    y = layer.non_linearity(projected + bias)
    if layer.num_heads > 1:
        y = mask_head(y, heads, layer.num_heads)
    return layer.linear_2(y)
