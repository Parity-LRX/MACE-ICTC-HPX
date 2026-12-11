# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""FP64 scalar bridge-U contraction for a frozen periodic inference plan."""

import torch
import torch.nn.functional as F


def prepare_scalar(product):
    owner = product.symmetric_contractions
    contraction, = owner.symmetric_contractions.contractions
    orders = range(contraction.correlation, 0, -1)
    parameters = tuple(weight.detach() for weight in (contraction.weights_max, *contraction.weights))
    basis = tuple(contraction.U_tensors(order).detach().to(device=parameters[0].device, dtype=torch.float64)
                  for order in orders)
    bank = {}
    channels = product.channels
    instruction, = product.linear.instructions
    if instruction.i_in != 0 or instruction.i_out != 0 or instruction.path_shape != (channels, channels):
        raise ValueError("Expected one scalar product channel map")
    linear_weight = product.linear.weight.detach().double().reshape(channels, channels).T * instruction.path_weight

    def evaluate(message, skip, rows):
        from ..pure_cartesian_ictd_fix import _so3_flat_to_mace_features

        values = _so3_flat_to_mace_features(message, channels, product.lmax).double()
        output = values.new_zeros(values.size(0), channels)
        stream = torch.cuda.current_stream(values.device)
        for element, indices in rows:
            key = element, stream
            coefficients = bank.get(key)
            if coefficients is None:
                coefficients = tuple(torch.einsum("...p,pc->c...", u, weight[element].double())
                                     for u, weight in zip(basis, parameters, strict=True))
                bank[key] = coefficients
            first, *lower = coefficients
            for page in indices.split(256):
                features = values.index_select(0, page)
                value = torch.einsum("c...i,bci->bc...", first, features)
                for term in lower:
                    value = torch.einsum("bc...i,bci->bc...", value + term, features)
                output.index_copy_(0, page, F.linear(value, linear_weight))
        return output if skip is None else output + skip.double()

    return evaluate
