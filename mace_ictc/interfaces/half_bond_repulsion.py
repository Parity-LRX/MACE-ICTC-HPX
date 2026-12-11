# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Original ZBL pointwise formula with FP64 endpoint energy reductions."""

import torch


def half_bond_repulsion(potential, distances, source, receiver, numbers):
    from mace.modules.radial import PolynomialCutoff

    left, right = numbers[source], numbers[receiver]
    powers = numbers.pow(potential.a_exp)
    screening_length = potential.a_prefactor * 0.529 / (powers[source] + powers[receiver])
    radius = distances.flatten()
    ratio = radius / screening_length
    c = potential.c
    screening = (c[0] * torch.exp(-3.2 * ratio) + c[1] * torch.exp(-0.9423 * ratio)
                 + c[2] * torch.exp(-0.4028 * ratio) + c[3] * torch.exp(-0.2016 * ratio))
    cutoff = potential.covalent_radii[left] + potential.covalent_radii[right]
    envelope = PolynomialCutoff.calculate_envelope(radius, cutoff, potential.p)
    values = (0.5 * ((14.3996 * left * right) / radius * screening) * envelope).double()
    atomic = values.new_zeros(numbers.numel())
    return atomic.index_add_(0, receiver, values).index_add_(0, source, values)
