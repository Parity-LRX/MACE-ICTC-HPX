# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Endpoint-constrained interpolation of frozen Bessel radial networks."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from ..radial_basis import mace_radial_embedding


@dataclass(frozen=True)
class Tables:
    lower: float
    cutoff: float
    scale: float
    intervals: int
    degree: int
    first: torch.Tensor
    messages: tuple[torch.Tensor, ...]


@torch.no_grad()
def fit(model, lower, intervals, degree, *, bessel_basis=None):
    sample = next(model.parameters())
    cutoff = float(model.max_radius)
    scale = intervals / (cutoff - lower)
    interior = np.cos(np.pi * (np.arange(degree - 3) + .5) / (degree - 3)) if degree > 3 else np.empty(0)
    nodes = np.concatenate(([-1., 1.], interior))
    powers = np.arange(1, degree + 1)
    slopes = powers[None, :] * np.array([[-1.], [1.]]) ** (powers[None, :] - 1)
    system = np.vstack((np.polynomial.polynomial.polyvander(nodes, degree), np.pad(slopes, ((0, 0), (1, 0)))))
    inverse = torch.as_tensor(np.linalg.inv(system), device=sample.device)
    ranges = torch.arange(intervals, dtype=torch.float64, device=sample.device)
    points = lower + (ranges[:, None] + (torch.as_tensor(nodes, device=sample.device) + 1.) / 2.) / scale
    tables = []
    for index, layer in enumerate(model.interactions):
        network = tuple((layer.fc[i].weight.detach().double(), layer.fc[i+1]._scale) for i in (0, 2, 4))
        gate = None
        if index:
            gate = layer.fc[-1].weight.detach().double() * layer.tp.weight.detach().reshape(-1, 1).double()

        def values(r):
            result = mace_radial_embedding(
                r, r_max=cutoff, number_of_basis=model.number_of_basis, function_type=model.function_type,
                polynomial_cutoff_p=model.polynomial_cutoff_p, sqrt_num_basis_norm=model.radial_sqrt_num_basis,
                bessel_basis=bessel_basis,
            )
            for weight, activation_scale in network:
                result = F.silu(F.linear(result, weight)) * activation_scale
            return result if gate is None else F.linear(result, gate)

        width = network[-1][0].size(0) if gate is None else gate.size(0)
        table = sample.new_empty(intervals, degree + 1, width)
        # Each interval is independent. Bound the FP64 scratch for wide gates
        # while retaining the same interpolation system and final table layout.
        page_intervals = max(1, (2 << 20) // (width * (degree + 1) * inverse.element_size()))
        for point_page, table_page in zip(points.split(page_intervals), table.split(page_intervals), strict=True):
            count = point_page.size(0)
            output = values(point_page.flatten())
            endpoints = point_page[:, :2].flatten()
            _, tangent = torch.func.jvp(values, (endpoints,), (torch.ones_like(endpoints),))
            samples = torch.cat((output.reshape(count, degree - 1, width),
                                 tangent.reshape(count, 2, width) / (2 * scale)), dim=1)
            table_page.copy_(inverse @ samples)
        tables.append(table)
    return Tables(lower, cutoff, scale, intervals, degree, tables[0], tuple(tables[1:]))
