# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Frozen pair-dependent radial tables with exact Agnesi pair sharing."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import torch
from torch.nn import functional as F

from ..._defaults import DEFAULT_RADIAL_LOWER_A
from ..radial_basis import mace_radial_embedding


@dataclass(frozen=True)
class RadialPolynomial:
    first: torch.Tensor
    second: torch.Tensor
    density: torch.Tensor | None
    pair_ids: torch.Tensor
    lower: float
    cutoff: float
    scale: float
    intervals: int
    degree: int
    error: dict
    layout: dict | None = None


def symmetric_mean_layout(values):
    """Map pairs to exactly equal means; never round or bucket nearby values.

    Agnesi's only species-dependent input is the mean covalent radius. Two
    pairs with the same mean in the fitting dtype therefore have identical
    radial values and derivatives for all distances. ZBL and node features
    keep their original species indices and are not part of this mapping.
    """
    if values.ndim != 1 or not values.numel() or not values.is_floating_point():
        raise ValueError("Expected a nonempty floating vector of covalent radii")
    if not bool((torch.isfinite(values) & (values > 0)).all()):
        raise ValueError("Covalent radii must be finite and positive")
    count = values.numel()
    means = 0.5 * (values[:, None] + values[None, :])
    signatures, inverse = torch.unique(means.flatten(), sorted=True, return_inverse=True)
    first = torch.full((signatures.numel(),), count * count, dtype=torch.long, device=values.device)
    first.scatter_reduce_(0, inverse, torch.arange(count * count, device=values.device),
                          reduce="amin", include_self=True)
    representatives = torch.stack((first // count, first % count), dim=1)
    return inverse.reshape(count, count).int(), representatives


def plan_pair_storage(radii, widths, *, intervals=256, degree=7, cache_bytes=512 << 20,
                      device_memory_bytes=None):
    """Select a table or exact-network route before allocating coefficients.

    ``widths`` are the output widths stored by the fitter. The budget bounds
    fixed coefficient storage, not transient or total process memory. A
    caller supplying device memory reserves at most one eighth for the bank.
    No coordinates, atom-count threshold, timings or reference errors enter
    this preparation decision. The caller implements the selected route.
    """
    if isinstance(cache_bytes, bool) or not isinstance(cache_bytes, Integral) or cache_bytes < 0:
        raise ValueError("cache_bytes must be a nonnegative integer")
    if isinstance(intervals, bool) or not isinstance(intervals, Integral) or intervals < 4 or degree not in (3, 5, 7):
        raise ValueError("Expected at least four intervals and cubic, quintic or septic fits")
    widths = tuple(widths)
    if (not widths or any(isinstance(w, bool) or not isinstance(w, Integral) or w < 0 for w in widths)
            or not sum(widths)):
        raise ValueError("Stored widths must be nonnegative integers with a positive sum")
    widths = tuple(int(w) for w in widths)
    cache_bytes, intervals = int(cache_bytes), int(intervals)
    budget = cache_bytes
    if device_memory_bytes is not None:
        if (isinstance(device_memory_bytes, bool) or not isinstance(device_memory_bytes, Integral)
                or device_memory_bytes <= 0):
            raise ValueError("device_memory_bytes must be a positive integer")
        budget = min(budget, int(device_memory_bytes) // 8)
    _, representatives = symmetric_mean_layout(radii.double())
    count = representatives.size(0)
    size = count * intervals * (degree + 1) * sum(widths) * 4
    return dict(requested="auto", selected="table" if size <= budget else "live",
                requested_cache_bytes=cache_bytes, effective_cache_bytes=budget,
                exact_table_count=count, estimated_coefficient_bytes=size, widths=list(widths))


def interpolation(degree, *, device):
    """Return interpolation nodes and the inverse endpoint-constrained system."""
    inside = np.cos(np.pi * (np.arange(degree - 3) + .5) / max(1, degree - 3))
    nodes = np.concatenate(([-1., 1.], inside))
    powers = np.arange(1, degree + 1)
    endpoint_slopes = np.concatenate((np.zeros((2, 1)), powers[None, :] *
                                     np.array([[-1.], [1.]]) ** (powers[None, :] - 1)), axis=1)
    equations = np.vstack((np.polynomial.polynomial.polyvander(nodes, degree), endpoint_slopes))
    return torch.as_tensor(nodes, device=device), torch.as_tensor(np.linalg.inv(equations), device=device)


def fit(model, elements, *, lower=DEFAULT_RADIAL_LOWER_A, degree=5, intervals=48, include_density=False,
        share_pairs=True, second_hidden=False):
    """Fit frozen radial functions in FP64 and retain FP32 coefficients.

    Exact Agnesi-equivalent pairs share one table by default. Tables are
    filled in their final storage, avoiding a second full bank during stack.
    ``share_pairs=False`` keeps separate symmetric pair tables for controls.
    """
    if model.training or any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("Polynomial deployment requires a frozen model")
    if elements.ndim != 1 or not elements.numel() or elements.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected a nonempty integer vector of active species indices")
    elements = elements.long()
    if degree not in (3, 5, 7) or intervals < 4:
        raise ValueError("Expected cubic, quintic or septic fits with at least four intervals")
    core = model.core
    if len(core.interactions) != 2:
        raise ValueError("Pair radial deployment expects two interaction layers")
    cutoff = float(core.max_radius)
    if not 0.0 < lower < cutoff:
        raise ValueError("The fit requires a positive lower distance below the model cutoff")
    if core.function_type != "bessel" or core.polynomial_cutoff_p is None:
        raise ValueError("Polynomial deployment expects the Bessel polynomial cutoff")
    scale = intervals / (cutoff - lower)
    device = elements.device
    auxiliary = hasattr(model, "radial_embedding")
    transform = None
    if auxiliary:
        import copy

        radial_module = copy.deepcopy(model.radial_embedding).double()
        transform = getattr(radial_module, "distance_transform", None)
        if transform is not None and not isinstance(transform, str) and type(transform).__name__ != "AgnesiTransform":
            raise ValueError("The selected distance transform has no symmetric pair rule")
    else:
        radial_module = None
    hidden_modules = []
    for layer in core.interactions:
        if len(layer.fc) != 7 or any(layer.fc[i].bias is not None for i in (0, 2, 4, 6)):
            raise ValueError("Polynomial deployment expects three unbiased normalized-SiLU layers")
        hidden_modules.append(tuple((layer.fc[i].weight.detach().double(), layer.fc[i+1]._scale)
                                    for i in (0, 2, 4)))
    final = core.interactions[-1]
    gate_weight = final.fc[-1].weight.detach().double() * final.tp.weight.detach().reshape(-1, 1).double()

    if include_density and not auxiliary:
        raise ValueError("Density tables require an auxiliary OMAT radial model")
    density_modules = tuple(copy.deepcopy(fn).double() for fn in model.density_functions) if include_density else ()

    def radial_values(radii, pair):
        if radial_module is not None:
            attributes = F.one_hot(torch.stack(pair), num_classes=model.atomic_numbers.numel()).double()
            edge_index = torch.stack((torch.zeros_like(radii, dtype=torch.long),
                                      torch.ones_like(radii, dtype=torch.long)))
            radial, after = radial_module(radii[:, None], attributes, edge_index, model.atomic_numbers)
            if after is not None:
                raise ValueError("Polynomial deployment expects cutoff inside the radial input")
        else:
            radial = mace_radial_embedding(radii, r_max=cutoff, number_of_basis=core.number_of_basis,
                                          function_type=core.function_type,
                                          polynomial_cutoff_p=core.polynomial_cutoff_p,
                                          sqrt_num_basis_norm=core.radial_sqrt_num_basis)
        first, second = (hidden(radial, weights) for weights in hidden_modules)
        values = first, second if second_hidden else F.linear(second, gate_weight)
        if density_modules:
            values += (torch.cat([torch.tanh(fn(radial).square()) for fn in density_modules], dim=1),)
        return values

    # Neighboring intervals share the function value and slope at their
    # endpoints. The remaining conditions use interior Chebyshev nodes.
    local, inverse = interpolation(degree, device=device)
    interval = torch.arange(intervals, device=device, dtype=torch.float64)
    radius_grid = lower + (interval[:, None] + (local + 1.) / 2.) / scale
    radii = radius_grid.flatten()
    endpoints = radius_grid[:, :2].flatten().contiguous()
    check_local = torch.linspace(-.96, .96, 13, dtype=torch.float64, device=device)
    check = (lower + (interval[:, None] + (check_local + 1.) / 2.) / scale).flatten()
    powers = torch.stack([check_local**k for k in range(degree+1)], dim=-1)
    slopes = torch.stack([torch.zeros_like(check_local)] + [2*scale*k*check_local**(k-1)
                                                          for k in range(1, degree+1)], dim=-1)
    names = ("first", "second", "density") if include_density else ("first", "second")
    tables = {}
    errors = {name + suffix: 0. for name in names for suffix in ("_value", "_slope")}
    count = elements.numel()
    pair_lookup = torch.zeros((count, count), dtype=torch.int32, device=device)
    shared = auxiliary and share_pairs and type(transform).__name__ == "AgnesiTransform"
    if shared:
        numbers = model.atomic_numbers.index_select(0, elements.long()).long()
        radii_by_type = transform.covalent_radii.index_select(0, numbers)
        pair_lookup, representatives = symmetric_mean_layout(radii_by_type)
        pairs = representatives.cpu().tolist()
    else:
        pairs = [(0, 0)] if not auxiliary else [(i, j) for i in range(count) for j in range(i, count)]
    with torch.no_grad():
        for table_index, (i, j) in enumerate(pairs):
            if auxiliary and not shared:
                pair_lookup[i, j] = pair_lookup[j, i] = table_index
            pair = elements[i], elements[j]
            values = radial_values(radii, pair)
            _, endpoint_tangent = torch.func.jvp(lambda r: radial_values(r, pair),
                                                  (endpoints,), (torch.ones_like(endpoints),))
            reference, tangent = torch.func.jvp(lambda r: radial_values(r, pair), (check,), (torch.ones_like(check),))
            for index, (name, value, derivative) in enumerate(zip(names, values, endpoint_tangent)):
                samples = torch.cat((value.reshape(intervals, degree-1, -1),
                                     derivative.reshape(intervals, 2, -1) / (2 * scale)), dim=1)
                coef = torch.einsum("ij,bjk->bik", inverse, samples).float().contiguous()
                fitted = torch.einsum("ij,bjk->bik", powers, coef.double()).reshape_as(reference[index])
                derivative = torch.einsum("ij,bjk->bik", slopes, coef.double()).reshape_as(tangent[index])
                errors[name+"_value"] = max(errors[name+"_value"], (fitted-reference[index]).abs().max().item())
                errors[name+"_slope"] = max(errors[name+"_slope"], (derivative-tangent[index]).abs().max().item())
                if name not in tables:
                    tables[name] = coef.new_empty((len(pairs), *coef.shape))
                tables[name][table_index].copy_(coef)
    density = tables["density"] if include_density else None
    layout = dict(active_elements=count, symmetric_pairs=count*(count+1)//2,
                  stored_tables=len(pairs), exact_mean_sharing=bool(shared),
                  coefficient_bytes=sum(t.numel()*t.element_size() for t in tables.values()))
    return RadialPolynomial(tables["first"], tables["second"], density,
                            pair_lookup, lower, cutoff, scale, intervals, degree, errors, layout)


def hidden(value, weights):
    for weight, scale in weights:
        value = F.silu(F.linear(value, weight)) * scale
    return value
