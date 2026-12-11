# SPDX-License-Identifier: MIT
"""FP64 energy reductions for eager native and adapted foundation models."""
from contextlib import contextmanager
import torch


def _energy_output_fp64(module, args, value):
    """Promote each atomic energy term before layer and graph reductions."""
    return value.to(dtype=torch.float64)


def _repulsion_output_fp64(module, args, value):
    """Keep MACE ZBL pointwise arithmetic, promoting before receiver sums."""
    if getattr(module, "original_name", type(module).__name__) != "ZBLBasis":
        return _energy_output_fp64(module, args, value)
    from mace.modules.radial import PolynomialCutoff

    distance, attributes, edge_index, atomic_numbers = args
    numbers = atomic_numbers[attributes.argmax(dim=1)].unsqueeze(-1)
    source, receiver = edge_index
    left, right = numbers[source].to(torch.int64), numbers[receiver].to(torch.int64)
    screening_length = (module.a_prefactor * 0.529 /
                        (left.pow(module.a_exp) + right.pow(module.a_exp)))
    ratio = distance / screening_length
    coefficients = module.c
    screening = (coefficients[0] * torch.exp(-3.2 * ratio) +
                 coefficients[1] * torch.exp(-0.9423 * ratio) +
                 coefficients[2] * torch.exp(-0.4028 * ratio) +
                 coefficients[3] * torch.exp(-0.2016 * ratio))
    edge_energy = (14.3996 * left * right) / distance * screening
    cutoff = module.covalent_radii[left] + module.covalent_radii[right]
    envelope = PolynomialCutoff.calculate_envelope(distance, cutoff, module.p)
    edge_energy = (0.5 * edge_energy * envelope).double()
    atomic = edge_energy.new_zeros(attributes.size(0), 1)
    return atomic.index_add(0, receiver, edge_energy).squeeze(-1)


@contextmanager
def _native_energy_fp64(model):
    # Temporary hooks preserve canonical parameters, state keys and exports.
    handles = []
    try:
        modules = [model.atomic_energies_fn, *model.readouts]
        for module in modules:
            handles.append(module.register_forward_hook(_energy_output_fp64))
        if hasattr(model, "pair_repulsion_fn"):
            handles.append(model.pair_repulsion_fn.register_forward_hook(_repulsion_output_fp64))
        yield
    finally:
        for handle in reversed(handles):
            handle.remove()


def foundation_forward_fp64(model, data, **options):
    """Eager native/legacy foundation forward with FP64 energy reductions.

    Feature and readout GEMMs keep their original dtype. Each atomic energy
    term is promoted before summing interaction layers, applying scale/shift
    and summing atoms. An existing FP32 graph sum is never merely upcast.
    Standard MACE ZBL retains its pointwise formula and promotes directed-edge
    energies before receiver reduction, including force-loss mixed derivatives.
    Other pair modules retain their own internal arithmetic and promote outputs.
    Hooks are scoped to this call and are absent from exported native models.
    """
    native = getattr(model, "native", model)
    with _native_energy_fp64(native):
        result = model(data, **options)
    if result["interaction_energy"].dtype != torch.float64:
        raise RuntimeError("Foundation energy reduction did not execute in FP64")
    return result
