# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Live element banks must retain feature and parameter mixed derivatives."""

import math

import pytest
import torch
import torch.nn.functional as F


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _native(block, weight, rows, bias):
    angular = block.transpose(-2, -1)
    output = angular.new_empty(*angular.shape[:-1], weight.shape[1])
    for species, indices in rows:
        if indices.numel():
            output.index_copy_(0, indices, F.linear(angular.index_select(0, indices),
                weight[species], None if bias is None else bias[species]))
    return output.transpose(-2, -1)


def _derivatives(function, samples, rows, cotangent, directions, biased):
    x, w, b = (value.detach().clone().requires_grad_() for value in samples)
    incoming = cotangent.detach().clone().requires_grad_()
    parameters = (x, w, b) if biased else (x, w)
    result = function(x, w, rows, b if biased else None)
    first = torch.autograd.grad(result, parameters, incoming, create_graph=True)
    mixed = sum((value*direction).sum() for value, direction in zip(first, directions))
    second = torch.autograd.grad(mixed, (*parameters, incoming), allow_unused=True)
    return (result.detach(), *(value.detach() for value in first),
            *(torch.zeros_like(source) if value is None else value.detach()
              for source, value in zip((*parameters, incoming), second)))


@pytest.mark.parametrize("atoms,species,cin,cout,angular,skew,biased", [
    (24576, 3, 64, 64, 1, False, True),
    (9017, 3, 65, 67, 7, False, True),
    (9017, 8, 128, 64, 3, False, False),
    (9017, 32, 32, 65, 5, False, True),
    (9017, 89, 65, 32, 7, False, True),
    (9017, 3, 219, 64, 1, False, False),
    (9017, 8, 64, 64, 3, True, True),
    (9017, 1, 65, 64, 3, False, True),
])
def test_packed_live_banks_mixed_gradients(atoms, species, cin, cout, angular, skew, biased):
    from mace_ictc.models.fp32_policy import strict_fp32
    from mace_ictc.models.packed_species import PackedSpeciesRows, packed_species_linear

    strict_fp32()
    torch.manual_seed(20261227)
    labels = torch.arange(atoms, device="cuda") % species
    if skew:
        labels[:atoms*9//10] = 0
    rows = PackedSpeciesRows(tuple((z, torch.where(labels == z)[0]) for z in range(89)), atoms)
    samples = (torch.randn(atoms, cin, angular, device="cuda") / math.sqrt(cin),
               torch.randn(89, cout, cin, device="cuda") / math.sqrt(cin),
               torch.randn(89, cout, device="cuda")*.03)
    cotangent = torch.randn(atoms, cout, angular, device="cuda")*.01
    directions = tuple(torch.randn_like(value)*.01 for value in samples)
    expected = _derivatives(_native, samples, rows, cotangent, directions, biased)
    actual = _derivatives(packed_species_linear, samples, rows, cotangent, directions, biased)
    for value, reference in zip(actual, expected, strict=True):
        bound = 32*torch.finfo(torch.float32).eps*reference.abs().amax().clamp_min(1.)
        assert torch.isfinite(value).all()
        assert (value-reference).abs().amax() <= bound


@pytest.mark.parametrize("frozen,accelerated", [(True, True), (False, False)])
def test_frozen_and_legacy_rows_keep_native_path(monkeypatch, frozen, accelerated):
    from mace_ictc.models import packed_species

    atoms = 8193
    labels = torch.arange(atoms, device="cuda") % 3
    rows = packed_species.PackedSpeciesRows(
        tuple((z, torch.where(labels == z)[0]) for z in range(3)), atoms,
        accelerated=accelerated)
    block = torch.randn(atoms, 16, 3, device="cuda", requires_grad=True)
    weight = torch.randn(3, 17, 16, device="cuda", requires_grad=not frozen)

    def fail(*args, **kwargs):
        raise AssertionError("Frozen and legacy calls must preserve native packing/GEMMs")

    monkeypatch.setattr(packed_species._Permute, "apply", fail)
    monkeypatch.setattr(packed_species, "_split_bank", fail)
    result = packed_species.packed_species_linear(block, weight, rows)
    expected = _native(block, weight, rows, None)
    torch.testing.assert_close(result, expected, atol=2e-5, rtol=2e-5)
    assert torch.isfinite(torch.autograd.grad(result.square().sum(), block)[0]).all()


@pytest.mark.parametrize("species,channels,paths,atoms", [(89, 65, 31, 1537),
                                                           (32, 32, 137, 4099)])
def test_empty_species_bank_gradients_and_legacy(species, channels, paths, atoms):
    from mace_ictc.models.species_circuit import reduce_bank

    torch.manual_seed(20261227)
    values = torch.randn(paths, atoms, channels, device="cuda")*.001
    labels = torch.arange(atoms, device="cuda") % 8
    reference = torch.zeros(species, paths, channels, dtype=torch.float64, device="cuda")
    reference.index_add_(0, labels, values.double().transpose(0, 1))
    reference = reference.transpose(1, 2).float()
    for accelerated in (False, True):
        result = reduce_bank(values, labels, species, accelerated=accelerated)
        torch.testing.assert_close(result, reference, atol=1e-7, rtol=3e-6)
        assert torch.equal(result[8:], torch.zeros_like(result[8:]))


@pytest.mark.parametrize("atoms,tile", [(4807, 1024), (6145, 768)])
def test_preordered_bank_tiles_preserve_stable_reduction(atoms, tile):
    from mace_ictc.models.species_circuit import _tile_rows, reduce_bank

    torch.manual_seed(2712)
    labels = torch.randint(0, 89, (atoms,), device="cuda", dtype=torch.int64)
    ordered = _tile_rows(labels, 89, tile)
    assert ordered is not None
    for part, start in enumerate(range(0, atoms, tile)):
        stop = min(atoms, start+tile)
        values = torch.randn(31, stop-start, 65, device="cuda")*.001
        expected = reduce_bank(values, labels[start:stop], 89)
        actual = reduce_bank(values, labels[start:stop], 89, ordered=ordered[part])
        assert torch.equal(actual, expected)
