"""Same-evaluation OMat checkpoints retain the original geometry transpose."""
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")

from mace_ictc.hp.periodic_graph import PeriodicGraph
from mace_ictc.interfaces import omat_moments
from mace_ictc.interfaces.omat_table import TablePlan
from mace_ictc.models.fp32_policy import strict_fp32

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _fixture(*, active=5, prefix=False, indexed=True):
    strict_fp32()
    torch.manual_seed(1208)
    device = "cuda"
    source = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 5, 6], device=device)
    receiver = torch.tensor([1, 4, 2, 5, 3, 6, 4, 0, 5, 6, 0], device=device)
    graph = PeriodicGraph._from_single_cell_half_bonds(
        torch.tensor([3, 8, 3, 8, 3, 8, 3], device=device), source, receiver,
        torch.zeros(source.numel(), 3, dtype=torch.int32, device=device))
    specs = tuple((degree, degree, torch.randn(2*degree+1, 2*degree+1, device=device))
                  for degree in range(3))
    weights = tuple(torch.randn(3, len(graph._species)*64, device=device)*.03 for _ in specs)
    bank = SimpleNamespace(first=torch.randn(4, 4, 64, device=device)*.05, degree=3)
    plan = TablePlan.__new__(TablePlan)
    plan.graph, plan.bank = graph, bank
    plan.first_specs, plan.weights, plan.odd = specs, weights, 0b1110
    plan.moment_page, plan.indexed_moment_edges = 3, indexed
    plan.layer_atoms = (active, 3) if prefix else None
    coordinate = torch.linspace(-.9, .9, source.numel(), device=device)
    interval = (torch.arange(source.numel(), device=device) % 4).int()
    interval[::5] = -1
    harmonics = torch.randn(source.numel(), 9, device=device)
    return plan, coordinate, interval, harmonics


class _Checkpoint:
    def __init__(self, owned):
        self.owned_nodes = owned
        self.phase = "projection"
        self.values = None
        self.writes = 0

    def capacity_first_message(self, values=None):
        if values is not None:
            assert not values.requires_grad
            if self.phase == "projection":
                self.values = values.clone()
                self.writes += 1
        elif self.values is not None and self.phase in ("last", "first_vjp"):
            # Match the real page callback: each autograd context gets an
            # independent owner gather, never a view into the rank checkpoint.
            return self.values.clone()
        return None


def _evaluate(plan, coordinate, interval, harmonics, exchange, cotangent):
    x = coordinate.detach().requires_grad_()
    y = harmonics.detach().requires_grad_()
    value, active = plan._first_message(y, x, interval, exchange)
    dx, dy = torch.autograd.grad(value, (x, y), cotangent)
    return value.detach(), dx, dy, active


@pytest.mark.parametrize("active,prefix,indexed", [
    (5, False, True), (5, False, False), (5, True, True), (7, False, True), (0, False, True),
])
def test_checkpoint_skips_moments_and_keeps_both_sweeps_transpose(monkeypatch, active, prefix, indexed):
    plan, coordinate, interval, harmonics = _fixture(active=active, prefix=prefix, indexed=indexed)
    exchange = _Checkpoint(active)
    width = sum(projection.size(0)*weight.size(0)
                for (_, _, projection), weight in zip(plan.first_specs, plan.weights))
    gradients = [torch.randn(active, width, device="cuda") for _ in range(2)]
    reference = [_evaluate(plan, coordinate, interval, harmonics,
                           SimpleNamespace(owned_nodes=active), gradient) for gradient in gradients]
    projected = _evaluate(plan, coordinate, interval, harmonics, exchange, gradients[0])
    assert exchange.writes == 1
    original = exchange.values.clone()
    for actual, expected in zip(projected[:3], reference[0][:3], strict=True):
        torch.testing.assert_close(actual, expected, atol=0., rtol=0.)

    class _NoForward:
        def __getitem__(self, grid):
            raise AssertionError("A retained first-message primal must skip the moments kernel")

    def no_projection(*args, **kwargs):
        raise AssertionError("A retained first-message primal must skip the projection GEMMs")

    monkeypatch.setattr(omat_moments, "_moments", _NoForward())
    monkeypatch.setattr(omat_moments, "_project_moments", no_projection)
    for phase, gradient, expected in zip(("last", "first_vjp"), gradients, reference, strict=True):
        exchange.phase = phase
        actual = _evaluate(plan, coordinate, interval, harmonics, exchange, gradient)
        assert actual[3] == active
        for left, right in zip(actual[:3], expected[:3], strict=True):
            torch.testing.assert_close(left, right, atol=0., rtol=0.)
    torch.testing.assert_close(exchange.values, original, atol=0., rtol=0.)
    assert exchange.writes == 1


@pytest.mark.parametrize("invalid", ["rows", "width", "precision", "grad", "strided", "device"])
def test_first_message_rejects_incompatible_checkpoints(invalid):
    plan, coordinate, interval, harmonics = _fixture()
    cached = torch.empty(5, 27, device="cuda")
    if invalid == "rows":
        cached = cached[:4]
    elif invalid == "width":
        cached = cached[:, :26].contiguous()
    elif invalid == "precision":
        cached = cached.double()
    elif invalid == "grad":
        cached.requires_grad_()
    elif invalid == "strided":
        cached = torch.empty(5, 54, device="cuda")[:, ::2]
    elif invalid == "device":
        cached = cached.cpu()
    with pytest.raises(ValueError, match="first-message checkpoint"):
        omat_moments.first_message(plan.graph, harmonics, plan.first_specs, plan.odd, plan.weights,
            coordinate, interval, plan.bank, plan.moment_page, owned_nodes=5, cached=cached)


def test_new_evaluation_replaces_the_primal_instead_of_reusing_previous_geometry():
    plan, coordinate, interval, harmonics = _fixture()
    exchange = _Checkpoint(5)
    initial, _ = plan._first_message(harmonics, coordinate, interval, exchange)
    # A new projection sweep is the only writer. The last sweep can then use
    # the new geometry's checkpoint without retaining the previous tape.
    changed, _ = plan._first_message(harmonics*1.1, coordinate*.8, interval, exchange)
    assert exchange.writes == 2
    assert not torch.equal(initial, changed)
    exchange.phase = "last"
    replayed, _ = plan._first_message(harmonics*1.1, coordinate*.8, interval, exchange)
    torch.testing.assert_close(replayed, changed, atol=0., rtol=0.)


def test_checkpoint_rebuilds_the_transpose_from_current_geometry():
    plan, coordinate, interval, harmonics = _fixture()
    # An even radial polynomial gives the same primal at opposite coordinates
    # while its radial transpose changes sign. Equal cached values must not
    # accidentally reuse the context of the original projection sweep.
    plan.bank.first[:, 1::2].zero_()
    exchange = _Checkpoint(5)
    gradient = torch.randn(5, 27, device="cuda")
    positive = _evaluate(plan, coordinate, interval, harmonics, exchange, gradient)
    expected = _evaluate(plan, -coordinate, interval, harmonics,
                         SimpleNamespace(owned_nodes=5), gradient)
    torch.testing.assert_close(positive[0], expected[0], atol=0., rtol=0.)
    assert bool(positive[1].abs().max() > 0.)
    torch.testing.assert_close(positive[1], -expected[1], atol=0., rtol=0.)
    exchange.phase = "first_vjp"
    actual = _evaluate(plan, -coordinate, interval, harmonics, exchange, gradient)
    for left, right in zip(actual[:3], expected[:3], strict=True):
        torch.testing.assert_close(left, right, atol=0., rtol=0.)
