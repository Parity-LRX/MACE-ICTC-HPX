# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Isolated first and mixed derivatives for live degree-major training."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")

from mace_ictc.interfaces.foundation_training import FoundationTrainingConfig
from mace_ictc.interfaces.mh1_training.degree_gate import DegreeGate
from mace_ictc.interfaces.mh1_training.live_message import LiveMessages
from mace_ictc.interfaces.mh1_training.occupied_radial import _local_coordinates
from mace_ictc.models.periodic.polynomial import coordinates


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_execution_selection():
    assert FoundationTrainingConfig().training_execution == "auto"
    FoundationTrainingConfig(training_execution="legacy").validate(2)
    with pytest.raises(ValueError, match="training execution"):
        FoundationTrainingConfig(training_execution="unknown").validate(2)


@cuda
def test_schedule_switch_after_plan_creation():
    selector = SimpleNamespace(degree=object(), convolution=SimpleNamespace(config=FoundationTrainingConfig()))
    x = torch.empty(1, 128, device="cuda", dtype=torch.float32)
    assert LiveMessages.use_degrees(selector, x)
    assert not LiveMessages.use_degrees(selector, x.double())
    for option in ({"training_execution": "legacy"}, {"density_normalization": "native"},
                   {"training_message_linear_layout": "node_component"}):
        selector.convolution.config = FoundationTrainingConfig(**option)
        assert not LiveMessages.use_degrees(selector, x)


@cuda
@pytest.mark.parametrize("vector", [False, True])
@pytest.mark.parametrize("selected", [(0,), (1,), (4,), (5,), None])
def test_degree_gate_partial_tangents(vector, selected):
    torch.manual_seed(27)
    n, c = 5, 512

    def rand(*shape):
        return torch.randn(shape, dtype=torch.float32, device="cuda") * .1

    q = tuple(rand(m, m) + torch.eye(m, device="cuda", dtype=torch.float32) for m in (1, 3, 5, 7))
    scale = (1.6791767923989418, 1.8467055342154763)
    pre = (0.04419417382415922,) * 4
    sample = (rand(n, 4*c), rand(n*3, c), rand(n*5, c), rand(n*7, c),
              rand(n, 1) + 1.1, rand(n, 4*c))
    if vector:
        sample += (rand(n*3, c),)
    tangents = tuple(rand(*x.shape) for x in sample)
    cotangents = tuple(rand(n*m, c) for m in (1, 3, 5, 7))

    def evaluate(fused):
        inputs = tuple(x.detach().requires_grad_(True) for x in sample)
        v = tuple(x.detach().requires_grad_(True) for x in cotangents)
        if fused:
            blocks = DegreeGate.apply((q, scale, pre), *inputs, *((None,) if not vector else ()))
        else:
            scalar = inputs[0] * q[0] / inputs[4] + inputs[5]
            s, *gate = scalar.split(c, 1)
            blocks = [s * s.sigmoid() * scale[0] * pre[0]]
            for l, m in enumerate((3, 5, 7), 1):
                value = (inputs[l].view(n, m, c)[:, :, None, :] * q[l][None, :, :, None]).sum(1)
                value = value / inputs[4][:, :, None]
                if l == 1 and vector:
                    value = value + inputs[6].view(n, 3, c)
                blocks.append((value * (gate[l-1].sigmoid() * scale[1])[:, None, :] * pre[l]).view(-1, c))
        first = torch.autograd.grad(blocks, inputs, v, create_graph=True)
        indices = range(len(inputs)) if selected is None else selected
        dot = sum((first[i] * tangents[i]).sum() for i in indices)
        mixed = torch.autograd.grad(dot, (*inputs, *v), allow_unused=True)
        return (*blocks, *first, *(torch.zeros_like(x) if g is None else g
                                   for x, g in zip((*inputs, *v), mixed)))

    for got, expected in zip(evaluate(True), evaluate(False), strict=True):
        torch.testing.assert_close(got, expected, atol=2e-6, rtol=2e-6)


@cuda
def test_local_coordinates_preserve_segments_and_cutoff():
    grid = SimpleNamespace(lower=.05, cutoff=6., intervals=384, scale=384 / (6. - .05))
    knots = torch.linspace(grid.lower, grid.cutoff, grid.intervals + 1, device="cuda", dtype=torch.float32)
    for current in (knots, torch.nextafter(knots, torch.zeros_like(knots)),
                    torch.nextafter(knots, torch.full_like(knots, 7.))):
        r = current.detach().requires_grad_(True)
        x, span = _local_coordinates(r, grid)
        reference, old_span = coordinates(r, grid)
        assert torch.equal(span, old_span)
        assert torch.equal(x[span < 0], reference[span < 0])
        exact = 2. * ((r.double() - grid.lower) * grid.scale - span.double()) - 1.
        torch.testing.assert_close(x[span >= 0].double(), exact[span >= 0], atol=8e-5, rtol=0.)
        dx = torch.autograd.grad(x.sum(), r)[0]
        assert torch.equal(dx, torch.autograd.grad(reference.sum(), r)[0])


@cuda
def test_permutation_tracks_actual_endpoints_and_restores_heads():
    from mace_ictc.interfaces.mh1_training.occupied_radial import OccupiedRadialGrid

    src = torch.tensor([0, 1, 4, 1, 2, 3, 4, 2], device="cuda")
    dst = torch.tensor([1, 0, 1, 4, 3, 2, 2, 4], device="cuda")
    for labels, old_src, old_dst in (([88, 1, 7, 1, 1], src, dst),
                                    ([2, 2, 15, 13, 12], dst[:4], src[:4])):
        species = torch.tensor(labels, device="cuda")
        grid = object.__new__(OccupiedRadialGrid)
        grid.model = SimpleNamespace(training_config=FoundationTrainingConfig())
        grid._node_inputs = species, old_src, old_dst
        grid._configure_nodes()
        order, inverse, new_src, new_dst = grid.node_order
        assert torch.equal(species[order][inverse], species)
        assert torch.equal(order[new_src], old_src)
        assert torch.equal(order[new_dst], old_dst)
        assert torch.equal(grid.order, new_dst.argsort(stable=True))
        x = torch.randn(len(labels), 3, device="cuda", requires_grad=True)
        summed = torch.zeros_like(x).index_add(0, new_dst, x[order][new_src])[inverse]
        target = torch.zeros_like(x).index_add(0, old_dst, x[old_src])
        torch.testing.assert_close(summed, target)
        torch.testing.assert_close(torch.autograd.grad(summed.square().sum(), x)[0],
                                   torch.autograd.grad(target.square().sum(), x)[0])
        grid.model.training_config = FoundationTrainingConfig(training_execution="legacy")
        grid._configure_nodes()
        assert grid.node_order is None and torch.equal(grid.order, old_dst.argsort(stable=True))


@cuda
def test_joined_degree_layout_selected_mixed_gradient():
    from mace_ictc.interfaces.mh1_training.degree_gate import _JoinDegrees

    torch.manual_seed(612)
    blocks = tuple(torch.randn(7, m, 512, device="cuda", dtype=torch.float32, requires_grad=True)
                   for m in (1, 3, 5, 7))

    def evaluate(values):
        first = torch.autograd.grad(values.sin().sum(), blocks, create_graph=True)
        mixed = torch.autograd.grad(first[1].sum() + first[3].sum(), blocks)
        return values, *first, *mixed

    for got, ref in zip(evaluate(_JoinDegrees.apply(*blocks)), evaluate(torch.cat(blocks, 1)), strict=True):
        torch.testing.assert_close(got, ref, atol=0., rtol=0.)


@cuda
@pytest.mark.parametrize("chunked", [False, True])
def test_legacy_does_not_reuse_a_warm_automatic_bank_adjoint(monkeypatch, chunked):
    """A cached compact plan must respect a later switch to legacy reductions."""
    from mace_ictc.interfaces.foundation_training import LiveProduct
    from mace_ictc.models import factorized_contraction, species_circuit

    count, channels, paths, nodes = 32, 8, 33, 1024
    module = object()
    weights = torch.ones(count, paths, channels, device="cuda", dtype=torch.float32, requires_grad=True)
    original = SimpleNamespace(weights_max=weights, weights=(), correlation=1)
    def contraction(part):
        return SimpleNamespace(symmetric_contractions=SimpleNamespace(contractions=[part]))
    product = SimpleNamespace(sc=contraction(module), original=contraction(original), agnostic=False, calls=0)
    plan = dict(input_size=1, pair=None, sizes=(1,),
                projections=[(module, 1, torch.eye(paths, device="cuda", dtype=torch.float32))],
                final=dict(sizes=(1, 1, paths, 1),
                           entries=tuple((0, 0, k, 0, 1.) for k in range(paths))))
    monkeypatch.setattr(factorized_contraction, "_plan", lambda *_: plan)
    if chunked:
        monkeypatch.setattr(species_circuit, "_BANK_GRAD_WORKSPACE_BYTES", 512*channels*paths*4)
    calls = []
    reduce = species_circuit.reduce_bank

    def record(*args, **kwargs):
        calls.append(kwargs.get("accelerated", True))
        return reduce(*args, **kwargs)

    monkeypatch.setattr(species_circuit, "reduce_bank", record)
    x = torch.ones(nodes, channels, 1, device="cuda", dtype=torch.float32)
    labels = torch.arange(nodes, device="cuda") % count
    for mode in ("auto", "legacy", "auto"):
        calls.clear()
        result = LiveProduct.forward(product, x, None, labels, training_execution=mode)
        gradient, = torch.autograd.grad(result.sum(), weights)
        assert calls == [mode == "auto"] * (2 if chunked else 1)
        assert plan["compact_adjoint_plan"].get("training_execution", "auto") == "auto"
        torch.testing.assert_close(gradient, torch.full_like(weights, nodes//count), atol=0, rtol=0)
