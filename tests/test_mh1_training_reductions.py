# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Exercise occupied-cell reindexing and the single-bank mixed pullback."""
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")

from mace_ictc.interfaces.mh1_training.hermite_jets import ProductCoefficients, adjacent_layout
from mace_ictc.models import mh1_joint
from mace_ictc.models.fp32_policy import strict_fp32
from mace_ictc.models.species_circuit import species_circuit

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("mode", ["auto", "legacy"])
def test_agnostic_mixed_tail_repeated_cotangents(mode, monkeypatch):
    strict_fp32()
    torch.manual_seed(1934)
    n = 2049
    x = (0.25 * torch.randn(n, 512, 3, device="cuda", dtype=torch.float32)).requires_grad_()
    # Deliberately non-contiguous, as allowed by the live species circuit.
    a = (0.25 * torch.randn(1, 512, 4, device="cuda", dtype=x.dtype))[..., ::2].requires_grad_()
    labels = torch.zeros(n, device=x.device, dtype=torch.long)
    plan = dict(input_size=3, component_input_grad=True, training_execution=mode,
                pair=dict(sizes=(3, 3, 1, 1), entries=((0, 1, 0, 0, 1.),)),
                final=dict(sizes=(5, 4, 2, 1), entries=((0, 2, 0, 0, 1.), (3, 3, 1, 0, 1.))))
    t1, t2 = torch.randn_like(x), torch.randn_like(x)
    calls = []
    original = mh1_joint.dispatch

    def observed(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(mh1_joint, "dispatch", observed)

    def evaluate(y):
        first, = torch.autograd.grad(y.square().sum(), x, create_graph=True, retain_graph=True)
        other, = torch.autograd.grad(y.sin().sum(), x, create_graph=True, retain_graph=True)
        loss = y.sum() + (first*t1).sum() + (other*t2).sum()
        result = torch.autograd.grad(loss, (x, a), retain_graph=True)
        again = torch.autograd.grad(loss, (x, a))
        return result + again

    actual = evaluate(species_circuit(x, a, labels, plan))
    expected = evaluate((a[..., 0]*x[..., 0]*x[..., 1] + a[..., 1])*x[..., 2])
    assert len(calls) == (2 if mode == "auto" else 0)
    for observed, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(observed, reference, atol=2.e-5, rtol=2.e-5)


@pytest.mark.parametrize("direct_first", [False, True])
def test_independent_linear_force_vjps_and_direct_energy(direct_first):
    """A linear readout has no data dependency from the mixed VJP back to y."""
    strict_fp32()
    torch.manual_seed(789)
    n = 2049
    def rand(*shape):
        return (0.25 * torch.randn(*shape, device="cuda", dtype=torch.float32)).requires_grad_()
    x, a = rand(n, 512, 3), rand(1, 512, 2)
    v, w = rand(n, 512, 1), rand(n, 512, 1)
    t, u = torch.randn_like(x), torch.randn_like(x)
    plan = dict(input_size=3, component_input_grad=True, training_execution="auto",
                pair=dict(sizes=(3, 3, 1, 1), entries=((0, 1, 0, 0, 1.),)),
                final=dict(sizes=(5, 4, 2, 1), entries=((0, 2, 0, 0, 1.), (3, 3, 1, 0, 1.))))
    y = species_circuit(x, a, torch.zeros(n, device=x.device, dtype=torch.long), plan)
    expected = ((a[..., 0]*x[..., 0]*x[..., 1] + a[..., 1])*x[..., 2]).unsqueeze(2)

    def terms(z):
        f, g = (v*z).sum(), (w*z).sum()
        h, = torch.autograd.grad(f, x, create_graph=True, retain_graph=True)
        k, = torch.autograd.grad(g, x, create_graph=True, retain_graph=True)
        return (h*t).sum(), (k*u).sum(), 0.2*(v*z).sum(), h.grad_fn, k.grad_fn

    actual, reference = terms(y), terms(expected)
    assert y.grad_fn.state is not None
    order = []
    y.grad_fn.register_prehook(lambda _: order.append("direct"))
    for node in actual[3:]:
        node.register_prehook(lambda _: order.append("mixed"))
    reorder = getattr(y.grad_fn, "_set_sequence_nr", None)
    if direct_first and reorder is not None:
        # Both branches are independent, so prioritize the direct one.
        reorder(max(node._sequence_nr() for node in actual[3:])+1000)
        for node in actual[3:]:
            node._set_sequence_nr(0)
    for alpha, beta in ((1., 1.), (-.75, 2.)):
        order.clear()
        def evaluate(values):
            loss = alpha*values[0]+beta*values[1]+values[2]
            return torch.autograd.grad(loss, (x, a, v, w), retain_graph=True)
        predicted = evaluate(actual)
        if direct_first and reorder is not None:
            assert order[0] == "direct", order
        for got, ref in zip(predicted, evaluate(reference), strict=True):
            torch.testing.assert_close(got, ref, rtol=2.e-5, atol=2.e-5)
        assert not y.grad_fn.state


def _grid(cells, intervals):
    n = cells.numel()
    position = torch.linspace(-1., 1., n+1, dtype=torch.float32, device="cuda", requires_grad=True)
    index = torch.arange(-1, n, device="cuda", dtype=torch.int32)
    left = cells//intervals*(intervals+1) + cells%intervals
    knots, inverse = torch.cat((left, left+1)).unique(sorted=True, return_inverse=True)
    lo, hi = inverse.chunk(2)
    rows = torch.arange(n, device=cells.device)
    equations = torch.tensor([[1, -1, 1, -1, 1, -1], [1, 1, 1, 1, 1, 1],
                              [0, 1, -2, 3, -4, 5], [0, 1, 2, 3, 4, 5],
                              [0, 0, 2, -6, 12, -20], [0, 0, 2, 6, 12, 20]],
                             device=cells.device, dtype=torch.float64)
    t = ((knots % (intervals+1)).double() / intervals)[:, None]
    scale = 0.5 / intervals
    envelope = t.sin(), t.cos()*scale, -t.sin()*scale**2
    grid = SimpleNamespace(cells=cells, cell_count=n, intervals=intervals, inverse=torch.linalg.inv(equations),
                           index=index, coordinate=position, envelope=envelope)
    mapping = (lo, hi, *(torch.full_like(knots, -1).index_copy_(0, side, rows) for side in (lo, hi)))
    return grid, t, mapping


def test_paired_quintic_same_jet_and_tangent():
    strict_fp32()
    torch.manual_seed(1213)
    cells = torch.arange(2653, device="cuda")
    cells = cells[cells % 17 != 4]
    grid, t, mapping = _grid(cells, 385)
    assert adjacent_layout(grid, 512) is None
    adj = adjacent_layout(grid, 1280)
    assert adj is not None and adj.size < grid.cell_count and int(adj.index[0]) == -1
    assert adjacent_layout(grid, 1280) is adj
    # An odd number of intervals must never merge the tail with the next pair.
    previous = cells.roll(1)
    assert torch.equal((adj.code & 1).bool(), ((cells%385)%2 == 1) & (cells-previous == 1))
    theta = torch.randn(1, 9, dtype=t.dtype, device=t.device, requires_grad=True)
    matrix = torch.randn(10, 8, device=t.device, dtype=torch.float32, requires_grad=True)
    jet = ((1+t)*theta, theta.expand(len(t), -1)/770, torch.zeros_like(t*theta))

    def evaluate(layout):
        h = ProductCoefficients.apply(*jet, *grid.envelope, *mapping, grid.inverse, True, layout)
        local = grid if layout is None else layout
        k = torch.arange(6, device=t.device)
        j = local.index.long().clamp_min(0)[:, None]
        rows = 6*j+k if layout is None else 3*(j//2)+k+3*(j & 1)*(k >= 3)
        projected = (h.flatten(0, 1) @ matrix)[rows]
        y = projected[:, -1]
        for k in range(4, -1, -1):
            y = y*local.coordinate[:, None] + projected[:, k]
        y = torch.where(local.index[:, None] >= 0, y, 0.)
        slope, = torch.autograd.grad(y.square().sum(), grid.coordinate, create_graph=True)
        gradients = torch.autograd.grad(y.square().mean()+slope.square().mean(), (theta, matrix), retain_graph=True)
        return y, slope, *gradients

    for actual, reference in zip(evaluate(adj), evaluate(None), strict=True):
        torch.testing.assert_close(actual, reference, atol=2.e-5, rtol=2.e-5)
    unpaired, _, _ = _grid(torch.arange(0, 5040, 2, device=t.device), 384)
    assert adjacent_layout(unpaired, 1280) is None
    grid.envelope[0].requires_grad_()
    assert adjacent_layout(grid, 1280) is None
