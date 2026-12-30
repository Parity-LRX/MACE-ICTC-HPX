# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Shared radial spline, indexed in-place selectors and cotangent ownership."""
import gc
import weakref

import pytest
import torch

pytest.importorskip("triton")

from mace_ictc.hp.periodic_graph import PeriodicGraph
from mace_ictc.models.periodic import frozen_first_factored as factored
from test_frozen_first_moments import _cuda, _fixture, _original_table, _reference
from test_frozen_first_windows import _check, _graph, _VOCABULARY


def test_factored_budget_is_linear_and_does_not_charge_a_donated_seed_twice():
    for count in (8, 32, 89):
        n = 500000
        args = 64, 3, 768, 3, count, n, n//16+count
        public = factored.factored_size(*args)
        native = factored.factored_size(*args, consume=True)
        assert public.retained == native.retained
        assert native.spline == 3 << 20
        assert native.factors+native.selector == 4*4*count*64*(64+1)
        assert public.scratch == n*16*64*4
        assert native.scratch == 0
        assert native.peak < 16 << 20 < public.peak


@pytest.mark.parametrize("c,degree,width,radial,depth", [
    (17, 1, 31, 5, 3), (65, 2, 69, 7, 4), (64, 3, 64, 3, 2), (128, 3, 64, 3, 4),
])
@torch.no_grad()
def test_full_only_and_graph_replacement(c, degree, width, radial, depth):
    device = _cuda()
    args = _fixture(device, c, 1, degree, depth, width, radial, atomic_numbers=_VOCABULARY)
    model, table, specs, _ = args
    graph, other = _graph(device, 147), _graph(device, 147, alternate=True)
    prepare = factored.prepare_factored
    plan = prepare(*args, graph, page=4, budget=16 << 20)
    assert plan.backend == "factored_sender" and plan.species == 8
    assert plan.spline.shape == (degree+1, 7*(radial+1), c)
    assert plan.elements == tuple(model.atomic_numbers.index(z) for z in graph._species)
    assert plan.retained_bytes >= sum(t.nbytes for t in (
        plan.spline, plan.order, plan.blocks, plan.factors, plan.selector))
    assert plan.retained_bytes < plan.planned_bytes <= plan.budget_bytes
    assert prepare(*args, graph, page=4, budget=plan.planned_bytes-1) is None
    assert not plan.consume_first and not plan.matches(other, plan.stream)
    assert not plan.matches(graph, torch.cuda.Stream(device=device))
    _check(plan, model, table, specs, graph, graph.num_atoms)
    ref = weakref.ref(graph)
    del graph
    gc.collect()
    assert ref() is None and plan.graph is None
    other._frozen_local, other._owned_nodes = False, other.num_atoms
    assert prepare(*args, other, page=4, budget=16 << 20) is None
    local = prepare(*args, other, page=4, budget=16 << 20, capacity_complete=True)
    assert local.elements != plan.elements
    _check(local, model, table, specs, other, other.num_atoms)
    other._owned_nodes -= 1
    assert prepare(*args, other, page=4, budget=16 << 20, capacity_complete=True) is None
    other._owned_nodes += 1
    other._capacity_layer_atoms = (other.num_atoms, 5)
    assert prepare(*args, other, page=4, budget=16 << 20, capacity_complete=True) is None


@pytest.mark.parametrize("channels", [33, 64, 128])
@torch.no_grad()
def test_inplace_reverse_requires_explicit_final_use(channels):
    device = _cuda()
    args = _fixture(device, channels, 1, 3, 2, 64, 3, atomic_numbers=_VOCABULARY)
    model, table, specs, _ = args
    # Species 3 spans four complete selector blocks and an incomplete tail.
    numbers = torch.tensor([1, 2, 15, 8, 6, 16]+[3]*67, device=device)
    n, edges = numbers.numel(), 147
    i = torch.arange(edges, device=device)
    graph = PeriodicGraph._from_single_cell_half_bonds(numbers, i % (n-1), (13*i+3) % (n-1),
        torch.zeros(edges, 3, device=device, dtype=torch.int32))
    public = factored.prepare_factored(*args, graph, page=21, budget=8 << 20)
    native = factored.prepare_factored(*args, graph, page=21, budget=8 << 20, consume=True)
    assert native.scratch_bytes == 0 and native.planned_bytes < public.planned_bytes
    _check(native._window, model, table, specs, graph, n)
    rng = torch.Generator(device=device).manual_seed(7733)

    def rand(*shape):
        return .1*torch.randn(*shape, device=device, generator=rng)

    x, y, initial, seed = rand(edges), rand(edges, 16), rand(edges), rand(n, 16*channels)
    index = (i%8-1).int()
    expected = _reference(graph, model, _original_table(model, table, specs), x, index, y, seed, initial)
    for plan, consume in ((public, False), (native, True)):
        out, grad, dy, dr = torch.empty_like(seed), seed.clone(), torch.empty_like(y), initial.clone()
        with pytest.raises(ValueError, match="ownership"):
            plan.adjoint(x, index, y, grad, dy, dr, consume=not consume)
        assert torch.equal(grad, seed)
        plan.forward(x, index, y, out)
        plan.adjoint(x, index, y, grad, dy, dr, consume=consume)
        assert torch.equal(grad, seed) is not consume
        for actual, target in zip((out, dy, dr), expected, strict=True):
            error = (actual.double()-target.double()).abs().amax()
            limit = 32*torch.finfo(torch.float32).eps*target.double().abs().amax().clamp_min(1.)
            assert error <= limit, (error, limit)
        assert torch.equal(initial[index < 0], dr[index < 0])
        assert not dy[index < 0].any() and not out[-1].any()
