# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Receiver-indexed first spline against the original exhaustive pair bank."""
import gc
import weakref

import pytest
import torch

pytest.importorskip("triton")

from mace_ictc.hp.periodic_graph import PeriodicGraph
from mace_ictc.models.periodic import frozen_first_sender as sender
from mace_ictc.models.periodic import frozen_first_windows as windows
from test_frozen_first_moments import _cuda, _fixture
from test_frozen_first_windows import _check, _graph, _VOCABULARY


def test_sender_sizes_scale_with_active_species_and_receivers_separately():
    sizes = [sender.sender_size(64, 64, 64, 3, 768, 3, s, 94080, 5880+s)
             for s in (8, 32, 89)]
    for s, cost in zip((8, 32, 89), sizes, strict=True):
        assert cost.spline == (3 << 20)*s
        assert cost.scratch == 94080*16*64*4
        assert cost.setup == sizes[0].setup
        assert cost.peak == cost.retained+cost.scratch
        assert cost.peak < 1 << 30


@pytest.mark.parametrize("c,degree,width,radial,depth", [
    (33, 1, 31, 5, 3), (65, 2, 69, 7, 4), (64, 3, 64, 3, 2), (128, 3, 64, 3, 4),
])
@torch.no_grad()
def test_sender_table_full_prefix_swap_and_budget(c, degree, width, radial, depth):
    device = _cuda()
    args = _fixture(device, c, 1, degree, depth, width, radial, atomic_numbers=_VOCABULARY)
    model, table, specs, _ = args
    original = table.first.clone()
    graph, other = _graph(device, 147), _graph(device, 147, alternate=True)
    plan = sender.prepare_sender(*args, graph, graph.num_atoms, page=3, budget=16 << 20)
    assert plan.backend == "sender_table" and plan.species == 8
    assert plan.spline.shape == (8, 7*(radial+1), (degree+1)*c)
    assert plan.elements == tuple(model.atomic_numbers.index(z) for z in graph._species)
    assert plan.retained_bytes >= sum(t.nbytes for t in (plan.spline, plan.order, plan.blocks))
    assert plan.retained_bytes < plan.planned_bytes <= plan.budget_bytes
    assert sender.prepare_sender(*args, graph, graph.num_atoms, page=3, budget=plan.planned_bytes-1) is None
    assert not plan.matches(other, plan.stream)
    assert not plan.matches(graph, torch.cuda.Stream(device=device))
    _check(plan, model, table, specs, graph, graph.num_atoms)
    ref = weakref.ref(graph)
    del graph
    gc.collect()
    assert ref() is None and plan.graph is None
    prefix = sender.prepare_sender(*args, other, 5, page=2, budget=plan.planned_bytes)
    assert prefix.elements != plan.elements and sum(n > 0 for n in prefix.counts) == 2
    _check(prefix, model, table, specs, other, 5)
    assert torch.equal(original, table.first)


@torch.no_grad()
def test_mixed_receiver_tiles_and_tail_senders():
    device = _cuda()
    args = _fixture(device, 65, 1, 3, 2, 64, 3, atomic_numbers=_VOCABULARY)
    model, table, specs, _ = args
    # The dominant element spans multiple selector blocks and pages. Six
    # singletons break the alignment of the remaining packed receiver rows.
    z = torch.tensor([1, 2, 15, 8, 6, 16]+[3]*57, device=device)
    i = torch.arange(147, device=device)
    graph = PeriodicGraph._from_single_cell_half_bonds(z, i % 62, (13*i+3) % 62,
        torch.zeros(i.numel(), 3, device=device, dtype=torch.int32))
    for prepare in (sender.prepare_sender, windows.prepare_window):
        plan = prepare(*args, graph, graph.num_atoms, page=21, budget=8 << 20)
        assert plan.sender_window == 4 and plan.species == 7
        _check(plan, model, table, specs, graph, graph.num_atoms)
