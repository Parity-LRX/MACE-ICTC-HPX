# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Stress first layer in the pre-existing fallback arena."""
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")

from mace_ictc.models.periodic import frozen_first_stress as stress
from mace_ictc.models.periodic.frozen_first_windows import FirstArena
from test_frozen_first_moments import _cuda, _fixture
from test_frozen_first_windows import _check, _graph, _VOCABULARY


@pytest.mark.parametrize("c,s", [(64, 8), (64, 89), (128, 8), (128, 89)])
def test_workspace_scales_by_receiver_windows(c, s):
    args = c, 3, 768, 3, s
    size = stress.stress_size(*args, 500004, 32768, 8 << 20)
    assert size == stress.stress_size(*args, 1 << 25, 32768, 8 << 20)
    assert size.cap == 32768 and 1 <= size.elements <= s
    assert size.spline == 4*4*768*4*c
    assert size.factors == 4*4*s*c
    assert size.selectors == 4*4*size.elements*c*c
    assert size.indices == 8*(s+size.cap+3*size.blocks)
    assert size.peak == (size.spline+size.factors+size.selectors+size.indices+511)//512*512
    assert size.peak <= 8 << 20
    if s == 89:
        assert size.elements < s
    assert stress.stress_size(*args, 1, 1, size.spline+size.factors) is None


@pytest.mark.parametrize("c,degree,width,radial,limit", [
    (33, 1, 31, 5, 64 << 10), (65, 2, 69, 7, 180 << 10),
    (64, 3, 64, 3, 180 << 10), (128, 3, 64, 3, 800 << 10),
])
@torch.no_grad()
def test_receiver_and_selector_tiles_preserve_radial_seed(c, degree, width, radial, limit):
    device = _cuda()
    args = _fixture(device, c, 1, degree, 3, width, radial, atomic_numbers=_VOCABULARY)
    model, table, specs, _ = args
    arena = FirstArena(table.first, limit)
    for alternate in (False, True):
        graph = _graph(device, 147, alternate=alternate)
        plan = stress.prepare_stress(*args, graph, page=3, arena=arena)
        assert plan is not None and plan.backend == "factored_stress"
        assert plan.cap == 3 and 1 <= plan.receiver_window < plan.species
        assert not plan.folded and plan.consume_first
        assert not plan.retained_bytes and plan.planned_bytes <= arena.nbytes
        with pytest.raises(ValueError, match="donated"):
            plan.adjoint(None, None, None, None, None, None)
        # _check supplies already-rotated first harmonics and compares their
        # cotangents before the caller applies the angular transpose.
        donated = SimpleNamespace(forward=plan.forward,
            adjoint=lambda *values: plan.adjoint(*values, consume=True))
        _check(donated, model, table, specs, graph, graph.num_atoms)
        assert not any(torch.is_tensor(t) for t in vars(plan).values())
        graph._owned_nodes = graph.num_atoms-1
        assert stress.prepare_stress(*args, graph, page=3, arena=arena) is None
        graph._owned_nodes += 1
        graph._capacity_layer_atoms = (graph.num_atoms, 5)
        assert stress.prepare_stress(*args, graph, page=3, arena=arena) is None


@torch.no_grad()
def test_unsupported_width_and_small_arena_leave_the_old_path_available():
    device = _cuda()
    graph = _graph(device, 147)
    for c, limit in ((129, 8 << 20), (64, 4096)):
        args = _fixture(device, c, 1, 3, 2, 64, 3, atomic_numbers=_VOCABULARY)
        arena = FirstArena(args[1].first, limit)
        assert stress.prepare_stress(*args, graph, page=32, arena=arena) is None
