# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Auto controller qualification and graph-local decisions without CUDA calls."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from mace_ictc.hp import auto_complete, layer_capacity
from mace_ictc.interfaces.lammps_periodic_hp import KokkosPeriodicHP


def _controller(*, enabled=True, **changes):
    inner = KokkosPeriodicHP.__new__(KokkosPeriodicHP)
    inner.__dict__.update(kind="ordinary", depth=4, graph=None, feature_exchange=None,
                          native=SimpleNamespace(_auto_messages_enabled=enabled), plan=None)
    outer = KokkosPeriodicHP.__new__(KokkosPeriodicHP)
    outer.__dict__.update(requested_execution_profile="auto", execution_profile="capacity",
        kind="ordinary", depth=4, device=torch.device("cuda:0"), _domain_capacity=False,
        capacity_topology="cuda", _capacity_bounds_explicit=False, _layered_capacity=True,
        _capacity_schedule_request="auto", _capacity_state_request="auto", _capacity_options={},
        capacity_multilayer_schedule="prefix", capacity_state_storage="host",
        capacity_tile_atoms=8, capacity_max_tile_atoms=16, _auto_complete_admission=None,
        _native_multilayer_boundary=False, _capacity_backend=inner, _capacity_plan=None)
    outer.__dict__.update(changes)
    return outer


@pytest.fixture
def budget(monkeypatch):
    query = Mock(return_value=dict(admitted=True, direct_peak_bytes=987))
    monkeypatch.setattr(auto_complete, "complete_admission", query)
    return query


@pytest.mark.parametrize("change", [
    dict(requested_execution_profile="speed", execution_profile="speed"),
    dict(execution_profile="speed"), dict(requested_execution_profile="capacity"),
    dict(kind="mh1"), dict(kind="omat"), dict(depth=2), dict(_domain_capacity=True),
    dict(device=torch.device("cpu")), dict(capacity_topology="cpu"),
    dict(_capacity_bounds_explicit=True), dict(enabled=False),
    dict(_capacity_schedule_request="prefix"), dict(_capacity_schedule_request="layer_rolling"),
    dict(_capacity_schedule_request="layer_checkpoint"), dict(_capacity_state_request="host"),
    dict(_capacity_state_request="device"), dict(_native_capacity_budget=dict(direct_block_admitted=False)),
])
def test_ineligible_controllers_do_not_query_memory(change, budget):
    outer = _controller(**change)
    assert outer._auto_complete_bounds(nodes=32, edges=256, owners=8, limit=16) == (8, 16)
    assert outer._auto_complete_admission is None
    budget.assert_not_called()


def test_existing_direct_or_unknown_request_skips_budget(budget):
    outer = _controller()
    assert outer._auto_complete_bounds(nodes=8, edges=256, owners=8, limit=16) == (8, 16)
    del outer._capacity_schedule_request
    assert outer._auto_complete_bounds(nodes=32, edges=256, owners=8, limit=16) == (8, 16)
    budget.assert_not_called()


@pytest.mark.parametrize("depth,schedule", [(3, "layer_rolling"), (5, "prefix")])
@pytest.mark.parametrize("admitted,nodes,expected", [
    (False, 32, (6, 12)), (True, 32, (32, 32)), (True, 10, (10, 12)),
])
def test_decision_is_local_to_existing_controller_bounds(depth, schedule, admitted, nodes, expected, budget):
    outer = _controller(depth=depth, capacity_multilayer_schedule=schedule)
    outer._capacity_backend.depth = depth
    budget.return_value = dict(admitted=admitted, direct_peak_bytes=987)
    assert outer._auto_complete_bounds(nodes=nodes, edges=256, owners=6, limit=12) == expected
    budget.assert_called_once_with(outer._capacity_backend, nodes=nodes, edges=256)
    assert budget.return_value == dict(admitted=admitted, direct_peak_bytes=987)
    assert outer._auto_complete_admission == dict(budget.return_value,
        previous_tile_atoms=6, previous_max_tile_atoms=12,
        selected_tile_atoms=expected[0], selected_max_tile_atoms=expected[1])
    assert (outer.capacity_tile_atoms, outer.capacity_max_tile_atoms) == (8, 16)
    assert outer.capacity_multilayer_schedule == schedule
    assert outer._capacity_plan is None and getattr(outer, "_native_single_direct", None) is None


def test_rebuild_clears_admission_retires_old_page_and_rechecks_unknown_shape(monkeypatch, budget):
    outer = _controller()
    inner = outer._capacity_backend
    monkeypatch.delenv("MFF_DEBUG_BUNDLE", raising=False)
    budget.side_effect = [dict(admitted=True), None]
    scheduler = Mock(return_value=SimpleNamespace(evaluate=Mock(return_value="frame")))
    monkeypatch.setattr(layer_capacity, "LayerCapacity", scheduler)
    # Opaque half-bond endpoints allow the adapter's upload step to leave the
    # original CPU graph intact, with no CUDA allocation or model execution.
    def field(count):
        host = SimpleNamespace(numel=lambda: count, device=torch.device("cpu"))
        uploaded = SimpleNamespace(numel=lambda: count, device=outer.device)
        return SimpleNamespace(device=outer.device, cpu=lambda: host, to=lambda device: uploaded)

    numbers = torch.ones(32, dtype=torch.int64)
    endpoints = field(256), field(256), field(3*256)
    for step, expected in enumerate(((32, 32), (8, 16)), start=1):
        outer.set_topology(numbers, *endpoints)
        assert outer._capacity_plan is None and outer._auto_complete_admission is None
        assert outer._native_capacity_budget is None
        assert inner.graph is None and getattr(inner, "_capacity_active_tile", None) is None
        if step == 2:
            assert inner.native._c64_first is None and inner.native._ordinary_receiver_specs == {}
        host_graph = outer.graph
        for _ in range(2):
            assert outer.evaluate(None, None, numbers, False, False, False) == "frame"
        assert budget.call_count == scheduler.call_count == step
        budget.assert_called_with(inner, nodes=32, edges=256)
        args, options = scheduler.call_args
        assert args[0] is inner and args[1] is host_graph and outer.graph is host_graph
        assert (options["tile_atoms"], options["max_tile_atoms"]) == expected
        assert not options["distributed"] and options["owned"] == 32
        value = object()
        assert options["callback"](value, False) is value and options["callback"](value, True) is value
        assert (outer.capacity_tile_atoms, outer.capacity_max_tile_atoms) == (8, 16)
        if step == 1:
            assert outer._auto_complete_admission["admitted"]
            outer._native_capacity_budget = dict(direct_block_admitted=True)
            inner.graph = inner._capacity_active_tile = object()
            inner.native._c64_first = object()
            inner.native._ordinary_receiver_specs = {1: object()}
        else:
            assert outer._auto_complete_admission is None
