"""Admission and rebuild transitions for the native single-rank device graph."""
from types import SimpleNamespace

import pytest
import torch

from mace_ictc.hp import native_ordinary_pages as pages
from mace_ictc.hp.native_capacity_budget import CudaMemorySnapshot
from mace_ictc.interfaces.lammps_periodic_hp import KokkosPeriodicHP
from test_ordinary_page_cache_budget import backend


def wrapper(**changes):
    inner = backend()
    inner.graph = None
    inner.device = torch.device("cuda:0")
    result = KokkosPeriodicHP.__new__(KokkosPeriodicHP)
    result.__dict__.update(requested_execution_profile="auto", execution_profile="capacity",
        kind="ordinary", depth=2, device=inner.device, _native_host_topology=True,
        _domain_capacity=False, capacity_topology="cuda", _capacity_bounds_explicit=False,
        capacity_tile_atoms=262144, capacity_max_tile_atoms=393216,
        _capacity_backend=inner, graph=None)
    result.__dict__.update(changes)
    return result


@pytest.fixture
def available(monkeypatch):
    calls = []

    def snapshot(device):
        calls.append(device)
        return CudaMemorySnapshot(30 << 30, 40 << 30, 1 << 30, 1 << 30)

    monkeypatch.setattr(pages, "cuda_memory_snapshot", snapshot)
    return calls


@pytest.mark.parametrize("change", [
    dict(requested_execution_profile="capacity"), dict(execution_profile="speed"),
    dict(kind="mh1"), dict(kind="omat"), dict(depth=3), dict(_domain_capacity=True),
    dict(_native_host_topology=False), dict(_capacity_bounds_explicit=True),
    dict(capacity_topology="cpu"), dict(device=torch.device("cpu")),
])
def test_other_schedules_do_not_query_memory(available, change):
    model = wrapper(**change)
    assert model.select_native_periodic_topology(500004, 27639837)
    assert model._native_single_direct is None
    assert available == []


def test_complete_skin_edge_count_admits_device_export(available):
    model = wrapper()
    assert not model.select_native_periodic_topology(500004, 27639837)
    assert model._native_single_direct == (500004, 27639837)
    assert available == [torch.device("cuda:0")]
    info = model._native_capacity_budget
    assert info["direct_block_admitted"] and info["topology_storage"] == "device"
    assert info["half_bonds"] == 27639837 and info["tiles"] == 1
    assert info["planned_peak_bytes"] <= info["available_working_bytes"]
    assert model.capacity_tile_atoms == 262144


def test_rebuild_rechecks_pressure_and_density(available, monkeypatch):
    model = wrapper()
    assert not model.select_native_periodic_topology(500004, 27639837)
    assert model.select_native_periodic_topology(500004, 276398370)
    assert model._native_single_direct is None
    monkeypatch.setattr(pages, "cuda_memory_snapshot", lambda _: CudaMemorySnapshot(
        6 << 30, 40 << 30, 1 << 30, 1 << 30))
    assert model.select_native_periodic_topology(500004, 27639837)
    assert model._native_single_direct is None


def test_override_and_unretired_graph_keep_host_route(available, monkeypatch):
    model = wrapper()
    monkeypatch.setenv("HPX_NATIVE_SINGLE_DIRECT", "0")
    assert model.select_native_periodic_topology(500004, 27639837)
    monkeypatch.setenv("HPX_NATIVE_SINGLE_DIRECT", "invalid")
    with pytest.raises(ValueError, match="HPX_NATIVE_SINGLE_DIRECT"):
        model.select_native_periodic_topology(500004, 27639837)
    monkeypatch.delenv("HPX_NATIVE_SINGLE_DIRECT")
    model._capacity_backend.graph = object()
    assert model.select_native_periodic_topology(500004, 27639837)
    assert available == []


@pytest.mark.parametrize("counts", [(0, 1), (8, -1), (8., 1), (True, 1)])
def test_invalid_native_counts_fail_before_memory_query(available, counts):
    with pytest.raises(ValueError, match="Native topology counts"):
        wrapper().select_native_periodic_topology(*counts)
    assert available == []


def test_direct_topology_and_outputs_use_the_original_backend():
    model = wrapper(_native_single_direct=(8, 10))
    calls = []

    def tensor(count):
        return SimpleNamespace(numel=lambda: count, device=torch.device("cuda:0"))

    def topology(*args):
        calls.append(args)
        model._capacity_backend.graph = object()

    inner = model._capacity_backend
    inner.set_topology = topology
    inner._capacity_bounded = True
    numbers, source, receiver, lattice = tensor(8), tensor(10), tensor(10), tensor(30)
    model.set_topology(numbers, source, receiver, lattice, 8)
    assert calls == [(numbers, source, receiver, lattice, 8)]
    assert not inner._capacity_bounded and model.graph is inner.graph
    output = object()
    inner.evaluate = lambda *args: (calls.append(args), output)[1]
    handed = []
    model._handoff_single_rank_allocator = lambda device: handed.append(device)
    args = (SimpleNamespace(device=inner.device), object(), numbers, False, True, True)
    assert model.evaluate(*args) is output
    assert calls[-1] == args
    assert handed == [inner.device]
    with pytest.raises(ValueError, match="admitted device graph"):
        model.set_topology(tensor(9), source, receiver, lattice, 9)


def test_live_species_rebind_does_not_retain_the_previous_graph():
    model = wrapper(_native_single_direct=(8, 10))
    inner = model._capacity_backend
    previous = model.graph = inner.graph = object()
    current = object()
    result = object()

    def rebind(*args):
        # The speed backend rebuilds species packing when numbers change,
        # even while the native neighbor list remains valid.
        inner.graph = current
        return result

    inner.evaluate = rebind
    model._handoff_single_rank_allocator = lambda device: None
    assert model.evaluate(SimpleNamespace(device=inner.device), None, None, True, False, False) is result
    assert model.graph is inner.graph is current
    assert model.graph is not previous


def test_rebuild_retires_direct_graph_and_clears_admission():
    model = wrapper(_native_single_direct=(8, 10))
    inner = model._capacity_backend
    inner.plan = SimpleNamespace(_virial_cache=object(), _packed_species_rows_cache=object())
    inner.graph = model.graph = object()
    bank = object()

    def release(*, force):
        assert force
        inner.graph = None
        return bank

    inner._release_domain_plan = release
    model.begin_native_topology_rebuild()
    assert model._native_single_direct is None and model.graph is inner.graph is None
    assert inner._capacity_reuse is bank and inner._capacity_active_tile is None
    assert inner.plan._virial_cache is inner.plan._packed_species_rows_cache is None
