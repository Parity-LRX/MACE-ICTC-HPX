"""Standalone dependency domains must remain separate from MPI ownership."""
from types import SimpleNamespace

import pytest
import torch

from mace_ictc.hp.capacity import _layer_prefixes
from mace_ictc.interfaces.lammps_periodic_hp import KokkosPeriodicHP


@pytest.mark.parametrize("depth,workspace,expected", [
    (2, "auto", True), (2, "compact", True), (2, "full", False),
    (3, "auto", False), (4, "compact", False),
])
def test_ordinary_prefixes_respect_depth_and_full_workspace(depth, workspace, expected):
    backend = SimpleNamespace(kind="ordinary", depth=depth,
                              native=SimpleNamespace(receiver_workspace=workspace))
    assert _layer_prefixes(backend) is expected


def _backend():
    backend = KokkosPeriodicHP.__new__(KokkosPeriodicHP)
    backend.execution_profile, backend.kind, backend.depth = "speed", "ordinary", 2
    backend.graph = None
    backend.plan = object()
    backend.native = SimpleNamespace()
    backend.feature_exchange = backend.exchange = None
    backend.offsets = {3: 1., 15: 2.}
    return backend


@pytest.mark.parametrize("first", [3, 4])
def test_binding_keeps_local_dependency_field_and_owner_energy_distinct(monkeypatch, first):
    monkeypatch.delenv("MFF_DEBUG_BUNDLE", raising=False)
    backend = _backend()
    numbers = torch.tensor([3, 3, 15, 15])
    source = torch.tensor([0, 1, 2])
    receiver = source + 1
    lattice = torch.zeros(3, 3, dtype=torch.int32)
    backend.set_topology(numbers, source, receiver, lattice, 2,
                         capacity_layer_atoms=(first, 2))
    graph = backend.graph
    assert graph._capacity_layer_atoms == (first, 2)
    assert graph._capacity_exchange.owned_nodes == first
    assert backend.feature_exchange is None and backend.exchange is None
    assert backend.owned_mask.tolist() == [True, True, False, False]
    assert backend.total_offset == 2.
    values = torch.zeros(4, 7)
    assert graph._capacity_exchange(values, False) is values
    assert graph._capacity_exchange(values, True) is values
    # Rebinding to a full graph must discard the page-local metadata.
    backend.set_topology(numbers, source, receiver, lattice)
    assert not hasattr(backend.graph, "_capacity_layer_atoms")
    assert not hasattr(backend.graph, "_capacity_exchange")


def test_binding_rejects_missing_owner_neighbor(monkeypatch):
    monkeypatch.delenv("MFF_DEBUG_BUNDLE", raising=False)
    with pytest.raises(ValueError, match="omits an owner message neighbor"):
        _backend().set_topology(torch.tensor([3, 3, 15, 15]),
            torch.tensor([0]), torch.tensor([3]), torch.zeros(1, 3, dtype=torch.int32),
            2, capacity_layer_atoms=(3, 2))
