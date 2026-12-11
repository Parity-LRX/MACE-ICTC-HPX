"""Receptive-field ownership, halo gradients and changing geometry."""
import pytest
import torch

from mace_ictc.hp.capacity import CapacityInference
from mace_ictc.hp.periodic_graph import PeriodicGraph


class _LocalModel:
    device = torch.device("cpu")
    feature_exchange = None
    kind = "test"

    def __init__(self, depth):
        self.depth = depth

    def set_topology(self, numbers, source, receiver, lattice, owned_count=-1):
        self.graph = PeriodicGraph._from_single_cell_half_bonds(numbers, source, receiver, lattice)
        self.owned = numbers.numel() if owned_count < 0 else owned_count

    @torch.enable_grad()
    def evaluate(self, positions, cell, numbers, total_energy, atomic_energy, stress):
        positions = positions.detach().requires_grad_()
        strain = torch.zeros(3, 3, dtype=positions.dtype, requires_grad=stress)
        transformed = positions @ (torch.eye(3) + strain)
        matrix = cell @ (torch.eye(3) + strain)
        graph = self.graph
        src, dst, _ = graph._directed()
        vector = graph._vectors(transformed, matrix)
        weight = torch.exp(-vector.square().sum(1))
        weight = torch.cat((weight, weight))
        x = numbers.double() * .1
        for _ in range(self.depth):
            x = torch.tanh(x + torch.zeros_like(x).index_add(0, dst, weight*x[src]))
        atomic = x.square() + numbers.double()
        energy = atomic[:self.owned].sum()
        variables = (positions, strain) if stress else (positions,)
        gradients = torch.autograd.grad(energy, variables)
        s = gradients[1][None]/cell.det().abs()[:, None, None] if stress else None
        return energy.item(), atomic.detach(), -gradients[0], s, True


def _fixture():
    n = 29
    source = torch.arange(n)
    receiver = (source+1) % n
    lattice = torch.zeros(n, 3, dtype=torch.int32)
    lattice[-1, 0] = 1
    graph = PeriodicGraph._from_single_cell_half_bonds(
        torch.arange(n) % 3 + 1, source, receiver, lattice)
    positions = torch.zeros(n, 3, dtype=torch.float64)
    positions[:, 0] = torch.arange(n)
    positions[:, 1] = .2*torch.sin(torch.arange(n).double())
    return graph, positions, torch.diag(torch.tensor([float(n), 5., 5.], dtype=torch.float64))[None]


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_complete_halo_matches_full_energy_force_stress(depth):
    graph, positions, cell = _fixture()
    backend = _LocalModel(depth)
    plan = CapacityInference(backend, graph, positions, tile_atoms=5, max_tile_atoms=20)
    assert len(plan.tiles) > 1
    owned = torch.cat([tile.nodes[:tile.core] for tile in plan.tiles])
    torch.testing.assert_close(owned.sort().values, torch.arange(graph.num_atoms))
    assert max(tile.nodes.numel() for tile in plan.tiles) <= 20
    for delta in (0., .03):
        live = positions + delta*torch.cos(positions)
        matrix = cell * (1+delta)
        actual = plan(live, matrix, stress=True)
        reference = _LocalModel(depth)
        reference.set_topology(graph._numbers, graph._source, graph._receiver, graph._lattice)
        e, a, f, s, _ = reference.evaluate(live, matrix, graph._numbers, True, True, True)
        torch.testing.assert_close(actual["energy"], torch.tensor([e], dtype=torch.float64))
        torch.testing.assert_close(actual["atomic_energy"], a)
        torch.testing.assert_close(actual["forces"].double(), f, atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(actual["stress"], s)


def test_rebuilt_plans_can_share_backend_without_stale_active_tile():
    graph, positions, cell = _fixture()
    plan = CapacityInference(_LocalModel(2), graph, positions, tile_atoms=100, max_tile_atoms=100)
    reference = plan(positions, cell)["forces"]
    n = graph.num_atoms
    source = torch.arange(n)
    shifts = torch.zeros(n, 3, dtype=torch.int32)
    shifts[-2:, 0] = 1
    changed_graph = PeriodicGraph._from_single_cell_half_bonds(
        graph._numbers, torch.cat((graph._source, source)),
        torch.cat((graph._receiver, (source+2) % n)), torch.cat((graph._lattice, shifts)))
    other = plan.with_graph(changed_graph, positions.flip(0))
    changed = other(positions+.01, cell)
    assert not torch.allclose(changed["forces"], reference)
    torch.testing.assert_close(plan(positions, cell)["forces"], reference)


def test_indivisible_halo_fails_without_truncating_neighbors():
    graph, positions, _ = _fixture()
    with pytest.raises(ValueError, match="complete receptive field"):
        CapacityInference(_LocalModel(4), graph, positions, tile_atoms=1, max_tile_atoms=2)


def test_single_complete_tile_returns_original_force_without_assembly_or_cast():
    class TrackingModel(_LocalModel):
        def evaluate(self, *args, **kwargs):
            result = super().evaluate(*args, **kwargs)
            self.last_force = result[2]
            return result

    graph, positions, cell = _fixture()
    backend = TrackingModel(2)
    plan = CapacityInference(backend, graph, positions, tile_atoms=100, max_tile_atoms=100)
    result = plan(positions, cell, stress=True)
    assert result["forces"] is backend.last_force
    assert result["forces"].dtype == torch.float64
    assert plan.last_explicit


@pytest.mark.parametrize("tile_atoms,max_tile_atoms", [(True, 20), (0, 20), (20, 10)])
def test_invalid_workspace_is_rejected(tile_atoms, max_tile_atoms):
    graph, positions, _ = _fixture()
    with pytest.raises(ValueError):
        CapacityInference(_LocalModel(2), graph, positions,
                          tile_atoms=tile_atoms, max_tile_atoms=max_tile_atoms)
