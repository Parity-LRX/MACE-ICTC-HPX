"""Species replacement must keep a prepared tile's layer domains and E0."""
import pytest
import torch


@pytest.mark.parametrize("prefixes", [None, (3, 2)])
def test_species_rebinding_preserves_layer_domains_and_recounts_offsets(monkeypatch, prefixes):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from mace_ictc.interfaces import omat_inference
    from mace_ictc.interfaces.lammps_periodic_hp import KokkosPeriodicHP

    class Plan:
        def __init__(self, model, graph, **options):
            self.graph = graph
            self.layer_domains = getattr(graph, "_capacity_layer_atoms", (graph.num_atoms,)*2)

        def with_graph(self, graph):
            return type(self)(None, graph)

        def __call__(self, positions, cell, **options):
            return dict(energy=positions.new_zeros((), dtype=torch.float64),
                atomic_energy=positions.new_zeros(positions.size(0), dtype=torch.float64),
                forces=torch.zeros_like(positions), stress=cell.new_zeros(1, 3, 3))

    monkeypatch.setattr(omat_inference, "OMatInference", Plan)
    backend = KokkosPeriodicHP.__new__(KokkosPeriodicHP)
    backend.execution_profile, backend.kind, backend.depth = "speed", "omat", 2
    backend.graph = backend.plan = backend.native = None
    backend.feature_exchange = backend.exchange = None
    backend.model, backend.options = object(), {}
    backend.offsets = {3: 1., 15: 2.}
    numbers = torch.tensor([3, 3, 15, 15], device="cuda")
    source = torch.tensor([0, 1, 2], device="cuda")
    receiver = source + 1
    lattice = torch.zeros(3, 3, dtype=torch.int32, device="cuda")
    backend.set_topology(numbers, source, receiver, lattice, 2, capacity_layer_atoms=prefixes)
    old_graph = backend.graph
    positions = torch.zeros(4, 3, dtype=torch.float64, device="cuda")
    cell = torch.eye(3, dtype=torch.float64, device="cuda")[None]
    changed = numbers.clone()
    changed[0] = 15
    for current, offset in ((changed, 3.), (numbers, 2.)):
        backend.evaluate(positions, cell, current, True, True, True)
        assert backend.graph is not old_graph
        assert getattr(backend.graph, "_capacity_layer_atoms", None) == prefixes
        assert backend.plan.layer_domains == (prefixes or (4, 4))
        assert backend.total_offset == offset
        assert backend.atom_offsets.dtype == torch.float64
        old_graph = backend.graph
