"""CUDA topology must match the CPU receptive field, including bit 63/packs."""
import numpy as np
import pytest
import torch

from mace_ictc.hp.capacity import _receptive_field
from mace_ictc.hp.periodic_graph import PeriodicGraph


def test_large_host_pack_releases_shared_offsets_before_dense_pages():
    import weakref
    from types import SimpleNamespace
    from mace_ictc.models.capacity_topology import _host_tiles_from_bonds

    # Stand in for a billion-byte offset stream without allocating it.
    source = np.array([0, 1, 2, 0], dtype=np.int64)
    receiver = torch.tensor([1, 2, 0, 2])
    lattice = torch.arange(12, dtype=torch.int32).reshape(4, 3)
    shared = np.array([0, 1, 0, 1], dtype=np.int32)
    original = weakref.ref(shared)
    parts = [[(0, shared[:1]), (2, shared[1:2])], [(0, shared[2:])], []]
    del shared

    def read_source():
        assert original() is None
        return source

    tiles = _host_tiles_from_bonds(
        SimpleNamespace(numel=lambda: 1 << 28, numpy=read_source),
        receiver, lattice, 3, [(torch.arange(3), 1, ())]*3, parts)
    for tile, rows in zip(tiles, ([0, 3], [0, 1], []), strict=True):
        torch.testing.assert_close(tile[2].long(), torch.from_numpy(source)[rows])
        torch.testing.assert_close(tile[3].long(), receiver[rows])
        torch.testing.assert_close(tile[4], lattice[rows])
    assert parts == [[], [], []]


@pytest.mark.parametrize("depth,owners", [(1, 5), (2, 5), (4, 5), (2, 1)])
def test_cuda_topology_matches_all_cpu_half_bonds(depth, owners):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from mace_ictc.models.capacity_topology import build_tiles

    # More than 64 tiles exercises the sign bit and a second label pack.
    n = 137
    s = torch.arange(n).repeat(2)
    t = torch.cat(((torch.arange(n)+1) % n, (torch.arange(n)+3) % n))
    lattice = torch.zeros(2*n, 3, dtype=torch.int32)
    lattice[n-1, 0] = 1
    lattice[2*n-3:, 0] = 1
    graph = PeriodicGraph._from_single_cell_half_bonds(torch.ones(n, dtype=torch.long), s, t, lattice)
    cores = [np.arange(start, min(start+owners, n)) for start in range(0, n, owners)]
    tiles, oversized = build_tiles(s.cuda(), t.cuda(), lattice.cuda(), cores, n, depth, n)
    assert not oversized
    for core, actual in zip(cores, tiles, strict=True):
        expected = _receptive_field(graph, core, depth)
        assert actual[1] == expected.core
        for value, reference in zip((actual[0], *actual[2:]),
                                    (expected.nodes, expected.source, expected.receiver, expected.lattice), strict=True):
            torch.testing.assert_close(value, reference, check_dtype=False)


def test_cuda_topology_reports_excess_halo_without_dropping_edges():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from mace_ictc.models.capacity_topology import build_tiles

    s = torch.arange(10, device="cuda")
    t = (s+1) % 10
    cores = [np.arange(5), np.arange(5, 10)]
    tiles, oversized = build_tiles(s, t, torch.zeros(10, 3, device="cuda", dtype=torch.int32),
                                   cores, 10, 2, 6)
    assert oversized == [0, 1]
    assert tiles == [None, None]


@pytest.mark.parametrize("owners", [1, 5])
def test_layer_prefixes_preserve_every_required_periodic_bond(owners):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from mace_ictc.models.capacity_topology import build_tiles

    n = 137
    source = torch.arange(n).repeat(2)
    receiver = torch.cat(((torch.arange(n)+1) % n, (torch.arange(n)+3) % n))
    lattice = torch.zeros(2*n, 3, dtype=torch.int32)
    lattice[n-1, 0] = 1
    lattice[2*n-3:, 0] = 1
    cores = [np.arange(start, min(start+owners, n)) for start in range(0, n, owners)]
    tiles, oversized = build_tiles(source.cuda(), receiver.cuda(), lattice.cuda(),
                                   cores, n, 2, n, layer_prefixes=True)
    assert not oversized
    for core, tile in zip(cores, tiles, strict=True):
        nodes, count, left, right, shift, prefixes = tile
        first = set(map(int, core))
        for node in core:
            first.update((int(node+delta) % n) for delta in (-3, -1, 1, 3))
        second = set(first)
        for node in first:
            second.update((node+delta) % n for delta in (-3, -1, 1, 3))
        assert prefixes == (len(first), len(core))
        assert count == len(core)
        assert set(nodes[:count].tolist()) == set(map(int, core))
        assert set(nodes[:prefixes[0]].tolist()) == first
        assert set(nodes.tolist()) == second
        expected = [i for i, (s, t) in enumerate(zip(source.tolist(), receiver.tolist()))
                    if s in first or t in first]
        torch.testing.assert_close(nodes[left.long()], source[expected])
        torch.testing.assert_close(nodes[right.long()], receiver[expected])
        torch.testing.assert_close(shift, lattice[expected])


def _bfs_tile(source, receiver, lattice, core, depth, layer_prefixes):
    """Small independent oracle, without a CSR or the CUDA label algorithm."""
    edges = list(zip(source.tolist(), receiver.tolist(), strict=True))
    visited, frontier = set(map(int, core)), set(map(int, core))
    shells = [sorted(visited)]
    for _ in range(depth):
        interior = visited.copy()
        neighbors = set()
        for left, right in edges:
            if left in frontier:
                neighbors.add(right)
            if right in frontier:
                neighbors.add(left)
        frontier = neighbors-visited
        visited.update(frontier)
        shells.append(sorted(frontier))
    ordered = ([node for shell in shells for node in shell] if layer_prefixes else
               sorted(map(int, core))+sorted(visited-set(map(int, core))))
    inverse = {node: index for index, node in enumerate(ordered)}
    selected = [index for index, (left, right) in enumerate(edges)
                if left in interior or right in interior]
    result = (torch.tensor(ordered, dtype=torch.int64), len(core),
              torch.tensor([inverse[edges[index][0]] for index in selected], dtype=torch.int32),
              torch.tensor([inverse[edges[index][1]] for index in selected], dtype=torch.int32),
              lattice[selected])
    return result+((len(shells[0])+len(shells[1]), len(core)),) if layer_prefixes else result


@pytest.mark.parametrize("owners", [1, 5])
@pytest.mark.parametrize("depth,prefixes,chunk", [(1, False, 7), (2, False, 37),
                                               (2, True, 7), (3, False, 37)])
def test_streamed_host_topology_matches_independent_bfs(owners, depth, prefixes, chunk):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from mace_ictc.models.capacity_topology import build_tiles

    # Single-owner packs cover bit 63 and a third pack. Extra nodes are
    # isolated; a periodic self bond and signed lattice rows test identity
    # and canonical edge order independently of source-node ordering.
    ring, n = 137, 149
    source = torch.cat((torch.arange(ring), torch.arange(ring), torch.tensor([17, 91])))
    receiver = torch.cat(((torch.arange(ring)+1) % ring,
                          (torch.arange(ring)+3) % ring, torch.tensor([17, 4])))
    lattice = torch.zeros(source.numel(), 3, dtype=torch.int32)
    lattice[ring-1, 0] = 1
    lattice[2*ring-3:2*ring, 0] = 1
    lattice[-2] = torch.tensor([1, 0, 0])
    lattice[-1] = torch.tensor([0, -1, 0])
    cores = [np.arange(start, min(start+owners, n), dtype=np.int64)
             for start in range(0, n, owners)]
    tiles, oversized = build_tiles(source, receiver, lattice, cores, n, depth, n,
                                   layer_prefixes=prefixes, device="cuda", chunk_edges=chunk)
    assert not oversized
    for core, actual in zip(cores, tiles, strict=True):
        expected = _bfs_tile(source, receiver, lattice, core, depth, prefixes)
        assert actual[1] == expected[1]
        for index in (0, 2, 3, 4):
            torch.testing.assert_close(actual[index], expected[index])
        if prefixes:
            assert actual[5] == expected[5]


def test_streamed_chunks_cannot_compose_more_than_one_hop_per_pass():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from mace_ictc.models.capacity_topology import build_tiles

    source = torch.arange(11)
    receiver = source+1
    lattice = torch.zeros(11, 3, dtype=torch.int32)
    # Updating BEFORE after each chunk would walk the entire chain in one
    # pass. Exact depth two includes only nodes 0,1,2 and bonds 0,1.
    tiles, oversized = build_tiles(source, receiver, lattice, [np.array([0])],
                                   12, 2, 3, layer_prefixes=True, device="cuda", chunk_edges=1)
    assert not oversized
    expected = _bfs_tile(source, receiver, lattice, np.array([0]), 2, True)
    for index in (0, 2, 3, 4):
        torch.testing.assert_close(tiles[0][index], expected[index])
    assert tiles[0][5] == (2, 1)


def test_streamed_host_topology_reports_oversized_and_handles_no_edges():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from mace_ictc.models.capacity_topology import build_tiles

    source = torch.arange(10)
    receiver = (source+1) % 10
    cores = [np.arange(5), np.arange(5, 10)]
    tiles, oversized = build_tiles(source, receiver, torch.zeros(10, 3, dtype=torch.int32),
                                   cores, 10, 2, 6, device="cuda", chunk_edges=7)
    assert oversized == [0, 1]
    assert tiles == [None, None]

    source = receiver = torch.empty(0, dtype=torch.int64)
    lattice = torch.empty((0, 3), dtype=torch.int32)
    tiles, oversized = build_tiles(source, receiver, lattice, cores, 10, 2, 10,
                                   layer_prefixes=True, device="cuda", chunk_edges=7)
    assert not oversized
    for core, tile in zip(cores, tiles, strict=True):
        torch.testing.assert_close(tile[0], torch.from_numpy(core))
        assert tile[1] == 5 and tile[5] == (5, 5)
        assert not tile[2].numel() and not tile[3].numel()
        assert tile[4].shape == (0, 3)


@pytest.mark.parametrize("profile,depth,distributed,policy,expected", [
    ("capacity", 2, False, "auto", True), ("capacity", 2, False, "device", False),
    ("capacity", 2, True, "auto", False), ("speed", 2, False, "auto", False),
    ("capacity", 3, False, "auto", False), ("capacity", 1, False, "auto", False)])
def test_native_host_export_capability_keeps_explicit_device_and_mpi_paths(
        monkeypatch, profile, depth, distributed, policy, expected):
    from mace_ictc.interfaces.lammps_periodic_hp import KokkosPeriodicHP

    backend = KokkosPeriodicHP.__new__(KokkosPeriodicHP)
    backend.execution_profile, backend._domain_capacity = profile, distributed
    backend.depth = depth
    backend._native_host_topology = False
    monkeypatch.setenv("HPX_LAMMPS_TOPOLOGY", policy)
    assert backend.prefers_host_topology() is expected
    assert backend._native_host_topology is False  # A policy query is pure.
    assert backend.enable_native_host_topology() is expected
    assert backend._native_host_topology is expected


@pytest.mark.parametrize("native", [False, True])
def test_cpu_pending_topology_keeps_pt_upload_without_native_handshake(monkeypatch, native):
    from types import SimpleNamespace

    from mace_ictc.hp.capacity import CapacityInference
    from mace_ictc.interfaces.lammps_periodic_hp import KokkosPeriodicHP

    class Prepared(Exception):
        pass

    class Pending:
        def __init__(self):
            self.uploaded = object()
            self.devices = []

        def to(self, device):
            self.devices.append(device)
            return self.uploaded

    captured = []

    def prepare(*args, **kwargs):
        captured.append(args[3:])
        raise Prepared

    monkeypatch.setattr(CapacityInference, "from_half_bonds", prepare)
    backend = KokkosPeriodicHP.__new__(KokkosPeriodicHP)
    backend.execution_profile, backend.capacity_topology = "capacity", "cuda"
    backend._domain_capacity = backend._layered_capacity = False
    backend._native_host_topology, backend._capacity_plan = native, None
    backend._capacity_backend, backend.device = object(), torch.device("cuda:0")
    backend.capacity_tile_atoms, backend.capacity_max_tile_atoms = 1, 2
    numbers = torch.tensor([1, 1])
    backend.graph = SimpleNamespace(_numbers=numbers)
    pending = tuple(Pending() for _ in range(3))
    backend._capacity_pending = pending
    # Stop at topology preparation: this regression needs no model/GPU math.
    with pytest.raises(Prepared):
        backend.evaluate(torch.zeros(2, 3), torch.eye(3).unsqueeze(0), numbers, False, False, False)
    assert captured == [pending if native else tuple(value.uploaded for value in pending)]
    assert all(value.devices == ([] if native else [backend.device]) for value in pending)


def _native_rebuild_fixture(kind):
    import weakref

    from mace_ictc.hp.capacity import CapacityInference, _HalfGraph, _Tile
    from mace_ictc.interfaces.lammps_periodic_hp import KokkosPeriodicHP

    class Resource:
        def __init__(self, **values):
            self.__dict__.update(values)

    inner = KokkosPeriodicHP.__new__(KokkosPeriodicHP)
    inner.kind, inner.depth, inner.feature_exchange = kind, 2, None
    inner.device, inner.lower = torch.device("cuda:0"), 0.5
    inner.offsets, inner.total_offset = {1: -3.0}, -6.0
    model, bank, packed, radial = (Resource() for _ in range(4))
    inner.model = model
    inner.graph = Resource(storage=torch.empty(3))
    inner.owned_mask, inner.atom_offsets = torch.ones(2, dtype=torch.bool), torch.ones(2)
    refs = {"inner_graph": weakref.ref(inner.graph), "inner_storage": weakref.ref(inner.graph.storage),
            "owner_mask": weakref.ref(inner.owned_mask), "atom_offsets": weakref.ref(inner.atom_offsets)}
    preserved = dict(model=model, bank=bank, packed=packed, radial=radial)
    inner.plan = inner._mh1_plan = inner.native = None
    if kind == "ordinary":
        fallback_graph = Resource(storage=torch.empty(3))
        direct = Resource(model=model, coefficients=bank, _radial=radial,
                          _first_weight_cache=packed, _direct_plan=None,
                          _virial_cache=(fallback_graph, 1, Resource()),
                          _packed_species_rows_cache=(torch.arange(2), Resource()))
        inner.plan = Resource(model=model, coefficients=bank, _radial=radial,
                              _first_weight_cache=packed, _direct_plan=direct,
                              _virial_cache=(inner.graph, 1, Resource()),
                              _packed_species_rows_cache=(torch.arange(2), Resource()))
        refs.update(fallback_graph=weakref.ref(fallback_graph),
                    fallback_storage=weakref.ref(fallback_graph.storage),
                    main_packed_rows=weakref.ref(inner.plan._packed_species_rows_cache[0]),
                    direct_packed_rows=weakref.ref(direct._packed_species_rows_cache[0]))
        inner.native = Resource(_host_schedule=Resource(graph=inner.graph, storage=torch.empty(3)))
        refs["native_schedule"] = weakref.ref(inner.native._host_schedule)
        refs["native_storage"] = weakref.ref(inner.native._host_schedule.storage)
        preserved["ordinary_plan"] = inner.plan
        preserved["direct_plan"] = direct
    elif kind == "omat":
        inner.plan = Resource(model=model, graph=inner.graph, _radial_signature=("frozen",),
                              bank=bank, table_plan=Resource(parts=packed), storage=torch.empty(3))
        refs["model_plan"] = weakref.ref(inner.plan)
        refs["model_storage"] = weakref.ref(inner.plan.storage)
    else:
        pairs = torch.tensor([0])
        graph = Resource(pairs=pairs, storage=torch.empty(3))
        inner._mh1_plan = Resource(model=model, intervals=192, r_min=0.5, graph=graph,
                                   layers=[Resource(full=True, radial=radial, graph=graph)])
        refs["model_plan"] = weakref.ref(inner._mh1_plan)
        refs["model_graph"] = weakref.ref(graph)
        refs["model_storage"] = weakref.ref(graph.storage)
        preserved["pairs"] = pairs

    outer = KokkosPeriodicHP.__new__(KokkosPeriodicHP)
    outer.execution_profile, outer.capacity_topology = "capacity", "cuda"
    outer._domain_capacity, outer._native_host_topology = False, True
    outer.kind, outer.depth, outer._capacity_owned_count = kind, 2, 2
    outer.capacity_tile_atoms, outer.capacity_max_tile_atoms = 1, 2
    outer._capacity_backend = inner
    outer.graph = _HalfGraph(torch.tensor([1, 1]), torch.tensor([0]), torch.tensor([1]),
                             torch.zeros(1, 3, dtype=torch.int32))
    outer._capacity_pending = outer.graph._source, outer.graph._receiver, outer.graph._lattice
    tile = _Tile(torch.tensor([0, 1]), 1, torch.tensor([0], dtype=torch.int32),
                 torch.tensor([1], dtype=torch.int32), torch.zeros(1, 3, dtype=torch.int32), (2, 1))
    inner._capacity_active_tile = tile
    outer._capacity_plan = CapacityInference.__new__(CapacityInference)
    outer._capacity_plan.backend, outer._capacity_plan.graph = inner, outer.graph
    outer._capacity_plan.tiles = (tile,)
    refs.update(host_graph=weakref.ref(outer.graph), host_source=weakref.ref(outer.graph._source),
                host_receiver=weakref.ref(outer.graph._receiver), host_lattice=weakref.ref(outer.graph._lattice),
                controller=weakref.ref(outer._capacity_plan), tile=weakref.ref(tile),
                tile_source=weakref.ref(tile.source))
    return outer, refs, preserved


@pytest.mark.parametrize("kind", ["ordinary", "omat", "mh1"])
def test_native_rebuild_releases_old_storage_before_export_and_preserves_coefficients(kind):
    backend, references, preserved = _native_rebuild_fixture(kind)
    inner = backend._capacity_backend
    backend.begin_native_topology_rebuild()
    assert backend.graph is None and backend._capacity_plan is None and backend._capacity_pending is None
    assert inner.graph is None and inner._capacity_active_tile is None
    # No garbage-collection pass is needed: no old graph/tile owner survives
    # the hook, so the next C++ host allocation cannot overlap these owners.
    assert all(reference() is None for reference in references.values())
    assert inner.model is preserved["model"]
    assert inner.lower == 0.5 and inner.offsets == {1: -3.0} and inner.total_offset == -6.0
    assert backend._capacity_owned_count == 2
    assert (backend.capacity_tile_atoms, backend.capacity_max_tile_atoms) == (1, 2)
    if kind == "ordinary":
        assert inner.plan is preserved["ordinary_plan"]
        assert inner.native._host_schedule is None
        for plan in (inner.plan, inner.plan._direct_plan):
            assert plan.model is preserved["model"] and plan.coefficients is preserved["bank"]
            assert plan._radial is preserved["radial"] and plan._first_weight_cache is preserved["packed"]
            assert plan._virial_cache is None and plan._packed_species_rows_cache is None
        assert inner.plan._direct_plan is preserved["direct_plan"]
        backend.begin_native_topology_rebuild()
        assert inner.plan is preserved["ordinary_plan"]
        assert inner.plan._direct_plan is preserved["direct_plan"]
    else:
        reuse = inner._capacity_reuse
        assert reuse.model is preserved["model"]
        if kind == "omat":
            assert reuse.bank is preserved["bank"] and reuse.table_plan.parts is preserved["packed"]
        else:
            assert reuse.graph.pairs is preserved["pairs"]
            assert reuse.layers[0].radial is preserved["radial"] and reuse.layers[0].full
        # Both a duplicate hook and the subsequent set_topology see an empty
        # inner graph. Neither may replace its previously detached bank.
        backend.begin_native_topology_rebuild()
        assert inner._capacity_reuse is reuse
        backend.set_topology(torch.tensor([1, 1]), torch.tensor([0]), torch.tensor([1]),
                             torch.zeros(1, 3, dtype=torch.int32))
        assert inner._capacity_reuse is reuse


@pytest.mark.parametrize("native,profile,distributed,depth", [
    (False, "capacity", False, 2), (True, "speed", False, 2),
    (True, "capacity", True, 2), (True, "capacity", False, 3)])
def test_native_rebuild_hook_does_not_touch_unnegotiated_or_other_routes(
        native, profile, distributed, depth):
    backend, references, _ = _native_rebuild_fixture("ordinary")
    backend._native_host_topology, backend.execution_profile = native, profile
    backend._domain_capacity, backend.depth = distributed, depth
    graph, plan, pending = backend.graph, backend._capacity_plan, backend._capacity_pending
    backend.begin_native_topology_rebuild()
    assert backend.graph is graph and backend._capacity_plan is plan and backend._capacity_pending is pending
    assert all(reference() is not None for reference in references.values())
