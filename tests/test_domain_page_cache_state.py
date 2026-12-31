"""State/lifetime contracts for optional D2 page and first-message caches.

The CPU fixtures exercise the real controller entry points without a model.
Geometry guards and the OMat route/sweep integrations require CUDA; all
execution belongs in the remote batch suite.
"""

import gc
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mace_ictc.hp.capacity import _HalfGraph, _Tile
from mace_ictc.hp.domain_capacity import DomainCapacity, _PageExchange
from mace_ictc.hp.domain_page_cache import PageMessageCache, PageTopologyState
from mace_ictc.interfaces.ghost_features import DomainExchange
from mace_ictc.interfaces.lammps_periodic_hp import KokkosPeriodicHP


class _MutableGraph:
    """A weak-referenceable graph payload; no inference is implemented here."""

    def __init__(self, numbers, source, receiver, lattice):
        self._numbers, self._source = numbers, source
        self._receiver, self._lattice = receiver, lattice
        self._cell_cache = None

    @property
    def num_atoms(self):
        return self._numbers.numel()

    @property
    def num_bonds(self):
        return self._source.numel()


@pytest.fixture
def cuda_device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for native geometry and OMat route integration")
    return torch.device("cuda")


@pytest.fixture
def owner_plan(monkeypatch):
    """Keep constructor admission real; provide two literal one-hop pages.

    Each core has one owner and one ghost. An optional ghost--ghost edge is
    deliberately absent from both pages, so a cached-only guard would miss it.
    Partitioning, index admission and CUDA byte queries are outside this test.
    """
    from mace_ictc.hp import domain_partition, host_topology_budget, native_capacity_budget
    from mace_ictc.hp import ordinary_page_cache_budget
    from mace_ictc.models import capacity_topology

    monkeypatch.setenv("HPX_CAPACITY_HOST_INDEX", "stream")
    monkeypatch.setenv("HPX_MPI_PAGE_CACHE", "1")
    monkeypatch.setenv("HPX_MPI_FIRST_MESSAGE_CACHE", "0")
    monkeypatch.delenv("HPX_CAPACITY_BUILD_TRACE", raising=False)
    monkeypatch.setattr(domain_partition, "partition_domain_cores", lambda *args: (
        [np.array([0], dtype=np.int64), np.array([1], dtype=np.int64)], {"workers": 1}))
    monkeypatch.setattr(host_topology_budget, "host_topology_index_budget", lambda **kwargs: (
        None, None, dict(requested_mode="stream", selected_mode="stream",
                         index_status="not_attempted", reason="literal_test_pages")))
    memory = SimpleNamespace(total_bytes=40 << 30, driver_free_bytes=36 << 30,
                             torch_reserved_bytes=0, torch_allocated_bytes=0)
    monkeypatch.setattr(native_capacity_budget, "cuda_memory_snapshot", lambda device: memory)
    # The dedicated budget suite checks bytes/schema qualification. Here an
    # accepted plain receipt isolates topology coverage and cache lifetimes.
    metadata = {"schema": ordinary_page_cache_budget._SCHEMA}
    monkeypatch.setattr(ordinary_page_cache_budget, "ordinary_page_cache_metadata",
                        lambda *args, **kwargs: metadata)

    def working(receipt, **options):
        assert receipt is metadata
        assert options["packet_rows"] == 4 and options["send_rows"] == 2
        assert options["native_device_private_bytes"] == 0
        return dict(schema=metadata["schema"], working_peak_bytes=4096,
                    phase_peak_bytes={"fixture": 4096})

    monkeypatch.setattr(ordinary_page_cache_budget, "ordinary_page_cache_working", working)

    def literal_pages(source, receiver, lattice, cores, nodes, depth, limit, **options):
        assert depth == 1 and not options.get("layer_prefixes", False)
        assert [core.tolist() for core in cores] == [[0], [1]]
        pages = [(torch.tensor(ids), 1, torch.tensor([0], dtype=torch.int32),
                  torch.tensor([1], dtype=torch.int32), torch.zeros(1, 3, dtype=torch.int32))
                 for ids in ([0, 2], [1, 3])]
        return pages, []

    monkeypatch.setattr(capacity_topology, "build_tiles", literal_pages)

    def make(*, ghost_edge=False, backend=None, device="cpu", first_message_cache="0", callback=None):
        monkeypatch.setenv("HPX_MPI_FIRST_MESSAGE_CACHE", first_message_cache)
        source = torch.tensor([0, 1, 2] if ghost_edge else [0, 1])
        receiver = torch.tensor([2, 3, 3] if ghost_edge else [2, 3])
        lattice = torch.zeros(source.numel(), 3, dtype=torch.int32)
        graph = _HalfGraph(torch.tensor([8, 8, 12, 12]), source, receiver, lattice)
        if backend is None:
            backend = SimpleNamespace(kind="ordinary", depth=2, exchange_widths=(2,),
                native=SimpleNamespace(channels=2, degree=1, species=2,
                                       receiver_workspace="compact"), feature_exchange=None)
        plan = DomainCapacity(backend, graph, torch.zeros(4, 3, device=device, dtype=torch.float64),
            source, receiver, lattice, owned=2,
            callback=callback if callback is not None else lambda values, adjoint: values,
            tile_atoms=1, max_tile_atoms=4, state_storage="device",
            page_cache_native_budget=dict(native_packet_rows=4, native_send_rows=2,
                                          native_device_private_peak_increment_bytes=0))
        if backend.kind == "ordinary":
            backend.native.table = SimpleNamespace(lower=.05, cutoff=6., scale=768/(6.-.05), intervals=768)
            assert plan._page_cache["enabled"]
        else:
            assert plan._page_cache_pending and not plan._page_cache["enabled"]
        return plan

    return make


def _populate_guard_pages(plan, device, *, population="complete", permute_first=False):
    plan.device = device
    pages = plan.pages if population == "complete" else plan.pages[:1] if population == "partial" else ()
    for index, page in enumerate(pages):
        ids = page.nodes.to(device)
        source, receiver = page.source.to(device).long(), page.receiver.to(device).long()
        if permute_first and index == 0:
            ids = ids.flip(0)
            source, receiver = receiver, source
        numbers = plan.graph._numbers.to(device).index_select(0, ids)
        graph = _HalfGraph(numbers, source, receiver, page.lattice.to(device))
        plan._page_states[id(page)] = SimpleNamespace(graph=graph, ids=ids)


def _trace_guard_rows(monkeypatch):
    from mace_ictc.models.periodic import frozen_inference

    rows = []
    native_launch = frozen_inference.launch

    def launch(kernel, grid, *arguments, **options):
        if kernel is frozen_inference._edge_geometry:
            rows.append(arguments[0].shape[0])
        return native_launch(kernel, grid, *arguments, **options)

    monkeypatch.setattr(frozen_inference, "launch", launch)
    return rows


@pytest.mark.parametrize("ghost_edge", [False, True])
def test_constructor_admits_cached_guard_only_for_owned_incident_edges(owner_plan, ghost_edge):
    plan = owner_plan(ghost_edge=ghost_edge)
    assert plan._cached_guard_complete is (not ghost_edge)


@pytest.mark.parametrize("population", ["empty", "partial", "complete"])
def test_guard_requires_every_cached_page(owner_plan, cuda_device, monkeypatch, population):
    plan = owner_plan()
    _populate_guard_pages(plan, cuda_device, population=population)
    rows = _trace_guard_rows(monkeypatch)
    positions = torch.tensor([[0., 0., 0.], [2., 0., 0.], [1., 0., 0.], [3., 0., 0.]],
                             device=cuda_device, dtype=torch.float64)
    cell = torch.eye(3, device=cuda_device, dtype=torch.float64)[None]*10
    assert plan._fallback_reason(positions, cell) is None
    assert rows == ([2, 2] if population == "complete" else [4])


def test_ghost_only_short_edge_is_checked_on_the_canonical_graph(owner_plan, cuda_device, monkeypatch):
    plan = owner_plan(ghost_edge=True)
    _populate_guard_pages(plan, cuda_device)
    rows = _trace_guard_rows(monkeypatch)
    # Both owner edges are long; only the unpaged ghost--ghost edge is short.
    positions = torch.tensor([[0., 0., 0.], [2., 0., 0.], [1., 0., 0.], [1.01, 0., 0.]],
                             device=cuda_device, dtype=torch.float64)
    cell = torch.eye(3, device=cuda_device, dtype=torch.float64)[None]*10
    assert plan._fallback_reason(positions, cell) == "short_bond"
    assert rows == [4]


@pytest.mark.parametrize("side", [-1, 0, 1])
@pytest.mark.parametrize("permuted", [False, True])
def test_cached_guard_keeps_exact_r_min_and_accumulates_pages(owner_plan, cuda_device, monkeypatch,
                                                           side, permuted):
    plan = owner_plan()
    _populate_guard_pages(plan, cuda_device, permute_first=permuted)
    rows = _trace_guard_rows(monkeypatch)
    radius = torch.tensor(.05, device=cuda_device, dtype=torch.float64)
    if side:
        radius = torch.nextafter(radius, torch.full_like(radius, -float("inf") if side < 0 else float("inf")))
    positions = torch.tensor([[0., 0., 0.], [2., 0., 0.], [0., 0., 0.], [3., 0., 0.]],
                             device=cuda_device, dtype=torch.float64)
    positions[2, 0] = radius
    cell = torch.eye(3, device=cuda_device, dtype=torch.float64)[None]*10
    assert plan._fallback_reason(positions, cell) == ("short_bond" if side < 0 else None)
    # The second, safe page must not clear the first page's strict FP64 flag.
    assert rows == [2, 2]


def test_first_message_pages_keep_raw_primals_when_vjp_overwrites_its_reads():
    owner = DomainCapacity.__new__(DomainCapacity)
    owner.owned, owner.device = 3, torch.device("cpu")
    owner.first_message_cache = None
    owner._first_message_cache_enabled = True
    owner._page_cache = dict(enabled=True, retained_bytes=0, limit_bytes=1 << 20,
                             first_message_cache=False, first_message_bytes=0)
    exchange = _PageExchange(owner)
    page, other_page, same_shape_page = (SimpleNamespace(core=2), SimpleNamespace(core=1), SimpleNamespace(core=2))
    exchange.phase, exchange.page, exchange.ids = "projection", page, torch.tensor([2, 0, 4])
    original = torch.tensor([[10., 11.], [20., 21.], [999., 999.]], dtype=torch.float32)
    exchange.capacity_first_message(original)
    original.fill_(999.)
    exchange.page, exchange.ids = other_page, torch.tensor([1, 4])
    exchange.capacity_first_message(torch.tensor([[30., 31.], [888., 888.]], dtype=torch.float32))
    assert owner.first_message_cache.pages[id(page)].shape == (2, 2)
    assert owner.first_message_cache.pages[id(other_page)].shape == (1, 2)
    old_cache = weakref.ref(owner.first_message_cache)
    expected = torch.tensor([[10., 11.], [20., 21.]], dtype=torch.float32)

    exchange.page, exchange.ids = page, torch.tensor([2, 0, 4])
    exchange.phase = "first_vjp"
    gathered = exchange.capacity_first_message()
    torch.testing.assert_close(gathered, torch.tensor([[10., 11.], [20., 21.]], dtype=torch.float32), rtol=0, atol=0)
    gathered.fill_(-7.)
    torch.testing.assert_close(exchange.capacity_first_message(), expected, rtol=0, atol=0)
    exchange.phase = "last"
    exchange.capacity_first_message().zero_()
    torch.testing.assert_close(exchange.capacity_first_message(), expected, rtol=0, atol=0)

    exchange.phase = "projection"
    exchange.capacity_first_message(torch.tensor([[40., 41.], [50., 51.], [777., 777.]], dtype=torch.float32))
    exchange.phase = "first_vjp"
    # A repeated capture within one evaluation cannot replace its primal.
    torch.testing.assert_close(exchange.capacity_first_message(), expected, rtol=0, atol=0)
    exchange.phase, exchange.page = "projection", same_shape_page
    exchange.capacity_first_message(torch.tensor([[40., 41.], [50., 51.]], dtype=torch.float32))
    exchange.phase = "first_vjp"
    torch.testing.assert_close(exchange.capacity_first_message(), torch.tensor([[40., 41.], [50., 51.]],
                               dtype=torch.float32), rtol=0, atol=0)
    exchange.page = page
    torch.testing.assert_close(exchange.capacity_first_message(), expected, rtol=0, atol=0)

    # The controller finally retires this object; a later evaluation may
    # capture a new geometry under the same immutable page identity.
    owner.first_message_cache = None
    gc.collect()
    assert old_cache() is None
    exchange.phase = "projection"
    exchange.capacity_first_message(torch.tensor([[60., 61.], [70., 71.]], dtype=torch.float32))
    exchange.phase = "first_vjp"
    torch.testing.assert_close(exchange.capacity_first_message(), torch.tensor([[60., 61.], [70., 71.]],
                               dtype=torch.float32), rtol=0, atol=0)
    torch.testing.assert_close(gathered, torch.full((2, 2), -7., dtype=torch.float32), rtol=0, atol=0)


def test_optional_first_message_hook_accepts_an_old_owner_without_cache_fields():
    owner = DomainCapacity.__new__(DomainCapacity)
    exchange = _PageExchange(owner)
    exchange.phase = "projection"
    assert exchange.capacity_first_message(torch.ones(2, 2, dtype=torch.float32)) is None
    for phase in ("last", "first_vjp"):
        exchange.phase = phase
        assert exchange.capacity_first_message() is None
    assert "first_message_cache" not in owner.__dict__


def _retain_inactive_omat_page(owner, page, device):
    """Leave no reference to the inactive payload outside its retained state."""
    class Plan:
        pass

    ids = torch.tensor([0, 1], device=device)
    graph = _MutableGraph(torch.tensor([8, 12], device=device),
                          torch.tensor([0], device=device), torch.tensor([1], device=device),
                          torch.zeros(1, 3, device=device, dtype=torch.int32))
    graph._cell_cache = object()
    plan = Plan()
    plan.graph = graph
    backend = SimpleNamespace(graph=graph, plan=plan, owned_mask=None, exchange=None,
                              atom_offsets=None, total_offset=0.)
    state = PageTopologyState.capture(backend, ids)
    owner._page_states[id(page)] = state
    return tuple(weakref.ref(value) for value in (state, graph, plan, ids))


@pytest.mark.parametrize("side", [-1, 0, 1])
def test_omat_live_route_retires_inactive_cache_before_allocating_and_keeps_active_stage(
        cuda_device, monkeypatch, side):
    """Exercise the real radial branch and DomainExchange hook forwarding."""
    from mace_ictc.hp.periodic_graph import PeriodicGraph
    from mace_ictc.interfaces import omat_inference
    from mace_ictc.interfaces.omat_deferred_node import PageFirstNodeState
    from mace_ictc.models import generated_direction_harmonics as angular

    page, inactive_page = SimpleNamespace(core=1), SimpleNamespace(core=1)
    graph = PeriodicGraph._from_single_cell_half_bonds(
        torch.tensor([8, 12], device=cuda_device), torch.tensor([0], device=cuda_device),
        torch.tensor([1], device=cuda_device), torch.zeros(1, 3, device=cuda_device, dtype=torch.int32))
    # Match set_topology for a one-owner page with one halo atom. This
    # lightweight plan skips the constructor and has no full-local kernels.
    graph._owned_nodes = page.core
    graph._frozen_local = False
    plan = omat_inference.OMatInference.__new__(omat_inference.OMatInference)
    plan.graph = graph
    plan.frozen_local = graph._frozen_local
    plan.geometry = plan.direction_harmonics = None
    plan.model = SimpleNamespace(training=False, parameters=lambda: (),
        core=SimpleNamespace(ictd_fix_edge_lmax=0), interaction_scale=torch.ones((), device=cuda_device))
    plan.bank = SimpleNamespace(lower=.5)
    plan.energy_offsets = torch.zeros(2, device=cuda_device, dtype=torch.float64)
    owner = DomainCapacity.__new__(DomainCapacity)
    stage = owner.stage = _PageExchange(owner)
    stage.phase, stage.page = "last", page
    stage.ids = torch.tensor([0, 1], device=cuda_device)
    stage.field = torch.ones(2, 2, device=cuda_device)
    owner.projected = torch.full((2, 2), 7., device=cuda_device)
    exchange = DomainExchange(stage, page.core)
    owned_mask = torch.arange(graph.num_atoms, device=cuda_device) < page.core
    backend = owner.backend = SimpleNamespace(graph=graph, plan=plan, feature_exchange=stage,
        exchange=exchange, owned_mask=owned_mask, atom_offsets=None, total_offset=0.)
    owner._page_states = {id(page): PageTopologyState.capture(backend, stage.ids)}
    inactive_refs = _retain_inactive_omat_page(owner, inactive_page, cuda_device)
    owner._page_cache = dict(enabled=True, retained_bytes=4096, limit_bytes=1 << 20,
                             first_message_cache=True, first_message_bytes=8)
    owner._first_message_cache_enabled = owner._cached_guard_complete = True
    owner._page_cache_pending, owner._page_cache_probe_done = True, False
    owner.first_message_cache = PageMessageCache(16)
    owner.first_message_cache.capture(id(page), torch.ones(1, 2, device=cuda_device), 1)
    cache_ref = weakref.ref(owner.first_message_cache)
    owner.first_node_cache = {id(inactive_page): PageFirstNodeState().capture(
        torch.ones(1, 2, device=cuda_device), torch.ones(1, device=cuda_device, dtype=torch.float64))}
    owner._first_node_cache_enabled, owner._first_node_cache_limit = True, 16
    node_refs = tuple(weakref.ref(value) for value in (
        owner.first_node_cache[id(inactive_page)], owner.first_node_cache[id(inactive_page)]._features,
        owner.first_node_cache[id(inactive_page)]._energy0))
    active = (backend.graph, backend.plan, owner.projected, stage.field, stage.ids,
              stage.phase, stage.page, backend.exchange, backend.feature_exchange)
    events = []

    def assert_active_unchanged():
        current = (backend.graph, backend.plan, owner.projected, stage.field, stage.ids,
                   stage.phase, stage.page, backend.exchange, backend.feature_exchange)
        assert all(actual is expected for actual, expected in zip(current, active, strict=True))

    retire = stage.capacity_live_fallback

    def retire_before_live():
        events.append("retire")
        retire()

    stage.capacity_live_fallback = retire_before_live

    def live(vectors, radius, harmonics, feature_exchange):
        assert events == ["retire"]
        assert feature_exchange is exchange
        assert_active_unchanged()
        assert not owner._page_states and owner.first_message_cache is None
        assert not owner._first_message_cache_enabled and not owner._cached_guard_complete
        assert owner.first_node_cache is None and not owner._first_node_cache_enabled
        assert owner._first_node_cache_limit == 0
        assert not owner._page_cache_pending and owner._page_cache_probe_done
        assert not owner._page_cache["enabled"] and owner._page_cache["reason"] == "omat_live_radial"
        gc.collect()
        assert cache_ref() is None and all(reference() is None for reference in inactive_refs)
        assert all(reference() is None for reference in node_refs)
        events.append("live")
        return radius.sum().double().expand(graph.num_atoms)

    def table(radius, harmonics, *, feature_exchange):
        assert events == []
        assert feature_exchange is exchange
        assert_active_unchanged()
        assert len(owner._page_states) == 2 and owner.first_message_cache is cache_ref()
        assert owner._page_cache["enabled"] and owner._first_message_cache_enabled
        assert owner._first_node_cache_enabled and all(reference() is not None for reference in node_refs)
        events.append("table")
        return radius.sum().double().expand(graph.num_atoms)

    plan._live, plan.table_plan = live, table
    # The model kernels are irrelevant to this route/lifetime contract. Keep
    # real PeriodicGraph geometry and autograd through the FP32 radial branch.
    monkeypatch.setattr(angular, "_Harmonics", SimpleNamespace(apply=lambda direction, _: direction))
    monkeypatch.setattr(angular, "_plan", lambda direction, degree: None)
    monkeypatch.setattr(omat_inference, "_repulsion",
                        lambda model, radius, graph: radius.new_zeros(graph.num_atoms, dtype=torch.float64))
    radius = torch.tensor(.5, device=cuda_device, dtype=torch.float32)
    if side:
        radius = torch.nextafter(radius, torch.full_like(radius, -float("inf") if side < 0 else float("inf")))
    positions = torch.zeros(2, 3, device=cuda_device, dtype=torch.float32)
    positions[1, 0] = radius
    cell = torch.eye(3, device=cuda_device)[None]
    with pytest.raises(ValueError, match="Changed exchange ownership"):
        plan(positions, cell, owned_mask=owned_mask, feature_exchange=DomainExchange(stage, graph.num_atoms))
    assert events == []
    result = plan(positions, cell, owned_mask=owned_mask, feature_exchange=exchange)
    torch.testing.assert_close(result["energy"], radius.double()[None], rtol=0., atol=0.)
    assert result["forces"].shape == (2, 3)
    assert events == (["retire", "live"] if side < 0 else ["table"])
    assert_active_unchanged()


def test_cold_omat_cache_admission_waits_for_complete_primal_sweep_and_finally(
        owner_plan, cuda_device, monkeypatch):
    """Cold preparation cannot turn on a partially populated first-message bank."""
    from mace_ictc.hp import omat_page_cache_budget

    model = SimpleNamespace(atomic_numbers=torch.tensor([8, 12], device=cuda_device),
        core=SimpleNamespace(channels=2, interactions=[SimpleNamespace(tp=SimpleNamespace(_groups=[{"l2": 0}]))]))
    backend = SimpleNamespace(kind="omat", depth=2, exchange_widths=(2,), model=model,
                              feature_exchange=None, plan=None, ready=False)
    holder, metadata_queries, sweeps, callbacks, cache_refs, primals = {}, [], [], [], [], {}
    receipt = {"schema": "state_fixture_omat_workspace", "first_state_width": 2}
    run = [0]

    def metadata(backend, *, plan):
        owner = holder["owner"]
        metadata_queries.append((owner.stage.phase, backend.ready))
        if not backend.ready:
            return None
        # A retry with newly prepared metadata belongs after all three
        # sweeps and cleanup, never after only the first prepared page.
        assert owner.stage.phase is owner.stage.field is owner.stage.page is owner.stage.ids is None
        assert owner.first_message_cache is owner.projected is None
        return receipt

    monkeypatch.setattr(omat_page_cache_budget, "omat_page_cache_metadata", metadata)
    monkeypatch.setattr(omat_page_cache_budget, "omat_page_cache_working",
        lambda metadata, **options: (None if metadata is None else
            dict(schema=receipt["schema"], working_peak_bytes=4096, phase_peak_bytes={"fixture": 4096})))

    def set_topology(numbers, source, receiver, lattice, owned_count):
        graph = _MutableGraph(numbers, source, receiver, lattice)
        graph._species = (8, 12)
        backend.graph, backend.plan = graph, SimpleNamespace(graph=graph)
        backend.owned_mask = torch.arange(numbers.numel(), device=cuda_device) < owned_count
        backend.exchange = DomainExchange(backend.feature_exchange, owned_count)
        backend.atom_offsets, backend.total_offset = None, 0.

    def callback(values, adjoint):
        callbacks.append((run[0], adjoint))
        return values.clone()

    backend.set_topology = set_topology
    owner = owner_plan(backend=backend, device=cuda_device, first_message_cache="1", callback=callback)
    holder["owner"] = owner

    def evaluate(local, cell, numbers, total_energy, atomic_energy, stress):
        stage, page = owner.stage, owner.stage.page
        enabled = owner._first_message_cache_enabled
        sweeps.append((run[0], stage.phase, enabled))
        backend.graph._cell_cache = object()
        distance = (local[1] - local[0]).square().sum().sqrt().float()
        primal = torch.stack((distance, distance + 1.)).reshape(1, 2)
        if stage.phase == "projection":
            backend.ready = True
            primals[run[0], id(page)] = primal.clone()
            stage.capacity_first_message(primal)
            if owner.first_message_cache is not None:
                cache_refs.append(weakref.ref(owner.first_message_cache))
                assert owner.first_message_cache.pages[id(page)].shape == (page.core, primal.size(1))
            return stage(primal, False)
        saved = stage.capacity_first_message()
        if enabled:
            torch.testing.assert_close(saved, primals[run[0], id(page)], atol=0., rtol=0.)
            saved.fill_(-99.)
            torch.testing.assert_close(stage.capacity_first_message(), primals[run[0], id(page)], atol=0., rtol=0.)
        else:
            assert saved is None and owner.first_message_cache is None
        if stage.phase == "last":
            stage(local.new_zeros(local.size(0), owner.width, dtype=torch.float32), True)
        else:
            assert stage.phase == "first_vjp"
        return (0., local.new_zeros(local.size(0)), local.new_zeros(local.size(0), 3), None, True)

    backend.evaluate = evaluate
    positions = torch.tensor([[0., 0., 0.], [2., 0., 0.], [1., 0., 0.], [3., 0., 0.]],
                             device=cuda_device, dtype=torch.float64)
    cell = torch.eye(3, device=cuda_device, dtype=torch.float64)[None] * 10
    for iteration in range(3):
        run[0] = iteration
        if iteration == 2:
            positions = positions.clone()
            positions[2:, 0] += .25
        owner.evaluate(positions, cell, owner.graph._numbers, True, True, False)
        assert owner._page_cache["enabled"] and owner._first_message_cache_enabled
        assert owner.first_message_cache is owner.projected is owner.scalar_cache is None
        assert owner.stage.phase is owner.stage.field is owner.stage.page is owner.stage.ids is None
        assert all(state.graph._cell_cache is None for state in owner._page_states.values())
        gc.collect()
        assert all(reference() is None for reference in cache_refs)
        if iteration == 0:
            assert metadata_queries == [("projection", False), (None, True)]
            assert not cache_refs and not owner._page_states
    assert [enabled for iteration, phase, enabled in sweeps if iteration == 0] == [False] * 6
    assert [enabled for iteration, phase, enabled in sweeps if iteration > 0] == [True] * 12
    assert callbacks == [(iteration, adjoint) for iteration in range(3) for adjoint in (False, True)]
    for page in owner.pages:
        assert not torch.equal(primals[1, id(page)], primals[2, id(page)])


def test_first_message_allocation_failure_retires_temporary_controller_state(monkeypatch):
    owner = DomainCapacity.__new__(DomainCapacity)
    owner.device, owner.owned, owner.width = torch.device("cpu"), 2, 4
    owner.direct, owner.boundary_paged, owner._collective_fallback = False, False, None
    owner.defer_first_readout, owner.scalar_width = True, 2
    owner.scalar_cache, owner.first_message_cache, owner.projected = None, None, object()
    owner._first_message_cache_enabled = True
    owner._page_cache = dict(enabled=True, retained_bytes=0, limit_bytes=1 << 20,
                             first_message_cache=False, first_message_bytes=0)
    ids = torch.tensor([0, 1, 2])
    graph = _MutableGraph(torch.tensor([8, 8, 12]), torch.tensor([0, 1]), torch.tensor([2, 2]),
                          torch.zeros(2, 3, dtype=torch.int32))
    owner.graph = graph
    page = _Tile(ids, 2, graph._source, graph._receiver, graph._lattice)
    owner.pages, owner.stage = (page,), _PageExchange(owner)
    backend = SimpleNamespace(graph=graph, feature_exchange=owner.stage, _capacity_active_tile=page,
                              owned_mask=None, exchange=None, atom_offsets=None, total_offset=0., plan=None)
    owner.backend = backend
    owner._page_states = {id(page): PageTopologyState.capture(backend, ids)}
    primal = torch.ones(2, 8, dtype=torch.float32)

    def evaluate(*arguments):
        graph._cell_cache = object()
        owner.stage.capacity_first_message(primal)
        pytest.fail("The injected first-bank allocation must fail")

    backend.evaluate = evaluate
    native_empty, scalar_refs, cache_refs = torch.empty, [], []

    def allocate(*shape, **options):
        dimensions = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        result = native_empty(*shape, **options)
        if dimensions == (2, 2):
            scalar_refs.append(weakref.ref(result))
        return result

    monkeypatch.setattr(torch, "empty", allocate)

    def fail_capture(cache, key, values, owners):
        cache_refs.append(weakref.ref(cache))
        raise torch.OutOfMemoryError("injected first-message allocation failure")

    monkeypatch.setattr(PageMessageCache, "capture", fail_capture)
    with pytest.raises(torch.OutOfMemoryError, match="injected first-message"):
        owner.evaluate(torch.zeros(3, 3, dtype=torch.float64), torch.eye(3, dtype=torch.float64)[None],
                       graph._numbers, False, False, False)
    assert owner.scalar_cache is owner.first_message_cache is owner.projected is None
    assert owner.stage.field is owner.stage.page is owner.stage.ids is owner.stage.phase is None
    assert graph._cell_cache is None
    assert owner._page_cache["first_message_bytes"] == 0
    gc.collect()
    assert scalar_refs and all(reference() is None for reference in scalar_refs)
    assert cache_refs and all(reference() is None for reference in cache_refs)


def test_old_controller_exception_is_not_masked_by_new_optional_cleanup():
    class ActivationFailure(RuntimeError):
        pass

    owner = DomainCapacity.__new__(DomainCapacity)
    owner.direct, owner._collective_fallback = False, None
    owner.device, owner.owned, owner.width = torch.device("cpu"), 1, 2
    owner.graph = _HalfGraph(torch.tensor([8]), torch.empty(0, dtype=torch.long),
                             torch.empty(0, dtype=torch.long), torch.empty(0, 3, dtype=torch.int32))
    owner.defer_first_readout, owner.scalar_cache, owner.projected = False, None, object()
    owner.pages = (object(),)
    owner.stage = SimpleNamespace(phase=None, field=None, page=None, ids=None)

    def activate(page, positions):
        raise ActivationFailure("original activation failure")

    owner._activate = activate
    with pytest.raises(ActivationFailure, match="original activation"):
        owner.evaluate(torch.zeros(1, 3, dtype=torch.float64), torch.eye(3, dtype=torch.float64)[None],
                       owner.graph._numbers, False, False, False)
    assert owner.projected is owner.scalar_cache is owner.first_message_cache is None
    assert owner.stage.field is owner.stage.page is owner.stage.ids is owner.stage.phase is None


def _controller_with_retained_page():
    outer, inner = KokkosPeriodicHP.__new__(KokkosPeriodicHP), KokkosPeriodicHP.__new__(KokkosPeriodicHP)
    owner = DomainCapacity.__new__(DomainCapacity)
    owner.backend, owner.stage = inner, _PageExchange(owner)
    ids = torch.tensor([0, 2])
    page = _Tile(ids, 1, torch.tensor([0]), torch.tensor([1]), torch.zeros(1, 3, dtype=torch.int32))
    graph = _MutableGraph(torch.tensor([8, 12]), page.source, page.receiver, page.lattice)
    inner.graph, inner.kind, inner.native = graph, "ordinary", SimpleNamespace(_host_schedule=object())
    inner.feature_exchange, inner.exchange = owner.stage, DomainExchange(owner.stage, 1)
    inner.owned_mask, inner.atom_offsets, inner.total_offset, inner.plan = torch.tensor([True, False]), None, 0., None
    inner._capacity_active_tile = page
    state = PageTopologyState.capture(inner, ids)
    owner.pages, owner._page_states = (page,), {id(page): state}
    owner.graph = _HalfGraph(torch.tensor([8, 8, 12, 12]), torch.tensor([0, 1]), torch.tensor([2, 3]),
                             torch.zeros(2, 3, dtype=torch.int32))
    outer.execution_profile, outer._domain_capacity, outer.capacity_topology = "capacity", True, "cuda"
    outer._capacity_backend, outer._native_host_topology = inner, True
    outer._uses_native_domain_budget = lambda: False
    outer.graph, outer._capacity_plan = owner.graph, owner
    outer._capacity_pending, outer._domain_topology_dirty = (owner.graph._source,), False
    references = tuple(weakref.ref(value) for value in (owner, state, graph, ids))
    return outer, inner, references


def test_same_shape_topology_setter_discards_domain_pages_and_reclaims_old_state():
    outer, inner, references = _controller_with_retained_page()
    numbers, source, receiver = torch.tensor([8, 8, 12, 12]), torch.tensor([0, 1]), torch.tensor([3, 2])
    assert outer.graph.num_atoms == numbers.numel() and outer.graph.num_bonds == source.numel()
    outer.set_topology(numbers, source, receiver, torch.zeros(2, 3, dtype=torch.int32), owned_count=2)
    assert outer._capacity_plan is None and outer._domain_topology_dirty
    assert inner.graph is None and inner._capacity_active_tile is None
    assert inner.native._host_schedule is None
    torch.testing.assert_close(outer.graph._receiver, torch.tensor([3, 2]), rtol=0, atol=0)
    gc.collect()
    assert all(reference() is None for reference in references)
