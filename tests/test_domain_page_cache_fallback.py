"""A live exact fallback retires optional caches until topology is rebuilt.

Run in the remote batch suite. CPU toy operators exercise the real controller
and backend retirement methods; they do not assert model numerical accuracy.
"""

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

from mace_ictc.hp.capacity import _HalfGraph, _Tile
from mace_ictc.hp.domain_capacity import DomainCapacity, _PageExchange, _RankTransport
from mace_ictc.hp.domain_page_cache import PageTopologyState
from mace_ictc.interfaces.ghost_features import DomainExchange
from mace_ictc.interfaces.lammps_periodic_hp import KokkosPeriodicHP


def _cache_empty(value):
    return value is None or isinstance(value, dict) and not value


class _Graph:
    def __init__(self, numbers, source, receiver, lattice):
        self._numbers, self._source = numbers, source
        self._receiver, self._lattice = receiver, lattice
        self._cell_cache = None

    @property
    def num_atoms(self):
        return self._numbers.numel()


class _Backend(KokkosPeriodicHP):
    """Only topology installation/operators are toy; retirement is production."""

    def __init__(self, stage):
        self.kind, self.depth = "ordinary", 2
        self.feature_exchange = stage
        self.native = SimpleNamespace(_host_schedule=None)
        self.graph, self.owned_mask, self.atom_offsets = None, None, None
        self.total_offset, self.exchange, self._capacity_active_tile = 0., None, None
        self.coefficients = object()
        direct = SimpleNamespace(_virial_cache=None, _packed_species_rows_cache=None,
                                 _direct_plan=None, coefficients=self.coefficients)
        self.plan = SimpleNamespace(_virial_cache=None, _packed_species_rows_cache=None,
                                    _direct_plan=direct, coefficients=self.coefficients)
        self.trace, self.topology_sizes, self.exact_graph_ref = [], [], None

    def set_topology(self, numbers, source, receiver, lattice, owned_count, **options):
        # This is the same release called by KokkosPeriodicHP.set_topology.
        # No test-specific clearing of direct-plan or native caches occurs.
        self._release_domain_plan(force=True)
        self.graph = _Graph(numbers.clone(), source, receiver, lattice)
        self.owned_mask = torch.arange(numbers.numel()) < owned_count
        self.atom_offsets = torch.zeros(numbers.numel(), dtype=torch.float64)
        self.exchange = DomainExchange(self.feature_exchange, owned_count)
        self.topology_sizes.append(numbers.numel())

    def evaluate(self, positions, cell, numbers, total_energy, atomic_energy, stress,
                 *, _page_device_output=False):
        rows = self.graph.num_atoms
        projected = torch.ones(rows, 1, dtype=torch.float32)
        if isinstance(self.feature_exchange, _RankTransport):
            self.trace.append("direct")
            self.exchange(projected, False)
            self.exchange(torch.zeros_like(projected), True)
            # Exact stress inference caches a graph in the direct-plan chain.
            # Both graph and packed-row caches must retire on return to pages.
            self.plan._direct_plan._virial_cache = (self.graph, 1, object())
            self.plan._direct_plan._packed_species_rows_cache = (self.graph._numbers, object())
            self.plan._packed_species_rows_cache = (self.graph._numbers, object())
            self.native._host_schedule = SimpleNamespace(graph=self.graph)
            self.exact_graph_ref = weakref.ref(self.graph)
        else:
            stage = self.feature_exchange
            self.trace.append(stage.phase)
            assert stage.capacity_first_message() is None
            if stage.phase == "projection":
                # A retired bank must remain off, even though every fresh page
                # exposes a valid FP32 first message on the recovery call.
                stage.capacity_first_message(torch.ones(stage.page.core, 4))
                assert _cache_empty(stage.owner.first_message_cache)
                stage.capacity_capture_scalar(projected)
                self.exchange(projected, False)  # raises _ProjectionReady
                pytest.fail("Projection must stop at its owner boundary")
            if stage.phase == "last":
                self.exchange(projected, False)
                self.exchange(torch.zeros_like(projected), True)
            else:
                assert stage.phase == "first_vjp"
                assert stage.capacity_gradient().shape == (stage.page.core, 1)
        virial = torch.zeros(1, 3, 3, dtype=torch.float64) if stress else None
        return (0., torch.zeros(rows, dtype=torch.float64),
                torch.zeros(rows, 3, dtype=torch.float32), virial, True)


def _owner_with_cached_pages():
    owner = DomainCapacity.__new__(DomainCapacity)
    owner.device, owner.owned, owner.width, owner.scalar_width = torch.device("cpu"), 2, 1, 1
    owner.direct, owner.boundary_paged, owner.defer_first_readout = False, False, True
    owner.state_storage = "device"
    owner.scalar_cache = owner.first_message_cache = owner.projected = None
    owner._last_fallback, owner._direct_topology_active = None, False
    owner._page_cache_pending, owner._page_cache_probe_done = False, True
    owner._first_message_cache_enabled = owner._cached_guard_complete = True
    owner._page_cache = dict(enabled=True, reason="complete_topologies_fit", retained_bytes=1024,
                             limit_bytes=1 << 20, first_message_cache=True, first_message_bytes=0)
    source, receiver = torch.tensor([0, 1]), torch.tensor([2, 3])
    lattice = torch.zeros(2, 3, dtype=torch.int32)
    owner.graph = _HalfGraph(torch.tensor([8, 8, 12, 12]), source, receiver, lattice)
    owner.pages = tuple(_Tile(torch.tensor(ids), 1, torch.tensor([0]), torch.tensor([1]),
                              torch.zeros(1, 3, dtype=torch.int32)) for ids in ([0, 2], [1, 3]))
    owner.stage, owner.transport = _PageExchange(owner), _RankTransport(owner)
    owner.backend = _Backend(owner.stage)
    owner._page_states = {}
    for page in owner.pages:
        owner.backend.set_topology(owner.graph._numbers[page.nodes], page.source,
                                   page.receiver, page.lattice, page.core)
        owner.backend._capacity_active_tile = page
        owner._page_states[id(page)] = PageTopologyState.capture(owner.backend, page.nodes)
    callbacks = []

    def exchange(values, adjoint):
        callbacks.append("R" if adjoint else "F")
        return values.clone()

    def no_readmission(**options):
        pytest.fail("An exact fallback must disable cache retry until topology rebuild")

    owner.callback, owner._prepare_page_cache = exchange, no_readmission
    # The strict GPU r_min predicate has its own tests. Inject only its result
    # here, to isolate cache retirement and recovery without a neighbor rebuild.
    owner._fallback_reason = lambda positions, cell: "short_bond" if positions[2, 0].item() < .05 else None
    return owner, callbacks


@pytest.mark.parametrize("stale_bank", [False, True])
def test_exact_fallback_then_distance_recovery_keeps_optional_caches_retired(monkeypatch, stale_bank):
    owner, callbacks = _owner_with_cached_pages()
    graph, pages, coefficients = owner.graph, owner.pages, owner.backend.coefficients
    cached_graphs = tuple(weakref.ref(state.graph) for state in owner._page_states.values())
    bank_reference = None
    if stale_bank:
        # Also cover defensive retirement when a caller supplies old optional
        # storage; the normal completed-step state has first_message_cache=None.
        owner.first_message_cache = torch.ones(owner.owned, 4)
        owner._page_cache["first_message_bytes"] = owner.owned*4*4
        bank_reference = weakref.ref(owner.first_message_cache)
    native_empty = torch.empty
    bank_allocations = []

    def allocate(*shape, **options):
        dimensions = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        if dimensions == (owner.owned, 4):
            bank_allocations.append(dimensions)
        return native_empty(*shape, **options)

    monkeypatch.setattr(torch, "empty", allocate)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: SimpleNamespace(synchronize=lambda: None))
    positions = torch.zeros(4, 3, dtype=torch.float64)
    positions[2, 0], positions[3, 0] = .01, 2.
    cell = torch.eye(3, dtype=torch.float64)[None]

    owner.evaluate(positions, cell, graph._numbers, True, True, True)
    assert owner.backend.trace == ["direct"]
    assert not owner._page_states and _cache_empty(owner.first_message_cache)
    assert not owner._first_message_cache_enabled and not owner._page_cache_pending
    assert not owner._cached_guard_complete
    assert not owner._page_cache["enabled"] and not owner._page_cache["first_message_cache"]
    assert owner._page_cache["limit_bytes"] == owner._page_cache["first_message_bytes"] == 0
    assert owner._page_cache["reason"] == "exact_fallback"
    gc.collect()
    assert all(reference() is None for reference in cached_graphs)
    if bank_reference is not None:
        assert bank_reference() is None

    # Recover the same neighbor list, then evaluate it twice. Cache admission
    # and stale direct-graph metadata must not survive through either call.
    positions[2, 0] = 1.
    for _ in range(2):
        owner.evaluate(positions, cell, graph._numbers, True, True, True)
        assert owner.graph is graph and owner.pages is pages
        assert not owner._direct_topology_active
        assert not owner._page_states and _cache_empty(owner.first_message_cache)
        assert not owner._first_message_cache_enabled and not owner._page_cache_pending
        assert owner._page_cache["limit_bytes"] == 0
        assert owner.scalar_cache is owner.projected is None
        assert owner.stage.phase is owner.stage.page is owner.stage.ids is owner.stage.field is None
        assert owner.backend.native._host_schedule is None
        assert owner.backend.plan._packed_species_rows_cache is None
        assert owner.backend.plan._direct_plan._packed_species_rows_cache is None
        assert owner.backend.plan._direct_plan._virial_cache is None
        assert owner.backend.plan.coefficients is owner.backend.plan._direct_plan.coefficients is coefficients
    assert not bank_allocations
    assert callbacks == ["F", "R"]*3
    assert owner.backend.trace == ["direct"]+["projection", "projection", "last", "last",
                                                     "first_vjp", "first_vjp"]*2
    gc.collect()
    assert owner.backend.exact_graph_ref() is None
