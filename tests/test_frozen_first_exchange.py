# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""First-message lifetime and domain callback checks for ordinary D2."""
from types import SimpleNamespace
import weakref

import pytest
import torch

triton = pytest.importorskip("triton")

from mace_ictc.hp.domain_capacity import _BoundaryPageExchange, _PageExchange, _RankTransport
from mace_ictc.hp.domain_page_cache import PageMessageCache
from mace_ictc.hp.periodic_graph import PeriodicGraph
from mace_ictc.interfaces.ghost_features import DomainExchange
from mace_ictc.interfaces.layer_prefix import DependencyPrefix
from mace_ictc.models.periodic.frozen_first_exchange import (
    prepare_exchange, restore_exchange_table, stage_budget,
)
from mace_ictc.models.periodic.frozen_first_windows import FirstArena
from mace_ictc.models.periodic.frozen_inference import FrozenInference, _project_first_harmonics
from test_frozen_first_moments import _cuda, _fixture, _original_table, _reference
from test_frozen_first_windows import _VOCABULARY


class _Owner:
    _last_fallback = None
    _first_message_cache_enabled = True
    first_message_cache = None


@pytest.mark.parametrize("exchange,depth,page,existing,channels,elements,intervals,restore", [
    (False, 2, 32768, False, 64, 8, 768, False),
    (False, 2, 0, False, 64, 8, 768, True),
    (False, 4, 0, False, 219, 8, 768, True),
    (False, 4, 32768, False, 219, 8, 768, False),
    (True, 3, 0, False, 256, 8, 768, True),
    (True, 3, 32768, False, 64, 8, 768, False),
    (True, 2, 32768, True, 64, 8, 768, False),
    (False, 2, 0, True, 64, 8, 768, False),
    (True, 2, 32768, False, 64, 8, 768, True),
    (True, 2, 32768, False, 128, 8, 768, True),
    (True, 2, 32768, False, 256, 8, 1024, True),  # exactly 1 GiB
    (True, 2, 32768, False, 256, 8, 1025, False),
    (False, 3, 0, False, 256, 8, 1025, False),
    (True, 2, 32768, False, 64, 89, 768, False),
    (False, 2, 0, False, 64, 89, 768, False),
])
def test_domain_table_residency_before_capacity_snapshot(
        monkeypatch, exchange, depth, page, existing, channels, elements, intervals, restore):
    from mace_ictc.models.periodic import frozen_inference

    original = object() if existing else None
    native = SimpleNamespace(first_table=original, _first_arena=_Owner(), first_arena_bytes=8 << 20,
                             _c64_first_page=page)
    arena = weakref.ref(native._first_arena)
    weight = SimpleNamespace(element_size=lambda: 4)
    model = SimpleNamespace(interactions=range(depth), node_embedding=SimpleNamespace(weight=weight),
                            atomic_numbers=range(elements), channels=channels)
    plan = SimpleNamespace(model=model, _native_inference=native, _first_specs=tuple(range(4)),
                           _radial=SimpleNamespace(intervals=intervals, degree=3))
    result = object()

    def build(table, core, specs):
        assert restore and not torch.is_grad_enabled()
        assert table is plan._radial and core is model and specs is plan._first_specs
        assert native._first_arena is None and arena() is None and native.first_arena_bytes == 0
        return result

    monkeypatch.setattr(frozen_inference, "_prepared_radial", build)
    restore_exchange_table(plan, object() if exchange else None)
    if restore:
        assert native.first_table is result and native._first_arena is None
        assert native.first_arena_bytes == 0
    else:
        assert native.first_table is original and native._first_arena is arena() is not None
        assert native.first_arena_bytes == 8 << 20


def _exchange(kind, phase="projection", receivers=12288, *, defer=True, boundary=False):
    owner = _Owner()
    owner.owned = receivers
    owner.defer_first_readout = defer
    owner.direct = kind is _RankTransport
    callback = kind(owner)
    if owner.direct:
        owner.transport = callback
    else:
        owner.stage = callback
        callback.phase = phase
        callback.page = (SimpleNamespace(core=receivers//2, layer_atoms=(receivers, receivers//2))
                         if boundary else SimpleNamespace(core=receivers, layer_atoms=()))
    return owner, DomainExchange(callback, receivers)


def _budget(exchange, *, receivers=12288, edges=16384, nodes=16384):
    return stage_budget(exchange, receivers=receivers, nodes=nodes, edges=edges,
                        state_width=256, arena_bytes=8 << 20)


@pytest.mark.parametrize("kind,phase,defer,boundary,eligible", [
    (_PageExchange, "projection", True, False, True),
    (_PageExchange, "last", True, False, False),
    (_PageExchange, "last", False, False, True),
    (_PageExchange, "first_vjp", True, False, True),
    (_PageExchange, "first_vjp", False, False, True),
    (_BoundaryPageExchange, "projection", False, False, True),
    (_BoundaryPageExchange, "last", False, True, True),
    (_BoundaryPageExchange, "first_vjp", False, False, True),
    (_BoundaryPageExchange, "first_vjp", False, True, False),
    (_PageExchange, "inactive", False, False, False),
    (_RankTransport, None, False, False, True),
])
def test_exchange_phases_only_borrow_the_first_state(kind, phase, defer, boundary, eligible):
    owner, exchange = _exchange(kind, phase, defer=defer, boundary=boundary)
    assert _budget(exchange) == (4*12288*256 if eligible else 0)
    assert _budget(exchange, nodes=12288) == (4*12288*256 if eligible else 0)
    assert _budget(exchange, edges=16383) == (4*12288*256-4*16383 if eligible else 0)
    owner._last_fallback = "short_bond"
    assert _budget(exchange) == 0


def test_no_loan_on_unknown_callback_inactive_page_or_unowned_rows():
    class External(_PageExchange):
        pass

    owner, exchange = _exchange(External)
    assert _budget(exchange) == 0
    assert _budget(DomainExchange(lambda x, reverse: x, 12288)) == 0
    assert _budget(DependencyPrefix(12288)) == 0
    owner, exchange = _exchange(_PageExchange)
    # Full receiver workspace with a shorter owner-only return gather.
    assert _budget(exchange, receivers=16384) == 0
    assert _budget(exchange, edges=0) == 0
    assert _budget(exchange.callback) == 0
    owner.stage.page = None
    assert _budget(exchange) == 0
    for rows in (0, 8192):
        owner, exchange = _exchange(_RankTransport, receivers=rows)
        assert _budget(exchange, receivers=rows) == 0
    owner, exchange = _exchange(_RankTransport, receivers=8193)
    assert _budget(exchange, receivers=8193, edges=512) == 0
    assert _budget(exchange, receivers=8193, edges=16384) == 4*8193*256


@pytest.mark.parametrize("edges", [12341, 16387])
@torch.no_grad()
def test_nonfolded_projection_and_cached_first_vjp_with_halo_senders(edges):
    device = _cuda()
    model, table, specs, odd = _fixture(device, 64, 1, 3, 2, 64, 3, atomic_numbers=_VOCABULARY)
    receivers = 9216
    n = receivers+3
    numbers = torch.tensor(([3, 15, 6, 2, 8]*1844)[:receivers]+[1, 7, 16], device=device)
    i = torch.arange(edges, device=device)
    src, dst = i % n, (13*i+3) % receivers
    lattice = torch.zeros(edges, 3, device=device, dtype=torch.int32)
    lattice[src == dst, 0] = 1
    graph = PeriodicGraph._from_single_cell_half_bonds(numbers, src, dst, lattice)
    graph._owned_nodes, graph._frozen_local = receivers, False
    native = FrozenInference.__new__(FrozenInference)
    native.table, native._c64_model_ref = table, weakref.ref(model)
    native.first_table = None
    native._c64_first_specs, native._c64_first_odd, native._c64_first_page = specs, odd, 32768
    native.first_arena_bytes = 8 << 20
    native._first_arena = FirstArena(table.first, native.first_arena_bytes)
    native.first_map = SimpleNamespace(input_size=256)
    native.circuits = (SimpleNamespace(output_size=256), object())
    owner, exchange = _exchange(_PageExchange, receivers=receivers)
    owner._page_cache = {}
    owner.first_message_cache = PageMessageCache(4*receivers*16*64)
    plan = prepare_exchange(native, graph, receivers, exchange)
    budget = 4*receivers*256-(4*edges if edges < 16384 else 0)
    assert native.first_arena_bytes < plan.planned_bytes <= plan.budget_bytes == budget
    assert not plan.folded and not getattr(plan, "consume_first", False)
    assert plan._arena is None and plan.retained_bytes == 0
    assert plan.cap > native._bounded_first(graph, receivers).cap
    gen = torch.Generator(device=device).manual_seed(844)

    def rand(*shape):
        return .1*torch.randn(*shape, device=device, generator=gen)

    q = torch.cat([basis.flatten() for _, _, basis in specs])

    def rotate(x, reverse):
        out = torch.empty_like(x)
        _project_first_harmonics[(triton.cdiv(edges, 128),)](x, q, out, edges, 3, reverse, 128)
        return out

    x, y, initial = rand(edges), rand(edges, 16), rand(edges)
    index = (i % 8 - 1).int()
    rotated = rotate(y, False)
    seed = rand(n, 16*64)
    seed[receivers:].zero_()
    ref, ref_dy, ref_dr = _reference(graph, model, _original_table(model, table, specs),
                                      x, index, rotated, seed, initial)
    first = torch.empty_like(seed[:receivers])
    plan.forward(x, index, rotated, first)
    exchange.capacity_first_message(first)
    owner.stage.phase = "last"
    assert prepare_exchange(native, graph, receivers, exchange) is None
    owner.stage.phase = "first_vjp"
    replay = prepare_exchange(native, graph, receivers, exchange)
    assert replay.planned_bytes == plan.planned_bytes and not replay.folded
    # The circuit overwrites the independently gathered primal with its VJP.
    # This helper must preserve that cotangent and the retained cache entry.
    field = exchange.capacity_first_message()
    assert torch.equal(first, field)
    field.copy_(seed[:receivers])
    dy, dr = torch.empty_like(y), initial.clone()
    replay.adjoint(x, index, rotated, field, dy, dr)
    assert torch.equal(exchange.capacity_first_message(), first)
    assert torch.equal(field, seed[:receivers])
    for actual, expected in ((first, ref[:receivers]), (rotate(dy, True), rotate(ref_dy, True)),
                             (dr, ref_dr)):
        error = (actual.double()-expected.double()).abs().amax()
        limit = 32*torch.finfo(torch.float32).eps*expected.double().abs().amax().clamp_min(1.)
        assert error <= limit, (error, limit)
    halo = (src >= receivers) & (index >= 0)
    assert dy[halo].abs().max() > 0 and not torch.equal(dr[halo], initial[halo])
    assert torch.equal(dr[index < 0], initial[index < 0]) and not dy[index < 0].any()
