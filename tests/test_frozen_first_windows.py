# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Bounded ordinary species windows against the original dense interpolation."""

import gc
from types import SimpleNamespace
import weakref

import pytest
import torch

pytest.importorskip("triton")
from mace_ictc.hp.periodic_graph import PeriodicGraph
from mace_ictc.models.periodic import frozen_first_moments as moments
from mace_ictc.models.periodic import frozen_first_windows as windows
from mace_ictc.models.periodic.frozen_inference import FrozenInference
from test_frozen_first_moments import _cuda, _fixture, _original_table, _reference


_VOCABULARY = (19, 15, 3, 2, 16, 8, 1, 6, 7, 5)


def _graph(device, edges, *, alternate=False, short_sender=False):
    # Eight active elements in a different order from the model. The first
    # five receivers omit all but two species, including singletons in the halo.
    z = [3, 15, 3, 3, 15, 6, 3, 8, 15, 1, 2, 3, 15, 3, 3, 7, 16, 3, 15, 3, 3, 3, 15]
    if alternate:
        z = [19 if a == 1 else 5 if a == 7 else a for a in z]
    if short_sender:
        z = [3 if a == 7 else a for a in z]
    numbers = torch.tensor(z, device=device)
    i = torch.arange(edges, device=device)
    s, t = (7*i+1) % (len(z)-1), (13*i+3) % (len(z)-1)
    t[:66] = 0
    t[2] = s[2]
    lattice = torch.zeros(edges, 3, device=device, dtype=torch.int32)
    lattice[2, 0] = 1
    return PeriodicGraph._from_single_cell_half_bonds(numbers, s, t, lattice)


def test_storage_bound_is_independent_of_vocabulary_and_atom_count():
    table = SimpleNamespace(first=torch.empty(768, 4, 64, device="meta"), intervals=768, degree=3)
    model = SimpleNamespace(channels=64, ictd_fix_edge_lmax=3,
        node_embedding=SimpleNamespace(weight=torch.empty(64, 89, device="meta")))
    for species in (3, 4, 8, 89):
        model.atomic_numbers = tuple(range(1, species+1))
        cost = windows.fallback_bytes(model, table)
        assert cost == (0 if species == 3 else 8 << 20)
        assert cost <= 4*species**2*768*4*4*64
    args = 65, 137, 69, 3
    first = windows.window_size(*args, 8, 50000, 32768, 8 << 20)
    assert first == windows.window_size(*args, 89, 1 << 23, 32768, 8 << 20)
    assert first.senders <= 4 and first.peak <= 8 << 20
    assert first.peak == (first.base + max(first.setup, first.weights+first.runtime) + 511)//512*512
    one = windows.window_size(*args, 1, 1, 1, 8 << 20)
    assert windows.window_size(*args, 89, 1 << 23, 32768, one.peak-1) is None
    fit = windows.window_size(*args, 89, 1 << 23, 32768, one.peak)
    assert fit.senders == 1 and fit.cap == 1


def _check(plan, model, table, specs, graph, receivers):
    n, e, device = graph.num_atoms, graph.num_bonds, graph.device
    c, hd = model.channels, (model.ictd_fix_edge_lmax+1)**2
    rng = torch.Generator(device=device).manual_seed(9458)

    def rand(*shape):
        return .1*torch.randn(*shape, device=device, generator=rng)

    x, y, initial = rand(e), rand(e, hd), rand(e)
    seed = rand(n, hd*c)
    seed[receivers:].zero_()
    index = (torch.arange(e, device=device)%8-1).int()
    index[147:] = -1
    expected = _reference(graph, model, _original_table(model, table, specs), x, index, y, seed, initial)
    result = x.new_full((n+1, hd*c), -31.)
    out = result[:receivers].fill_(float("nan"))
    dy, dr = y.new_full(y.shape, float("nan")), initial.clone()
    plan.forward(x, index, y, out)
    plan.adjoint(x, index, y, seed[:receivers], dy, dr)
    for actual, target in ((out, expected[0][:receivers]), (dy, expected[1]), (dr, expected[2])):
        error = (actual.double()-target.double()).abs().amax()
        limit = 32*torch.finfo(torch.float32).eps*target.double().abs().amax().clamp_min(1.)
        assert error <= limit, (error, limit)
    assert (result[receivers:] == -31.).all()
    inactive = (index < 0) | ((graph._source >= receivers) & (graph._receiver >= receivers))
    assert not dy[inactive].any() and torch.equal(dr[inactive], initial[inactive])
    if receivers == n:
        assert not out[-1].any()
    else:
        cross = ((graph._source < receivers) ^ (graph._receiver < receivers)) & (index >= 0)
        assert dy[cross].abs().max() > 0 and not torch.equal(dr[cross], initial[cross])
    with pytest.raises(ValueError, match="overlap"):
        plan.adjoint(x, index, y, seed[:receivers], y, dr)


@pytest.mark.parametrize("c,degree,width,radial,depth", [
    (33, 1, 31, 5, 3), (65, 2, 69, 7, 4), (64, 3, 64, 3, 2), (128, 3, 64, 3, 4),
])
@torch.no_grad()
def test_full_and_capacity_windows(c, degree, width, radial, depth):
    device = _cuda()
    model, table, specs, odd = _fixture(device, c, 1, degree, depth, width, radial,
                                        atomic_numbers=_VOCABULARY)
    graph = _graph(device, 147)
    args = model, table, specs, odd, graph
    plan = moments.prepare(*args, page=3)
    assert plan.species == 8 and plan.sender_window == 4 and plan.cap == 3
    assert plan.planned_bytes == moments.full_workspace_bytes(model, table, graph, page=3)
    assert plan.retained_bytes == 0 and not any(torch.is_tensor(v) for v in vars(plan).values())
    assert plan.elements == tuple(model.atomic_numbers.index(z) for z in graph._species)
    _check(plan, model, table, specs, graph, graph.num_atoms)
    other = _graph(device, 147, alternate=True)
    assert not plan.matches(other, plan.stream)
    assert not plan.matches(graph, torch.cuda.Stream(device=device))
    ref = weakref.ref(graph)
    del graph, args
    gc.collect()
    assert ref() is None and plan.graph is None
    other._frozen_local = False
    other._owned_nodes = other.num_atoms
    # The available bytes can shrink below one normal sender block.
    tiny = windows.window_size(c, c, width, degree, 1, 2, 2, 8 << 20)
    args = model, table, specs, odd, other
    assert moments.prepare(*args, capacity_complete=True, window_bytes=0) is None
    local = moments.prepare(*args, page=2, capacity_complete=True, window_bytes=tiny.peak)
    assert local.sender_window == 1 and local.cap == 2 and local.planned_bytes <= tiny.peak
    _check(local, model, table, specs, other, other.num_atoms)


@pytest.mark.parametrize("degree,width,radial", [(2, 69, 7), (3, 64, 3)])
@torch.no_grad()
def test_owned_prefix_includes_rare_halo_senders(degree, width, radial):
    device = _cuda()
    if torch.cuda.get_device_capability(device) != (8, 0):
        pytest.skip("Rolling first moments target SM80")
    model, table, specs, odd = _fixture(device, 65, 1, degree, 4, width, radial,
                                        atomic_numbers=_VOCABULARY)
    graph, owned = _graph(device, 32768), 5
    graph._frozen_local, graph._owned_nodes = False, owned
    _, full = graph._model_species(model.atomic_numbers)
    rows = FrozenInference._receiver_rows(graph, full, owned)
    plan = moments.prepare_prefix(model, table, specs, odd, graph, owned, rows=rows, page=2)
    assert plan is not None and plan.folded and plan.receivers == sum(plan.counts) == owned
    assert sum(n > 0 for n in plan.counts) == 2
    assert plan.planned_bytes <= plan.budget_bytes == 4*(degree+1)**2*graph.num_bonds
    _check(plan, model, table, specs, graph, owned)
    assert moments.prepare_prefix(model, table, specs, odd, graph, owned, scratch_bytes=0) is None


@torch.no_grad()
def test_short_sender_tail_and_independent_embedding_width():
    device = _cuda()
    model, table, specs, odd = _fixture(device, 33, 1, 3, 3, 64, 3, atomic_numbers=_VOCABULARY)
    with torch.random.fork_rng(devices=[device.index]):
        torch.manual_seed(164)
        model.node_embedding = torch.nn.Linear(len(_VOCABULARY), 17, bias=False, device=device)
        model.interactions[0].linear_up.adapters["0"] = torch.nn.Linear(17, 33, bias=True, device=device)
    model.eval().requires_grad_(False)
    graph = _graph(device, 147, short_sender=True)
    plan = moments.prepare(model, table, specs, odd, graph, page=4)
    assert plan.species == 7 and plan.sender_window == 4
    _check(plan, model, table, specs, graph, graph.num_atoms)


@torch.no_grad()
def test_reserved_workspace_orders_cross_stream_reuse_after_exception():
    device = _cuda()
    model, table, specs, odd = _fixture(device, 65, 1, 3, 3, 64, 3, atomic_numbers=_VOCABULARY)
    graph = _graph(device, 147)
    native = FrozenInference.__new__(FrozenInference)
    native.table, native._c64_model_ref = table, weakref.ref(model)
    native._c64_first_specs, native._c64_first_odd, native._c64_first_page = specs, odd, 0
    native.first_arena_bytes = windows.fallback_bytes(model, table)
    arena = native._first_arena = windows.FirstArena(table.first, native.first_arena_bytes)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream), pytest.raises(RuntimeError, match="injected"):
        with arena.borrow(stream) as storage:
            storage.fill_(13.)
            raise RuntimeError("injected")
    with arena.borrow(torch.cuda.current_stream(device)) as storage:
        assert (storage == 13.).all()
    plan = native._bounded_first(graph, graph.num_atoms)
    assert plan.planned_bytes <= native.first_arena_bytes
    _check(plan, model, table, specs, graph, graph.num_atoms)
    # An empty ownership prefix contributes no angular gradient and must
    # preserve the radial seed from the remaining interactions.
    empty = native._bounded_first(graph, 0)
    e = graph.num_bonds
    x, index = torch.zeros(e, device=device), torch.zeros(e, device=device, dtype=torch.int32)
    y = x.new_zeros(e, 16)
    flat, dy, dr = x.new_empty(0, 65*16), torch.ones_like(y), torch.ones_like(x)
    empty.forward(x, index, y, flat)
    empty.adjoint(x, index, y, flat, dy, dr)
    assert not dy.any() and (dr == 1.).all()
    ref = weakref.ref(storage)
    del storage, plan, empty, native, arena
    gc.collect()
    assert ref() is None
