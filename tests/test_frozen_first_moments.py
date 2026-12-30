# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Frozen scalar-to-harmonic first layer against the original folded-table path."""

import gc
from types import SimpleNamespace
import weakref

import pytest
import torch

triton = pytest.importorskip("triton")

from mace_ictc.hp.periodic_graph import PeriodicGraph
from mace_ictc.models.periodic import frozen_first_moments as moments


def _cuda():
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("Requires NVIDIA CUDA SM80+")
    from mace_ictc.models.fp32_policy import strict_fp32

    strict_fp32()
    return torch.device("cuda", torch.cuda.current_device())


def _graph(device, species, edges=147):
    # Empty species groups on some pages, a high-degree receiver crossing
    # two warp boundaries, both orientations of a periodic self image, and
    # an isolated final receiver.
    labels = [0, 0, 0, 0, 0, 1, 2, 2, 1, 1, 2, 0, 0, 1, 2, 0, 0, 2, 1]
    numbers = torch.tensor([(3, 15, 16, 8)[v % species] for v in labels], device=device)
    if species == 4:
        numbers[-1] = 8
    edge = torch.arange(edges, device=device)
    source, target = (edge*7+1) % 18, (edge*11+3) % 18
    target[:71] = 0
    target[2] = source[2]
    lattice = torch.zeros((len(edge), 3), dtype=torch.int32, device=device)
    lattice[2, 0] = 1
    return PeriodicGraph._from_single_cell_half_bonds(numbers, source, target, lattice)


def _fixture(device, channels, hidden, degree, depth, width, order, *, atomic_numbers=(1, 3, 8, 15, 16)):
    from mace_ictc.models.pure_cartesian_ictd_fix import ICTDResidualInteractionBlock

    with torch.random.fork_rng(devices=[device.index]):
        torch.manual_seed(61643)
        model = torch.nn.Module()
        model.channels, model.lmax, model.ictd_fix_edge_lmax = channels, hidden, degree
        model.atomic_numbers = atomic_numbers
        model.node_embedding = torch.nn.Linear(len(atomic_numbers), channels, bias=False)
        layer = ICTDResidualInteractionBlock(channels=channels, lmax=degree, input_lmax=0, target_lmax=degree,
            num_elements=len(atomic_numbers), number_of_basis=8, internal_compute_dtype=torch.float32,
            use_self_connection=False, freeze_conv_tp_weight=True, avg_num_neighbors=11.)
        # Isolate the first layer; subsequent layers enter only through their
        # incoming feature cotangent and nonzero radial cotangent.
        model.interactions = torch.nn.ModuleList([layer] + [torch.nn.Identity() for _ in range(depth-1)])
        if width != 64:
            layer.fc[-1] = torch.nn.Linear(width, layer.tp.num_paths*channels, bias=False)
        for value in layer.message_selector.weights.values():
            value.normal_(std=.1)
        layer.tp.weight.uniform_(.5, 1.5)
        model.to(device, torch.float32).eval().requires_grad_(False)
        projections = layer.tp._get_bond_projectors(device, torch.float32)
        specs = tuple((g["segments"][0][0], g["l2"], q)
                      for g, q in zip(layer.tp._groups, projections, strict=True))
        table = SimpleNamespace(first=.1*torch.randn(7, order+1, width, device=device, dtype=torch.float32),
                                degree=order, intervals=7)
    return model, table, specs, (0xfe0e if degree == 3 else 0xe)


def _original_table(model, table, specs):
    from mace_ictc.models.periodic.frozen_inference import _prepared_radial

    if table.first.size(-1) == 64:
        return _prepared_radial(table, model, specs)

    # The production backbone fixes the radial hidden width at 64. Exercise
    # other widths independently by expanding the sampled gates before the
    # message and selector maps, without calling the new weight builder.
    layer = model.interactions[0]
    up = layer.linear_up.adapters["0"].weight.double()
    embedding = model.node_embedding.weight.double().T @ up.T
    gates = table.first.double() @ layer.fc[-1].weight.double().T
    gates = gates.view(table.intervals, table.degree+1, len(specs), model.channels)
    by_degree = []
    for path, ell, _ in specs:
        bank = embedding*layer.tp.weight[path].double()
        per_sender = gates[None, :, :, path, :]*bank[:, None, None, :]
        mapped = per_sender @ layer.message_linear.weights[str(ell)].double().T
        selector = layer.message_selector.weights[str(ell)].double()
        both = torch.einsum("sijc,roc->rsijo", mapped, selector)
        by_degree.append(both / layer.avg_num_neighbors)
    return torch.cat(by_degree, dim=-1).float().contiguous()


def _reference(graph, model, packed, x, index, y, seed, initial_dr):
    from mace_ictc.models.periodic.frozen_inference import _first_message, _first_adjoint

    n, edges = graph.num_atoms, graph.num_bonds
    species, _, intervals, coeffs, _ = packed.shape
    c, degree = model.channels, model.ictd_fix_edge_lmax
    hd = (degree+1)**2
    elements, _ = graph._model_species(model.atomic_numbers)
    types = graph._native_model_types(elements)
    out, dy, dr = torch.empty_like(seed), torch.empty_like(y), initial_dr.clone()
    src, dst = graph._source, graph._receiver
    _first_message[(n, triton.cdiv(c, 32), degree+1)](
        packed, x, index, y, graph._pointer, graph._incidences, src, dst, types, out,
        c, hd, species, intervals, coeffs-1, degree, 32, True, num_warps=4)
    _first_adjoint[(triton.cdiv(edges, 4),)](
        packed, x, index, y, src, dst, types, seed, dy, dr, edges, n, c, hd, species,
        intervals, coeffs-1, degree, triton.next_power_of_2(c), 4, True, False, num_warps=4)
    return out, dy, dr


@pytest.mark.parametrize("c,hidden,degree,depth,width,order,species", [
    (17, 1, 1, 2, 64, 3, 3),
    (65, 2, 2, 3, 64, 3, 3),
    (96, 2, 3, 4, 64, 3, 3),
    (193, 3, 3, 2, 64, 3, 1),
    (37, 1, 1, 3, 31, 5, 2),
    (33, 1, 2, 4, 69, 7, 3),
    (48, 2, 3, 2, 33, 3, 3),
    (64, 1, 3, 2, 64, 3, 3),
])
@torch.no_grad()
def test_grouped_moments_and_adjoint(c, hidden, degree, depth, width, order, species):
    device = _cuda()
    model, table, specs, odd = _fixture(device, c, hidden, degree, depth, width, order)
    graph = _graph(device, species)
    original = table.first.clone()
    packed = _original_table(model, table, specs)
    plan = moments.prepare(model, table, specs, odd, graph, page=5)
    assert plan is not None and plan.matches(graph, torch.cuda.current_stream(device))
    hd = (degree+1)**2
    if c == 64:
        from mace_ictc.models.periodic.frozen_c64_first import _Pages

        assert type(plan) is _Pages
    else:
        assert (plan.channels, plan.hd, plan.degree, plan.radial_width) == (c, hd, degree, width)
        assert plan.backend == ("omat_grouped" if degree == 3 and width == 64 else "grouped")
    assert plan.scratch_bytes == 5*4*(hd*species*width + (2*degree+1)*c)
    assert plan.species == species and [len(o) for _, o, _ in plan.pages] == [5, 5, 5, 4]
    assert not plan.matches(_graph(device, species), plan.stream)
    generator = torch.Generator(device=device).manual_seed(6213)

    def rand(*shape):
        return .1*torch.randn(*shape, generator=generator, device=device, dtype=torch.float32)

    e = graph.num_bonds
    for i in range(2):
        x = torch.linspace(-1., 1., e, device=device, dtype=torch.float32)*(1-2*i)
        index = ((torch.arange(e, device=device)+i) % 8 - 1).int()
        y, seed, initial = rand(e, hd), rand(graph.num_atoms, c*hd), rand(e)
        expected = _reference(graph, model, packed, x, index, y, seed, initial)
        out, dy, dr = torch.empty_like(seed), torch.full_like(y, float("nan")), initial.clone()
        plan.forward(x, index, y, out)
        plan.adjoint(x, index, y, seed, dy, dr)
        for value, target in zip((out, dy, dr), expected, strict=True):
            limit = 32*torch.finfo(torch.float32).eps*target.double().abs().amax().clamp_min(1.)
            assert (value.double()-target.double()).abs().amax() <= limit
        assert torch.equal(dr[index < 0], initial[index < 0])
        assert not dy[index < 0].any() and not out[-1].any()
    assert torch.equal(table.first, original)
    with pytest.raises(ValueError, match="overlap"):
        plan.adjoint(x, index, y, seed, y, dr)
    with pytest.raises(ValueError, match="overlap"):
        plan.adjoint(x, index, y, seed, dy, x)
    other = torch.cuda.Stream(device=device)
    assert not plan.matches(graph, other)
    with torch.cuda.stream(other), pytest.raises(RuntimeError, match="Rebind"):
        plan.forward(x, index, y, out)
    ref = weakref.ref(graph)
    del graph
    gc.collect()
    assert ref() is None and plan.graph is None


@torch.no_grad()
def test_first_moment_guards():
    for page in (0, -1, 32769, 1.5, True):
        with pytest.raises(ValueError, match="page"):
            moments.prepare(None, None, None, 0, None, page)
    device = _cuda()
    model, table, specs, odd = _fixture(device, 33, 2, 2, 3, 64, 3)
    graph = _graph(device, 3)
    prepare = moments.prepare
    assert prepare(model.train(), table, specs, odd, graph) is None
    model.eval()
    assert prepare(model, table, specs, odd, _graph(device, 4)) is not None
    assert prepare(model, table, specs, 0, graph) is None
    assert prepare(model, table, specs[::-1], odd, graph) is None
    assert prepare(model, table, specs, odd, None) is None
    graph._owned_nodes = graph.num_atoms-1
    assert prepare(model, table, specs, odd, graph) is None
    del graph._owned_nodes
    graph._capacity_layer_atoms = (graph.num_atoms, graph.num_atoms)
    assert prepare(model, table, specs, odd, graph) is None
    del graph._capacity_layer_atoms
    with torch.inference_mode():
        assert prepare(model, table, specs, odd, graph) is None
    model.interactions[0].message_selector = None
    assert prepare(model, table, specs, odd, graph) is None


@torch.no_grad()
def test_first_moment_scratch_budget_limits_receivers():
    device = _cuda()
    model, table, specs, odd = _fixture(device, 256, 2, 3, 3, 64, 3)
    numbers = torch.tensor([3, 15, 16], device=device).repeat(11000)
    graph = PeriodicGraph._from_single_cell_half_bonds(
        numbers, torch.tensor([0], device=device), torch.tensor([1], device=device),
        torch.zeros((1, 3), dtype=torch.int32, device=device))
    plan = moments.prepare(model, table, specs, odd, graph, page=32768)
    per_row = 4*(16*3*64 + 7*256)
    assert plan is not None and plan.cap == (512 << 20)//per_row < plan.page
    assert plan.scratch_bytes == plan.cap*per_row <= 512 << 20
    assert sum(order.numel() for _, order, _ in plan.pages) == len(numbers)


def test_full_workspace_charges_wide_inputs_and_species_orders():
    c, s, n = 64, 3, 257
    graph = SimpleNamespace(num_atoms=n, _species=(3, 15, 16))
    table = SimpleNamespace(first=torch.empty(7, 4, 64, device="meta"))

    def required(width, page):
        up = torch.nn.Linear(width, c, bias=True, device="meta")
        layer = SimpleNamespace(linear_up=SimpleNamespace(adapters={"0": up}))
        model = SimpleNamespace(channels=c, ictd_fix_edge_lmax=3, interactions=(layer,),
                                node_embedding=torch.nn.Linear(5, width, bias=False, device="meta"))
        return moments.full_workspace_bytes(model, table, graph, page=page)

    wide = 16*c
    assert required(wide, 128)-required(c, 128) >= 8*(wide-c)*(c+3*s)
    # A tile of one row incurs N live orders and N+1 cuts. Include the
    # search results, their stack and the simultaneous concatenation.
    orders = 8*(n+1+(2*s+1)*(n+1))
    assert required(wide, 1) >= orders + 8*(wide*c + s*wide) + 4*4*s*s*c*64 + (32 << 20)


def test_prefix_arena_budget_has_no_simultaneous_setup_and_tile():
    c, s = 65, 3
    cap, weights, setup, scratch, peak = moments._prefix_size(c, s, 901, 317, 16 << 20)
    assert cap == 317 and weights == 4*4*s*s*c*64
    assert setup == 8*(2*s*c+2*c*s*64)
    assert scratch == cap*4*(16*s*64+7*c)
    assert peak == (weights+max(setup, scratch)+511)//512*512
    assert moments._prefix_size(c, s, 901, 317, weights+setup-1) is None
    smaller = moments._prefix_size(c, s, 901, 317, peak-512)
    assert smaller[0] < cap and smaller[-1] <= peak-512


@pytest.mark.parametrize("channels,depth,species,receivers", [
    (65, 3, 3, 5),   # Receiver rows omit both non-Li senders.
    (128, 4, 3, 11),
    (64, 3, 1, 19),  # Includes an isolated receiver.
])
@torch.no_grad()
def test_prefix_page_transpose_and_budget(channels, depth, species, receivers):
    from mace_ictc.models.periodic.frozen_inference import FrozenInference

    device = _cuda()
    if torch.cuda.get_device_capability(device) != (8, 0):
        pytest.skip("Rolling first moments target SM80")
    model, table, specs, odd = _fixture(device, channels, 1, 3, depth, 64, 3)
    graph = _graph(device, species, edges=32768)
    graph._frozen_local = False
    graph._owned_nodes = receivers
    _, full = graph._model_species(model.atomic_numbers)
    rows = FrozenInference._receiver_rows(graph, full, receivers)
    plan = moments.prepare_prefix(model, table, specs, odd, graph, receivers, rows=rows, page=3)
    assert plan is not None and plan.folded and plan.cap == 3
    assert plan.receivers == receivers and sum(plan.counts) == receivers
    assert plan.planned_bytes <= plan.budget_bytes == graph.num_bonds*16*4
    assert plan.blas_bytes == plan.order_bytes == 0
    assert not any(torch.is_tensor(t) for t in vars(plan).values())
    assert moments.prepare_prefix(model, table, specs, odd, graph, receivers, scratch_bytes=0) is None
    assert moments.prepare(model, table, specs, odd, graph) is None
    e, n = graph.num_bonds, graph.num_atoms
    generator = torch.Generator(device=device).manual_seed(51483)

    def rand(*shape):
        return .1*torch.randn(*shape, generator=generator, device=device, dtype=torch.float32)

    # Pad with inactive edges so the explicit, seeded all-node reference
    # also exercises the production large-edge kernel without a dense graph.
    x, y, initial = rand(e), rand(e, 16), rand(e)
    index = (torch.arange(e, device=device) % 7).int()
    index[147:] = -1
    seed = rand(n, 16*channels)
    seed[receivers:].zero_()
    packed = _original_table(model, table, specs)
    expected, expected_dy, expected_dr = _reference(graph, model, packed, x, index, y, seed, initial)
    out = torch.empty_like(seed[:receivers])
    dy, dr = torch.full_like(y, float("nan")), initial.clone()
    plan.forward(x, index, y, out)
    plan.adjoint(x, index, y, seed[:receivers], dy, dr)
    for actual, target in ((out, expected[:receivers]), (dy, expected_dy), (dr, expected_dr)):
        limit = 32*torch.finfo(torch.float32).eps*target.double().abs().amax().clamp_min(1.)
        assert (actual.double()-target.double()).abs().amax() <= limit
    touch = (graph._source < receivers) | (graph._receiver < receivers)
    unused = ~touch | (index < 0)
    assert not dy[unused].any() and torch.equal(dr[unused], initial[unused])
    if receivers < n:
        cross = ((graph._source < receivers) ^ (graph._receiver < receivers)) & (index >= 0)
        assert dy[cross].abs().max() > 0 and not torch.equal(dr[cross], initial[cross])
        with pytest.raises(ValueError, match="buffers"):
            plan.forward(x, index, y, seed)
    with pytest.raises(ValueError, match="overlap"):
        plan.adjoint(x, index, y, seed[:receivers], y, dr)
    # Rebuild the plan from the graph only, as in the replay path.
    replay = moments.prepare_prefix(model, table, specs, odd, graph, receivers, page=3)
    assert replay.counts == plan.counts and replay.planned_bytes == plan.planned_bytes
    repeated = torch.empty_like(out)
    dr.copy_(initial)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    replay.forward(x, index, y, repeated)
    replay.adjoint(x, index, y, seed[:receivers], dy, dr)
    torch.cuda.synchronize(device)
    assert torch.cuda.max_memory_allocated(device)-before <= plan.budget_bytes
    assert torch.equal(repeated, out)
    other = torch.cuda.Stream(device=device)
    with torch.cuda.stream(other), pytest.raises(RuntimeError, match="Rebind"):
        plan.forward(x, index, y, out)
    ref = weakref.ref(graph)
    del graph
    gc.collect()
    assert ref() is None
    with pytest.raises(RuntimeError, match="Rebind"):
        plan.forward(x, index, y, out)


@pytest.mark.parametrize("channels,depth", [(64, 2), (65, 3)])
@torch.no_grad()
def test_whole_tile_is_explicit_and_still_requires_complete_ownership(channels, depth):
    device = _cuda()
    model, table, specs, odd = _fixture(device, channels, 1, 3, depth, 64, 3)
    graph = _graph(device, 3)
    graph._frozen_local = False
    graph._owned_nodes = graph.num_atoms
    args = model, table, specs, odd, graph
    assert moments.prepare(*args) is None
    whole = moments.prepare(*args, capacity_complete=True)
    assert whole is not None
    budget = moments.full_workspace_bytes(model, table, graph, page=8192)
    assert budget >= whole.scratch_bytes + 8*graph.num_atoms + (32 << 20)
    assert moments.prepare_prefix(*args, graph.num_atoms) is None  # Small edge count.
    graph._owned_nodes -= 1
    assert moments.prepare(*args, capacity_complete=True) is None
    graph._owned_nodes = graph.num_atoms
    graph._capacity_layer_atoms = (graph.num_atoms, graph.num_atoms)
    assert moments.prepare(*args, capacity_complete=True) is None
    del graph._capacity_layer_atoms
    graph._pointer = graph._pointer[:-1]
    assert moments.prepare(*args, capacity_complete=True) is None


@torch.no_grad()
def test_prefix_ineligible_species_degree_and_precision():
    device = _cuda()
    graph = _graph(device, 3, edges=32768)
    for degree, width, order in ((2, 64, 3), (3, 33, 3), (3, 64, 5)):
        args = _fixture(device, 65, 2, degree, 3, width, order)
        assert moments.prepare_prefix(*args, graph, 5) is None
    args = _fixture(device, 65, 2, 3, 3, 64, 3)
    if torch.cuda.get_device_capability(device) == (8, 0):
        assert moments.prepare_prefix(*args, _graph(device, 4, edges=32768), 5) is not None
    assert moments.prepare_prefix(*args, graph, 0) is None
    assert moments.prepare_prefix(*args, graph, graph.num_atoms+1) is None
    with torch.inference_mode():
        assert moments.prepare_prefix(*args, graph, 5) is None
    with pytest.raises(ValueError, match="budget"):
        moments.prepare_prefix(*args, graph, 5, scratch_bytes=-1)
