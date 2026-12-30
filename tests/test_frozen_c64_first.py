# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Ordinary first moments against the frozen, preprojected FP32 message and VJP."""

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

triton = pytest.importorskip("triton")

from mace_ictc.hp.periodic_graph import PeriodicGraph
from mace_ictc.models.periodic import frozen_c64_first as first


def test_receiver_permutations_include_empty_species_and_short_last_page():
    rows = [(1, torch.tensor([1, 2, 4])), (3, torch.tensor([3, 5, 6])), (5, torch.tensor([0]))]
    pages = list(first._receiver_pages(rows, 7, 3))
    assert [(sl, order.tolist(), counts) for sl, order, counts in pages] == [
        (slice(0, 3), [1, 2, 0], (2, 0, 1)),
        (slice(3, 6), [1, 0, 2], (1, 2, 0)),
        (slice(6, 7), [0], (0, 1, 0)),
    ]
    for bad in (0, -1, 32769, 1.5, True):
        with pytest.raises(ValueError, match="page"):
            first.prepare(None, None, None, 0, None, page=bad)
    assert first.prepare(None, None, None, 0, None) is None


def _graph(device, numbers):
    n = len(numbers)
    index = torch.arange(137, device=device)
    src, dst = (index*7+1) % (n-1), (index*11+3) % (n-1)
    dst[:43] = 0
    dst[2] = src[2]  # periodic self image, both signs in the same receiver
    lattice = torch.zeros((len(src), 3), dtype=torch.int32, device=device)
    lattice[2, 0] = 1
    return PeriodicGraph._from_single_cell_half_bonds(torch.tensor(numbers, device=device), src, dst, lattice)


def _model(device):
    from mace_ictc.models.pure_cartesian_ictd_fix import ICTDResidualInteractionBlock

    with torch.random.fork_rng(devices=[device.index]):
        torch.manual_seed(51643)
        model = torch.nn.Module()
        model.channels, model.lmax, model.ictd_fix_edge_lmax = 64, 1, 3
        model.atomic_numbers = (1, 3, 8, 15, 16)
        model.node_embedding = torch.nn.Linear(5, 64, bias=False)
        layer = ICTDResidualInteractionBlock(channels=64, lmax=3, input_lmax=0, target_lmax=3,
            num_elements=5, number_of_basis=8, internal_compute_dtype=torch.float32,
            use_self_connection=False, freeze_conv_tp_weight=True, avg_num_neighbors=11.)
        model.interactions = torch.nn.ModuleList([layer, torch.nn.Identity()])
        # Nontrivial selectors distinguish receiver species from sender species.
        for value in layer.message_selector.weights.values():
            value.normal_(std=.1)
        model.to(device, torch.float32).eval().requires_grad_(False)
        projections = layer.tp._get_bond_projectors(device, torch.float32)
        specs = tuple((g["segments"][0][0], g["l2"], q)
                      for g, q in zip(layer.tp._groups, projections, strict=True))
    return model, specs


def _reference(graph, table, types, x, index, y, seed, initial_dr):
    from mace_ictc.models.periodic.frozen_inference import _first_message, _first_adjoint

    n, edges = graph.num_atoms, graph.num_bonds
    out, dy, dr = torch.empty_like(seed), torch.empty_like(y), initial_dr.clone()
    src, dst = graph._source, graph._receiver
    _first_message[(n, 2, 4)](table, x, index, y, graph._pointer, graph._incidences,
        src, dst, types, out, 64, 16, 5, 7, 3, 3, 32, True, num_warps=4)
    _first_adjoint[(triton.cdiv(edges, 4),)](table, x, index, y, src, dst, types, seed, dy, dr,
        edges, n, 64, 16, 5, 7, 3, 3, 64, 4, True, False, num_warps=4)
    return out, dy, dr


@torch.no_grad()
def test_cuda_frozen_first_pages_and_vjp():
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("Requires NVIDIA CUDA SM80+")
    from mace_ictc.models.fp32_policy import strict_fp32
    from mace_ictc.models.periodic.frozen_inference import _prepared_radial

    strict_fp32()
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(51935)

    def rand(*shape):
        return .2 * torch.randn(*shape, generator=generator, device=device, dtype=torch.float32)

    model, specs = _model(device)
    table = SimpleNamespace(first=rand(7, 4, 64), degree=3, intervals=7)
    original = table.first.clone()
    reference = _prepared_radial(table, model, specs)
    numbers = [3, 3, 3, 3, 3, 15, 16, 16, 15, 15, 16, 3, 3, 15, 16, 3, 3, 16, 15]
    graph = _graph(device, numbers)
    create = first.prepare
    assert create(model, table, specs, 0, graph) is None
    assert create(model, table, specs, 0xfe0e, _graph(device, [1, *numbers])) is not None
    assert create(model.train(), table, specs, 0xfe0e, graph) is None
    model.eval()
    graph._owned_nodes = len(numbers)-1
    assert create(model, table, specs, 0xfe0e, graph) is None
    assert create(model, table, specs, 0xfe0e, graph, capacity_complete=True) is None
    del graph._owned_nodes
    graph._capacity_layer_atoms = (len(numbers), len(numbers))
    assert create(model, table, specs, 0xfe0e, graph) is None
    assert create(model, table, specs, 0xfe0e, graph, capacity_complete=True) is None
    del graph._capacity_layer_atoms
    graph._frozen_local = False
    assert create(model, table, specs, 0xfe0e, graph) is None
    assert create(model, table, specs, 0xfe0e, graph, capacity_complete=True) is not None
    graph._species_rows = tuple(row[:-1] for row in graph._species_rows)
    assert create(model, table, specs, 0xfe0e, graph, capacity_complete=True) is None
    for z, page in ((numbers, 5), (numbers[::-1], 7), ([15]*len(numbers), 8192)):
        graph = _graph(device, z)
        plan = create(model, table, specs, 0xfe0e, graph, page)
        assert plan is not None and plan.matches(graph, torch.cuda.current_stream(device))
        assert not plan.matches(_graph(device, z), plan.stream)
        assert plan.scratch_bytes == 4*64*(16*len(set(z))+7)*min(page, len(z))
        assert sum(order.numel() for _, order, _ in plan.pages) == len(z)
        elements, _ = graph._model_species(model.atomic_numbers)
        types = graph._native_model_types(elements)
        other = torch.cuda.Stream(device=device)
        assert not plan.matches(graph, other)
        e = graph.num_bonds
        for i in range(2):
            x = torch.linspace(-1., 1., e, device=device, dtype=torch.float32)*(1-2*i)
            index = ((torch.arange(e, device=device)+i) % 8 - 1).int()
            y, seed, initial = rand(e, 16), rand(len(z), 1024), rand(e)
            expected = _reference(graph, reference, types, x, index, y, seed, initial)
            out, dy, dr = torch.empty_like(seed), torch.full_like(y, float("nan")), initial.clone()
            plan.forward(x, index, y, out)
            plan.adjoint(x, index, y, seed, dy, dr)
            for value, target in zip((out, dy, dr), expected, strict=True):
                limit = 32*torch.finfo(torch.float32).eps*target.double().abs().amax().clamp_min(1.)
                assert (value.double()-target.double()).abs().amax() <= limit
            assert torch.equal(dr[index < 0], initial[index < 0])
            assert not dy[index < 0].any() and not out[-1].any()
        with pytest.raises(ValueError, match="overlap"):
            plan.adjoint(x, index, y, seed, y, dr)
        with pytest.raises(ValueError, match="overlap"):
            plan.adjoint(x, index, y, seed, dy, x)
        with pytest.raises(ValueError, match="buffers"):
            plan.forward(x, index.long(), y, out)
        with torch.cuda.stream(other), pytest.raises(RuntimeError, match="Rebind"):
            plan.forward(x, index, y, out)
        ref = weakref.ref(graph)
        del graph
        gc.collect()
        assert ref() is None and plan.graph is None
    assert torch.equal(table.first, original)
