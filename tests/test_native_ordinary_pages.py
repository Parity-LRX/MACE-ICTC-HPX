"""Byte decisions for native single-rank D2, independent of CUDA availability."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from mace_ictc.hp.native_capacity_budget import CudaMemorySnapshot, NativeCapacityBudgetExhausted
from mace_ictc.hp.native_ordinary_pages import native_ordinary_pages, page_bytes
from test_ordinary_page_cache_budget import backend


GIB = 1 << 30


def plan(atoms=262144, free=22, total=24, cached=0, degree=52, model=None):
    snapshot = CudaMemorySnapshot(free*GIB, total*GIB, (cached+1)*GIB, GIB)
    return native_ordinary_pages(backend() if model is None else model, atoms=atoms,
        edges=atoms*degree, nominal_owners=158905, nominal_limit=317810,
        memory_snapshot=snapshot)


def tile(owner, first, nodes, edges):
    return (SimpleNamespace(numel=lambda: nodes), owner, SimpleNamespace(numel=lambda: edges),
            None, None, (first, owner))


def test_single_block_depends_on_free_bytes_and_density_not_card_name():
    roomy = plan()
    assert roomy.owners == roomy.limit == 262144
    assert roomy.diagnostics["direct_block_admitted"]
    assert roomy.diagnostics["future_output_bytes"] == 0
    assert roomy.diagnostics["native_return_reserve_bytes"] == (512 << 20) + 2*52*262144
    assert roomy.diagnostics["native_return_reserve_bytes"] <= roomy.diagnostics["headroom_bytes"]
    assert plan(free=6).owners < 262144
    assert plan(degree=340).owners < 262144
    assert plan(free=5, cached=17).owners == roomy.owners
    assert plan(atoms=1048576, free=74, total=80).owners == 1048576
    assert plan(atoms=1048576, free=22, total=80).owners < 1048576


def test_small_unsupported_or_unrelated_models_keep_original_schedule():
    assert plan(atoms=512) is None
    assert plan(degree=0) is None
    assert plan(model=backend(channels=32)) is None
    assert plan(model=backend(hidden_degree=2)) is None
    assert plan(model=backend(channels=256, hidden_degree=2)) is None
    assert plan(model=backend(implementation="triton")) is None
    assert plan(model=SimpleNamespace(kind="omat", depth=2)) is None


@pytest.mark.parametrize("channels,grouped", [(64, False), (128, True), (192, True), (256, True)])
def test_lh3_pages_use_the_actual_field_and_grouped_projection(channels, grouped):
    model = backend(channels=channels, hidden_degree=3, degree_workspace=grouped)
    p = plan(model=model, free=74, total=80, atoms=163840)
    assert p.shape["field_width"] == p.shape["first_state_width"] == 16*channels
    assert p.diagnostics["direct_block_admitted"]
    assert plan(model=model, free=3, atoms=163840).owners < 163840
    if grouped:
        degree = p.shape["degree_workspace"]
        assert p.shape["path_width"] == max(degree["group_widths"])
        t = tile(4096, 4200, 5000, 80000)
        extra = dict(degree, temporary_width=degree["temporary_width"]+65536)
        wide = replace(p, shape=dict(p.shape, degree_workspace=extra))
        assert wide.costs(t)[1] > p.costs(t)[1]


@pytest.mark.parametrize("degree,grouped", [(1, False), (3, False), (3, True)])
def test_wide_auto_pages_follow_frozen_width_and_live_memory(degree, grouped):
    peaks = []
    for c in (128, 160, 192, 256, 384, 512, 1024):
        model = backend(channels=c, hidden_degree=degree, degree_workspace=grouped)
        roomy = plan(model=model, atoms=32768, total=80, free=74)
        info = roomy.diagnostics
        assert info["channels"] == c and info["hidden_degree"] == degree
        assert info["field_width"] == (degree+1)**2*c
        assert info["grouped_projection"] is grouped
        assert roomy.owners == 32768 and info["direct_block_admitted"]
        peaks.append(info["direct_peak_bytes"])
    assert all(a < b for a, b in zip(peaks, peaks[1:]))
    tight = plan(model=model, atoms=32768, total=80, free=3)
    assert 0 < tight.owners < 32768
    assert not tight.fits(tile(32768, 32768, 32768, 32768*52))
    assert tight.fits(tile(512, 700, 1000, 40000))


def test_real_halo_and_edge_counts_bound_post_partition_and_cache():
    budget = plan(atoms=1048576)
    assert budget.diagnostics["future_output_bytes"] == 44*1048576
    owner = 262144
    t = tile(owner, 300000, 350000, 15000000)
    top, scratch = budget.costs(t)
    assert top > 52*15000000
    assert budget.fits(t)
    assert not budget.fits(tile(owner, 300000, 350000, 150000000))
    assert budget.costs(tile(owner, 340000, 350000, 15000000))[1] > scratch
    assert budget.costs(tile(owner, 300000, 400000, 15000000))[1] > scratch
    resident = replace(budget, available=4*top+scratch).finalize([t]*4)
    assert resident["cache_enabled"] and resident["planned_peak_bytes"] == 4*top+scratch
    stream = replace(budget, available=4*top+scratch-1).finalize([t]*4)
    assert not stream["cache_enabled"] and stream["planned_peak_bytes"] == top+scratch
    with pytest.raises(NativeCapacityBudgetExhausted):
        replace(budget, available=top+scratch-1).finalize([t]*4)


def test_no_budget_is_distinct_from_cuda_failure():
    with pytest.raises(NativeCapacityBudgetExhausted, match="Native capacity budget exhausted"):
        plan(free=0)


def test_model_metadata_sets_path_width_and_bounds_are_checked():
    small = plan().shape
    large = plan(model=backend(path_multipliers=(4,6,8,2))).shape
    assert large["path_width"] == 2*small["path_width"]
    page = dict(owners=200000, first=250000, nodes=300000, edges=12000000)
    assert page_bytes(large, **page)[1] > page_bytes(small, **page)[1]
    with pytest.raises(ValueError):
        page_bytes(small, **dict(page, first=100000))


def test_indivisible_dense_page_is_refused_not_truncated():
    with pytest.raises(NativeCapacityBudgetExhausted) as err:
        plan().fits(tile(1, 1, 1, 200000000))
    assert err.value.diagnostics["reason"] == "indivisible_page"


def test_post_partition_refines_only_dense_core(monkeypatch):
    import torch
    from mace_ictc.hp.capacity import CapacityInference, _HalfGraph
    from mace_ictc.models import capacity_topology

    budget = plan()
    inner = backend()
    inner.device = torch.device("cpu")
    calls = []

    def build(source, receiver, lattice, cores, nodes, depth, limit, **kwargs):
        calls.append([len(c) for c in cores])
        out = []
        for i, core in enumerate(cores):
            edges = 150000000 if len(core) > 1 and i == 0 else 50
            out.append(tile(len(core), len(core), len(core), edges))
        return out, []

    monkeypatch.setattr(capacity_topology, "build_tiles", build)
    numbers = torch.ones(8, dtype=torch.int64)
    graph = _HalfGraph(numbers, numbers, numbers, numbers)
    result = CapacityInference.from_half_bonds(inner, graph,
        torch.arange(24.).reshape(8, 3), numbers, numbers, numbers,
        tile_atoms=4, max_tile_atoms=8, page_budget=budget)
    assert calls == [[4, 4], [2, 2], [1, 1]]
    assert [t.core for t in result.tiles] == [1, 1, 2, 4]
    assert result.native_page_budget["tiles"] == len(result.tiles) == 4
    assert result._page_states == {}


def test_streamed_last_activation_retires_without_losing_outputs():
    import torch
    from mace_ictc.hp.capacity import CapacityInference
    from test_capacity_inference import _LocalModel, _fixture

    class Model(_LocalModel):
        releases = 0

        def _release_domain_plan(self, *, force):
            assert force and self.graph is not None
            self.graph = None
            self.releases += 1

    graph, pos, cell = _fixture()
    model = Model(2)
    streamed = CapacityInference(model, graph, pos, tile_atoms=5, max_tile_atoms=20)
    streamed.native_page_budget = dict(route="streamed", cache_enabled=False)
    plain = CapacityInference(_LocalModel(2), graph, pos, tile_atoms=5, max_tile_atoms=20)
    for i in range(2):
        live = pos+.02*i*torch.cos(pos)
        actual = streamed(live, cell, stress=True)
        reference = plain(live, cell, stress=True)
        assert model.releases == i+1
        assert model.graph is model._capacity_active_tile is None
        for key in reference:
            torch.testing.assert_close(actual[key], reference[key])


def test_cache_tracks_live_geometry_and_dies_with_plan():
    import torch
    from mace_ictc.hp.capacity import CapacityInference
    from test_capacity_inference import _LocalModel, _fixture

    class Model(_LocalModel):
        calls = 0
        exchange = plan = atom_offsets = owned_mask = None
        total_offset = 0.

        def set_topology(self, *args, **kwargs):
            self.calls += 1
            super().set_topology(*args, **kwargs)
            self.graph.owned = self.owned

        def evaluate(self, *args, **kwargs):
            self.owned = self.graph.owned
            return super().evaluate(*args, **kwargs)

    graph, pos, cell = _fixture()
    model = Model(2)
    cached = CapacityInference(model, graph, pos, tile_atoms=5, max_tile_atoms=20)
    cached._page_states = {}
    plain = CapacityInference(Model(2), graph, pos, tile_atoms=5, max_tile_atoms=20)
    for delta in (0., .02, -.04):
        live = pos+delta*torch.cos(pos)
        actual = cached(live, cell*(1+delta), stress=True)
        reference = plain(live, cell*(1+delta), stress=True)
        for key in reference:
            torch.testing.assert_close(actual[key], reference[key])
        assert all(s.graph._cell_cache is None for s in cached._page_states.values())
    assert model.calls == len(cached.tiles)
    assert cached.diagnostics()["topology_cache_hits"] == 2*len(cached.tiles)
    assert cached.with_graph(graph, pos.flip(0))._page_states is None
