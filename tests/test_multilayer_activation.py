"""Layer prefixes and rolling checkpoints share uncached page activation."""
from types import SimpleNamespace

import pytest
import torch

from mace_ictc.hp.layer_capacity import LayerCapacity
from mace_ictc.models import capacity_topology


@pytest.mark.parametrize("depth", range(3, 9))
@pytest.mark.parametrize("storage", ["host", "device"])
def test_multilayer_activation_reloads_indices_and_live_positions(monkeypatch, depth, storage):
    installed = []

    def set_topology(numbers, source, receiver, lattice, owned):
        installed.append(numbers.tolist())
        assert owned == 2 and source.numel() == receiver.numel() == 1

    def build(source, receiver, lattice, cores, nodes, hops, limit, **kwargs):
        assert hops == 1 and sorted(map(len, cores)) == [2, 2]
        return [(torch.as_tensor(core), len(core), source, receiver, lattice)
                for core in cores], []

    monkeypatch.setattr(capacity_topology, "build_tiles", build)
    model = SimpleNamespace(kind="ordinary", depth=depth, device="cpu",
                            exchange_widths=[2048]*(depth-1), set_topology=set_topology)
    graph = SimpleNamespace(num_atoms=4, _numbers=torch.arange(4))
    pos = torch.arange(12.).reshape(4, 3)
    plan = LayerCapacity(model, graph, pos, torch.tensor([0]), torch.tensor([1]),
                         torch.zeros(1, 3), owned=4, callback=None, tile_atoms=2,
                         max_tile_atoms=4, distributed=False, state_storage=storage)
    assert not plan.direct
    for i, page in enumerate((*plan.pages, plan.pages[0])):
        live = pos + i
        torch.testing.assert_close(plan._activate(page, live), live[page.nodes])
        assert installed[-1] == page.nodes.tolist()
        assert plan.stage.page is page
    assert len(installed) == 3
    assert not plan._page_cache["enabled"] and not plan._page_states


def test_single_rank_auto_rolling_admits_complete_block_only_with_room(monkeypatch):
    from mace_ictc.hp import multilayer_capacity_budget as budget
    from mace_ictc.hp import native_capacity_budget as cuda

    backend = SimpleNamespace(kind="ordinary", native=SimpleNamespace(degree=3),
                              device="cuda", exchange_widths=(2048, 2048))
    calls = []

    def select(nodes=98304, edges=5996544):
        return budget.single_rank_rolling_bounds(backend, nodes=nodes, edges=edges,
                                                  owners=48000, limit=96000)

    def snapshot(device):
        calls.append(device)
        return cuda.CudaMemorySnapshot(free << 30, 24 << 30, reserved << 30, 1 << 30)

    monkeypatch.setattr(cuda, "cuda_memory_snapshot", snapshot)
    assert select() == (48000, 96000, None)  # unknown model
    metadata = dict(schema="ordinary_multilayer_complete_v1", message_widths=(2048, 2048, 2048),
                    product_widths=(2048, 2048, 128), state_widths=(2048, 2048, 128),
                    path_width=8192, map_skip_width=4096, species=2, compact_receivers=True)
    monkeypatch.setattr(budget, "multilayer_direct_budget_metadata", lambda model: metadata)
    assert select(nodes=48000) == select(edges=0) == (48000, 96000, None)
    assert not calls
    free, reserved = 5, 1
    owners, limit, info = select()
    assert (owners, limit) == (48000, 96000)
    assert not info["direct_block_admitted"]
    reserved = 18
    owners, limit, info = select()
    assert owners == limit == 98304
    assert info["direct_block_admitted"] and info["direct_peak_bytes"] <= info["available_working_bytes"]
    assert select(edges=100000000)[:2] == (48000, 96000)
    assert len(calls) == 3


def _wide_backend(c=256, depth=3):
    from test_ordinary_page_cache_budget import channel_map

    hidden = 16*c
    maps = [channel_map([(c, c)]*4, input_order=0, output_order=1) for _ in range(depth-1)]
    last = channel_map([(c, c)], input_order=0, output_order=1)
    skip = SimpleNamespace(shape=(2, c, c), dtype=torch.float32)
    model = SimpleNamespace(num_interaction=depth, interactions=maps+[last],
        products=[SimpleNamespace(target_lmax=l) for l in [3]*(depth-1)+[0]],
        layer_energy_readouts=maps, long_range_module=None, dispersion=None,
        readout_head_scales=None, atomic_numbers=[8, 12])
    native = SimpleNamespace(channels=c, degree=3, species=2, receiver_workspace="auto",
        product_maps=maps+[last], linear_ups=maps, message_maps=maps,
        specs=[dict(plan=dict(xdim=hidden, odim=hidden)) for _ in maps],
        _path_width=lambda spec: spec["plan"]["odim"], first_sc=None,
        circuits=[SimpleNamespace(input_size=hidden, output_size=m.output_size) for m in maps+[last]],
        skips=[[skip]*4 for _ in maps[:-1]]+[[skip]],
        linear_readouts=[torch.empty(c, dtype=torch.float64) for _ in maps],
        hidden=16, final_readout=torch.empty(16, c, dtype=torch.float64),
        energy2_output=torch.empty(16, dtype=torch.float64))
    return SimpleNamespace(kind="ordinary", native=native, device="cuda", depth=depth,
                           plan=SimpleNamespace(model=model), exchange_widths=(hidden,)*(depth-1))


@pytest.mark.parametrize("channels,depth", [(192, 3), (256, 3), (512, 4), (384, 5)])
def test_wide_prefix_checks_real_pages_and_leaves_rolling_qualification_alone(monkeypatch, channels, depth):
    from mace_ictc.hp import multilayer_capacity_budget as budget
    from mace_ictc.hp import native_capacity_budget as cuda
    from mace_ictc.hp.inference_policy import multilayer_schedule

    model = _wide_backend(channels, depth)
    assert multilayer_schedule(model, "cuda", "auto")[0] == "prefix"
    assert budget.multilayer_direct_budget_metadata(model) is None
    free = 74
    monkeypatch.setattr(cuda, "cuda_memory_snapshot", lambda _: cuda.CudaMemorySnapshot(
        free << 30, 80 << 30, 0, 0))

    def select(owners):
        return budget.single_rank_prefix_bounds(model, nodes=32768, edges=32768*52,
                                                owners=owners, limit=owners*2)

    owners, limit, plan = select(16000)
    assert owners == limit == 32768 and plan.diagnostics["direct_block_admitted"]
    free = 2
    owners, limit, plan = select(40000)
    assert 0 < owners < 32768 and not plan.diagnostics["direct_block_admitted"]
    assert plan.fits((torch.empty(1024, device="meta"), 512, torch.empty(30000, device="meta")))
    assert not plan.fits((torch.empty(1024, device="meta"), 512, torch.empty(20000000, device="meta")))
    with pytest.raises(cuda.NativeCapacityBudgetExhausted):
        plan.fits((torch.empty(1024, device="meta"), 1, torch.empty(20000000, device="meta")))
    free = 0
    with pytest.raises(cuda.NativeCapacityBudgetExhausted):
        select(16000)
    model.plan.model.products[0].target_lmax = 1
    assert select(16000) == (16000, 32000, None)


def test_prefix_refines_only_over_budget_cores_without_changing_mpi(monkeypatch):
    def build(source, receiver, lattice, cores, nodes, hops, limit, **kwargs):
        assert hops == 1
        return [(torch.as_tensor(core), len(core), source, receiver, lattice) for core in cores], []

    monkeypatch.setattr(capacity_topology, "build_tiles", build)
    model = SimpleNamespace(kind="ordinary", depth=3, device="cpu", exchange_widths=(4096, 4096))
    graph = SimpleNamespace(num_atoms=8, _numbers=torch.arange(8))
    args = (model, graph, torch.arange(24.).reshape(8, 3), torch.tensor([0]),
            torch.tensor([1]), torch.zeros(1, 3))
    options = dict(owned=8, callback=None, tile_atoms=4, max_tile_atoms=8, state_storage="host")
    budget = SimpleNamespace(fits=lambda page: page[1] <= 2 or 0 not in page[0])
    plan = LayerCapacity(*args, **options, distributed=False, page_budget=budget)
    assert plan._local_host_fields and sorted(p.core for p in plan.pages) == [2, 2, 4]
    original = LayerCapacity(*args, **options, distributed=True)
    assert not original._local_host_fields and len(original.pages) == 2
    with pytest.raises(ValueError, match="single-rank"):
        LayerCapacity(*args, **options, distributed=True, page_budget=budget)
