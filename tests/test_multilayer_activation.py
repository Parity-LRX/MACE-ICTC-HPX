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
