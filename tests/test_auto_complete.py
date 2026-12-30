# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Shape-only complete-block admission with synthetic memory counters."""

from types import SimpleNamespace

import pytest

from mace_ictc.hp import auto_complete
from mace_ictc.hp.auto_messages import _complete_metadata
from mace_ictc.hp.multilayer_capacity_budget import _direct_peak
from mace_ictc.hp.native_capacity_budget import CudaMemorySnapshot
from mace_ictc.hp.native_ordinary_pages import page_bytes
from mace_ictc.hp.ordinary_page_cache_budget import ordinary_d2_shapes
from test_ordinary_page_cache_budget import Shape, backend as d2_backend, channel_map


GIB = 1 << 30


def _backend(depth):
    if depth == 2:
        return d2_backend()
    c = 128
    hidden = channel_map([(c, c)]*4, input_order=0, output_order=1)
    last = channel_map([(c, c)], input_order=0, output_order=0)
    message = channel_map([(c, 3*c)]*4, input_order=2, output_order=0)
    maps = [hidden]*(depth-1)
    skip = Shape(2, c, c)
    native = SimpleNamespace(channels=c, degree=3, species=2, receiver_workspace="auto",
        product_maps=maps+[last], linear_ups=maps, message_maps=[message]*len(maps),
        specs=[dict(plan=dict(odim=message.input_size)) for _ in maps],
        _path_width=lambda spec: spec["plan"]["odim"],
        circuits=[SimpleNamespace(input_size=16*c, output_size=m.input_size) for m in maps+[last]],
        skips=[[skip]*4 for _ in maps[:-1]]+[[skip]])
    return SimpleNamespace(kind="ordinary", native=native, depth=depth,
                           exchange_widths=(hidden.output_size,)*len(maps))


def _decision(model, nodes=32768, edges=1 << 20, *, free=74*GIB, total=80*GIB,
              reserved=0, allocated=0):
    return auto_complete.complete_admission(model, nodes=nodes, edges=edges,
        memory_snapshot=CudaMemorySnapshot(free, total, reserved, allocated))


@pytest.mark.parametrize("depth", [2, 3, 5])
def test_exact_budget_and_one_byte_short(depth):
    model = _backend(depth)
    nodes, edges = 512, 32768
    info = _decision(model, nodes, edges, free=GIB)
    assert info["headroom_bytes"] == (512 << 20) + 2*edges
    assert info["future_output_bytes"] == (44 if depth == 2 else 60)*nodes
    threshold = info["direct_peak_bytes"] + info["headroom_bytes"] + info["future_output_bytes"]
    assert _decision(model, nodes, edges, free=threshold)["admitted"]
    low = _decision(model, nodes, edges, free=threshold-1)
    assert not low["admitted"] and low["available_working_bytes"] == low["direct_peak_bytes"]-1
    assert not _decision(model, nodes, edges, free=0)["admitted"]
    assert _decision(model, nodes, edges, free=0, reserved=threshold+1, allocated=1)["admitted"]
    # An asynchronous reserved < allocated sample gives no negative cache credit.
    assert _decision(model, nodes, edges, free=threshold, allocated=GIB)["admitted"]


@pytest.mark.parametrize("depth", [2, 4])
def test_size_density_and_available_memory(depth):
    model = _backend(depth)
    roomy = _decision(model)
    assert roomy["admitted"] and roomy["direct_block_admitted"]
    assert roomy["native_growth_bytes"] == 64*32768
    assert (roomy["headroom_bytes"]-roomy["native_growth_bytes"]
            == 74*GIB//(10 if depth == 2 else 8))
    sizes = [_decision(model, nodes=n)["direct_peak_bytes"] for n in (8192, 32768, 65536)]
    assert sizes[0] < sizes[1] < sizes[2]
    costs = [_decision(model, edges=e)["direct_peak_bytes"]
             for e in (1, 16383, 16384, 32768, 1 << 20)]
    assert costs == sorted(costs) and costs[0] < costs[-1]
    assert not _decision(model, nodes=1 << 26)["admitted"]
    assert not _decision(model, edges=1 << 30)["admitted"]
    assert not _decision(model, nodes=1 << 31, total=1 << 60, free=1 << 60)["admitted"]
    # Keep the same free bytes. Only actually reusable cache and the device
    # ceiling can increase the budget.
    budgets = [_decision(model, free=GIB, reserved=15*GIB, total=total*GIB)
               for total in (2, 8, 16, 80)]
    assert [b["available_reusable_bytes"]//GIB for b in budgets] == [2, 8, 16, 16]
    working = [b["available_working_bytes"] for b in budgets]
    assert working[0] < working[1] < working[2] == working[3]
    assert not _decision(model, free=GIB, total=80*GIB)["admitted"]


def test_d2_keeps_full_live_set_and_grouped_width(monkeypatch):
    model = d2_backend(channels=128, hidden_degree=3, degree_workspace=True)
    shape = ordinary_d2_shapes(model, release_scratch=False)
    for policy in ("0", "1"):
        monkeypatch.setenv("ICTC_HP_RELEASE_ADJOINT_SCRATCH", policy)
        info = _decision(model)
        assert info["release_scratch"] is False
        assert info["direct_peak_bytes"] == sum(page_bytes(
            shape, owners=32768, first=32768, nodes=32768, edges=1 << 20))
    assert model.native._receiver_specs is None and len(model.native._degree_workspaces) == 1


def test_multilayer_charges_full_scratch_across_identity_exchanges(monkeypatch):
    model = _backend(4)
    nodes, edges = 512, 32768
    args = dict(nodes=nodes, owners=nodes, edges=edges, angular_size=16,
                widths=model.exchange_widths, transport=0, private=0)
    metadata = _complete_metadata(model)
    full = _direct_peak(metadata, **args, release_scratch=False)["additional_peak_bytes"]
    released = _direct_peak(metadata, **args, release_scratch=True)["additional_peak_bytes"]
    assert released < full
    # A snapshot that would fit only with early release must always fail.
    reserve = (512 << 20) + max(64*nodes, 2*edges) + 60*nodes
    for policy in ("0", "1"):
        monkeypatch.setenv("ICTC_HP_RELEASE_ADJOINT_SCRATCH", policy)
        info = _decision(model, nodes, edges, free=reserve+released)
        assert info["release_scratch"] is False
        assert info["direct_peak_bytes"] == full
        assert info["available_working_bytes"] == released
        assert not info["admitted"]
        assert _decision(model, nodes, edges, free=reserve+full)["admitted"]


def test_ineligible_schemas_skip_the_memory_query(monkeypatch):
    def unexpected(_):
        raise AssertionError("Unexpected CUDA memory query")

    monkeypatch.setattr(auto_complete, "cuda_memory_snapshot", unexpected)
    d2, d3, d4 = _backend(2), _backend(3), _backend(4)
    d2.native.spec["plan"]["odim"] += 1
    d3.native.circuits.pop()
    d4.exchange_widths = (0,)*3
    for model in (d2, d3, d4, SimpleNamespace(kind="omat", depth=2),
                  SimpleNamespace(kind="ordinary", depth=3)):
        model.device = "cuda"
        assert auto_complete.complete_admission(model, nodes=32768, edges=1 << 20) is None
    for nodes, edges in ((0, 100), (10, 0), (2, -1), (False, 40), (2, 2.5)):
        assert auto_complete.complete_admission(_backend(2), nodes=nodes, edges=edges) is None
