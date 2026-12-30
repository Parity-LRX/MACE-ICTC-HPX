# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Per-frame occupied MH-1 interpolation cells, without a persistent edge map."""

from types import SimpleNamespace as NS

import pytest
import torch

pytest.importorskip("triton")

from mace_ictc.interfaces.mh1_inference.blocked_spline import _sweep, pair_policy
from mace_ictc.interfaces.mh1_inference.occupied_cells import occupied


@pytest.mark.parametrize("complete,host", [(False, False), (True, False), (False, True), (True, True)])
def test_occupied_budget_complete_device_only(complete, host, monkeypatch):
    for name in ("HPX_MH1_PAIR_CACHE_BYTES", "HPX_MH1_PAIR_BLOCK_BYTES"):
        monkeypatch.delenv(name, raising=False)
    convs = [NS(projection=[NS(out_features=g)], hidden_width=64) for g in (512, 1280)]
    _, budget = pair_policy(convs, 32**2, 5_398_680, 192, 32768,
        allowance=lambda size: (size - int(host), size), complete_nodes=complete)
    assert budget is not None and budget.host == host
    assert budget.local_device == (complete and not host)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("by_sender", [False, True])
def test_occupied_frame_mapping_and_short_windows(by_sender):
    # One geometry cell can be shared by multiple directed edges. The
    # third frame contains only out-of-cutoff half bonds.
    z = torch.arange(3, device="cuda")
    sweep = _sweep(list(range(9)), 3, z, 2, by_sender=by_sender, host=False, row_cache={})
    assert any(b-a < 2 for a, b, _, _ in sweep.blocks)
    half = torch.arange(45, device="cuda").repeat(2)
    pair = ((half // 5 + (torch.arange(len(half), device="cuda") // 45)*4) % 9).int()
    arena = torch.empty(2*192*24, device="cuda", dtype=torch.float32)
    for shift in (0, 11, None):
        span = ((torch.arange(45, device="cuda")*23 + (shift or 0)) % 192).int()
        span[::5] = -1
        span[1::5] = span[2::5]
        if shift is None:
            span.fill_(-1)
        inv, ids, prefix, work, peak = occupied(arena, sweep, half, pair, span, 24)
        assert peak*24 <= work.numel()
        assert inv.untyped_storage().data_ptr() == arena.untyped_storage().data_ptr()
        assert ids.untyped_storage().data_ptr() == arena.untyped_storage().data_ptr()
        assert work.untyped_storage().data_ptr() == arena.untyped_storage().data_ptr()
        interval = span[half]
        cells = (pair*192 + interval)[interval >= 0]
        expected = torch.unique(cells)
        actual = ids[:prefix[-1]]
        assert torch.equal(actual.sort().values, expected)
        assert torch.equal(inv[actual.long()], torch.arange(len(actual), device="cuda"))
        for begin, stop, _, _ in sweep.blocks:
            rows = actual[prefix[begin]:prefix[stop]]
            slots = sweep.slots[rows.long() // 192]
            assert bool(((slots >= begin) & (slots < stop)).all())
        if shift is None:
            assert peak == prefix[-1] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_occupied_falls_back_to_dense_within_original_arena():
    z = torch.arange(3, device="cuda")
    keys = list(range(9))
    sweep = _sweep(keys, 3, z, 3, by_sender=False, host=False, row_cache={})
    half = torch.arange(9*192, device="cuda")
    pair = (half // 192).int()
    span = (half % 192).int()
    arena = torch.empty(3*192*24, device="cuda", dtype=torch.float32)
    assert occupied(arena, sweep, half, pair, span, 24) is None
    assert occupied(arena[:1], sweep, half, pair, span, 24) is None
    # Overall sparse, but three keys saturate one window before metadata.
    first = sweep.slots[pair.long()] < 3
    span[~first] = -1
    assert occupied(arena, sweep, half, pair, span, 24) is None
    # A layer-specific active-pair list cannot borrow the full-graph map.
    part = _sweep(keys, 3, z, 3, by_sender=False, host=False, row_cache={}, active=[0, 2])
    assert occupied(arena, part, half, pair, span, 24) is None
