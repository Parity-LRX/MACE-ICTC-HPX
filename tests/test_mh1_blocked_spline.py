# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Occupied directed element-pair scheduling and spline VJPs for MH-1."""

from types import SimpleNamespace as NS

import pytest
import torch

pytest.importorskip("triton")

from mace_ictc.interfaces.mh1_inference.blocked_spline import (
    BlockedSpline, _project, _sweep, active_pairs, compact_allowance, pair_policy,
)
from mace_ictc.interfaces.mh1_inference._schedule import _compact_budget
from mace_ictc.interfaces.mh1_inference.paged import _PairRadial, _pair_ids, _reuse_bank
from mace_ictc.interfaces.mh1_inference.spline_message import extension, _extension_source


def _convs():
    return [NS(projection=[NS(out_features=g)], hidden_width=64) for g in (512, 1280)]


@pytest.fixture(autouse=True)
def defaults(monkeypatch):
    monkeypatch.delenv("HPX_MH1_PAIR_CACHE_BYTES", raising=False)
    monkeypatch.delenv("HPX_MH1_PAIR_BLOCK_BYTES", raising=False)


@pytest.mark.parametrize("count", [1, 9, 64])
def test_small_occupied_pair_banks_keep_full_route(count):
    # Even a large vocabulary may only have a sparse set of observed pairs.
    assert pair_policy(_convs(), count, 4_000_000, 192, 32768) == (True, None)


@pytest.mark.parametrize("count", [90, 32**2, 89**2, 120**2])
def test_budget_scales_with_real_pairs_and_not_vocabulary(count):
    full, plan = pair_policy(_convs(), count, 400_000, 192, 32768)
    assert not full and plan is not None
    assert plan.host == (count * 2 * 66 * 192 * 6 * 4 > 512 << 20)
    for capacity, gate in zip(plan.capacities, (512, 1280), strict=True):
        assert 0 < capacity < count
        assert capacity * 192 * 6 * (66 + gate + 1) * 4 <= plan.block_bytes <= 128 << 20


def test_compact_scratch_is_reused_and_tiny_graph_preserved(monkeypatch):
    assert pair_policy(_convs(), 9, 13, 192, 32768) == (False, None)
    full, plan = pair_policy(_convs(), 9, 13000, 192, 32768)
    assert not full and not plan.host and plan.block_bytes == 2 * 13000 * 1280 * 4
    assert plan.capacities == (9, 9)
    monkeypatch.setenv("HPX_MH1_PAIR_CACHE_BYTES", "0")
    _, plan = pair_policy(_convs(), 9, 1_000_000, 192, 32768)
    assert plan.host
    monkeypatch.setenv("HPX_MH1_PAIR_BLOCK_BYTES", "32")
    with pytest.raises(ValueError, match="one projected pair"):
        pair_policy(_convs(), 100, 1_000_000, 192, 32768)


def test_large_compact_bank_stays_on_gpu_and_uses_gemm_cost():
    info = {}
    def fit(p, edges, intervals=192):
        info.clear()
        return pair_policy(_convs(), p, edges, intervals, 32768,
                           allowance=lambda n: (n, n), diagnostics=info)
    full, plan = fit(32**2, 5_398_680)
    assert not full and not plan.host and info["route"] == "blocked_device"
    assert info["compact_bytes"] > 512 << 20 and info["host_transfer_bytes"] == 0
    assert fit(89**2, 5_398_680) == (False, None)
    assert info["route"] == "compact_cost" and info["projected_macs"] > info["compact_macs"]
    # The same vocabulary can benefit from blocks on a larger or shorter-table graph.
    for _, plan in (fit(89**2, 15_000_000), fit(89**2, 5_398_680, 96)):
        assert plan is not None and not plan.host


def test_compact_cost_requires_room_for_full_edge_projection():
    info = {}
    full, plan = pair_policy(_convs(), 89**2, 5_398_680, 192, 32768,
                             allowance=lambda n: (n, n-1), diagnostics=info)
    assert not full and plan is not None and not plan.host
    assert info["route"] == "blocked_device" and info["host_transfer_bytes"] == 0
    assert plan.cache_bytes == info["compact_bytes"]


def test_complete_nodes_admit_projection_with_original_gate_scratch():
    info = {}
    _, plan = pair_policy(_convs(), 89**2, 5_398_680, 192, 32768,
        allowance=lambda n: (n, n), diagnostics=info,
        complete_nodes=True, pair_groups=lambda: 89)
    assert plan is not None and not plan.host
    assert info["route"] == "blocked_device" and info["complete_node_projection"]
    assert plan.capacities == (89, 54)
    assert plan.block_bytes == 2*32768*1280*4
    assert plan.cache_bytes == info["compact_bytes"]
    # Very sparse graphs cannot amortize projection of all interval cells.
    assert pair_policy(_convs(), 89**2, 20_000, 192, 32768,
        allowance=lambda n: (n, n), complete_nodes=True, pair_groups=lambda: 89) == (False, None)


def test_complete_node_explicit_projection_cap_and_partial_defaults(monkeypatch):
    opts = dict(allowance=lambda n: (n, n), pair_groups=lambda: 89)
    monkeypatch.setenv("HPX_MH1_PAIR_BLOCK_BYTES", str(128 << 20))
    _, complete = pair_policy(_convs(), 89**2, 5_398_680, 192, 32768,
        complete_nodes=True, **opts)
    assert complete.capacities == (50, 21) and complete.block_bytes == 128 << 20
    assert pair_policy(_convs(), 89**2, 5_398_680, 192, 32768,
        complete_nodes=False, **opts) == (False, None)


def test_complete_projection_preserves_an_already_sufficient_original_window():
    _, plan = pair_policy(_convs(), 16**2, 5_398_680, 192, 32768,
        complete_nodes=True, pair_groups=lambda: 16)
    assert plan.capacities == (50, 21)


def test_pair_limits_follow_captured_settings(monkeypatch):
    from mace_ictc.interfaces import frozen_policy

    monkeypatch.setenv("HPX_MH1_PAIR_CACHE_BYTES", str(8 << 30))
    monkeypatch.setenv("HPX_MH1_PAIR_BLOCK_BYTES", str(128 << 20))
    settings = frozen_policy.resolve("mh1", eligible=True).snapshot()
    monkeypatch.setenv("HPX_MH1_PAIR_CACHE_BYTES", "0")
    monkeypatch.setenv("HPX_MH1_PAIR_BLOCK_BYTES", "0")
    with frozen_policy.scope(settings):
        _, plan = pair_policy(_convs(), 89**2, 5_398_680, 192, 32768,
            allowance=lambda n: (n, n), complete_nodes=True, pair_groups=lambda: 89)
    assert not plan.host
    assert plan.capacities == (50, 21) and plan.block_bytes == 128 << 20
    assert plan.cache_bytes == 8 << 30


def test_host_streaming_only_when_required_or_explicit(monkeypatch):
    info = {}
    def run(allowance):
        return pair_policy(_convs(), 89**2, 5_398_680, 192, 32768,
                           allowance=allowance, diagnostics=info)
    _, plan = run(lambda n: (n-1, n-1))
    assert plan.host and info["host_transfer_bytes"] == 2 * info["compact_bytes"]
    def no_query(_):
        raise AssertionError("Explicit limits must not sample the allocator")
    for limit in (0, 1 << 30):
        monkeypatch.setenv("HPX_MH1_PAIR_CACHE_BYTES", str(limit))
        _, plan = run(no_query)
        assert plan.host and plan.cache_bytes == limit


def test_memory_allowance_and_matching_bank_not_charged_twice(monkeypatch):
    memory = NS(total_bytes=40 << 30, driver_free_bytes=12 << 30,
                torch_reserved_bytes=10 << 30, torch_allocated_bytes=6 << 30)
    assert compact_allowance(memory, 50000, 10 << 30) == (4 << 30) - 44*50000
    assert compact_allowance(memory, 50000, 20 << 30) == 0
    monkeypatch.setattr("mace_ictc.hp.native_capacity_budget.cuda_memory_snapshot",
                        lambda device: memory)
    def estimate(owner, first, nodes, edges):
        return 1000*owner + 100*first + 10*nodes + edges
    monkeypatch.setattr("mace_ictc.hp.native_foundation_pages._workspace",
                        lambda backend: NS(estimate=estimate))
    model = NS(convolutions=[NS(output_degrees={0: 5, 1: 2}), NS(output_degrees={0: 3})],
               native=NS(interactions=[None, NS(linear_up=NS(output_width=11))]))
    keys = torch.tensor([2, 40, 702])
    reuse = NS(model=model, intervals=192, r_min=.05, graph=NS(pairs=keys),
               layers=[NS(full=False, radial=NS(coefficients=torch.ones(1)))])
    info = {}
    def limits(nodes, prior):
        graph = {"_mh1_pairs": (keys, None), "_mh1_species": torch.zeros(nodes, dtype=torch.long),
                 "_capacity_layer_atoms": (13, 6)}
        half = NS(edges=torch.empty(2, 19, dtype=torch.long))
        return _compact_budget(model, graph, half, prior, .05, 192, 8 << 30, info)

    # The compact edge route allocates at input extents (17, 13), including
    # for an owner prefix with only (13, 6) active receiver rows.
    projection = 4*(17*11 + 13*3 + 2*17*11)
    fresh = limits(17, None)
    assert info["compact_resident_bytes"] == 0
    assert info["edge_projection_bytes"] == projection
    assert fresh == ((14 << 30) - 44*17 - estimate(6, 13, 17, 19),
                     (14 << 30) - 44*17 - estimate(13, 17, 17, 19) - projection)
    matched = limits(17, reuse)
    assert info["compact_resident_bytes"] == 8 << 30
    assert matched == tuple(n + (7 << 30) for n in fresh)
    larger = limits(35, reuse)
    assert larger[0] < matched[0] and larger[1] < matched[1]


def test_layer_prefix_counts_inactive_slots_and_receiver_group_boundaries():
    src = torch.tensor([4, 0, 3, 2, 1, 3, 4])
    dst = torch.tensor([0, 4, 1, 1, 0, 2, 2])
    z = torch.tensor([0, 44, 1, 85, 7])
    keys, inv = _pair_ids(z, src, dst, 89)
    graph = dict(edge_index=torch.stack((src, dst)), _mh1_species=z,
                 _mh1_pairs=(keys, inv), _capacity_layer_atoms=(4, 2))
    active = active_pairs(graph, 2, len(keys))
    assert [count for _, count in active] == [6, 4]
    for count, (indices, _) in zip((4, 2), active, strict=True):
        visible = torch.unique(inv[dst < count])
        assert list(indices) == visible.tolist()
        for sender in (False, True):
            sweep = _sweep(keys.tolist(), 89, z, 3, by_sender=sender, host=True,
                           row_cache={}, active=indices)
            assert torch.equal((sweep.slots >= 0).nonzero().flatten(), visible.long())
            assert all(stop - begin <= 3 for begin, stop, _, _ in sweep.blocks)
    # Two receiver rows of two pairs each fit in separate windows without
    # scanning the second receiver's CSR twice.
    sweep = _sweep([0, 1, 2, 3], 2, torch.arange(2), 3, by_sender=False,
                   host=True, row_cache={})
    assert sweep.blocks == ((0, 2, 0, 1), (2, 4, 1, 2))


def test_sparse_keys_rebind_changes_inverse_but_preserves_exact_match():
    species = torch.tensor([2, 70, 2, 7, 70, 70])
    source = torch.tensor([0, 2, 3, 4, 2])
    dest = torch.tensor([1, 4, 1, 3, 1])
    keys, inverse = _pair_ids(species, source, dest, 89)
    assert keys.tolist() == [2*89+70, 7*89+70, 70*89+7]
    assert inverse.tolist() == [0, 0, 1, 2, 0]
    model = object()
    prior = NS(model=model, intervals=192, r_min=.05, graph=NS(pairs=keys),
               layers=[NS(full=False, radial=NS(coefficients=torch.ones(1)))])
    def reused(k):
        return _reuse_bank(prior, model, 192, .05, False, k, True)
    # More of the second pair, same three keys and different edge order.
    new, order = _pair_ids(species, torch.tensor([3, 4, 3, 0]), torch.tensor([1, 3, 5, 1]), 89)
    assert reused(new) and order.tolist() == [1, 2, 1, 0]
    species[3] = 8
    changed, _ = _pair_ids(species, source, dest, 89)
    assert len(changed) == len(keys) and not reused(changed)
    assert not _reuse_bank(prior, model, 96, .05, False, new, True)
    assert not _reuse_bank(prior, model, 192, .05, True, new, True)


@pytest.mark.parametrize("sender", [True, False])
@pytest.mark.parametrize("capacity", [1, 3, 10])
def test_each_directed_pair_visited_once_in_each_central_sweep(sender, capacity):
    z = torch.tensor([71, 3, 71, 0, 12, 71, 3, 88, 12, 43])
    src = torch.tensor([0, 1, 2, 3, 4, 1, 5, 6, 7, 8, 8, 2])
    dst = torch.tensor([1, 2, 3, 4, 5, 3, 0, 1, 2, 3, 4, 5])
    keys, inv = _pair_ids(z, src, dst, 89)
    nodes = len(z) if sender else 6
    sweep = _sweep(keys.tolist(), 89, z[:nodes], capacity, by_sender=sender,
                   host=True, row_cache={})
    hits = torch.zeros_like(src)
    for begin, stop, lo, hi in sweep.blocks:
        active = torch.isin(src if sender else dst, sweep.rows[lo:hi])
        slot = sweep.slots[inv.long()]
        valid = active & (slot >= begin) & (slot < stop)
        hits += valid.long()
        assert (sweep.permutation[slot[valid].long()] == inv[valid]).all()
    assert hits.tolist() == [1] * len(src)


def test_reject_invalid_type_and_preserve_independent_density():
    with pytest.raises(ValueError, match="outside"):
        _sweep([8*8], 8, torch.tensor([1]), 2, by_sender=False, host=True, row_cache={})
    compact = torch.arange(3*4*6*5, dtype=torch.float32).view(3, 4, 6, 5)
    gate = torch.arange(12, dtype=torch.float32).view(3, 4)
    output = torch.empty(3, 4, 6, 4)
    _project(compact, gate, output)
    torch.testing.assert_close(output[..., :-1], compact[..., :-1] @ gate.T)
    assert torch.equal(output[..., -1], compact[..., -1])


def _layout():
    # Scalar input, scalar plus odd vector output, non-warp-aligned channels.
    c = 35
    plan = dict(c=c, p=2, bdim=4, xdim=c, odim=4*c, ooffset=(0, c),
                counts=(1, 1), path_specs=((0, 1, 0, 0, 1, 0, 1), (1, 1, 0, 1, 1, c, 3)),
                unit_weights=True, inference_degree_layout=True)
    projection = dict(hdim=4, static_rows=tuple(((i, 1.),) for i in range(4)))
    return plan, projection


@pytest.mark.parametrize("prefix", [False, True])
def test_blocked_kernel_layout_is_separate(prefix):
    plan, projection = _layout()
    original = _extension_source(plan, projection, 7, 3, prefix)
    blocked = _extension_source(plan, projection, 7, 3, prefix, True)
    assert "slots[pair[edge]]" not in original
    assert "if (task >= nodes*" in original and "torch::Tensor rows" not in original
    assert blocked.count("slots[pair[edge]]") == 3
    assert blocked.count("rows.numel()") == 6
    assert ("if (dst >= receivers) continue;" in blocked) == prefix
    assert "FeatureGradient && active ? dx[" in blocked
    assert "double rho = channel == 0 ? density[dst]" in blocked
    assert "static_cast<float>(inverse_step)" in blocked
    assert "static_cast<float>(inverse_step)" not in original
    assert "float* density" in original and "double* density" in blocked


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_blocked_geometry_and_density_preserve_compact_arithmetic():
    from mace_ictc.models.fp32_policy import strict_fp32
    strict_fp32()
    plan, projection = _layout()
    device = torch.device("cuda")
    z = torch.arange(4, device=device)
    src, dst = z[1:], z.new_zeros(3)
    pairs, keys = _pair_ids(z, src, dst, 4)
    gate = torch.zeros(2*plan["c"], 5, device=device, dtype=torch.float32)
    table = gate.new_zeros(3, 7, 6, 6)
    graph = NS(species=z, owned_nodes=4)
    layer = NS(gate=gate, graph=graph, plan=plan, projection=projection, atomic_numbers=range(4),
               radial=NS(intervals=7, width=6, coefficients=table), receiver_prefix=True)
    kernel = extension(layer, limit=3, receiver_prefix=True, blocked=True)
    # A synthetic linear spline returns t and (interval+1) directly through
    # the reference Triton evaluator, including zero values beyond cutoff.
    radial = _PairRadial.__new__(_PairRadial)
    radial.intervals, radial.width, radial.lower, radial.r_max = 7, 2, .05, 6.
    radial.scale = radial.intervals / (radial.r_max-radial.lower)
    radial.coefficients = table.new_zeros(1, 7, 6, 2)
    radial.coefficients[0, :, 1, 0] = 1.
    radial.coefficients[0, :, 0, 1] = torch.arange(1, 8, device=device)
    r = torch.tensor([.11, .9, 1.75, 3.40002, 4.88, 5.15, 5.97, 6.], dtype=torch.float64, device=device)
    vectors = r.new_zeros(len(r), 3)
    vectors[:, 0] = r
    (expected_t, expected_interval), _ = radial.evaluate(r, keys.new_zeros(len(r)))
    span, t = keys.new_empty(len(r)), table.new_empty(len(r))
    kernel.geometry(vectors, r, table.new_empty(len(r),4), table.new_empty(len(r),3,4),
                    table.new_empty(len(r),3), span, t, radial.lower, radial.scale, radial.r_max)
    assert torch.equal(span+1, expected_interval.flatten().int())
    assert torch.equal(t[span>=0], expected_t.flatten()[span>=0])
    # Three separate windows contribute 1, half an ulp and half an ulp.
    # Rounding each partial to FP32 would incorrectly leave the sum at 1.
    table[:, 0, 0, -1] = table.new_tensor([1., 2.**-24, 2.**-24])
    helper = BlockedSpline(layer, kernel, 1, pairs.tolist(), {})
    density = table.new_empty(4,1)
    helper.forward(table.new_zeros(4,plan["xdim"]), table.new_zeros(3,4), table, src,
                   z[:3], table.new_ones(3), keys, keys.new_zeros(3), table.new_zeros(3),
                   z.new_tensor([0,3,3,3,3]), z[:3], table.new_empty(4,plan["odim"]), density)
    assert torch.equal(density.flatten(), table.new_tensor([1.+2.**-23, 0., 0., 0.]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("host", [False, True])
@pytest.mark.parametrize("capacity", [1, 3, 20])
def test_cuda_bounded_projection_full_halo_and_prefix_vjp(host, capacity):
    from mace_ictc.models.fp32_policy import strict_fp32
    strict_fp32()
    plan, projection = _layout()
    # Last node is isolated, node 6 is a halo sender, and receiver 7 is
    # outside the prefix. The table includes both directions of pairs.
    device = torch.device("cuda")
    z = torch.tensor([88, 2, 88, 51, 7, 7, 2, 7, 20], device=device)
    src = torch.tensor([0, 1, 2, 3, 4, 5, 6, 6, 7, 1, 1, 0], device=device)
    dst = torch.tensor([1, 0, 3, 2, 5, 4, 2, 7, 0, 2, 2, 3], device=device)
    receivers, edges = 6, len(src)
    pairs, keys = _pair_ids(z, src, dst, 89)
    def csr(ids):
        offsets = torch.cat([ids.new_zeros(1), torch.bincount(ids, minlength=len(z)).cumsum(0)])
        return offsets, torch.argsort(ids, stable=True)
    def rand(*sizes):
        return torch.randn(*sizes, device=device, generator=generator) * .08
    generator = torch.Generator(device=device).manual_seed(742)
    table = rand(len(pairs), 7, 6, 6)
    gate = rand(2*plan["c"], 5)
    expanded = torch.cat([table[..., :-1] @ gate.T, table[..., -1:]], dim=-1)
    if host:
        table = table.cpu()
    graph = NS(species=z, owned_nodes=receivers)
    radial = NS(intervals=7, width=6, coefficients=table)
    layer = NS(gate=gate, graph=graph, plan=plan, projection=projection,
               radial=radial, atomic_numbers=range(89), receiver_prefix=True)
    full = extension(layer, limit=3, receiver_prefix=True)
    blocks = extension(layer, limit=3, receiver_prefix=True, blocked=True)
    active = torch.unique(keys[dst < receivers]).tolist() if capacity == 3 else None
    window = BlockedSpline(layer, blocks, min(capacity, len(pairs)), pairs.tolist(), {}, active=active)
    x = rand(len(z), plan["xdim"])
    h, jac, directions = rand(edges, 4), rand(edges, 3, 4), rand(edges, 3)
    half = torch.arange(edges, device=device)
    parity = (half % 2 * 2 - 1).float()
    span = (half % 7).int()
    span[-1] = -1
    t = (half % 4).float() / 4
    ds = rand(receivers, 1)
    dy = rand(receivers, plan["odim"])
    def evaluate(kernel, bank, grad):
        y, density = torch.empty_like(dy), torch.empty_like(ds)
        kernel.forward(x, h, bank, src, half, parity, keys, span, t, *csr(dst), y, density)
        dx = torch.empty_like(x) if grad else x.new_empty(0)
        dv = torch.full((edges, 3), .125, device=device, dtype=torch.float64)
        kernel.reverse(x, h, jac, directions, bank, dst, half, parity, keys, span, t,
                       *csr(src), dy, ds, dx, dv, 1.75)
        return y, density, dx, dv
    for grad in (True, False):
        expected = evaluate(full, expanded, grad)
        actual = evaluate(window, table, grad)
        for out, ref in zip(actual, expected, strict=True):
            torch.testing.assert_close(out, ref, rtol=0., atol=32*torch.finfo(torch.float32).eps)
        if grad:
            assert actual[2][6].abs().sum() > 0 and actual[2][-1].count_nonzero() == 0
        assert torch.all(actual[3][-1] == .125) and torch.all(actual[3][7] == .125)
