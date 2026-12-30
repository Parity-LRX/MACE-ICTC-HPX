# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""The optional C64 receiver and paired adjoint against the ordinary generated pair."""

import weakref

import pytest
import torch

pytest.importorskip("triton")
from mace_ictc.models.periodic import frozen_c64_message as c64
from mace_ictc.models.periodic import polynomial


def _layout(device):
    from mace_ictc.models.bond_projection import projection_plan
    from mace_ictc.models.fused_message import _plan
    from mace_ictc.models.ictd_irreps import EdgeWeightedPathPreservingTensorProduct

    paths = [(i, j, k) for i in range(2) for j in range(4) for k in range(4)
             if abs(i-j) <= k <= i+j and not (i+j+k)%2]
    with torch.random.fork_rng(devices=[]):
        tp = EdgeWeightedPathPreservingTensorProduct(channels=64, lmax=3, allowed_paths=paths,
                                                    internal_compute_dtype=torch.float32)
    projection = projection_plan(tp, tp._get_bond_projectors(device, torch.float32), device, torch.float32)
    plan = dict(_plan(tp, (0, 1), device, True), inference_degree_layout=True, csr_accumulator_limit=24)
    return plan, projection


def test_unavailable_and_template_drift():
    assert c64.prepare({}, 3) is None
    assert c64.prepare({}, 3, mode="single") is None
    with pytest.raises(ValueError, match="HPX_ORDINARY_C64_MESSAGE"):
        c64.prepare({}, 3, mode="typo")
    with pytest.raises(RuntimeError, match="Unexpected CSR source"):
        c64._prefetch("obsolete", 3)


@pytest.mark.parametrize("degree", (3, 5, 7))
def test_exact_vector_pack_and_generated_offsets(degree):
    # Compare bits, including negative zero and a subnormal.
    words = torch.arange(7*(degree+1)*640, dtype=torch.int32).view(7, degree+1, 640)
    words[0, 0, 0] = -2**31
    original = words.clone()
    packed = c64._pack(words.view(torch.float32)).view(torch.int32)
    for begin in range(0, degree+1, 4):
        block = packed[:, begin:begin+4].view(7, 640, -1)
        assert torch.equal(block, words[:, begin:begin+4].transpose(1, 2))
    assert torch.equal(words, original)
    p, projection = _layout(torch.device("cpu"))
    for tile in (32, 64):
        for butterfly in (False, True):
            _, _, cuda, _ = c64._sources(p["path_specs"], tuple(p["ooffset"].items()), tuple(p["counts"].items()),
                                          projection["static_rows"], projection["bdim"], degree, tile, butterfly)
            assert cuda.count("const int64_t incidence=ORDER[index];") == 1
            assert cuda.count(f"int64_t row=int64_t(bank)*{(degree+1)*640};") == 2
            assert cuda.count("horner<false>") == 10
            assert cuda.count("horner<true>") == 10*(tile//32)
            assert cuda.count("__shfl_xor_sync") == 16*int(butterfly)
            assert ("atomicAdd(DG+e,dr)" in cuda) == (tile == 32)
            assert ("atomicAdd(DH+" in cuda) == (tile == 32)
            assert "gate_value(" not in cuda and "gate_and_slope(" not in cuda


def _run(spec, x, h, r, j, s, t, ptr, order, seed, radius_seed):
    ext, table = spec["polynomial_extension"], spec["radial_table"]
    out = torch.zeros_like(seed)
    ext.polynomial_forward(x, h, spec["unit"], table, r, j, s, t, r.new_empty(0), ptr, order,
                           s.new_empty(0), out, 0, True)
    dx, dh, dr = torch.zeros_like(x), torch.zeros_like(h), radius_seed.clone()
    ext.polynomial_adjoint(x, h, table, r, j, s, t, seed, dx, dh, dr)
    assert torch.equal(dr[j < 0], radius_seed[j < 0])
    assert not dh[j < 0].any() and not dx[-1].any()
    return out, dx, dh, dr


@pytest.mark.parametrize("mode", ("single", "forward", "prefetch64", "butterfly64", "prefetch32", "butterfly32"))
@torch.no_grad()
def test_cuda_dynamic_second_message_and_vjp(mode):
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("NVIDIA CUDA SM80+ required")
    device = torch.device("cuda", torch.cuda.current_device())
    p, projection = _layout(device)
    rng = torch.Generator(device=device).manual_seed(71923)

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=torch.float32, generator=rng) * .25

    table = rand(7, 4, 640)
    saved = table.clone()
    spec = dict(plan=p, projection=projection, unit=table.new_ones(10, 64), channel_tile=64, radial_table=table)
    extension = spec["polynomial_extension"] = polynomial.prepare(spec, 1, 64, 3, interleave_bonds=True)
    for bad in (dict(receiver_compact=True), dict(plan=dict(p, c=128)),
                dict(radial_table=table.clone().requires_grad_()), dict(channel_tile=32)):
        assert c64.prepare(dict(spec, **bad), 3, mode=mode) is None
    candidate = c64.prepare(spec, 3, mode=mode)
    assert candidate is not None and candidate["plan"]["csr_accumulator_limit"] == 48
    assert spec["plan"] is p and p["csr_accumulator_limit"] == 24
    assert spec["polynomial_extension"] is extension and candidate["radial_table"] is table
    for n, edges, misaligned in ((19, 137, 0), (5, 7, 1), (3, 0, 0)):
        ix = torch.arange(edges, device=device)
        s, t = (ix*7+1) % (n-1), (ix*11+3) % (n-1)
        t[:35] = 0
        if edges:
            t[2] = s[2]  # both incidences of a periodic self image
        receivers = torch.stack((t, s), 1).flatten()
        ptr = s.new_zeros(n+1)
        ptr[1:] = torch.bincount(receivers, minlength=n).cumsum(0)
        order = receivers.argsort(stable=True)
        h = rand(edges*16+misaligned)[misaligned:].view(edges, 16)
        r = torch.linspace(-1., 1., edges, device=device, dtype=torch.float32)
        j = ((ix+1) % 8 - 1).int()
        args = rand(n, 256), h, r, j, s, t, ptr, order, rand(n, 2560), rand(edges)
        ref = _run(spec, *args)
        actual = _run(candidate, *args)
        for value, expected in zip(actual, ref, strict=True):
            if value.numel():
                limit = 32*torch.finfo(torch.float32).eps*expected.double().abs().amax().clamp_min(1.)
                assert (value.double()-expected.double()).abs().amax() <= limit
    assert torch.equal(table, saved)
    if mode != "single":
        packed = weakref.ref(candidate["polynomial_extension"]._packed)
        del candidate
        assert packed() is None
