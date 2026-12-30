# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Local full-channel receiver transpose against the paired polynomial adjoint."""

import pytest
import torch

pytest.importorskip("triton")
from test_frozen_c64_message import _layout

from mace_ictc.models.generated_cartesian_message import _literal
from mace_ictc.models.periodic import frozen_c64_receiver as receiver
from mace_ictc.models.periodic import polynomial


def test_receiver_codegen_retains_all_sparse_entries():
    p, projection = _layout(torch.device("cpu"))
    rows = list(projection["static_rows"])
    # No new FP32 sparsification on top of the supplied projector.
    tiny = 2.**-70
    rows[0] = ((rows[0][0][0], tiny), *rows[0][1:])
    args = p["path_specs"], tuple(p["ooffset"].items()), tuple(p["counts"].items()), tuple(rows), p["bdim"]
    for stash in (0, 32, 48):
        cuda, components = receiver._source(*args, stash)
        assert _literal(tiny) in cuda
        assert cuda.count("*v") == sum(map(len, rows))
        assert 48 <= components <= 88
        assert cuda.count("=V[") == 40 and cuda.count("=shared_pack(&P[") == stash//4
        assert cuda.count("=gate_and_slope(coeff+") == 10
        assert cuda.count("__shfl_xor_sync") == 16
        assert cuda.count("atomicAdd(DH+") == cuda.count("atomicAdd(DR+") == 1
        assert "int64_t(banks[k])*2560" in cuda and "const int64_t dst=blockIdx.x" in cuda
    assert receiver.prepare({}, 3) is None
    with pytest.raises(ValueError, match="stash"):
        receiver.prepare({}, 3, stash=47)


@pytest.mark.parametrize("stash", (0, 32, 48))
@torch.no_grad()
def test_cuda_c64_receivers_against_half_bonds(stash):
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("NVIDIA CUDA SM80+ required")
    device = torch.device("cuda", torch.cuda.current_device())
    rng = torch.Generator(device=device).manual_seed(8739)

    def rand(*shape):
        return .2*torch.randn(*shape, dtype=torch.float32, device=device, generator=rng)

    p, projection = _layout(device)
    spec = dict(plan=p, projection=projection, radial_table=rand(7, 4, 640), channel_tile=64)
    baseline = spec["polynomial_extension"] = polynomial.prepare(spec, 1, 64, 3, interleave_bonds=True)
    assert receiver.prepare(spec, 5, stash=stash) is None
    assert receiver.prepare(dict(spec, receiver_compact=True), 3, stash=stash) is None
    candidate = receiver.prepare(spec, 3, stash=stash)
    assert candidate is not None and candidate._ictc_receiver_stash == stash
    assert spec["polynomial_extension"] is baseline

    for nodes, edges, pad in ((17, 139, 0), (6, 35, 1), (3, 1, 0), (2, 0, 0)):
        ix = torch.arange(edges, device=device)
        s, t = (ix*3+1) % (nodes-1), (ix*7+2) % (nodes-1)
        t[:67] = 0  # traverse multiple 32-arc windows, including a partial last window
        if edges:
            s[0] = t[0]
        destinations = torch.stack((t, s), 1).flatten()
        ptr = ix.new_zeros(nodes+1)
        ptr[1:] = torch.bincount(destinations, minlength=nodes).cumsum(0)
        arcs = destinations.argsort(stable=True)
        j = ((ix+1)%8-1).int()
        r = torch.linspace(-1., 1., edges, dtype=torch.float32, device=device)
        h = rand(edges*16+pad)[pad:].view(edges, 16)
        x, v = rand(nodes, 256), rand(nodes, 2560)
        # Change the table too. The extension may retain only generated code.
        table = rand(7, 4, 640)
        before = table.clone()
        args = x, h, table, r, j, s, t
        seed = rand(edges)
        expected = torch.zeros_like(x), torch.zeros_like(h), seed.clone()
        actual = torch.zeros_like(x), torch.zeros_like(h), seed.clone()
        baseline.polynomial_adjoint(*args, v, *expected)
        candidate.receiver_adjoint(*args, ptr, arcs, v, *actual)
        assert torch.equal(before, table)
        assert not actual[0][-1].any() and not actual[1][j<0].any()
        assert torch.equal(actual[2][j<0], seed[j<0])
        for result, ref in zip(actual, expected, strict=True):
            if result.numel():
                limit = 32*torch.finfo(torch.float32).eps*ref.double().abs().amax().clamp_min(1.)
                delta = (result.double()-ref.double()).abs().amax()
                assert delta <= limit, (delta, limit)
        with pytest.raises(RuntimeError, match="complete C64 incidence"):
            candidate.receiver_adjoint(*args, ptr[:-1], arcs, v, *actual)
