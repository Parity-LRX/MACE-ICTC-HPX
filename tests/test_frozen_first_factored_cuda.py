# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""C64/C128 warp implementation versus the original sender/receiver radial table."""

import pytest
import torch

pytest.importorskip("triton")

from mace_ictc.models.periodic.frozen_first_factored import prepare_factored
from test_frozen_first_moments import _cuda, _fixture, _original_table, _reference
from test_frozen_first_windows import _graph, _VOCABULARY


@pytest.mark.parametrize("alternate,sparse", [(False, False), (True, True)])
@pytest.mark.parametrize("channels", [64, 128])
@pytest.mark.parametrize("degree", [1, 2, 3])
@torch.no_grad()
def test_warp_first_cubic_against_original_bank(monkeypatch, alternate, sparse, channels, degree):
    device = _cuda()
    args = _fixture(device, channels, 1, degree, 2, 64, 3, atomic_numbers=_VOCABULARY)
    model, table, specs, _ = args
    graph = _graph(device, 151, alternate=alternate)
    if sparse:
        # Noncontiguous supported channels, including lanes on each side
        # of the 32-channel forward slab boundary. Keep the odd l paths.
        layer = model.interactions[0]
        layer.tp.weight[:, 1::3] = 0.
        layer.fc[-1].weight[3::5] = 0.
        layer.message_selector.weights["1"][:, 2::7, :] = 0.
    monkeypatch.setenv("HPX_ORDINARY_FIRST_FACTORED_CUDA", "0")
    monkeypatch.setenv("HPX_ORDINARY_FIRST_SELECTOR_CUDA", "1" if alternate else "0")
    original = prepare_factored(*args, graph, page=13, budget=8 << 20, consume=True)
    assert original._cuda is None and original._cuda_selector is None
    monkeypatch.setenv("HPX_ORDINARY_FIRST_FACTORED_CUDA", "1")
    limit = original.planned_bytes
    assert prepare_factored(*args, graph, page=13, budget=limit-1, consume=True) is None
    warp = prepare_factored(*args, graph, page=13, budget=limit, consume=True)
    assert warp._cuda is not None and warp.scratch_bytes == 0
    assert (warp._cuda_selector is not None) == alternate
    assert warp.retained_bytes == original.retained_bytes and warp.planned_bytes == limit
    assert not any(torch.is_tensor(x) for x in vars(warp._cuda).values())
    assert prepare_factored(*args, graph, page=13, budget=8 << 20)._cuda is None
    n, e = graph.num_atoms, graph.num_bonds
    gen = torch.Generator(device=device).manual_seed(70243)

    def sample(*shape):
        return .1*torch.randn(*shape, device=device, dtype=torch.float32, generator=gen)

    # CSR includes an isolated node, a periodic self-image, a receiver
    # spanning several 32-edge batches and partial receiver/edge warps.
    x = torch.linspace(-1., 1., e, device=device, dtype=torch.float32)
    hd = (degree+1)**2
    y, seed, initial_dr = sample(e, hd), sample(n, hd*channels), sample(e)
    if hd == 9 and sparse:
        # Also exercise a base address offset by one FP32 word.
        y = sample(e*hd+1)[1:].view(e, hd)
    j = (torch.arange(e, device=device)%8-1).int()
    j[-7:] = -1
    expected = _reference(graph, model, _original_table(model, table, specs), x, j, y, seed, initial_dr)
    for plan in (original, warp):
        out = torch.full_like(seed, float("nan"))
        dy, dr = torch.full_like(y, float("nan")), initial_dr.clone()
        plan.forward(x, j, y, out)
        plan.adjoint(x, j, y, seed.clone(), dy, dr, consume=True)
        for actual, ref in zip((out, dy, dr), expected, strict=True):
            bound = 32*torch.finfo(torch.float32).eps*ref.double().abs().amax().clamp_min(1.)
            error = (actual.double() - ref.double()).abs().amax()
            assert error <= bound, (error, bound)
        assert not out[-1].any() and not dy[j < 0].any()
        assert torch.equal(dr[j < 0], initial_dr[j < 0])


@pytest.mark.parametrize("c,degree,width,radial", [
    (33, 3, 64, 3), (96, 2, 64, 3), (64, 3, 29, 3), (128, 3, 64, 5),
])
@torch.no_grad()
def test_other_layouts_keep_generic_factored_path(monkeypatch, c, degree, width, radial):
    device = _cuda()
    monkeypatch.setenv("HPX_ORDINARY_FIRST_FACTORED_CUDA", "1")
    args = _fixture(device, c, 1, degree, 2, width, radial, atomic_numbers=_VOCABULARY)
    graph = _graph(device, 151)
    plan = prepare_factored(*args, graph, page=13, budget=8 << 20, consume=True)
    assert plan is not None and plan._cuda is None


@torch.no_grad()
def test_qualified_default_and_explicit_opt_out_share_original_budget(monkeypatch):
    device = _cuda()
    args = _fixture(device, 64, 1, 3, 2, 64, 3, atomic_numbers=_VOCABULARY)
    graph = _graph(device, 151)
    monkeypatch.delenv("HPX_ORDINARY_FIRST_FACTORED_CUDA", raising=False)
    monkeypatch.delenv("HPX_ORDINARY_FIRST_SELECTOR_CUDA", raising=False)
    default = prepare_factored(*args, graph, page=13, budget=8 << 20, consume=True)
    assert default._cuda is not None and default._cuda_selector is not None
    monkeypatch.setenv("HPX_ORDINARY_FIRST_SELECTOR_CUDA", "0")
    edge_only = prepare_factored(*args, graph, page=13, budget=default.planned_bytes, consume=True)
    assert edge_only._cuda is not None and edge_only._cuda_selector is None
    assert edge_only.retained_bytes == default.retained_bytes and edge_only.scratch_bytes == 0
    monkeypatch.delenv("HPX_ORDINARY_FIRST_SELECTOR_CUDA")
    monkeypatch.setenv("HPX_ORDINARY_FIRST_FACTORED_CUDA", "0")
    original = prepare_factored(*args, graph, page=13, budget=8 << 20, consume=True)
    assert original._cuda is None and original._cuda_selector is None
    assert default.retained_bytes == original.retained_bytes
    assert default.planned_bytes == original.planned_bytes and default.scratch_bytes == 0


@pytest.mark.parametrize("channels", [64, 128])
@pytest.mark.parametrize("degree", [1, 2, 3])
@torch.no_grad()
def test_in_place_selector_and_transpose(monkeypatch, channels, degree):
    device = _cuda()
    monkeypatch.setenv("HPX_ORDINARY_FIRST_SELECTOR_CUDA", "1")
    monkeypatch.setenv("HPX_ORDINARY_FIRST_FACTORED_CUDA", "1")
    args = _fixture(device, channels, 1, degree, 2, 64, 3, atomic_numbers=_VOCABULARY)
    graph = _graph(device, 151)
    plan = prepare_factored(*args, graph, page=13, budget=8 << 20, consume=True)
    assert plan._cuda_selector is not None and plan.scratch_bytes == 0
    assert not any(torch.is_tensor(x) for x in vars(plan._cuda_selector).values())
    n, c, hd = graph.num_atoms, channels, (degree+1)**2
    gen = torch.Generator(device=device).manual_seed(894125)
    for reverse in (False, True):
        source = torch.randn(n, hd*c, device=device, generator=gen)
        expected = []
        for ell in range(degree+1):
            m = 2*ell+1
            values = source[:, ell*ell*c:(ell+1)**2*c].double()
            q = plan.selector[ell, graph._node_type].double()
            if reverse:
                out = values.reshape(n, c, m).transpose(1, 2) @ q
            else:
                out = q @ values.reshape(n, m, c).transpose(1, 2)
            expected.append(out.reshape(n, m*c))
        ref = torch.cat(expected, dim=1)
        for offset in (4, 2):
            # One aligned field, one 8-byte aligned but non-float4 fallback.
            storage = source.new_full((source.numel()+8,), -37.)
            field = storage[offset:offset+source.numel()].view_as(source)
            field.copy_(source)
            plan._transform_all(field, reverse)
            assert (storage[:offset] == -37.).all() and (storage[offset+source.numel():] == -37.).all()
            bound = 32*torch.finfo(torch.float32).eps*ref.abs().amax().clamp_min(1.)
            error = (field.double() - ref).abs().amax()
            assert error <= bound, (error, bound)
