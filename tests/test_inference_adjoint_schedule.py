# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Device coverage and workload boundaries of automatic inference dispatch."""
from types import SimpleNamespace

import pytest
import torch

from mace_ictc.models.inference_adjoint_schedule import adjoint_plan, choose_channel_tile
from mace_ictc.models.operator_plans import supports_triton_cuda


def _plan(**kwargs):
    return dict(dict(inference_adjoint_channel_tile="auto", generated_channel_tile=0,
                     inference_degree_layout=True, generated_geometry_streaming=True,
                     generated_specialized_adjoint=True, c=192,
                     path_specs=((0, 7, 0, 0, 7, 0, 7),)), **kwargs)


@pytest.mark.parametrize("cc", [(7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)])
def test_auto_uses_cuda_capability_not_product_name(monkeypatch, cc):
    from mace_ictc.interfaces import omat_forward_schedule

    device = torch.device("cuda:1")
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.version, "hip", None)
    def capability(d):
        assert d == device
        return cc

    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    monkeypatch.setattr(omat_forward_schedule, "angular_layout", lambda layout, columns: layout)
    plan = _plan()
    selected = adjoint_plan(plan, SimpleNamespace(device=device), 4096, True)
    enabled = cc >= (8, 0)
    assert selected["generated_channel_tile"] == (64 if enabled else 0)
    assert plan["generated_channel_tile"] == 0
    assert supports_triton_cuda(device) == enabled
    assert omat_forward_schedule.supported(device, True, ()) == enabled
    assert not omat_forward_schedule.supported(device, False, ())
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.version, "hip", "6.0")
    assert adjoint_plan(plan, SimpleNamespace(device=device), 4096, True) is plan
    assert not omat_forward_schedule.supported(device, True, ())


def test_workload_guards_and_explicit_overrides():
    for change in (dict(c=128), dict(c=160), dict(c=257), dict(path_specs=()),
                   dict(path_specs=((0, 5, 0, 0, 5, 0, 5),)), dict(inference_degree_layout=False),
                   dict(generated_geometry_streaming=False), dict(generated_specialized_adjoint=False)):
        assert choose_channel_tile(_plan(**change), 8192, (9, 0)) == 0
    plan = _plan()
    assert choose_channel_tile(plan, 4095, (9, 0)) == 0
    assert choose_channel_tile(plan, 4096, (9, 0), False) == 0
    x = SimpleNamespace(device=torch.device("cpu"))
    assert adjoint_plan(plan, x, 8192, True) is plan
    for tile in (0, 32, 64):
        fixed = _plan(inference_adjoint_channel_tile=tile)
        assert adjoint_plan(fixed, x, 8192, True)["generated_channel_tile"] == tile
        assert adjoint_plan(fixed, x, 8192, False) is fixed
    for role in ("need_geometry", "need_gate"):
        assert adjoint_plan(plan, None, 8192, True, **{role: False}) is plan


def test_auto_cuda_joint_adjoint_matches_untiled():
    if not torch.cuda.is_available() or not supports_triton_cuda(torch.device("cuda")):
        pytest.skip("NVIDIA CUDA SM80+ required")
    from mace_ictc.models.generated_cartesian_message import generated_adjoint
    from test_frozen_receiver_message import _metadata

    channels, nodes, edges = 192, 128, 4096
    base, proj = _metadata(channels, 3, 3)
    base.update(generated_geometry_streaming=True, generated_specialized_adjoint=True,
                inference_adjoint_channel_tile="auto", generated_channel_tile=0)
    gen = torch.Generator(device="cuda").manual_seed(739)
    def rand(*shape):
        return 0.15 * torch.randn(*shape, device="cuda", dtype=torch.float32, generator=gen)

    x = rand(nodes, base["xdim"])
    sh = rand(edges, proj["hdim"])
    w = rand(base["p"], channels)
    g = rand(edges, base["p"], channels)
    src = torch.arange(edges, device=x.device) % nodes
    dst = (src + 1) % nodes
    v = rand(nodes, base["odim"])
    selected = adjoint_plan(base, x, edges, True)
    assert selected["generated_channel_tile"] == 64

    def run(policy):
        dx = torch.zeros_like(x)
        dh, dg = generated_adjoint(x, sh, w, g, src, dst, x.new_empty(0), v, dx, policy,
                                   proj, (True, True, True))
        return dx, dh, dg

    for result, ref in zip(run(selected), run(base)):
        torch.testing.assert_close(result, ref, atol=2e-5, rtol=2e-4)
