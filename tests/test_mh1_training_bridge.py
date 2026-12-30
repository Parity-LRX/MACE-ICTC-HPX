# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Compare every head of the live MH-1 linear composition with native e3nn."""
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")
o3 = pytest.importorskip("e3nn.o3")
blocks = pytest.importorskip("mace.modules.blocks")

from mace_ictc.interfaces.foundation_training import FoundationTrainingConfig
from mace_ictc.interfaces.mh1_training import live_bridge
from mace_ictc.models.fp32_policy import strict_fp32

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _model():
    scalar = o3.Irreps("512x0e")
    both = o3.Irreps("512x0e + 512x1o")
    message = o3.Irreps("128x0e + 128x1o")
    heads = o3.Irreps("6x0e")
    out0 = blocks.LinearReadoutBlock(both, heads)
    out1 = blocks.NonLinearReadoutBlock(
        scalar, o3.Irreps("96x0e"), torch.nn.functional.silu, heads, num_heads=6)
    modules = (o3.Linear(scalar, both), o3.Linear(both, scalar), o3.Linear(both, message),
               o3.Linear(both, both), o3.Linear(scalar, scalar), out0, out1)
    for layer in modules:
        layer.cuda().float()
    skip0, skip1, up, prod0, prod1 = modules[:5]
    native = SimpleNamespace(interactions=(SimpleNamespace(skip_tp=skip0),
                                           SimpleNamespace(skip_tp=skip1, linear_up=up)),
                             products=(SimpleNamespace(linear=prod0, use_sc=True),
                                       SimpleNamespace(linear=prod1, use_sc=True)),
                             readouts=(out0, out1), heads=tuple(range(6)))
    prepared = SimpleNamespace(layers=(SimpleNamespace(degree=object()), SimpleNamespace(degree=object())))
    return native, prepared, tuple(p for layer in modules for p in layer.parameters())


def test_no_composition_for_unrecognized_or_legacy_linear_paths():
    native, prepared, _ = _model()
    config = FoundationTrainingConfig()
    assert live_bridge.supported(native, prepared, config)
    assert not live_bridge.supported(native, prepared, FoundationTrainingConfig(training_execution="legacy"))
    for module in (native.readouts[0], native.readouts[1], native.products[0].linear):
        with module.register_full_backward_pre_hook(lambda *_: None):
            assert not live_bridge.supported(native, prepared, config)
        assert live_bridge.supported(native, prepared, config)
    native.products[1].use_sc = False
    assert not live_bridge.supported(native, prepared, config)
    native.products[1].use_sc = True
    native.readouts[1].num_heads = 5
    assert not live_bridge.supported(native, prepared, config)
    native.readouts[1].num_heads = 6
    native.interactions[0].skip_tp = native.products[0].linear
    assert not live_bridge.supported(native, prepared, config)


def test_all_head_outputs_and_mixed_vjps():
    strict_fp32()
    torch.manual_seed(812)
    native, prepared, parameters = _model()
    assert live_bridge.supported(native, prepared, FoundationTrainingConfig())
    n = 18
    heads = torch.arange(n, device="cuda") % 6
    input_rows = tuple(torch.randn(n, d, device="cuda", dtype=torch.float32, requires_grad=True)
                       for d in (512, 2048, 512))
    tangent = tuple(torch.randn_like(x) for x in input_rows)

    def evaluate(fold):
        emb, p0, p1 = input_rows
        start, end = native.interactions
        read0, read1 = native.readouts
        if fold:
            up, first, bias, readout = live_bridge.first(native, p0, emb)
            last = live_bridge.second(native, p1, heads, bias, readout)
        else:
            state = native.products[0].linear(p0) + start.skip_tp(emb)
            up = end.linear_up(state)
            first = read0(state, heads)
            last = read1(native.products[1].linear(p1) + end.skip_tp(state), heads)
        loss = up.square().mean() + first.square().mean() + last.square().mean()
        gradient = torch.autograd.grad(loss, input_rows, create_graph=True)
        mixed = torch.autograd.grad(loss + sum((u*v).sum() for u, v in zip(gradient, tangent)), parameters)
        return up, first, last, *gradient, *mixed

    for current, reference in zip(evaluate(True), evaluate(False), strict=True):
        torch.testing.assert_close(current, reference, rtol=3e-5, atol=2e-5)
