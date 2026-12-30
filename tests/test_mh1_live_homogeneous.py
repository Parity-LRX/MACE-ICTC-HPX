# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""The constant column stays in the learned projection and its mixed VJP."""
import pytest
import torch
from torch.nn import functional as F

pytest.importorskip("triton")

from mace_ictc.interfaces.mh1_training.live_message import _LiveHomogeneous


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("needs", ["both", "hidden", "weights"])
@pytest.mark.parametrize("rows", [3, 8193])
def test_live_cutoff_column_vjps(rows, needs):
    from mace_ictc.models.fp32_policy import strict_fp32

    strict_fp32()
    torch.manual_seed(3701)

    def sample(*shape, require=True):
        return (torch.randn(*shape, device="cuda", dtype=torch.float32) / 8).requires_grad_(require)

    x = sample(rows, 6, 64, require=needs != "weights")
    c = sample(rows, 6, 1, require=False)
    w = sample(128, 65, require=needs != "hidden")
    v = sample(rows, 6, 128)
    inputs = tuple(y for y in (x, w) if y.requires_grad)
    t = tuple(torch.randn_like(y) for y in inputs)

    def evaluate(y):
        direct = torch.autograd.grad(y, inputs, v, retain_graph=True)
        first = torch.autograd.grad(y, inputs, v, create_graph=True)
        mixed = torch.autograd.grad(first, (*inputs, v), t, allow_unused=True)
        return y, *direct, *first, *mixed

    actual = evaluate(_LiveHomogeneous.apply(x, c, w))
    reference = evaluate(F.linear(torch.cat((x, c), dim=-1), w))
    for got, ref in zip(actual, reference, strict=True):
        if ref is None:
            assert got is None
        else:
            torch.testing.assert_close(got, ref, atol=2e-5, rtol=2e-5)
    if w.requires_grad:
        assert actual[len(inputs)][:, -1].abs().max() > 0
