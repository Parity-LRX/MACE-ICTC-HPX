"""Precision and layout contracts for the two frozen ordinary readouts."""

import pytest
import torch

triton = pytest.importorskip("triton")

from mace_ictc.models.periodic import frozen_inference as original
from mace_ictc.models.periodic.ordinary_readout import energy_readouts, final_readout


pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip,
                                reason="NVIDIA CUDA Triton required")
_CASES = [
    # n, C, H, pitch of the first state, ownership, wide offsets
    (17, 128, 16, 512, "none", False),
    (19, 97, 13, 398, "weighted", True),
    (9, 64, 7, 64, "boolean", False),
    (1, 17, 3, 21, "zero", True),
]


def _inputs(n, c, h, pitch, ownership):
    rng = torch.Generator(device="cuda").manual_seed(182934)

    def rand(*shape, dtype=torch.float64):
        return torch.randn(*shape, dtype=dtype, device="cuda", generator=rng)

    # The skip state can contain additional vector or higher-L components.
    # Pad their contents with NaNs to detect reads outside the scalar plane.
    a = rand(n, pitch, dtype=torch.float32)*.25
    a[:, c:] = float("nan")
    b = rand(n*c+2, dtype=torch.float32)[1:-1].view(n, c)
    b.mul_(.25)
    z = torch.arange(n, device="cuda")%5
    mask = None
    if ownership == "weighted":
        mask = torch.linspace(-1.75, 1.3, n, device="cuda", dtype=torch.float64)
        mask[::5] = 0.
    elif ownership == "boolean":
        mask = z%2 == 0
    elif ownership == "zero":
        mask = torch.zeros(n, device="cuda", dtype=torch.float32)
    return (a, b, z, mask, rand(5, h, c)*.03125, rand(h, c)*.04, rand(h)*.125,
            rand(5, h)*.08, rand(c)*.064, rand(5)*.11)


def _buffer(size, dtype, *, capacity=None):
    # A buggy D1-stride write must still land inside the guard allocation.
    fill = -10984.25
    capacity = size if capacity is None else capacity
    base = torch.full((capacity+32,), fill, device="cuda", dtype=dtype)

    def check():
        assert (base[:16]==fill).all() and (base[16+size:]==fill).all()

    return base[16:16+size], check


def _bilayer(kernel, data, factors, wide):
    a, b, z, mask, skip, product, tail, bias, linear, linear_bias = data
    n, c = b.shape
    h = len(tail)
    e, check_e = _buffer(n, torch.float64)
    da, check_a = _buffer(n*c, torch.float32, capacity=a.numel())
    db, check_b = _buffer(n*c, torch.float32)
    kernel[(n,)](a, b, z, z if mask is None else mask, skip, product, tail, bias,
                 linear, linear_bias, e, da, db, n, c, h, triton.next_power_of_2(c),
                 triton.next_power_of_2(h), a.stride(0), *factors, mask is not None,
                 WIDE=wide, num_warps=4)
    check_e()
    check_a()
    check_b()
    return e, da.view(n, c), db.view(n, c)


def _final(kernel, data, prior, factors, wide):
    _, x, z, mask, _, w, tail, *_ = data
    n, c = x.shape
    h = len(tail)
    energy, check_e = _buffer(n, torch.float64)
    energy.copy_(prior)
    dx, check_x = _buffer(n*c, torch.float32)
    kernel[(n,)](x, w, tail, z if mask is None else mask, energy, dx, c, h,
                 triton.next_power_of_2(c), triton.next_power_of_2(h), *factors,
                 mask is not None, WIDE=wide, num_warps=4)
    check_e()
    check_x()
    return energy, dx.view(n, c)


def _reference(data, factors, prior=None):
    a, b, z, mask, skip, product, tail, bias, linear, linear_bias = data
    a = a[:, :b.size(1)]
    terms = product.float()*b[:, None, :]
    if prior is None:
        scale, shift, head1, head2, act = factors
        first = (linear*a.double()).sum(1)+linear_bias[z]
        hidden = (terms+skip[z].float()*a[:, None, :]).sum(-1)+bias[z].float()
    else:
        head2, scale, shift, act = factors
        hidden = terms.sum(-1)
    sigmoid = torch.sigmoid(hidden)
    last = ((hidden*sigmoid).double()*tail).sum(-1)
    derivative = (sigmoid*(1.+hidden*(1.-sigmoid))).double()
    seed = torch.full_like(last, scale)
    if mask is not None:
        seed *= mask.double()
    dh = derivative*tail*(head2*act)*seed[:, None]
    db = (dh[:, :, None]*product).sum(1).float()
    if prior is not None:
        return (prior+last*(head2*act))*scale+shift, db
    da = (linear*head1*seed[:, None]+(dh[:, :, None]*skip[z]).sum(1)).float()
    return (first*head1+last*act*head2)*scale+shift, da, db


def _compare(actual, expected):
    for a, b in zip(actual, expected, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        bound = 32*torch.finfo(torch.float32).eps*max(1., float(b.abs().max()))
        assert float((a-b).abs().max()) <= bound
    assert actual[0].dtype == torch.float64
    assert abs(float(actual[0].sum()-expected[0].sum()))/len(actual[0]) < 1.e-6


@pytest.mark.parametrize("n,c,h,pitch,ownership,wide", _CASES)
def test_bilayer_mixed_readout(n, c, h, pitch, ownership, wide):
    assert energy_readouts.arg_names == original._energy_readouts.arg_names
    data = _inputs(n, c, h, pitch, ownership)
    factors = (.953821, -.132719, -.673831, 1.432715, 1.6791767923968743)
    actual = _bilayer(energy_readouts, data, factors, wide)
    _compare(actual, _reference(data, factors))
    _compare(actual, _bilayer(original._energy_readouts, data, factors, wide))
    if data[3] is not None:
        unmasked = (*data[:3], None, *data[4:])
        assert torch.equal(actual[0], _bilayer(energy_readouts, unmasked, factors, wide)[0])
        for gradient in actual[1:]:
            assert not gradient[data[3]==0].any()


@pytest.mark.parametrize("n,c,h,pitch,ownership,wide", _CASES)
def test_multilayer_mixed_readout(n, c, h, pitch, ownership, wide):
    assert final_readout.arg_names == original._final_readout.arg_names
    data = _inputs(n, c, h, pitch, ownership)
    factors = (-.718129, -1.253137, .193758, 1.6791767923968743)
    prior = torch.linspace(-.8, .33, n, device="cuda", dtype=torch.float64)
    actual = _final(final_readout, data, prior, factors, wide)
    _compare(actual, _reference(data, factors, prior))
    _compare(actual, _final(original._final_readout, data, prior, factors, wide))
    if data[3] is not None:
        unmasked = (*data[:3], None, *data[4:])
        assert torch.equal(actual[0], _final(final_readout, unmasked, prior, factors, wide)[0])
        assert not actual[1][data[3]==0].any()


def test_readout_fp64_cancellation_and_fp32_hidden():
    data = _inputs(1, 64, 3, 256, "none")
    for t in data:
        if t is not None:
            t.zero_()
    a, b, _, _, skip, product, tail, bias, linear, linear_bias = data
    # The two zero activations have derivative 1/2. The third saturates
    # sigmoid in FP32. Losing a tail, matrix or first-head bit changes the
    # result after cancellation, even when the stored gradient is FP32.
    skip[0, 0, 0], skip[0, 1, 0] = 1.+2.**-28, -1.
    product[0, 1], product[1, 1] = 1.+2.**-30, -1.
    tail[0], tail[1], tail[2] = 1., 1., 1.+2.**-30
    bias[0, 2] = 24.
    linear[3], linear_bias[0], a[0, 3] = 1.+2.**-29, -1., 1.
    skip[0, 0, 4], linear[4] = 2.+2.**-25, 1.
    e, da, db = _bilayer(energy_readouts, data, (1.125, -27., -1., 1., 1.), True)
    assert e.item() == (24.*(1.+2.**-30)-2.**-29)*1.125-27.
    assert da[0, 0].item() == 1.125*2.**-29
    assert db[0, 1].item() == 1.125*2.**-31
    assert da[0, 4].item() == 1.125*2.**-26

    product[2, 2], b[0, 2] = 24., 1.
    prior = tail.new_tensor([-24.+2.**-32])
    e, dx = _final(final_readout, data, prior, (1., .9375, 0., 1.), False)
    assert e.item() == (24.*2.**-30+2.**-32)*.9375
    assert dx[0, 1].item() == .9375*2.**-31

    # A tiny difference on either side of a unit term is invisible to
    # FP32 projection but survives an accidental FP64 projection.
    product.zero_()
    tail.zero_()
    tail[0] = 1.
    b.fill_(1.)
    product[0, 0], product[0, 1] = 1.+2.**-28, -1.
    factors = (1., 1., 0., 1.)
    prior.zero_()
    assert _final(final_readout, data, prior, factors, False)[0].item() == 0.
    assert _final(original._final_readout, data, prior, factors, False)[0].item() > 0.
