"""Live OMat Hermite construction/projection and their mixed derivatives."""
import json
import os
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

pytest.importorskip('triton')
from mace_ictc.interfaces.omat_radial_coefficients import hermite_coefficients, hermite_project


METRICS = []


@pytest.fixture(scope='module', autouse=True)
def _coefficient_receipt():
    yield
    path = os.environ.get('HPX_HERMITE_REPORT')
    if path:
        Path(path).write_text(json.dumps(dict(comparisons=METRICS,
            reference='original Torch FP64 inverse @ stack(value_lo,value_hi,slope_lo,slope_hi,curve_lo,curve_hi)',
            full_network_validation=False), indent=2, allow_nan=False)+'\n')


def _compare_coefficients(actual, expected, name, *, atol=2e-12, rtol=2e-12):
    delta = actual.detach()-expected.detach()
    METRICS.append(dict(name=name, max_abs=float(delta.abs().max()) if delta.numel() else 0.,
        relative_L2=float(delta.norm()/expected.detach().norm().clamp_min(1e-30)), atol=atol, rtol=rtol))
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def _inputs(device, *, dtype=torch.float32):
    generator = torch.Generator(device=device).manual_seed(317)
    jets = tuple(torch.randn(9, 5, device=device, dtype=torch.float64, generator=generator,
                             requires_grad=True) for _ in range(3))
    weight = torch.randn(7, 5, device=device, dtype=dtype, generator=generator, requires_grad=True)
    lower = torch.tensor([0, 1, 3, 4, 6, 7], device=device)
    upper = lower + 1
    equations = torch.tensor([
        [1, -1, 1, -1, 1, -1], [1, 1, 1, 1, 1, 1],
        [0, 1, -2, 3, -4, 5], [0, 1, 2, 3, 4, 5],
        [0, 0, 2, -6, 12, -20], [0, 0, 2, 6, 12, 20],
    ], device=device, dtype=torch.float64)
    return jets, weight, lower, upper, torch.linalg.inv(equations)


def _reference(jets, weight, lower, upper, inverse):
    data = torch.stack(tuple(value.index_select(0, side)
                             for value in jets for side in (lower, upper)), dim=1)
    return F.linear(inverse @ data, weight.double()).to(weight.dtype)


@pytest.mark.parametrize('chunk_cells', (1, 4, 19))
def test_projection_and_correlated_cotangent_match_reference(chunk_cells):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    jets, weight, lower, upper, inverse = _inputs(device)
    actual = hermite_project(jets, weight, lower, upper, inverse,
        chunk_bytes=chunk_cells * 2 * 6 * weight.size(0) * 8)
    expected = _reference(jets, weight, lower, upper, inverse)
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
    # Large correlated degree sensitivities exercise the six-term FP64
    # cancellation before returning a gradient to the original FP32 weight.
    gradient = torch.linspace(-3., 4., actual.numel(), device=device).reshape_as(actual) * 1e4
    parameters = *jets, weight
    left = torch.autograd.grad(actual, parameters, gradient)
    right = torch.autograd.grad(expected, parameters, gradient)
    for a, b in zip(left, right, strict=True):
        torch.testing.assert_close(a, b, rtol=3e-6, atol=2e-6)


def test_primitive_double_backward_uses_original_live_inputs():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    jets, weight, lower, upper, inverse = _inputs(device, dtype=torch.float64)
    function = lambda *inputs: hermite_project(inputs[:3], inputs[3], lower, upper, inverse, chunk_bytes=2048)
    assert torch.autograd.gradcheck(function, (*jets, weight), atol=1e-6, rtol=1e-5, fast_mode=True)
    assert torch.autograd.gradgradcheck(function, (*jets, weight), atol=2e-6, rtol=1e-5, fast_mode=True)


def test_current_weight_and_jet_updates_and_frozen_inputs():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    jets, weight, lower, upper, inverse = _inputs(device)
    for _ in range(2):
        actual = hermite_project(jets, weight, lower, upper, inverse, chunk_bytes=512)
        expected = _reference(jets, weight, lower, upper, inverse)
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
        with torch.no_grad():
            weight.add_(.125)
            jets[0].mul_(.95)
    weight.requires_grad_(False)
    output = hermite_project(jets, weight, lower, upper, inverse)
    gradients = torch.autograd.grad(output.sum(), jets)
    assert all(torch.isfinite(value).all() for value in gradients)
    frozen = tuple(value.detach() for value in jets)
    weight.requires_grad_(True)
    gradient, = torch.autograd.grad(hermite_project(frozen, weight, lower, upper, inverse).sum(), (weight,))
    assert torch.isfinite(gradient).all()


def test_projection_validation_and_empty_cell_bank():
    jets, weight, lower, upper, inverse = _inputs('cpu')
    output = hermite_project(jets, weight, lower[:0], upper[:0], inverse)
    assert output.shape == (0, 6, weight.size(0))
    gradients = torch.autograd.grad(output.sum(), (*jets, weight))
    assert all(torch.count_nonzero(value)==0 for value in gradients)
    with pytest.raises(ValueError, match='chunk_bytes'):
        hermite_project(jets, weight, lower, upper, inverse, chunk_bytes=True)


def test_noncontiguous_knot_jets_and_partial_gradient_inputs():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    jets, weight, lower, upper, inverse = _inputs(device)
    jets = tuple(value.T.contiguous().T.detach().requires_grad_(True) for value in jets)
    assert not jets[0].is_contiguous()
    jets[1].requires_grad_(False)
    actual = hermite_project(jets, weight, lower, upper, inverse, chunk_bytes=2048)
    expected = _reference(jets, weight, lower, upper, inverse)
    inputs = jets[0], jets[2], weight
    gradient = torch.ones_like(actual)
    left = torch.autograd.grad(actual, inputs, gradient)
    right = torch.autograd.grad(expected, inputs, gradient)
    for a, b in zip(left, right, strict=True):
        torch.testing.assert_close(a, b, rtol=3e-6, atol=2e-6)


def _coefficient_reference(jets, lower, upper, inverse):
    data = torch.stack(tuple(value.index_select(0, side)
                             for value in jets for side in (lower, upper)), dim=1)
    return inverse @ data


@pytest.mark.parametrize('device', ('cpu', 'cuda'))
def test_hidden_coefficients_forward_and_fp64_vjp(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA required')
    jets, _, lower, upper, inverse = _inputs(device)
    actual = hermite_coefficients(jets, lower, upper, inverse)
    expected = _coefficient_reference(jets, lower, upper, inverse)
    assert actual.shape == (lower.numel(), 6, jets[0].size(1)) and actual.dtype == torch.float64
    _compare_coefficients(actual, expected, f'{device}/forward')
    gradient = torch.randn_like(actual)
    left = torch.autograd.grad(actual, jets, gradient)
    right = torch.autograd.grad(expected, jets, gradient)
    for part, (a, b) in enumerate(zip(left, right, strict=True)):
        _compare_coefficients(a, b, f'{device}/ordinary_vjp/{part}')


@pytest.mark.parametrize('device', ('cpu', 'cuda'))
def test_hidden_coefficients_correlated_six_degree_cotangent(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA required')
    jets, _, lower, upper, inverse = _inputs(device)
    actual = hermite_coefficients(jets, lower, upper, inverse)
    expected = _coefficient_reference(jets, lower, upper, inverse)
    # Neighboring cells share knots. Endpoint/near-endpoint power rows give
    # strongly correlated six-degree sensitivities, including cancellation in
    # the derivative jets before their two cell contributions are combined.
    coordinate = torch.tensor([-1., 1., .125, -.25, .5, .875], device=device, dtype=torch.float64)
    amplitude = torch.linspace(-3., 4., lower.numel()*jets[0].size(1), device=device,
                               dtype=torch.float64).reshape(lower.numel(), -1)*1e4
    gradient = amplitude[:, None, :]*torch.stack(tuple(coordinate**k for k in range(6)), 1)[:, :, None]
    left = torch.autograd.grad(actual, jets, gradient)
    right = torch.autograd.grad(expected, jets, gradient)
    for part, (a, b) in enumerate(zip(left, right, strict=True)):
        # Same absolute/relative criterion as the existing projected correlated
        # cotangent test above; do not broaden it for the new helper.
        _compare_coefficients(a, b, f'{device}/correlated_vjp/{part}', atol=2e-6, rtol=3e-6)


@pytest.mark.parametrize('device', ('cpu', 'cuda'))
def test_hidden_coefficients_gradgrad_and_nonlinear_live_cotangent(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA required')
    jets, _, lower, upper, inverse = _inputs(device)
    function = lambda *inputs: hermite_coefficients(inputs, lower, upper, inverse)
    assert torch.autograd.gradcheck(function, jets, atol=1e-6, rtol=1e-5, fast_mode=True)
    assert torch.autograd.gradgradcheck(function, jets, atol=2e-6, rtol=1e-5, fast_mode=True)
    results = []
    for build in (hermite_coefficients, _coefficient_reference):
        inputs = tuple(value.detach().clone().requires_grad_(True) for value in jets)
        coefficients = build(inputs, lower, upper, inverse)
        loss = coefficients.sin().sum() + .1*coefficients.square().sum()
        first = torch.autograd.grad(loss, inputs, create_graph=True)
        second = torch.autograd.grad(sum(value.square().sum() for value in first), inputs)
        results.append((*first, *second))
    for part, (a, b) in enumerate(zip(results[0], results[1], strict=True)):
        _compare_coefficients(a, b, f'{device}/nonlinear_gradgrad/{part}')


@pytest.mark.parametrize('device', ('cpu', 'cuda'))
@pytest.mark.parametrize('trainable', ((False, False, False), (True, False, False),
                                    (False, True, False), (False, False, True), (True, False, True)))
def test_hidden_coefficients_noncontiguous_partial_frozen_and_current_inputs(device, trainable):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA required')
    jets, _, lower, upper, inverse = _inputs(device)
    jets = tuple(value.T.contiguous().T.detach().requires_grad_(flag)
                 for value, flag in zip(jets, trainable, strict=True))
    lower = torch.stack((lower, lower), 1)[:, 0]
    upper = torch.stack((upper, upper), 1)[:, 0]
    inverse = inverse.T.contiguous().T
    assert not jets[0].is_contiguous() and not inverse.is_contiguous() and not lower.is_contiguous()
    assert lower.unique().numel() == lower.numel() and upper.unique().numel() == upper.numel()
    selected = tuple(value for value in jets if value.requires_grad)
    for update in range(2):
        actual = hermite_coefficients(jets, lower, upper, inverse)
        expected = _coefficient_reference(jets, lower, upper, inverse)
        _compare_coefficients(actual, expected, f'{device}/partial{trainable}/u{update}/forward')
        assert actual.requires_grad is any(trainable)
        if selected:
            gradient = torch.randn_like(actual)
            left = torch.autograd.grad(actual, selected, gradient)
            right = torch.autograd.grad(expected, selected, gradient)
            for part, (a, b) in enumerate(zip(left, right, strict=True)):
                _compare_coefficients(a, b, f'{device}/partial{trainable}/u{update}/vjp{part}')
        with torch.no_grad():
            for part, value in enumerate(jets):
                value.add_((part+1)*.125)


@pytest.mark.parametrize('device', ('cpu', 'cuda'))
@pytest.mark.parametrize('nodes', (0, 9))
def test_hidden_coefficients_empty_cells_and_no_saved_learned_values(device, nodes):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA required')
    jets, _, lower, upper, inverse = _inputs(device)
    jets = tuple(value[:nodes].detach().requires_grad_(True) for value in jets)
    saved = []

    def save(value):
        saved.append(tuple(value.shape))
        return value

    with torch.autograd.graph.saved_tensors_hooks(save, lambda value: value):
        output = hermite_coefficients(jets, lower[:0], upper[:0], inverse)
    assert tuple(jets[0].shape) not in saved
    assert output.shape == (0, 6, jets[0].size(1))
    first = torch.autograd.grad(output.square().sum(), jets, create_graph=True)
    second = torch.autograd.grad(sum(value.sum() for value in first), jets)
    assert all(torch.count_nonzero(value) == 0 for value in (*first, *second))


def test_hidden_coefficients_validation_and_fixed_inverse_contract():
    jets, _, lower, upper, inverse = _inputs('cpu')
    cases = ((jets[:2], lower, upper, inverse),
             (tuple(value.float() for value in jets), lower, upper, inverse),
             (tuple(value[:, :0] for value in jets), lower, upper, inverse),
             (jets, lower.int(), upper, inverse),
             (jets, lower, upper[:-1], inverse),
             (jets, lower, upper, inverse.float()),
             (jets, lower, upper, inverse.detach().requires_grad_()),
             (tuple(value[:0] for value in jets), lower, upper, inverse))
    for arguments in cases:
        with pytest.raises(ValueError):
            hermite_coefficients(*arguments)
