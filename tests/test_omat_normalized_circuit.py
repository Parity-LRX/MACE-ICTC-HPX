"""Analytic polynomial boundary tests for the frozen density/CG fusion."""
import pytest
import torch


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _plan():
    # An independent two-term polynomial, scalar x0² and vector (x1*x2/2,0,0).
    identity = lambda n: tuple(tuple(float(i == j) for j in range(n)) for i in range(n))
    return dict(input_size=16, pair=None,
        final=dict(sizes=(16, 16, 2, 4), entries=((0, 0, 0, 0, 1.), (1, 2, 1, 1, .5))),
        basis_input=identity(16), basis_output=(identity(1), identity(3)))


@pytest.mark.parametrize("n", (0, 1, 17, 129))
@pytest.mark.parametrize("stride", (1, 2))
def test_density_polynomial_forward_and_transpose(n, stride):
    from mace_ictc.interfaces.omat_normalized_circuit import normalized_circuit

    rng = torch.Generator(device="cuda").manual_seed(176431)
    x = torch.randn(n, 2048, dtype=torch.float32, device="cuda", generator=rng).requires_grad_()
    storage = torch.rand(n, stride, dtype=torch.float32, device="cuda", generator=rng) * 10
    rho = storage[:, :1].requires_grad_()
    species = torch.arange(n, device="cuda") % 5
    bank = torch.randn(5, 128, 2, dtype=torch.float32, device="cuda", generator=rng)
    average = 33.7
    c = 128
    value = (x * (1. / average)) * (average / (rho + 1.))
    first = value[:, :c]
    vector = value[:, c:4*c].view(n, c, 3)
    scalar = first.square() * bank[species, :, 0]
    second = .5 * vector[:, :, 0] * vector[:, :, 1] * bank[species, :, 1]
    expected = torch.cat((scalar, torch.stack((second, second * 0, second * 0), -1).flatten(1)), 1)
    cotangent = torch.randn(n, 4*c, dtype=torch.float32, device="cuda", generator=rng)
    ex, er = torch.autograd.grad(expected, (x, rho), cotangent)
    actual = normalized_circuit(x.detach(), rho.detach(), bank, species, _plan(), average)
    ax, ar = normalized_circuit(x.detach(), rho.detach(), bank, species, _plan(), average, cotangent)
    for got, reference in ((actual, expected), (ax, ex), (ar, er)):
        if n:
            limit = 32 * torch.finfo(torch.float32).eps * reference.detach().abs().amax().clamp_min(1.)
            assert (got-reference).abs().amax() <= limit
        else:
            assert got.shape == reference.shape
