"""A last-sweep imported projection has zero local VJP and a live skip path."""
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from mace_ictc.hp.domain_capacity import _PageExchange
from mace_ictc.interfaces.ghost_features import DomainExchange, project_owned


class _Owner:
    defer_first_readout = False
    device = torch.device("cpu")


class _ProjectionGemmLedger(TorchDispatchMode):
    """Observe the production F.linear GEMMs without changing its backward."""
    def __init__(self, matrix, calls):
        super().__init__()
        self.matrix, self.calls = matrix, calls

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        if function is torch.ops.aten.mm.default and args[1].data_ptr() == self.matrix.data_ptr():
            if tuple(args[1].shape) == tuple(self.matrix.shape):
                self.calls["projection_reverse"] += 1
            elif tuple(args[1].shape) == tuple(reversed(self.matrix.shape)):
                self.calls["projection_forward"] += 1
        return function(*args, **(kwargs or {}))


class _CountingExchange:
    def __init__(self, page, calls, legacy_zeros):
        self.page, self.calls, self.legacy_zeros = page, calls, legacy_zeros

    def __getattr__(self, name):
        return getattr(self.page, name)

    def __call__(self, values, adjoint):
        self.calls["reverse" if adjoint else "forward"] += 1
        result = self.page(values, adjoint)
        # Reproduce the previous callback after it has recorded exactly the
        # same rank-wide cotangent. The production OMat callback returns None.
        return torch.zeros_like(values) if adjoint and self.legacy_zeros else result


def _inputs(dtype):
    generator = torch.Generator().manual_seed(812)
    def values(*shape):
        return torch.randn(*shape, generator=generator, dtype=dtype)*.2
    return dict(coordinates=values(3, 4), projection=values(6, 4), imported=values(9, 6),
                neighbors=values(3, 5), message=values(6, 3), skip=values(4, 3),
                first_readout=values(2), last_readout=values(3))


def _energy(features, packed, data, readout, skip):
    # Every final owner uses imported owner/ghost projections. Its residual
    # also uses that owner's local first feature. Both readouts reduce in FP64.
    message = (data["neighbors"] @ packed) @ data["message"]
    residual = features @ data["skip"] if skip else torch.zeros_like(message)
    last = torch.tanh(message+residual)
    energy = (last.double() @ data["last_readout"].double()).square().sum()
    if readout:
        energy = energy+(features[:, :2].double() @ data["first_readout"].double()).square().sum()
    return energy


def _run(data, *, legacy_zeros, readout, skip, kind="omat"):
    owner = _Owner()
    owner.backend = SimpleNamespace(kind=kind)
    owner.projected = data["imported"].clone()
    page = _PageExchange(owner)
    page.phase = "last"
    page.ids = torch.tensor([4, 0, 2, 6, 8])
    page.page = SimpleNamespace(core=3, nodes=page.ids)
    page.field = torch.zeros_like(owner.projected)
    calls = dict(projection_forward=0, projection_reverse=0, forward=0, reverse=0)
    exchange = DomainExchange(_CountingExchange(page, calls, legacy_zeros), 3)
    coordinate = data["coordinates"].clone().requires_grad_()
    features = torch.sin(coordinate)
    with _ProjectionGemmLedger(data["projection"], calls):
        packed = project_owned(lambda values: torch.nn.functional.linear(values, data["projection"]),
                               features, exchange, total_nodes=5)
        energy = _energy(features, packed, data, readout, skip)
        gradient, = torch.autograd.grad(energy, coordinate)
    return energy.detach(), gradient, page.field, calls


def _reference(data, *, readout, skip):
    coordinate = data["coordinates"].clone().requires_grad_()
    ids = torch.tensor([4, 0, 2, 6, 8])
    # The mathematical last-sweep partial derivative holds the imported
    # projection fixed relative to local geometry, while exposing its own VJP.
    imported = data["imported"].index_select(0, ids).requires_grad_()
    energy = _energy(torch.sin(coordinate), imported, data, readout, skip)
    gradient, projected = torch.autograd.grad(energy, (coordinate, imported))
    field = torch.zeros_like(data["imported"]).index_add_(0, ids, projected)
    return energy.detach(), gradient, field


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("readout,skip", [(True, True), (True, False), (False, True)])
def test_none_cuts_only_the_zero_projection_vjp_and_preserves_direct_feature_paths(dtype, readout, skip):
    data = _inputs(dtype)
    baseline = _run(data, legacy_zeros=True, readout=readout, skip=skip)
    candidate = _run(data, legacy_zeros=False, readout=readout, skip=skip)
    expected = _reference(data, readout=readout, skip=skip)
    for actual in (baseline, candidate):
        for value, reference in zip(actual[:3], expected, strict=True):
            torch.testing.assert_close(value, reference, atol=0., rtol=0.)
    assert bool(candidate[1].abs().max() > 0.)
    assert bool(candidate[2].abs().max() > 0.)
    assert baseline[3] == dict(projection_forward=1, projection_reverse=1, forward=1, reverse=1)
    assert candidate[3] == dict(projection_forward=1, projection_reverse=0, forward=1, reverse=1)


@pytest.mark.parametrize("kind", ["ordinary", "mh1"])
def test_other_non_deferred_device_backends_keep_their_original_zero_tensor_callback(kind):
    data = _inputs(torch.float32)
    actual = _run(data, legacy_zeros=False, readout=True, skip=True, kind=kind)
    expected = _reference(data, readout=True, skip=True)
    for value, reference in zip(actual[:3], expected, strict=True):
        torch.testing.assert_close(value, reference, atol=0., rtol=0.)
    assert actual[3] == dict(projection_forward=1, projection_reverse=1, forward=1, reverse=1)
