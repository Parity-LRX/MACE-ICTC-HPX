"""Owner scalar checkpoints join local readouts with returned projection VJPs."""
from types import SimpleNamespace

import pytest
import torch

from mace_ictc.hp.domain_capacity import DomainCapacity, _PageExchange


class _Owner:
    defer_first_readout = True
    scalar_width = 2
    device = torch.device("cpu")


def test_deferred_page_returns_projection_cotangents_and_reuses_scalar_bank():
    owner = _Owner()
    owner.scalar_cache = torch.empty(4, 2)
    owner.projected = torch.arange(48, dtype=torch.float32).view(8, 6)
    stage = _PageExchange(owner)
    stage.phase = "projection"
    primals = torch.arange(20, dtype=torch.float32).view(4, 5)
    for ids in (torch.tensor([3, 0, 6]), torch.tensor([2, 1, 7])):
        stage.ids, stage.page = ids, SimpleNamespace(core=2, nodes=ids)
        stage.capacity_capture_scalar(primals[ids[:2]])
    torch.testing.assert_close(owner.scalar_cache, primals[:, :2])
    address = owner.scalar_cache.data_ptr()
    stage.phase = "last"
    stage.field = torch.zeros(8, 6)
    original = owner.scalar_cache.clone()
    for ids in (torch.tensor([3, 0, 6]), torch.tensor([2, 1, 7])):
        stage.ids, stage.page = ids, SimpleNamespace(core=2, nodes=ids)
        assert stage.capacity_last_only
        torch.testing.assert_close(stage.capacity_scalar(), original[ids[:2]])
        torch.testing.assert_close(stage(torch.empty(2, 2), False), owner.projected[ids])
        stage.capacity_store_scalar_adjoint(torch.full((2, 2), 7.))
        assert stage(torch.ones(3, 6), True) is None
    assert owner.scalar_cache.data_ptr() == address
    torch.testing.assert_close(owner.scalar_cache, torch.full((4, 2), 7.))
    torch.testing.assert_close(stage.field.sum(1), torch.tensor([6., 6., 6., 6., 0., 0., 6., 6.]))
    stage.phase = "first_vjp"
    assert not stage.capacity_last_only and stage.capacity_vjp
    torch.testing.assert_close(stage.capacity_scalar_gradient(), torch.full((2, 2), 7.))


def test_joined_readout_seed_matches_the_complete_chain_rule():
    torch.manual_seed(17)
    coordinates = torch.randn(11, 4, dtype=torch.float32, requires_grad=True)
    matrix = torch.randn(7, 4)
    state = torch.sin(coordinates)
    projected = state @ matrix.T
    objective = projected.square().sum() + (state[:, :2]**3).sum()
    reference, = torch.autograd.grad(objective, coordinates, retain_graph=True)
    returned, = torch.autograd.grad(projected.square().sum(), projected, retain_graph=True)
    readout, = torch.autograd.grad((state[:, :2]**3).sum(), state, retain_graph=True)
    seed = returned @ matrix + readout
    actual, = torch.autograd.grad(state, coordinates, seed)
    torch.testing.assert_close(actual, reference, atol=4e-6, rtol=4e-6)


def test_projection_allocation_failure_releases_the_scalar_checkpoint(monkeypatch):
    plan = object.__new__(DomainCapacity)
    plan.direct = False
    plan.defer_first_readout = True
    plan.device = torch.device("cpu")
    plan.graph = SimpleNamespace(num_atoms=8)
    plan.owned, plan.scalar_width, plan.width = 4, 2, 6
    plan.scalar_cache = plan.projected = None
    plan.stage = SimpleNamespace(field=None, page=None, ids=None, phase=None)
    plan._fallback_reason = lambda positions, cell: None
    original_zeros = torch.zeros

    def allocate(*shape, **kwargs):
        if shape == (8, 6):
            assert plan.scalar_cache is not None
            raise RuntimeError("injected projection allocation failure")
        return original_zeros(*shape, **kwargs)

    monkeypatch.setattr(torch, "zeros", allocate)
    with pytest.raises(RuntimeError, match="injected projection allocation failure"):
        plan.evaluate(None, None, None, True, True, False)
    assert plan.scalar_cache is None and plan.projected is None
    assert vars(plan.stage) == dict(field=None, page=None, ids=None, phase=None)
