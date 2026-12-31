"""Autograd dispatch must stay local to the current training call."""
from types import SimpleNamespace

import pytest
import torch

from mace_ictc._training_autograd import training_autograd


@pytest.mark.parametrize('previous', [False, True])
def test_scoped_worker_state(monkeypatch, previous):
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    monkeypatch.setattr(torch.distributed, 'is_initialized', lambda: False)
    device_value = SimpleNamespace(is_cuda=True)
    with torch.autograd.set_multithreading_enabled(previous):
        with pytest.raises(RuntimeError, match='intentional'):
            with training_autograd(device_value, enabled=True):
                assert not torch.autograd.is_multithreading_enabled()
                raise RuntimeError('intentional')
        assert torch.autograd.is_multithreading_enabled() == previous


@pytest.mark.parametrize('cuda,enabled,count,ddp', [
    (False, True, 1, False), (True, False, 1, False),
    (True, True, 2, False), (True, True, 1, True),
])
def test_worker_fallback(monkeypatch, cuda, enabled, count, ddp):
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: count)
    monkeypatch.setattr(torch.distributed, 'is_available', lambda: True)
    monkeypatch.setattr(torch.distributed, 'is_initialized', lambda: ddp)
    with torch.autograd.set_multithreading_enabled(True):
        with training_autograd(SimpleNamespace(is_cuda=cuda), enabled=enabled):
            assert torch.autograd.is_multithreading_enabled()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_force_mixed_derivative_on_current_thread():
    from threading import get_ident
    if torch.cuda.device_count() != 1:
        pytest.skip('single device only')
    x = torch.tensor([2., 3.], device='cuda', requires_grad=True)
    w = torch.tensor(1.5, device='cuda', requires_grad=True)
    calls = []
    w.register_hook(lambda g: calls.append(get_ident()))
    previous = torch.autograd.is_multithreading_enabled()
    with training_autograd(x, enabled=True):
        force = -torch.autograd.grad(w * x.square().sum(), x, create_graph=True)[0]
    with training_autograd(force, enabled=True):
        force.square().sum().backward(inputs=(w,))
    assert calls == [get_ident()]
    torch.testing.assert_close(w.grad, 8 * w.detach() * x.detach().square().sum())
    assert torch.autograd.is_multithreading_enabled() == previous
