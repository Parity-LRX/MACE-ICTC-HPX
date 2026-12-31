"""A Stage Two training checkpoint must recover the active force and stress objective."""
import pytest
import torch

from mace_ictc.training import ForceTrainer


class _HarmonicModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float64))

    def forward(self, pos, *args):
        return self.scale * pos.square().sum(dim=1, keepdim=True)


def _trainer(**kwargs):
    pos = torch.tensor([[1., 0., 0.], [0., 2., 0.]], dtype=torch.float64)
    batch = (pos, torch.ones(2, dtype=torch.long), torch.zeros(2, dtype=torch.long),
             torch.zeros_like(pos), torch.tensor([1.]), torch.tensor([0, 1]),
             torch.tensor([1, 0]), torch.zeros(2, 3), torch.eye(3)[None] * 4, torch.zeros(1, 3, 3))
    return ForceTrainer(_HarmonicModel(), [batch], device="cpu", operator_plan="reference",
                        atomic_energy_keys=[1], atomic_energy_values=[0.], loss_type="mse",
                        learning_rate=0.01, log_interval=0, **kwargs)


@pytest.mark.parametrize("metadata_only", [False, True])
def test_resume_keeps_stage_two_loss_and_update(tmp_path, metadata_only):
    original = _trainer(swa_start_epoch=0, swa_energy_weight=7., swa_force_weight=3.,
                        swa_stress_weight=20., swa_lr=0.002)
    original.train_epoch(0)
    path = tmp_path / "stage_two.pth"
    original.save_checkpoint(path, epoch=0)
    if metadata_only:
        checkpoint = torch.load(path, weights_only=True)
        for key in ("a", "b", "c"):
            del checkpoint[key]
        torch.save(checkpoint, path)

    resumed = _trainer()
    assert resumed.load_checkpoint(path, training_state=True) == 1
    assert (resumed.a, resumed.b, resumed.c) == (7., 3., 20.)
    assert resumed.optimizer.param_groups[0]["lr"] == 0.002

    def loss_and_grad(trainer):
        out = trainer._compute(trainer.train_loader[0], training=True)
        assert out["stress_loss"] > 0
        loss = out["total_loss"]
        return loss.detach(), torch.autograd.grad(loss, trainer.model.scale)[0]

    torch.testing.assert_close(loss_and_grad(resumed), loss_and_grad(original))
    original.train_epoch(1)
    resumed.train_epoch(1)
    torch.testing.assert_close(resumed.model.scale, original.model.scale)
    torch.testing.assert_close(resumed._swa_state, original._swa_state)
    assert resumed._swa_n == original._swa_n == 2

    warm = _trainer()
    assert warm.load_checkpoint(path, training_state=False) == 0
    assert (warm.a, warm.b, warm.c) == (1., 10., 0.)
    assert not warm._stage_two_active


def test_stage_one_resume_keeps_configured_loss(tmp_path):
    path = tmp_path / "stage_one.pth"
    _trainer().save_checkpoint(path)
    resumed = _trainer(energy_weight=5., force_weight=2.)
    resumed.load_checkpoint(path, training_state=True)
    assert (resumed.a, resumed.b, resumed.c) == (5., 2., 0.)
    assert not resumed._stage_two_active
