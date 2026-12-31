"""Resume a shuffled epoch including its short final accumulation group."""
import pytest
import torch
from torch.utils.data import DataLoader

from mace_ictc.training import ForceTrainer


class _TraceTrainer(ForceTrainer):
    def _compute(self, batch, *, training):
        if training:
            self.order.append(batch.item())
        loss = (self.model.weight.squeeze() - batch + torch.rand(())).square()
        return {"total_loss": loss, "_metric_sums": {"energy_loss_sum": loss.detach(),
                                                     "energy_count": 1}}


def _trainer(path, interval=0, *, size=5, seed=73, scheduler="cosine", warmup=1):
    loader = DataLoader(torch.arange(size), batch_size=None, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    trainer = _TraceTrainer(
        torch.nn.Linear(1, 1, bias=False, dtype=torch.float64), loader,
        checkpoint_path=str(path), checkpoint_interval_steps=interval,
        device="cpu", operator_plan="reference", gradient_accumulation_steps=2,
        epochs=2, learning_rate=0.01, min_learning_rate=1e-6, log_interval=0,
        warmup_batches=warmup, lr_scheduler=scheduler,
    )
    trainer.order = []
    trainer.rates = []
    trainer.optimizer.register_step_pre_hook(
        lambda opt, args, kwargs: trainer.rates.append(opt.param_groups[0]["lr"])
    )
    return trainer


@pytest.mark.parametrize("step", [1, 2, 3])
def test_resume_restores_order_metrics_and_cosine(tmp_path, step):
    original = _trainer(tmp_path / "model.pth", interval=step)
    saved = tmp_path / "model.recovery.pth"
    # Interval one also writes steps two and three. Use a rolling file for step one.
    if step == 1:
        original.val_loader = [torch.tensor(1)]
        original.validation_interval_steps = 1
        original.keep_checkpoints = 6
        saved = tmp_path / "model.e0s1.pth"
    first = original.train_epoch(0)
    original.checkpoint_interval_steps = 0  # Keep the first epoch's recovery file.
    expected = original.train_epoch(1)
    resumed = _trainer(tmp_path / "restart.pth", seed=11)
    resumed.val_loader = original.val_loader
    resumed.validation_interval_steps = original.validation_interval_steps
    epoch = resumed.load_checkpoint(saved, training_state=True)
    assert epoch == int(step == 3)
    assert resumed.global_step == step
    if epoch == 0:
        actual = resumed.train_epoch(epoch)
        assert actual["steps"] == 5
        assert actual["total_loss"] == first["total_loss"]
    assert resumed.train_epoch(1)["total_loss"] == expected["total_loss"]
    assert resumed.global_step == original.global_step == 6
    assert resumed.order == original.order[min(2 * step, 5):]
    assert resumed.rates == original.rates[step:]
    assert torch.equal(resumed.model.weight, original.model.weight)
    torch.testing.assert_close(resumed.optimizer.state_dict(), original.optimizer.state_dict(),
                               rtol=0, atol=0)


def test_resume_rejects_changed_mid_epoch_length_but_allows_warm_start(tmp_path):
    trainer = _trainer(tmp_path / "model.pth", interval=2)
    trainer.train_epoch(0)
    saved = tmp_path / "model.recovery.pth"
    other = _trainer(tmp_path / "other.pth", size=7)
    assert other.load_checkpoint(saved, training_state=False) == 0
    assert other.global_step == other._post_warmup_step == 0
    with pytest.raises(ValueError, match="loader length"):
        other.load_checkpoint(saved, training_state=True)


def test_legacy_cosine_uses_optimizer_steps(tmp_path):
    trainer = _trainer(tmp_path / "model.pth", interval=3)
    trainer.train_epoch(0)
    saved = tmp_path / "model.recovery.pth"
    checkpoint = torch.load(saved, weights_only=True)
    for key in ("lr_scheduler_state", "training_rank_states", "best_validation_loss"):
        del checkpoint[key]
    torch.save(checkpoint, saved)
    trainer.checkpoint_interval_steps = 0
    trainer.train_epoch(1)
    restored = _trainer(tmp_path / "other.pth")
    assert restored.load_checkpoint(saved, training_state=True) == 1
    restored.train_epoch(1)
    assert restored.rates == trainer.rates[3:]
