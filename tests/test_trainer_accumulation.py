"""Compare accumulated updates with explicit means of microbatch losses."""
import math

import pytest
import torch

from mace_ictc.training import ForceTrainer


class _ScalarTrainer(ForceTrainer):
    def _compute(self, batch, *, training):
        loss = (self.model.weight.squeeze() - batch).square()
        return {"total_loss": loss, "_metric_sums": {"energy_loss_sum": loss.detach(),
                                                     "energy_count": 1}}


@pytest.mark.parametrize("batches,group,limit", [
    (1, 2, None), (3, 2, None), (4, 2, None), (5, 3, None), (3, 1, None), (5, 2, 2),
])
def test_accumulation_matches_explicit_groups(batches, group, limit):
    data = list(range(1, batches + 1))
    model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
    torch.nn.init.constant_(model.weight, 0.5)
    trainer = _ScalarTrainer(model, data, device="cpu", operator_plan="reference",
                             gradient_accumulation_steps=group, max_steps=limit,
                             epochs=2, learning_rate=0.01, min_learning_rate=0., log_interval=0)
    updates = []
    trainer.optimizer.register_step_pre_hook(
        lambda opt, args, kwargs: updates.append((model.weight.grad.item(), opt.param_groups[0]["lr"]))
    )
    expected_steps = limit or 2 * math.ceil(batches / group)
    reference = torch.nn.Parameter(model.weight.detach().clone())
    optimizer = torch.optim.AdamW([reference], lr=0.01, weight_decay=0.)
    expected = []
    for epoch in range(2):
        trainer.train_epoch(epoch)
        for start in range(0, batches, group):
            if len(expected) == expected_steps:
                break
            lr = 0.005 * (1 + math.cos(math.pi * len(expected) / expected_steps))
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad()
            torch.stack([(reference - x).square() for x in data[start:start + group]]).mean().backward()
            expected.append((reference.grad.item(), lr))
            optimizer.step()
        assert trainer.global_step == len(expected)
        assert model.weight.grad is None
        torch.testing.assert_close(model.weight, reference, rtol=1e-12, atol=1e-12)

    assert trainer.global_step == expected_steps
    for actual, target in zip(updates, expected, strict=True):
        assert actual == pytest.approx(target, rel=1e-12, abs=1e-12)
    assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(0.)
