"""Exercise validation checkpoints with two CPU ranks and a bounded collective timeout."""
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from mace_ictc.training import ForceTrainer


class _DistributedTrainer(ForceTrainer):
    def _compute(self, batch, *, training):
        if training:
            loss = self.model(batch).square().mean()
        else:
            # The first validation wins, later ones should only rotate files.
            loss = torch.tensor(float(self.global_step))
        return {"total_loss": loss, "_metric_sums": {"energy_loss_sum": loss.detach(),
                                                     "energy_count": 1}}

    def save_checkpoint(self, path, *, epoch=0):
        assert self.rank == 0
        super().save_checkpoint(path, epoch=epoch)


def _run_rank(rank, directory, interval):
    dist.init_process_group("gloo", init_method=(directory / "init").as_uri(),
                            world_size=2, rank=rank, timeout=timedelta(seconds=15))
    try:
        model = DistributedDataParallel(torch.nn.Linear(1, 1), broadcast_buffers=False)
        data = [torch.tensor([[float(rank + 1)]])] * 3
        trainer = _DistributedTrainer(
            model, data, val_loader=data[:1], device="cpu", operator_plan="reference",
            distributed=True, rank=rank, world_size=2, main_process=(rank == 0),
            checkpoint_path=str(directory / "best.pth"), log_interval=0,
            validation_interval_steps=interval, evals_per_epoch=2, keep_checkpoints=1,
        )
        trainer._dispersion_graph_observation["observed_batches"] = rank + 1
        assert trainer.fit() == (1. if interval else 3.)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Requires Gloo")
@pytest.mark.parametrize("interval", [1, 0])
def test_ddp_validation_checkpoints(tmp_path, interval):
    mp.spawn(_run_rank, args=(tmp_path, interval), nprocs=2, join=True)
    assert sorted(p.name for p in tmp_path.glob("*.pth")) == ["best.e0s3.pth", "best.pth"]
    for name, step in [("best.pth", 1 if interval else 3), ("best.e0s3.pth", 3)]:
        checkpoint = torch.load(tmp_path / name, map_location="cpu", weights_only=True)
        assert checkpoint["global_step"] == step
        stats = checkpoint["training_hyperparameters"]["dispersion_training_graph_observation"]
        assert stats["scope"] == "distributed"
        assert stats["observed_batches"] == 3


def _run_recovery(rank, directory):
    dist.init_process_group("gloo", init_method=(directory / "init").as_uri(),
                            world_size=2, rank=rank, timeout=timedelta(seconds=15))
    try:
        model = DistributedDataParallel(torch.nn.Linear(1, 1), broadcast_buffers=False)
        data = [torch.tensor([[float(rank + 1)]])] * 3
        trainer = _DistributedTrainer(
            model, data, device="cpu", operator_plan="reference", log_interval=0,
            distributed=True, rank=rank, world_size=2, main_process=(rank == 0),
            checkpoint_path=str(directory / "model.pth") if rank == 0 else None,
            checkpoint_interval_steps=2 if rank == 0 else 0,
        )
        # No validation before the save. Historical counts were already reduced.
        trainer._restore_dispersion_graph_observation({"observed_batches": 5})
        trainer._dispersion_graph_observation["observed_batches"] = rank + 1
        expected = trainer.train_epoch(0)
        final_weights = {k: v.clone() for k, v in model.state_dict().items()}
        # Rank zero wrote one file for both ranks. Each needs its own partial sums.
        dist.barrier()
        start = trainer.load_checkpoint(directory / "model.recovery.pth", training_state=True)
        assert start == 0 and trainer.global_step == 2
        actual = trainer.train_epoch(start)
        assert trainer.global_step == 3
        assert actual["steps"] == expected["steps"] == 3
        assert actual["total_loss"] == expected["total_loss"]
        torch.testing.assert_close(model.state_dict(), final_weights, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Requires Gloo")
def test_ddp_recovery_sums_ranks_and_preserves_history_once(tmp_path):
    mp.spawn(_run_recovery, args=(tmp_path,), nprocs=2, join=True)
    path = tmp_path / "model.recovery.pth"
    assert not (tmp_path / "model.recovery.pth.tmp").exists()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    assert checkpoint["global_step"] == 2
    stats = checkpoint["training_hyperparameters"]["dispersion_training_graph_observation"]
    assert stats["scope"] == "distributed"
    assert stats["observed_batches"] == 5 + 1 + 2
