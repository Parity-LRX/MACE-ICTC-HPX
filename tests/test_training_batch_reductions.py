# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Check per-graph training reductions with and without padded atoms."""
import pytest
import torch

from mace_ictc.training import train_loop


class _Quadratic(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones((), dtype=torch.float64))

    def forward(self, pos, *args):
        return (self.scale * pos.square().sum(dim=1, keepdim=True),)


@pytest.mark.parametrize("padded", [False, True])
def test_trainer_uses_known_graph_count(monkeypatch, padded):
    model = _Quadratic()
    trainer = train_loop.ForceTrainer(
        model, [None], device="cpu", operator_plan="reference", loss_type="mse",
        atomic_energy_keys=[1], atomic_energy_values=[2.0], force_weight=1.0,
    )
    scatter = train_loop.scatter

    def checked_scatter(*args, **kwargs):
        assert kwargs["dim_size"] == 2
        return scatter(*args, **kwargs)

    monkeypatch.setattr(train_loop, "scatter", checked_scatter)
    n = 4 if padded else 3
    pos = torch.zeros(n, 3, dtype=torch.float64)
    pos[:, 0] = torch.arange(1, n + 1)
    cell = torch.eye(3, dtype=pos.dtype).repeat(2, 1, 1)
    empty = torch.empty(0, dtype=torch.long)
    batch = (
        pos, torch.ones(n, dtype=torch.long), torch.tensor([0, 0, 1, 1])[:n],
        torch.zeros_like(pos), pos.new_tensor([7., 10.]),
        empty, empty, pos.new_empty((0, 3)), cell, torch.zeros_like(cell),
    )
    if padded:
        batch += ({"atom_mask": torch.tensor([1, 1, 1, 0])},)
    result = trainer._compute(batch, training=True)
    # Predicted energies including offsets are 9 and 11 for 2 and 1 atoms.
    assert result["energy_loss"].item() == pytest.approx(1.)
    assert result["force_loss"].item() == pytest.approx(56 / 9)
    trainer._backward_loss(result["total_loss"])
    assert model.scale.grad.item() == pytest.approx(11.5 + 112 / 9)


def test_single_structure_with_unbatched_cell():
    trainer = train_loop.ForceTrainer(
        _Quadratic(), [None], device="cpu", operator_plan="reference", loss_type="mse",
        atomic_energy_keys=[1], atomic_energy_values=[2.0], force_weight=1.0,
    )
    pos = torch.tensor([[1., 0., 0.]], dtype=torch.float64)
    cell = torch.eye(3, dtype=pos.dtype)
    empty = torch.empty(0, dtype=torch.long)
    batch = (pos, torch.ones(1, dtype=torch.long), torch.zeros(1, dtype=torch.long),
             torch.zeros_like(pos), pos.new_tensor([2.]), empty, empty,
             pos.new_empty((0, 3)), cell, torch.zeros_like(cell))
    assert trainer._compute(batch, training=True)["energy_loss"].item() == pytest.approx(1.)
