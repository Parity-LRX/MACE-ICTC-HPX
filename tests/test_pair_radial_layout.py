import pytest
import torch

from mace_ictc.models.periodic.pair_radial import symmetric_mean_layout, plan_pair_storage


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_exact_pair_means_share_without_merging_nearby_values(dtype):
    two = torch.tensor(2., dtype=dtype)
    close = torch.nextafter(two, torch.tensor(3., dtype=dtype))
    radii = torch.stack((two.new_tensor(1.), two.new_tensor(1.5), two, close))
    index, representatives = symmetric_mean_layout(radii)
    means = .5 * (radii[:, None] + radii[None, :])
    stored = means[representatives[:, 0], representatives[:, 1]]
    assert torch.equal(stored[index.long()], means)
    assert torch.equal(index, index.T)
    assert index[0, 2] == index[1, 1]
    assert index[0, 3] != index[0, 2]
    assert len(stored) < len(radii)*(len(radii)+1)//2
    assert torch.all(representatives[:, 0] <= representatives[:, 1])


@pytest.mark.parametrize("radii", [[], [0.], [-1.], [float("inf")], [float("nan")]])
def test_invalid_radii_are_rejected(radii):
    with pytest.raises(ValueError):
        symmetric_mean_layout(torch.tensor(radii, dtype=torch.float64))


def test_storage_budget_boundary_and_explicit_override():
    radii = torch.tensor([1., 1.5, 2.], dtype=torch.float64)
    size = plan_pair_storage(radii, (8, 16, 2))["estimated_coefficient_bytes"]
    assert plan_pair_storage(radii, (8, 16, 2), cache_bytes=size)["selected"] == "table"
    assert plan_pair_storage(radii, (8, 16, 2), cache_bytes=size-1)["selected"] == "live"
    assert plan_pair_storage(radii, (8, 16, 2), cache_bytes=0)["selected"] == "live"


def test_storage_budget_respects_device_memory():
    radii = torch.tensor([1., 2.], dtype=torch.float64)
    size = plan_pair_storage(radii, (8, 16))["estimated_coefficient_bytes"]
    decision = plan_pair_storage(radii, (8, 16), cache_bytes=2*size, device_memory_bytes=8*size-1)
    assert decision["effective_cache_bytes"] == size-1
    assert decision["selected"] == "live"


@pytest.mark.parametrize("budget", [-1, True, 1.5])
def test_invalid_storage_budget_is_rejected(budget):
    with pytest.raises(ValueError):
        plan_pair_storage(torch.tensor([1.]), (8,), cache_bytes=budget)
