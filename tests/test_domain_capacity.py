"""The collective preflight must share native geometry's exact r_min boundary."""
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("side", [-1,0,1])
@pytest.mark.parametrize("cached", [False,True])
def test_rank_preflight_uses_native_radius_boundary(side,cached):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from mace_ictc.hp.capacity import _HalfGraph
    from mace_ictc.hp.domain_capacity import DomainCapacity

    lower = .05
    radius = torch.tensor(lower,dtype=torch.float64,device="cuda")
    if side:
        radius = torch.nextafter(radius,torch.full_like(radius,float("-inf") if side < 0 else float("inf")))
    positions = torch.zeros(2,3,device="cuda",dtype=torch.float64)
    positions[1,0] = radius
    plan = DomainCapacity.__new__(DomainCapacity)
    plan.device = positions.device
    plan.graph = _HalfGraph(torch.tensor([8,12]),torch.tensor([0]),torch.tensor([1]),
                             torch.zeros(1,3,dtype=torch.int32))
    plan._isolated_page = False
    table = SimpleNamespace(lower=lower,cutoff=6.,scale=768/(6.-lower),intervals=768)
    plan.backend = SimpleNamespace(kind="ordinary",native=SimpleNamespace(table=table))
    if cached:
        # A page may permute global rows; the physical FP64 geometry and the
        # strict lower-bound predicate must remain identical after gathering.
        local = _HalfGraph(torch.tensor([12,8],device="cuda"),
                           torch.tensor([1],device="cuda"),torch.tensor([0],device="cuda"),
                           torch.zeros(1,3,device="cuda",dtype=torch.int32))
        plan._cached_guard_complete = True
        plan.pages = (object(),)
        plan._page_states = {0:SimpleNamespace(graph=local,ids=torch.tensor([1,0],device="cuda"))}
    reason = plan._fallback_reason(positions,torch.eye(3,device="cuda",dtype=torch.float64)[None]*10)
    assert reason == ("short_bond" if side < 0 else None)
