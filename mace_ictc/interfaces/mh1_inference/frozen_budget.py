# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Charge optional full-graph MH-1 caches after the original live-set estimate."""
from types import SimpleNamespace


def extra_allowance(plan):
    from ...hp.native_capacity_budget import cuda_memory_snapshot
    from ...hp.native_foundation_pages import _workspace
    from .blocked_spline import compact_allowance

    model = plan.model
    widths = tuple(linear.output_width if hasattr(linear, "output_width") else linear.irreps_out.dim
                   for linear in (layer.linear_up for layer in model.native.interactions[1:]))
    work = _workspace(SimpleNamespace(kind="mh1", depth=len(model.convolutions), model=model,
        radial_bank="auto", _capacity_elements=0, exchange_widths=widths))
    if work is None:
        return 0
    n = plan.species.numel()
    required = work.estimate(n, n, n, plan.graph.half.edges.size(1))
    memory = cuda_memory_snapshot(plan.species.device)
    return compact_allowance(memory, n, required)
