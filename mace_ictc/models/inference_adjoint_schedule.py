# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Bounded, metadata-only dispatch for frozen-gate coordinate adjoints.

No shape-specific timing, device allocations or synchronization are performed.
The score is a source-level live-value proxy, not a measured register count.
"""


def choose_channel_tile(plan, edges, capability, need_features=True):
    """Return 0 (original schedule) or 64 for a qualified workload."""
    if not need_features or capability < (8, 0) or edges < 4096:
        return 0
    if not (plan.get('inference_degree_layout', False)
            and plan.get('generated_geometry_streaming', False)
            and plan.get('generated_specialized_adjoint', False)):
        return 0
    channels = plan['c']
    paths = plan['path_specs']
    if not 128 <= channels <= 256 or not paths:
        return 0
    # x, dx, output cotangents, gate/weight/gate-gradient values per lane.
    # Large angular inputs and wide channels jointly create live-value pressure.
    width = max(2*row[1]+row[-1]+3 for row in paths)
    max_input = max(row[1] for row in paths)
    max_output = max(row[-1] for row in paths)
    # L2/C256 is a measured counterexample: the live-value score alone does not
    # predict whether splitting improves end-to-end force latency.
    if max_input != 7 or max_output != 7:
        return 0
    score = ((channels+31)//32)*width
    return 64 if score >= 144 else 0


def adjoint_plan(plan, x, edges, need_features, *, need_geometry=True, need_gate=True):
    """Resolve the requested policy once per streamed backward invocation."""
    requested = plan.get('inference_adjoint_channel_tile', 0)
    if not need_features or requested == 0:
        return plan
    if requested == 'auto':
        if not (need_geometry and need_gate):
            return plan
        if edges < 4096 or x.device.type != "cuda":
            return plan
        import torch
        if torch.version.cuda is None or torch.version.hip:
            return plan
        tile = choose_channel_tile(plan, edges, torch.cuda.get_device_capability(x.device))
    else:
        tile = requested
    return {**plan, 'generated_channel_tile': tile} if tile else plan
