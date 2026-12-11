# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Return inactive Torch cache to native allocators after a pressured call.

The caller owns the existing CUDA stream barrier and invokes this helper once
after each complete native graph evaluation, never inside a tile loop. Live
outputs, fitted banks and plans remain owned by their existing references.
"""

from collections.abc import Mapping
from dataclasses import asdict
from math import isfinite

from .native_capacity_budget import cuda_memory_snapshot


_BUDGET_POLICY = "native_host_foundation_available_bytes"


def native_allocator_handoff(device, budget_diagnostics, *, kind, depth,
                             execution_profile, native_host_topology,
                             distributed, topology_backend="cuda",
                             bounds_explicit=False, debug=False):
    """Release unused Torch cache only for a pressure-scaled native plan.

    Return a receipt, or ``None`` for an untouched path. The eligibility context
    must describe the current full-graph call. Its budget receipt must be the
    current rebuild's unmodified ``native_capacity_bounds`` diagnostics. A
    factor-one plan, a one-full-tile plan (no diagnostics), any explicit bound,
    or ordinary/PT/speed/MPI/non-D2 execution performs no CUDA calls here.

    Call only after the full capacity ``__call__`` and the caller's existing
    stream synchronization. This helper adds no explicit barrier, changes no bounds and
    keeps no state: each eligible full-graph call releases its newly inactive
    cache once. Failures propagate instead of returning a success receipt.

    ``debug=True`` includes raw before/after ``cuda_memory_snapshot`` counters;
    otherwise no memory query is made. The device context is restored on exit.
    Torch's public ``empty_cache`` has no per-device argument and can release
    inactive cache on other devices in this process; the native use case is a
    single visible GPU, not a claim of device-local allocator behavior.
    """
    device_type = getattr(device, "type", None)
    if device_type is None and isinstance(device, str):
        device_type = device.split(":", 1)[0]
    eligible = (native_host_topology and not distributed
                and execution_profile == "capacity" and topology_backend == "cuda"
                and device_type == "cuda" and kind in ("omat", "mh1") and depth == 2)
    if not eligible or bounds_explicit or not isinstance(budget_diagnostics, Mapping):
        return None

    factor = budget_diagnostics.get("scale_factor")
    if (budget_diagnostics.get("policy") != _BUDGET_POLICY
            or budget_diagnostics.get("kind") != kind
            or budget_diagnostics.get("depth") != depth
            or budget_diagnostics.get("reason") != "available_bytes_pressure"
            or isinstance(factor, bool) or not isinstance(factor, (int, float))
            or not isfinite(factor) or not 0 < factor < 1):
        return None

    import torch

    target = torch.device(device)
    if target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    receipt = dict(policy="native_host_foundation_allocator_handoff",
                   performed=True, device=str(target), kind=kind, depth=depth,
                   reason="available_bytes_pressure", scale_factor=factor)
    with torch.cuda.device(target):
        if debug:
            receipt["before"] = asdict(cuda_memory_snapshot(target))
        torch.cuda.empty_cache()
        if debug:
            receipt["after"] = asdict(cuda_memory_snapshot(target))
    return receipt
