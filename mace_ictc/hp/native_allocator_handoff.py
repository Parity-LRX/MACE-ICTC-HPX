# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Return inactive Torch cache to native allocators after a pressured call.

The caller owns the existing CUDA stream barrier and invokes this helper once
after each complete native graph evaluation, never inside a tile loop. Live
outputs, fitted banks and plans remain owned by their existing references.
"""

from collections.abc import Mapping
from dataclasses import asdict
from math import isfinite

from .native_capacity_budget import CudaMemorySnapshot, cuda_memory_snapshot


_BUDGET_POLICY = "native_host_foundation_available_bytes"


def return_native_scratch(device, reserve, *, policy, debug=False, memory_snapshot=None):
    """At the synchronized full-call boundary, give native scratch priority.

    Only driver free bytes are available to a subsequent Kokkos allocation.
    Avoid flushing a warm allocator when the reserve already fits or there is
    little to reclaim. A release cannot guarantee a future contiguous block.
    """
    if type(reserve) is not int or reserve <= 0:
        return None
    import torch

    # Most MD steps have ample driver space. Avoid collecting the full Torch
    # allocator statistics twice per step unless there is pressure to resolve.
    if memory_snapshot is None and torch.cuda.mem_get_info(device)[0] >= reserve:
        return None
    memory = cuda_memory_snapshot(device) if memory_snapshot is None else memory_snapshot
    if not isinstance(memory, CudaMemorySnapshot):
        raise TypeError("Expected a CudaMemorySnapshot")
    unused = max(0, memory.torch_reserved_bytes - memory.torch_allocated_bytes)
    if memory.driver_free_bytes >= reserve or unused < min(64 << 20, reserve):
        return None

    target = torch.device(device)
    if target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    result = dict(policy=policy, performed=True, device=str(target),
                  native_return_reserve_bytes=reserve,
                  driver_free_bytes_before=memory.driver_free_bytes,
                  torch_reserved_unused_bytes=unused)
    with torch.cuda.device(target):
        torch.cuda.empty_cache()
        if debug:
            after = cuda_memory_snapshot(target)
            result["driver_free_bytes_after"] = after.driver_free_bytes
            result["torch_reserved_bytes_after"] = after.torch_reserved_bytes
    return result


def native_allocator_handoff(device, budget_diagnostics, *, kind, depth,
                             execution_profile, native_host_topology,
                             distributed, topology_backend="cuda",
                             bounds_explicit=False, debug=False):
    """Release unused Torch cache for qualifying native plans under pressure.

    Return a receipt, or ``None`` for an untouched path. The eligibility context
    must describe the current full-graph call. Its budget receipt must be the
    current rebuild's diagnostics. Shape-aware plans check live driver free
    memory. Legacy foundation schedules use their initial scale factor.
    Explicit bounds, standalone, speed, MPI and non-D2 calls bypass this path.

    Call only after the full capacity ``__call__`` and the caller's existing
    stream synchronization. This helper adds no explicit barrier, changes no bounds and
    keeps no state. Failures propagate instead of returning a success receipt.

    ``debug=True`` records additional allocator counters after a release.
    The device context is restored on exit.
    Torch's public ``empty_cache`` has no per-device argument and can release
    inactive cache on other devices in this process; the native use case is a
    single visible GPU, not a claim of device-local allocator behavior.
    """
    device_type = getattr(device, "type", None)
    if device_type is None and isinstance(device, str):
        device_type = device.split(":", 1)[0]
    eligible = (native_host_topology and not distributed
                and execution_profile == "capacity" and topology_backend == "cuda"
                and device_type == "cuda" and kind in ("ordinary", "omat", "mh1") and depth == 2)
    if not eligible or bounds_explicit or not isinstance(budget_diagnostics, Mapping):
        return None
    if kind == "ordinary":
        if budget_diagnostics.get("policy") != "native_ordinary_d2":
            return None
        return return_native_scratch(device, budget_diagnostics.get("native_return_reserve_bytes"),
                                     policy="native_ordinary_allocator_handoff", debug=debug)

    if (budget_diagnostics.get("policy") == "native_foundation_d2"
            and budget_diagnostics.get("kind") == kind and budget_diagnostics.get("depth") == depth):
        return return_native_scratch(device, budget_diagnostics.get("native_return_reserve_bytes"),
                                     policy="native_foundation_allocator_handoff", debug=debug)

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
