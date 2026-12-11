# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Opt-in GPU adjacency/page phase handoff for the native LAMMPS bridge.

The bridge supplies the actual retired Kokkos allocation span, not an edge
count estimate.  This helper runs after its force consumers and result tensors
have retired.  It does not choose a model route, resize pages or change the
existing domain budget.
"""

from dataclasses import dataclass

from .native_capacity_budget import cuda_memory_snapshot


def adjacency_activation_mode(value):
    """Distinguish default large-host admission from the explicit diagnostic."""
    if value is None:
        return "default"
    if value == "1":
        return "explicit_1"
    if value == "0":
        return "disabled"
    raise ValueError("HPX_NATIVE_RETIRE_ADJACENCY must be 0 or 1")


def auto_state_requires_host(num_atoms, feature_width, total_bytes):
    """Prove that even one required FP32 rank field exceeds the entire GPU.

    Both native D2 device-state schedules retain a projected rank field of
    this shape. The existing byte policy accounts for at least two such
    fields. This strict lower bound is independent of currently free bytes,
    so retiring adjacency cannot reverse an automatic host-state decision.
    It does not select storage or resize pages.
    """
    if (type(num_atoms) is not int or num_atoms < 0
            or type(feature_width) is not int or feature_width < 1
            or type(total_bytes) is not int or total_bytes < 1):
        raise ValueError("Expected nonnegative rank rows and positive field width/device bytes")
    return 4 * num_atoms * feature_width > total_bytes


@dataclass(frozen=True)
class NativeAdjacencyLease:
    adjacency_bytes: int
    native_rows: int

    def __post_init__(self):
        if (type(self.adjacency_bytes) is not int or self.adjacency_bytes < 0
                or type(self.native_rows) is not int or self.native_rows < 0):
            raise ValueError("Native adjacency spans and row capacity must be nonnegative integers")

    def reserve(self, total_bytes):
        if type(total_bytes) is not int or total_bytes <= 0:
            raise ValueError("CUDA device size must be a positive integer")
        # Preserve the existing native grow/sort allowance, now based on native
        # nmax, in addition to the exact adjacency allocation being restored.
        # Changes in the physical domain may still require larger allocations;
        # those retain their real allocation outcome and are never called a
        # successful restoration merely because this byte check passed.
        return self.adjacency_bytes + 64 * self.native_rows + max(64 << 20, total_bytes // 128)


class NativeAdjacencyHandoffExhausted(RuntimeError):
    def __init__(self, receipt):
        self.receipt = receipt
        super().__init__(
            "HPX native adjacency restoration reserve exhausted: "
            f"driver_free_bytes={receipt['driver_free_bytes_after']} "
            f"required_bytes={receipt['restore_reserve_bytes']}; "
            "this is a phase admission failure, not a reported CUDA allocation failure")


def handoff_native_adjacency(device, lease):
    """Return inactive Torch cache and require space for the next native build.

    The caller has synchronized all model/native consumers, removed the active
    GPU page references and released native result tensors.  There is no MPI
    collective here: a rank-local failure is handled by the native fail-fast
    exception boundary.
    """
    import torch

    if not isinstance(lease, NativeAdjacencyLease):
        raise TypeError("Expected a NativeAdjacencyLease")
    target = torch.device(device)
    if target.type != "cuda":
        raise ValueError("Native adjacency handoff requires CUDA")
    with torch.cuda.device(target):
        before = cuda_memory_snapshot(target)
        torch.cuda.empty_cache()
        after = cuda_memory_snapshot(target)
    reserve = lease.reserve(after.total_bytes)
    receipt = dict(
        policy="native_adjacency_phase_lease_v1", adjacency_bytes=lease.adjacency_bytes,
        native_row_capacity=lease.native_rows, native_grow_reserve_bytes=64 * lease.native_rows,
        restore_reserve_bytes=reserve, driver_free_bytes_before=before.driver_free_bytes,
        driver_free_bytes_after=after.driver_free_bytes,
        driver_free_bytes_delta=after.driver_free_bytes-before.driver_free_bytes,
        torch_allocated_bytes_after=after.torch_allocated_bytes,
        torch_reserved_bytes_before=before.torch_reserved_bytes,
        torch_reserved_bytes_after=after.torch_reserved_bytes,
        restoration_admitted=after.driver_free_bytes >= reserve)
    if not receipt["restoration_admitted"]:
        raise NativeAdjacencyHandoffExhausted(receipt)
    return receipt
