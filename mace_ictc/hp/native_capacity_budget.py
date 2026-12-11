# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Available-byte policy for native streamed-host foundation inference pages.

The caller supplies the original, already device-scaled bounds on every graph
rebuild. This module neither mutates those bounds nor frees allocator caches.
It changes page sizes only; model arithmetic, radial fits and graph edges are
outside this policy. The estimate is not an allocation-success guarantee.
"""

from dataclasses import dataclass


_GIB = 1 << 30
_REFERENCE_DEVICE_BYTES = 39 * _GIB
_HEADROOM_BYTES = 512 << 20
_OUTPUT_BYTES_PER_ATOM = 44


@dataclass(frozen=True)
class CudaMemorySnapshot:
    """Driver and this process's PyTorch allocator counters, all in bytes."""

    driver_free_bytes: int
    total_bytes: int
    torch_reserved_bytes: int
    torch_allocated_bytes: int

    def __post_init__(self):
        values = (self.driver_free_bytes, self.total_bytes,
                  self.torch_reserved_bytes, self.torch_allocated_bytes)
        if any(type(value) is not int or value < 0 for value in values):
            raise ValueError("CUDA memory counters must be nonnegative integer byte counts")
        if self.total_bytes == 0 or self.driver_free_bytes > self.total_bytes:
            raise ValueError("Expected positive CUDA total bytes and free bytes <= total bytes")


class NativeCapacityBudgetExhausted(RuntimeError):
    """No estimated working budget remains; this is not a CUDA allocation OOM."""

    def __init__(self, diagnostics):
        self.diagnostics = dict(diagnostics)
        super().__init__(
            "Native capacity budget exhausted: "
            f"{diagnostics['available_working_bytes']} working bytes after reserving "
            f"{diagnostics['future_output_bytes']} output bytes and "
            f"{diagnostics['headroom_bytes']} headroom bytes")


def cuda_memory_snapshot(device):
    """Read the selected CUDA device without empty_cache or a policy benchmark.

    Call after the old graph/workspace has been retired and its producers have
    completed, immediately before tile construction. Existing positions,
    Kokkos neighbors, fitted banks and native buffers are already reflected in
    driver free bytes. The caller owns synchronization; this function does not
    create a stream barrier or change the current CUDA device.
    """
    import torch

    target = torch.device(device)
    if target.type != "cuda":
        raise ValueError("Native capacity memory snapshots require a CUDA device")
    if target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    reserved = torch.cuda.memory_reserved(target)
    allocated = torch.cuda.memory_allocated(target)
    free, total = torch.cuda.mem_get_info(target)
    return CudaMemorySnapshot(int(free), int(total), int(reserved), int(allocated))


def native_capacity_bounds(tile_atoms, max_tile_atoms, *, num_atoms, device, kind,
                           depth, execution_profile, native_host_topology,
                           distributed, host_bonds, topology_backend="cuda",
                           bounds_explicit=False, memory_snapshot=None):
    """Return ``(owners, halo_limit, diagnostics_or_None)`` for this rebuild.

    ``tile_atoms`` and ``max_tile_atoms`` are the immutable nominal bounds,
    including the existing ``_default_tile_bounds`` device scaling. Never feed
    the previous effective result back as the nominal input. ``bounds_explicit``
    must cover either CLI/Python bound or either tile-bound environment variable;
    any such override bypasses the entire policy, including the memory query.

    Only negotiated native-host, single-rank, two-layer OMat/MH capacity plans
    with actual CPU bonds and a CUDA tile builder are eligible. A graph fitting
    the original owner bound keeps the existing one-full-tile path untouched.
    Other skips return unchanged bounds and no diagnostics, without a query.

    For eligible multi-tile graphs, cached-but-unused PyTorch storage is reusable
    in addition to driver free bytes. Reserve 44 bytes/atom for the simultaneous
    assembled FP64 forces/atomic energies and returned FP32 forces, plus 512 MiB
    of headroom. Already-live native arrays must not be reserved a second time.
    The working reference is 80% of min(device bytes, 39 GiB), matching the
    nominal bounds' reference without enlarging them on larger devices. Below
    it, scale both bounds by the same byte ratio, with integer floor rounding.
    This byte estimate is deliberately separate from a real CUDA allocation
    failure; exhausted estimates raise NativeCapacityBudgetExhausted.
    """
    if (any(type(value) is not int or value < 1 for value in (tile_atoms, max_tile_atoms))
            or max_tile_atoms < tile_atoms):
        raise ValueError("Capacity tile bounds must be positive integers with max >= tile")
    if type(num_atoms) is not int or num_atoms < 0:
        raise ValueError("num_atoms must be a nonnegative integer")
    device_type = getattr(device, "type", None)
    if device_type is None and isinstance(device, str):
        device_type = device.split(":", 1)[0]
    eligible = (native_host_topology and host_bonds and not distributed
                and execution_profile == "capacity" and topology_backend == "cuda"
                and device_type == "cuda" and kind in ("omat", "mh1") and depth == 2)
    if not eligible or bounds_explicit or num_atoms <= tile_atoms:
        return tile_atoms, max_tile_atoms, None

    memory = cuda_memory_snapshot(device) if memory_snapshot is None else memory_snapshot
    if not isinstance(memory, CudaMemorySnapshot):
        raise TypeError("Expected a CudaMemorySnapshot")
    # Counters are separate samples. A transient allocated > reserved reading
    # must never manufacture negative cached storage or increase the budget.
    unused = max(0, memory.torch_reserved_bytes - memory.torch_allocated_bytes)
    reusable = min(memory.total_bytes, memory.driver_free_bytes + unused)
    output = _OUTPUT_BYTES_PER_ATOM * num_atoms
    available = reusable - output - _HEADROOM_BYTES
    reference = min(memory.total_bytes, _REFERENCE_DEVICE_BYTES) * 4 // 5
    numerator = min(max(0, available), reference)
    owners = tile_atoms * numerator // reference if reference else 0
    limit = max_tile_atoms * numerator // reference if reference else 0
    diagnostics = dict(
        policy="native_host_foundation_available_bytes",
        kind=kind, depth=depth, num_atoms=num_atoms,
        nominal_tile_atoms=tile_atoms, nominal_max_tile_atoms=max_tile_atoms,
        effective_tile_atoms=owners, effective_max_tile_atoms=limit,
        driver_free_bytes=memory.driver_free_bytes, total_bytes=memory.total_bytes,
        torch_reserved_bytes=memory.torch_reserved_bytes,
        torch_allocated_bytes=memory.torch_allocated_bytes,
        torch_reserved_unused_bytes=unused, available_reusable_bytes=reusable,
        future_output_bytes=output, headroom_bytes=_HEADROOM_BYTES,
        available_working_bytes=available, working_reference_bytes=reference,
        scale_factor=numerator / reference if reference else 0.,
        reason="default_bounds_fit" if numerator == reference else "available_bytes_pressure")
    if available <= 0 or owners < 1 or limit < 1:
        diagnostics["reason"] = "native_capacity_budget_exhausted"
        raise NativeCapacityBudgetExhausted(diagnostics)
    return owners, limit, diagnostics
