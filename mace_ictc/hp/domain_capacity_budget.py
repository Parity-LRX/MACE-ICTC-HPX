# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Byte budgets for paged native MPI inference and its allocator boundary.

The rank's live Kokkos arrays are reflected in the CUDA memory snapshot.  This
policy reserves only allocations which can coexist with the neural pages later:
assembled outputs, native integration scratch, and communication state.  It is a
preparation estimate, not a substitute for a real CUDA-allocation outcome.
"""

from .native_capacity_budget import CudaMemorySnapshot, cuda_memory_snapshot


_MIB = 1 << 20


def native_device_pair_budget_fields(values, *, feature_width):
    """Decode rebuild-only metadata from the qualified native transport ABI.

    Legacy five-field callbacks have no route/cache receipt. Keep them usable
    with the conservative envelope of the qualified 1.5-growth DualView core;
    an unknown cache is not a qualification of an arbitrary core layout.
    """
    if len(values) not in (5,10) or any(type(value) is not int or value < 0 for value in values):
        raise ValueError("Invalid native Device Pair allocation metadata")
    if type(feature_width) is not int or feature_width < 1:
        raise ValueError("Invalid native Device Pair field width")
    packet,send,boundary,owned,nodes = values[:5]
    if (owned > nodes or boundary > nodes or send > boundary
            or send and not packet or packet and not boundary):
        raise ValueError("Inconsistent native Device Pair row dimensions")
    if len(values) == 10:
        route,known,resident,increment,index_fits = values[5:]
        if (route not in (0,1) or known not in (0,1) or index_fits not in (0,1)
                or not known and resident or not route and (increment or not index_fits)):
            raise ValueError("Inconsistent native Device Pair allocation metadata")
        source = "native_10_fields"
    else:
        words = values[0]*feature_width
        index_fits = int(words <= (1 << 31)-1 and words*3//2 <= (1 << 31)-1)
        # Both requests are <=PW and both new capacities are <=floor(1.5PW).
        # One old view can coexist with the two new views during a grow.
        # The two initial one-element views contribute at most another 16B.
        increment = 24*(words*3//2)+16 if words and index_fits else 0
        route,known,resident = -1,0,0
        source = "legacy_5_fields_conservative"
    return dict(native_device_private_bytes=increment,
                native_device_private_index_fits=bool(index_fits)), dict(
        source=source,device_pair_route=("unknown" if route == -1 else bool(route)),
        snapshot_known=bool(known),snapshot_pair_gpu_bytes=resident,
        future_peak_increment_bytes=increment,device_private_index_fits=bool(index_fits),
        layout_contract="qualified_pair_dualview_resize_1p5")


def domain_capacity_bounds(tile_atoms, max_tile_atoms, *, num_atoms, owned_atoms,
                           feature_width, boundary_rows, scalar_width=0,
                           state_storage="auto", bounds_explicit=False,
                           memory_snapshot, ordinary_page=None, native_device_private_bytes=0,
                           native_device_private_index_fits=True):
    """Return local ``(owners, halo_limit, storage, receipt)`` before consensus.

    Callers reduce the requested storage and effective bounds across ranks
    before allocating a controller.  Explicit host/device storage remains an
    override.  A byte estimate never changes arithmetic or removes neighbors.
    The nominal limits are immutable and already scaled by the public model
    policy.  Rebuilds always start from those nominal values.
    """
    values = (tile_atoms, max_tile_atoms, num_atoms, owned_atoms,
              feature_width, boundary_rows, scalar_width)
    if any(type(value) is not int for value in values):
        raise TypeError("Domain budget dimensions must be integers")
    if (not 1 <= tile_atoms <= max_tile_atoms or not 0 <= owned_atoms <= num_atoms
            or not 0 <= boundary_rows <= num_atoms or feature_width < 1 or scalar_width < 0):
        raise ValueError("Invalid domain capacity dimensions")
    if state_storage not in ("auto", "host", "device"):
        raise ValueError("capacity_state_storage must be auto, host or device")
    if type(native_device_private_bytes) is not int or native_device_private_bytes < 0:
        raise ValueError("native_device_private_bytes must be a nonnegative integer")
    if type(native_device_private_index_fits) is not bool:
        raise TypeError("native_device_private_index_fits must be bool")
    memory = memory_snapshot
    if not isinstance(memory, CudaMemorySnapshot):
        raise TypeError("Expected a CudaMemorySnapshot")
    unused = max(0, memory.torch_reserved_bytes - memory.torch_allocated_bytes)
    reusable = min(memory.total_bytes, memory.driver_free_bytes + unused)
    # FP64 [N,3] force and [N] atomic energy coexist with returned FP32 force.
    outputs = 44 * num_atoms
    # Verlet's force merge, sorting and native communication can allocate after
    # the model has returned. Scale this allowance with the actual row domain.
    native_scratch = 64 * num_atoms
    headroom = max(64 * _MIB, memory.total_bytes // 128)
    common = outputs + native_scratch + headroom
    # Forward input/output or imported primals/cotangents coexist. Reverse adds
    # ordered FP64 values only for communicated rows; scalar readout cache is
    # needed only by the existing ordinary device-state schedule.
    device_fields = (8 * num_atoms * feature_width
                     + 8 * boundary_rows * feature_width
                     + 4 * owned_atoms * scalar_width)
    room_after_native = max(0, reusable - common)
    ordinary = None
    if ordinary_page is not None:
        from .ordinary_page_budget import ordinary_device_page_bounds

        ordinary = ordinary_device_page_bounds(
            ordinary_page, tile_atoms=tile_atoms, max_tile_atoms=max_tile_atoms,
            num_atoms=num_atoms, owned_atoms=owned_atoms, feature_width=feature_width,
            scalar_width=scalar_width, boundary_rows=boundary_rows,
            available_bytes=reusable-common, bounds_explicit=bounds_explicit,
            native_device_private_bytes=native_device_private_bytes,
            native_device_private_index_fits=native_device_private_index_fits)
    storage = state_storage
    if storage == "auto":
        if ordinary is not None:
            storage = "device" if ordinary["device_fits"] else "host"
        else:
            # Other architectures retain their qualified policy. Ordinary D2
            # schemas outside the explicit compact/deferred estimator do too.
            field_room = max(0,room_after_native-native_device_private_bytes)
            storage = ("host" if not native_device_private_index_fits
                       or device_fields > field_room // 3 else "device")
    estimated_state = (ordinary["state_peak_bytes"] if ordinary is not None
                       else device_fields+native_device_private_bytes)
    retained = estimated_state if storage == "device" else 0
    available = reusable - common - retained
    reference = memory.total_bytes * 3 // 4
    numerator = min(max(0, available), reference)
    owners = tile_atoms if bounds_explicit else max(1, tile_atoms * numerator // reference)
    maximum = max_tile_atoms if bounds_explicit else max(owners, max_tile_atoms * numerator // reference)
    if ordinary is not None and storage == "device":
        # Preserve nominal pages when they fit; otherwise use the largest
        # complete one-hop scale fitting all compute/transport byte bounds.
        # Explicit storage never silently changes to host, even if its
        # conservative estimate fails. Explicit bounds are never resized.
        owners, maximum = ordinary["effective_tile_atoms"], ordinary["effective_max_tile_atoms"]
    receipt = dict(
        policy="native_domain_available_bytes", num_atoms=num_atoms,
        owned_atoms=owned_atoms, feature_width=feature_width,
        boundary_rows=boundary_rows, requested_state_storage=state_storage,
        interlayer_state_storage=storage,
        nominal_tile_atoms=tile_atoms, nominal_max_tile_atoms=max_tile_atoms,
        effective_tile_atoms=owners, effective_max_tile_atoms=maximum,
        bounds_explicit=bool(bounds_explicit),
        driver_free_bytes=memory.driver_free_bytes, total_bytes=memory.total_bytes,
        torch_reserved_bytes=memory.torch_reserved_bytes,
        torch_allocated_bytes=memory.torch_allocated_bytes,
        torch_reserved_unused_bytes=unused, available_reusable_bytes=reusable,
        future_output_bytes=outputs, native_scratch_bytes=native_scratch,
        headroom_bytes=headroom, native_return_reserve_bytes=native_scratch + headroom,
        estimated_device_state_bytes=estimated_state,
        retained_device_state_bytes=retained,
        native_device_private_peak_increment_bytes=native_device_private_bytes,
        native_device_private_reserved_bytes=(native_device_private_bytes if storage == "device" else 0),
        native_device_private_index_fits=native_device_private_index_fits,
        host_boundary_state_bytes=(8 * boundary_rows * feature_width if storage == "host" else 0),
        available_working_bytes=available, working_reference_bytes=reference,
        scale_factor=numerator / reference,
        budget_exhausted=available <= 0 or storage == "device" and not native_device_private_index_fits,
        reason=("explicit_bounds" if bounds_explicit else
                "default_bounds_fit" if numerator == reference else "available_bytes_pressure"))
    if ordinary is not None:
        receipt["ordinary_page_estimate"] = ordinary
        receipt["legacy_estimated_device_state_bytes"] = device_fields
        if storage == "device":
            receipt.update(effective_tile_atoms=owners, effective_max_tile_atoms=maximum,
                           scale_factor=owners/tile_atoms,
                           reason=("explicit_bounds" if bounds_explicit else
                                   "ordinary_device_page_bytes" if ordinary["device_fits"] else
                                   "explicit_device_page_estimate_exceeded"))
    # Exhaustion is conveyed to the collective caller so every rank takes the
    # same error branch before any forward/reverse exchange. It is not CUDA OOM.
    return owners, maximum, storage, receipt


def domain_allocator_handoff(device, receipt, *, debug=False, memory_snapshot=None):
    """Release inactive cache once at a pressured full native-call boundary.

    Caller must have completed the existing CUDA stream synchronization.  No
    page loop calls this helper.  We query the driver at the return boundary,
    and leave the allocator untouched when the native scratch reserve fits.
    Live banks, plans and outputs are never freed or replaced here.
    """
    if not isinstance(receipt, dict) or receipt.get("policy") != "native_domain_available_bytes":
        return None
    reserve = receipt.get("native_return_reserve_bytes", 0)
    if type(reserve) is not int or reserve <= 0:
        return None
    memory = cuda_memory_snapshot(device) if memory_snapshot is None else memory_snapshot
    if not isinstance(memory, CudaMemorySnapshot):
        raise TypeError("Expected a CudaMemorySnapshot")
    unused = max(0, memory.torch_reserved_bytes - memory.torch_allocated_bytes)
    if memory.driver_free_bytes >= reserve or unused < min(64 * _MIB, reserve):
        return None
    import torch

    target = torch.device(device)
    if target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    result = dict(policy="native_domain_allocator_handoff", performed=True,
                  device=str(target), native_return_reserve_bytes=reserve,
                  driver_free_bytes_before=memory.driver_free_bytes,
                  torch_reserved_unused_bytes=unused)
    with torch.cuda.device(target):
        torch.cuda.empty_cache()
        if debug:
            after = cuda_memory_snapshot(target)
            result["driver_free_bytes_after"] = after.driver_free_bytes
            result["torch_reserved_bytes_after"] = after.torch_reserved_bytes
    return result
