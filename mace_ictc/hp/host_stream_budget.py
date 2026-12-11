# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Bound transient integer labels shared by streamed host page construction."""

import os

from .native_capacity_budget import CudaMemorySnapshot, cuda_memory_snapshot


def stream_pack_budget(nodes, pages, depth, chunk_edges, *, device,
                       memory_snapshot=None, environment=None):
    """Choose concurrent 64-page packs without changing tile or halo bounds.

    Labels and scratch exist only during construction and retire before model
    evaluation. The unchanged one-pack builder remains available explicitly or
    when a memory snapshot cannot admit extra packs. No allocator is flushed.
    """
    if (any(type(value) is not int or value < 0 for value in (nodes, pages))
            or type(depth) is not int or depth < 1
            or type(chunk_edges) is not int or chunk_edges < 1):
        raise ValueError("Invalid streamed page construction dimensions")
    environment = os.environ if environment is None else environment
    requested = environment.get("HPX_CAPACITY_STREAM_PACKS", "auto")
    if requested != "auto" and (not requested.isdecimal() or not 1 <= int(requested) <= 8):
        raise ValueError("HPX_CAPACITY_STREAM_PACKS must be auto or an integer from 1 to 8")
    limit = 4 if requested == "auto" else int(requested)
    needed = (pages+63)//64
    limit = min(limit, max(1, needed))
    receipt = dict(requested=requested, packs=1, core_pages=pages, nodes=nodes,
                   label_bytes_per_pack=(3 if depth > 1 else 2)*nodes*8,
                   scratch_bytes=32*nodes+(16+11*limit)*chunk_edges+(64 << 20),
                   memory_budget_bytes=None, reason="single_pack")
    if limit == 1 or nodes == 0:
        return 1, receipt
    try:
        memory = cuda_memory_snapshot(device) if memory_snapshot is None else memory_snapshot
    except RuntimeError:
        receipt["reason"] = "memory_snapshot_unavailable"
        return 1, receipt
    if not isinstance(memory, CudaMemorySnapshot):
        raise TypeError("Expected a CudaMemorySnapshot")
    reusable = min(memory.total_bytes, memory.driver_free_bytes
                   + max(0, memory.torch_reserved_bytes-memory.torch_allocated_bytes))
    # Keep 512 MiB untouched and cap this transient phase at one third of the
    # device. Scratch includes one active pack's membership masks/counts,
    # compaction payload and bounded endpoint staging, without full-E storage.
    budget = min(max(0, reusable-(512 << 20)), memory.total_bytes//3)
    admitted = max(1, (budget-receipt["scratch_bytes"])//receipt["label_bytes_per_pack"])
    selected = min(limit, admitted)
    receipt.update(packs=selected, memory_budget_bytes=budget,
                   available_reusable_bytes=reusable,
                   reason="shared_endpoint_passes" if selected > 1 else "single_pack_memory_budget")
    return selected, receipt
