# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Read-only admission of one complete ordinary graph for the auto controller."""

from .native_capacity_budget import CudaMemorySnapshot, cuda_memory_snapshot
from .native_ordinary_pages import page_bytes
from .ordinary_page_cache_budget import ordinary_d2_shapes


def _complete_peak(backend, nodes, edges):
    if backend.depth == 2:
        shape = ordinary_d2_shapes(backend, release_scratch=False)
        if shape is None:
            return None

        def cost(bonds):
            return sum(page_bytes(shape, owners=nodes, first=nodes, nodes=nodes, edges=bonds))

        # The small-edge kernel needs separate gradient buffers. Keep the
        # upper envelope across its cutoff so adding an edge cannot admit a
        # previously rejected graph.
        peak = cost(edges)
        return max(peak, cost(16383)) if edges >= 16384 else peak

    from .auto_messages import _complete_metadata
    from .multilayer_capacity_budget import _direct_peak

    native = backend.native
    widths = tuple(backend.exchange_widths)
    if (native.receiver_workspace not in ("auto", "compact", "full")
            or len(widths) != backend.depth-1 or len(native.skips) != len(widths)
            or any(type(w) is not int or w <= 0 for w in widths)
            or widths != tuple(m.output_size for m in native.linear_ups)):
        return None
    metadata = _complete_metadata(backend)
    if metadata is None:
        return None
    estimate = _direct_peak(metadata, nodes=nodes, owners=nodes, edges=edges,
        angular_size=(native.degree+1)**2, widths=widths, transport=0, private=0,
        release_scratch=False)
    return None if estimate is None else estimate["additional_peak_bytes"]


def complete_admission(backend, *, nodes, edges, memory_snapshot=None):
    """Inspect the existing frozen inner backend before building a controller.

    The outer caller selects auto, single-rank CUDA and implicit tile bounds.
    The inner profile is always speed and its previous transport may still be
    present. Keep the planned identity exchanges for depth >= 3 and charge
    the entire scratch lifetime regardless of any later release at exchange.
    Optional first moments are admitted separately after topology construction.

    Unknown shapes return None. A negative decision leaves the original
    controller, page/cache budgets and nominal bounds to the caller.
    """
    depth = getattr(backend, "depth", None)
    if (getattr(backend, "kind", None) != "ordinary" or type(depth) is not int or depth < 2
            or type(nodes) is not int or nodes < 1 or type(edges) is not int or edges < 1):
        return None
    try:
        native = backend.native
        if (type(native.degree) is not int or not 0 <= native.degree <= 3
                or type(native.channels) is not int or native.channels <= 0):
            return None
        peak = _complete_peak(backend, nodes, edges)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None
    if type(peak) is not int or peak <= 0:
        return None
    memory = cuda_memory_snapshot(backend.device) if memory_snapshot is None else memory_snapshot
    if not isinstance(memory, CudaMemorySnapshot):
        raise TypeError("Expected a CudaMemorySnapshot")
    unused = max(0, memory.torch_reserved_bytes-memory.torch_allocated_bytes)
    reusable = min(memory.total_bytes, memory.driver_free_bytes+unused)
    margin = max(512 << 20, reusable//(10 if depth == 2 else 8))
    growth = max(64*nodes, 2*edges)
    output = (44 if depth == 2 else 60)*nodes
    available = reusable-margin-growth-output
    # The receiver grid uses one x-block per node. All tensor payloads must
    # fit signed 64-bit byte offsets even for a synthetic memory snapshot.
    in_range = nodes < (1 << 31) and peak < (1 << 63)
    admitted = in_range and peak <= available
    return dict(policy="auto_ordinary_complete", admitted=admitted, direct_block_admitted=admitted,
                reason=("index_range" if not in_range else "fits" if admitted else "insufficient_bytes"),
                depth=depth, num_atoms=nodes, half_bonds=edges, release_scratch=False,
                driver_free_bytes=memory.driver_free_bytes, total_bytes=memory.total_bytes,
                torch_reserved_unused_bytes=unused, available_reusable_bytes=reusable,
                native_growth_bytes=growth, headroom_bytes=margin+growth, future_output_bytes=output,
                available_working_bytes=available, direct_peak_bytes=peak)
