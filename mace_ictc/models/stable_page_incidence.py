# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Stable integer half-bond CSR for one active inference page.

Each incidence retains its original interleaved code: 2e for the receiver and
2e+1 for the source. Sorting those codes within each destination reproduces
``argsort(stack((receiver, source), 1).flatten(), stable=True)`` exactly. No
geometry or floating-point values are read, and no graph is cached.
"""
import traceback

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


# Bound one row's register tile. Larger rows retain the original global sort.
# The actual tile is the next power of two of this page's maximum degree.
_MAX_ROW_ELEMENTS = 1024
_UNSUPPORTED = set()


if triton is not None:
    @triton.jit
    def _count_half(SOURCE, RECEIVER, COUNTS, E, BLOCK: tl.constexpr):
        edge = tl.program_id(0).to(tl.int64)*BLOCK+tl.arange(0,BLOCK)
        active = edge < E
        left = tl.load(SOURCE+edge,active,0)
        right = tl.load(RECEIVER+edge,active,0)
        tl.atomic_add(COUNTS+left,1,active,sem="relaxed")
        tl.atomic_add(COUNTS+right,1,active,sem="relaxed")

    @triton.jit
    def _place_half(SOURCE, RECEIVER, CURSOR, ORDER, E, BLOCK: tl.constexpr):
        edge = tl.program_id(0).to(tl.int64)*BLOCK+tl.arange(0,BLOCK)
        active = edge < E
        left = tl.load(SOURCE+edge,active,0)
        right = tl.load(RECEIVER+edge,active,0)
        # Atomic placement may vary. The following row sort removes that
        # variation while retaining both sides of self/parallel edges.
        to_right = tl.atomic_add(CURSOR+right,1,active,sem="relaxed")
        to_left = tl.atomic_add(CURSOR+left,1,active,sem="relaxed")
        tl.store(ORDER+to_right,2*edge,active)
        tl.store(ORDER+to_left,2*edge+1,active)

    @triton.jit
    def _sort_rows(POINTER, ORDER, BLOCK: tl.constexpr):
        node = tl.program_id(0).to(tl.int64)
        start, stop = tl.load(POINTER+node),tl.load(POINTER+node+1)
        offset = tl.arange(0,BLOCK)
        code = tl.load(ORDER+start+offset,offset < stop-start,
                       9223372036854775807)
        ordered = tl.sort(code,descending=False)
        tl.store(ORDER+start+offset,ordered,offset < stop-start)


def _unsupported_kernel(error):
    # CUDA allocation/runtime failures retain their real classification.
    # Only known Triton compilation/resource failures select the old backend.
    return (type(error).__module__.startswith("triton.") and
            type(error).__name__ in ("CompilationError", "OutOfResources",
                                      "UnsupportedLanguageConstruct", "CompileTimeAssertionFailure"))


def _release_unsupported_tracebacks(error):
    # A failed JIT/launcher frame can own its tensor arguments even after our
    # local scratch names are deleted. Clear finished frames and exception
    # chains before leaving the handler; the active caller's scratch is then
    # retired outside except, before the replacement backend allocates.
    pending,seen = [error],set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        linked = (current.__cause__,current.__context__)
        if current.__traceback__ is not None:
            traceback.clear_frames(current.__traceback__)
        current.__traceback__ = current.__cause__ = current.__context__ = None
        pending.extend(value for value in linked if isinstance(value,BaseException))


def _torch_incidence(source, receiver, nodes, reason):
    destinations = torch.stack((receiver,source),dim=1).view(-1)
    counts = torch.bincount(destinations,minlength=nodes)
    pointer = torch.cat((counts.new_zeros(1),counts.cumsum(0)))
    return pointer,torch.argsort(destinations,stable=True),dict(
        backend="torch_stable",fallback_reason=reason,max_degree=None,row_sort_elements=0)


def stable_half_incidence(source, receiver, nodes):
    """Return ``(pointer, stable_incidence_codes, preparation_receipt)``.

    Endpoints follow the same validated-range contract as PeriodicGraph's
    private half-bond constructor. Unsupported devices, kernels or row sizes
    use the complete original stable-sort implementation.
    """
    if (not isinstance(source,torch.Tensor) or not isinstance(receiver,torch.Tensor)
            or source.dtype != torch.int64 or receiver.dtype != torch.int64
            or source.ndim != 1 or source.shape != receiver.shape
            or source.device != receiver.device):
        raise ValueError("Stable half incidence requires matching int64 endpoint vectors")
    if type(nodes) is not int or nodes < 0 or nodes == 0 and source.numel():
        raise ValueError("Invalid stable-incidence node count")
    if not source.numel():
        return source.new_zeros(nodes+1),source.new_empty(0),dict(
            backend="empty",fallback_reason=None,max_degree=0,row_sort_elements=0)
    if triton is None or not source.is_cuda:
        return _torch_incidence(source,receiver,nodes,"triton_or_cuda_unavailable")
    with torch.cuda.device(source.device):
        return _cuda_half_incidence(source,receiver,nodes)


def _cuda_half_incidence(source, receiver, nodes):
    device_key = (str(source.device),torch.cuda.get_device_capability(source.device))
    if (device_key,"count") in _UNSUPPORTED:
        return _torch_incidence(source,receiver,nodes,"unsupported_count_kernel")
    source,receiver = source.contiguous(),receiver.contiguous()
    edges = source.numel()
    counts = source.new_zeros(nodes)
    count_unavailable = False
    try:
        _count_half[(triton.cdiv(edges,256),)](source,receiver,counts,edges,256,num_warps=4)
    except Exception as error:
        if not _unsupported_kernel(error):
            raise
        _UNSUPPORTED.add((device_key,"count"))
        _release_unsupported_tracebacks(error)
        count_unavailable = True
    if count_unavailable:
        del counts
        return _torch_incidence(source,receiver,nodes,"unsupported_count_kernel")
    # One host scalar chooses a bounded resource tile; its synchronization is
    # included when benchmarking this complete preparation function.
    maximum = int(counts.max().item())
    if maximum > _MAX_ROW_ELEMENTS:
        del counts
        return _torch_incidence(source,receiver,nodes,"row_exceeds_bounded_sort")
    block = triton.next_power_of_2(max(1,maximum))
    if (device_key,block) in _UNSUPPORTED:
        del counts
        return _torch_incidence(source,receiver,nodes,"unsupported_row_sort_kernel")
    pointer = torch.cat((counts.new_zeros(1),counts.cumsum(0)))
    del counts
    cursor = pointer[:-1].clone()
    order = source.new_empty(2*edges)
    row_unavailable = False
    try:
        _place_half[(triton.cdiv(edges,256),)](source,receiver,cursor,order,edges,256,num_warps=4)
        _sort_rows[(nodes,)](pointer,order,block,num_warps=4)
    except Exception as error:
        if not _unsupported_kernel(error):
            raise
        _UNSUPPORTED.add((device_key,block))
        _release_unsupported_tracebacks(error)
        row_unavailable = True
    if row_unavailable:
        del cursor,pointer,order
        return _torch_incidence(source,receiver,nodes,"unsupported_row_sort_kernel")
    return pointer,order,dict(backend="triton_stable_rows",fallback_reason=None,
                              max_degree=maximum,row_sort_elements=block)
