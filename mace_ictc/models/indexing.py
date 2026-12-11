# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Host-side selection of element-offset width for bounded Triton grids."""


def wide_offsets(*tensors, block_rows=256):
    """Include padded lanes when deciding whether signed int32 offsets fit.

    Pointers already refer to the first element of each view, so a view's
    storage_offset does not enter this relative-address bound. Keeping the
    decision on the host avoids a device branch and retains the int32 kernel
    specialization for ordinary fields. Kernels using a larger row tile must
    pass that tile explicitly.
    """
    for tensor in tensors:
        if tensor is None or not tensor.numel():
            continue
        strides = tensor.stride()
        span = 1 + sum((size-1)*abs(stride) for size, stride in zip(tensor.shape, strides))
        padding = block_rows * max((abs(stride) for stride in strides), default=1)
        if span + padding >= 2**31:
            return True
    return False
