# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Local autograd scheduling for eager, single-GPU HPX training."""
from contextlib import nullcontext

import torch


def training_autograd(tensor, *, enabled):
    """Keep short, sequential GPU launches on the calling thread.

    The engine may otherwise hand each backward pass to a different host
    worker. Do not serialize multi-device or distributed autograd. The torch
    context restores the calling thread's previous state even on failure.
    """
    if (not enabled or not tensor.is_cuda or torch.cuda.device_count() != 1
            or (torch.distributed.is_available() and torch.distributed.is_initialized())):
        return nullcontext()
    return torch.autograd.set_multithreading_enabled(False)
