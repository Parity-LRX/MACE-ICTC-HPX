# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Submit an ordered set of ordinary CUDA launches for frozen inference."""

from functools import lru_cache
from typing import NamedTuple

import torch


class Launch(NamedTuple):
    function: int
    grid: tuple
    threads: int
    shared: int
    arguments: tuple


class Launches:
    def __init__(self):
        self.sequence = []
        self.tensors = []
        self.kernels = []
        self.extension = launcher()
        self.bindings = ()

    def _argument(self, value):
        if torch.is_tensor(value):
            pointer = value.data_ptr()
            for index, base in enumerate(self.bindings):
                if base.data_ptr() <= pointer < base.data_ptr()+base.nbytes:
                    # The high bit tags a rebound pointer; seven bits select
                    # its binding and 56 bits retain the full byte offset.
                    # A 32-bit offset silently corrupts views beyond 4 GiB.
                    offset = pointer-base.data_ptr()
                    if index >= 128 or offset >= 1 << 56:
                        raise ValueError("Native launch binding exceeds its address encoding")
                    return (1 << 63) | index << 56 | offset
            self.tensors.append(value)
            return pointer
        return int(value)

    def add(self, kernel, grid, *args, **options):
        # Triton 3 emits the non-specialized arguments followed by a scratch
        # pointer. These kernels require neither clusters nor global scratch.
        compiled = kernel.warmup(*args, grid=grid, **options)
        if compiled.metadata.num_ctas != 1 or compiled.metadata.global_scratch_size:
            raise RuntimeError("Unexpected Triton kernel launch configuration")
        compiled._init_handles()
        self.kernels.append(compiled)
        arguments = []
        for name, kind in compiled.src.signature.items():
            if kind == "constexpr":
                continue
            i = compiled.src.fn.arg_names.index(name) if isinstance(name, str) else name[0]
            arguments.append(self._argument(args[i]))
        self.sequence.append(Launch(compiled.function, tuple(grid)+(1,)*(3-len(grid)),
                                    compiled.metadata.num_warps*32, compiled.metadata.shared, tuple(arguments)+(0,)))

    def cuda(self, function, blocks, args, *, threads=128):
        self.sequence.append(Launch(function, (blocks, 1, 1), threads, 0,
                                    tuple(self._argument(value) for value in args)))

    def compile(self):
        return self.extension.Sequence(self.sequence)


def launch(kernel, grid, *args, recorder=None, **options):
    if recorder is None:
        return kernel[grid](*args, **options)
    recorder.add(kernel, grid, *args, **options)


@lru_cache(maxsize=1)
def supported():
    import triton

    return bool(triton.__version__.split(".")[:2] == ["3", "3"] and torch.version.cuda and not torch.version.hip)


@lru_cache(maxsize=1)
def launcher():
    from torch.utils.cpp_extension import load
    from pathlib import Path

    # The pointer-packet ABI changed with the 56-bit offset encoding. Give
    # it a distinct module name so an older shared extension cannot decode
    # packets from this implementation.
    return load(name="ictc_periodic_launch_sequence_v2",
                sources=[str(Path(__file__).with_name("native_launch.cpp"))],
                with_cuda=False, extra_cflags=["-O3"], extra_ldflags=["-l:libcuda.so.1"])
