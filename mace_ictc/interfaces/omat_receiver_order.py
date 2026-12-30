# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Visit second-layer OMat receiver rows in stable species order within each page.

Only the launch order changes. The first and second graph bindings can share
compiled code and coefficient tensors, never this graph's row permutation.
"""

from copy import copy

import torch


def ordered_source(source):
    """Supply one additional page-local row lookup to the staged kernels."""
    # Seed, path and output pointers all use the original page-relative row.
    # Test the tail before loading the permutation on the last partial warp.
    for old, new, count in (
        ("TABLES, int64_t planes", "TABLES, int64_t planes, const int64_t* __restrict__ visits", 1),
        ("const int64_t row=blockIdx.x;", "const int64_t row=visits[start+blockIdx.x];", 1),
        ("const int64_t row=int64_t(blockIdx.x)*gridDim.y+threadIdx.x/channels;",
         "const int64_t task=int64_t(blockIdx.x)*gridDim.y+threadIdx.x/channels;", 1),
        ("if (row>=rows) return;\n    const int64_t dst=start+row;",
         "if (task>=rows) return;\n    const int64_t row=visits[start+task];\n    const int64_t dst=start+row;", 1),
        ("Tensor a0, Tensor a1, Tensor a2, Tensor a3",
         "Tensor a0, Tensor a1, Tensor a2, Tensor a3, Tensor visits", 1),
        ("a3.data_ptr<float>(), a0.size(0)", "a3.data_ptr<float>(), a0.size(0), visits.data_ptr<int64_t>()", 1),
        ("offsets,a0,a1,a2,a3", "offsets,a0,a1,a2,a3,visits", 4),
        ("check_tensor(offsets,x,at::kInt);",
         'check_tensor(offsets,x,at::kInt); check_tensor(visits,x,at::kLong);\n'
         '    TORCH_CHECK(visits.numel()==x.size(0),"OMat receiver permutation length");', 1),
    ):
        if source.count(old) != count:
            raise RuntimeError(f"Unexpected OMat receiver kernel boundary {old!r}")
        source = source.replace(old, new)
    return source


def page_order(species, cap):
    """All indices are local to the balanced terminal page, including its tail."""
    visits = torch.empty_like(species)
    for start in range(0, len(species), cap):
        sl = slice(start, start+cap)
        visits[sl].copy_(torch.argsort(species[sl], stable=True))
    return visits


class _Ordered:
    """Only the complete terminal path uses this private copy of the joint ABI."""

    def __init__(self, extension, visits):
        self.extension, self.visits = extension, visits

    def joint_forward(self, *args):
        self.extension.joint_forward(*args[:11], self.visits, *args[11:])

    def joint_seeded(self, *args):
        self.extension.joint_seeded(*args[:11], self.visits, *args[11:])


def ordered_joint(joint, species, cap):
    from .omat_joint_message import _extension

    result = copy(joint)
    module = _extension(*joint.receiver_order_args, ordered=True)
    result.extension = _Ordered(module, page_order(species, cap))
    return result
