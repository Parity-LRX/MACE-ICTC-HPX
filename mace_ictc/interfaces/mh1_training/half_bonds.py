"""CUDA preparation of reciprocal neighbor lists for MH-1 training."""

from math import isfinite, prod

import torch

from ..mh1_inference.half_bonds import HalfBonds


class TrainingHalfBonds(HalfBonds):
    @classmethod
    def from_cuda(cls, edges, units, shifts, *, atoms, shift_atol_A=1e-6):
        """Pair reciprocal edges on the same CUDA device as the graph."""
        if (isinstance(shift_atol_A, bool) or not isinstance(shift_atol_A, (int, float))
                or not isfinite(shift_atol_A) or shift_atol_A < 0):
            raise ValueError("shift_atol_A must be finite and nonnegative")
        edge_count = edges.size(1)
        if edge_count % 2:
            raise ValueError("Each half bond requires two distinct directed edges")
        if not edge_count:
            return cls(dict(edge_index=edges, unit_shifts=units, shifts=shifts), device=edges.device,
                       shift_atol_A=shift_atol_A)
        limits = units.double().abs().amax(dim=0).tolist()
        if any(not isfinite(limit) or limit > 2**31 - 1 for limit in limits):
            raise ValueError("Unit shifts must be finite and fit in signed 32-bit integers")
        limits = [int(limit) for limit in limits]
        bases = [2 * limit + 1 for limit in limits]
        if 2 * atoms**2 * prod(bases) > 2**63:
            return cls(dict(edge_index=edges, unit_shifts=units, shifts=shifts), device=edges.device,
                       shift_atol_A=shift_atol_A)

        integer = units.to(torch.long)
        if not bool((integer == units).all()):
            raise ValueError("Expected integer unit shifts for the periodic graph")
        src, dst = edges
        x, y, z = integer.unbind(dim=1)
        positive_shift = (x > 0) | ((x == 0) & ((y > 0) | ((y == 0) & (z > 0))))
        forward = (src < dst) | ((src == dst) & positive_shift)
        # The low bit gives the direction. The remaining bits identify the
        # canonical endpoints and periodic image without hash collisions.
        key = torch.minimum(src, dst) * atoms + torch.maximum(src, dst)
        for axis, limit, base in zip((x, y, z), limits, bases, strict=True):
            key = key * base + torch.where(forward, axis, -axis) + limit
        sorted_keys, order = (2 * key + ~forward).sort()
        even, odd = sorted_keys[::2], sorted_keys[1::2]
        valid = ((even % 2 == 0) & (odd == even + 1)).all()
        reciprocal = ((shifts[order[::2]] + shifts[order[1::2]]).abs() <= shift_atol_A).all()
        if not bool(valid & reciprocal):
            raise ValueError("Expected unique reciprocal edges with Cartesian shifts within shift_atol_A")

        first, second = order.view(-1, 2).unbind(dim=1)
        representatives, permutation = torch.minimum(first, second).sort()
        opposite = torch.maximum(first, second)[permutation]
        bond = torch.arange(edge_count // 2, device=edges.device)
        half = cls.__new__(cls)
        half.shift_atol_A = float(shift_atol_A)
        half.representatives = representatives
        half.edges = edges.index_select(1, representatives)
        half.gather = torch.empty_like(order).index_copy_(0, representatives, bond).index_copy_(0, opposite, bond)
        half.parity = torch.ones((edge_count, 1), device=edges.device, dtype=torch.float32)
        half.parity.index_fill_(0, opposite, -1.0)
        return half
