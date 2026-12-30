# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Bounded packing of species rows for differentiable batched channel GEMMs."""

import torch
from .monomial_operator import triton


if triton is not None:
    import triton.language as tl

    @triton.jit
    def _permute_kernel(X, S, Y, N, CAP, SN, SM, SC, M: tl.constexpr, C: tl.constexpr,
                        PACK: tl.constexpr, B: tl.constexpr):
        i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
        n = i // (M*C)
        o = tl.load(S+n, n<N, 0)
        valid = (n < N) & (o >= 0) & (o < CAP)
        src = n if PACK else o
        dst = o if PACK else n
        v = tl.load(X+src*SN+((i//C)%M)*SM+(i%C)*SC, valid, 0.)
        tl.store(Y+dst*(M*C)+i%(M*C), v, valid)


class _Permute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, slots, padded_nodes, pack):
        ctx.save_for_backward(slots)
        ctx.padded, ctx.pack = padded_nodes, pack
        n, m, c = slots.numel(), x.size(1), x.size(2)
        shape = (padded_nodes if pack else n, m, c)
        y = x.new_zeros(shape) if pack and padded_nodes != n else x.new_empty(shape)
        _permute_kernel[(triton.cdiv(n*m*c,512),)](x,slots,y,n,padded_nodes,*x.stride(),m,c,pack,512,num_warps=4)
        return y

    @staticmethod
    def backward(ctx, grad):
        slots, = ctx.saved_tensors
        return _Permute.apply(grad,slots,ctx.padded,not ctx.pack),None,None,None


def _split_bank(bank, packed):
    """Break up long dW reductions without introducing a custom autograd rule."""
    batch, rows, inputs = packed.shape
    outputs = bank.size(1)
    if (not packed.is_cuda or packed.dtype != torch.float32 or batch >= 64
            or min(batch, inputs, outputs) <= 0
            or rows < 2048 or not torch.is_grad_enabled() or not bank.requires_grad):
        return torch.bmm(packed, bank.transpose(1, 2))
    limit = min(512 // batch, rows // 128, (16 << 20) // (4 * batch * inputs * outputs))
    parts = next((p for p in range(limit, 1, -1) if rows % p == 0 and (rows // p) % 4 == 0), 1)
    weights = bank[:, None].expand(batch, parts, outputs, inputs).reshape(batch * parts, outputs, inputs)
    pieces = packed.reshape(batch * parts, rows // parts, inputs)
    return torch.bmm(pieces, weights.transpose(1, 2)).view(batch, rows, outputs)


class PackedSpeciesRows(tuple):
    """Ordinary species-row pairs plus optional immutable packing metadata.

    Rebuild after changing species assignments. The object contains topology
    only; weights and node features are never retained. Excess padding leaves
    ``layout`` unset so callers can use their existing grouped implementation.
    """

    def __new__(cls, rows, nodes, *, padding_limit=2, accelerated=True, training_metadata=False):
        if not isinstance(accelerated, bool):
            raise TypeError("accelerated must be a boolean")
        pairs = tuple(rows)
        value = super().__new__(cls, pairs)
        value.accelerated = accelerated
        value.layout = None
        active = [(species, index) for species, index in pairs if index.numel()]
        if not active or len(active) == 1:
            return value
        capacity = max(index.numel() for _, index in active)
        if len(active) * capacity > padding_limit * nodes:
            return value
        device = active[0][1].device
        species = torch.tensor([int(z) for z, _ in active], device=device, dtype=torch.long)
        order = torch.cat([index for _, index in active])
        if order.numel() != nodes:
            raise ValueError("Species rows must cover every node exactly once")
        if training_metadata and accelerated and len(active) >= 16 and device.type == "cuda":
            target = torch.arange(nodes, device=device)
            if nodes != len(active) * capacity:
                counts = torch.tensor([index.numel() for _, index in active], device=device)
                ends = counts.cumsum(0)
                gaps = torch.arange(len(active), device=device) * capacity - (ends - counts)
                target += gaps[torch.searchsorted(ends, target, right=True)]
        else:
            target = torch.cat([torch.arange(index.numel(), device=device) + slot * capacity
                                for slot, (_, index) in enumerate(active)])
        slots = torch.full_like(order,-1).index_copy_(0, order, target)
        torch._assert_async((slots>=0).all(), "Species rows must cover every node exactly once")
        value.layout = species, slots, capacity
        return value


def packed_species_linear(block, weight, rows, bias=None):
    """Map [N,I,M] by each node's live [O,I] species matrix."""
    if rows.layout is None:
        from .species_linear import grouped_species_linear
        return grouped_species_linear(block, weight, tuple(rows), bias)
    species, slots, capacity = rows.layout
    angular = block.transpose(-2, -1)
    width, inputs = angular.shape[1:]
    padded_nodes = species.numel() * capacity
    fast = (rows.accelerated and triton is not None and angular.is_cuda and angular.dtype == torch.float32
            and torch.is_grad_enabled() and weight.requires_grad
            and padded_nodes >= 8192 and min(width, inputs, weight.size(1)) > 0
            and slots.device == angular.device and slots.numel() == angular.size(0)
            and slots.is_contiguous() and slots.dtype == torch.int64)
    if fast and capacity >= 512 and capacity % 4 and species.numel() < 64:
        aligned = (capacity + 127) // 128 * 128
        if species.numel() * aligned <= 2 * slots.numel():
            slots = slots + (slots // capacity) * (aligned - capacity)
            capacity = aligned
            padded_nodes = species.numel() * capacity
    packed = (_Permute.apply(angular,slots,padded_nodes,True) if fast else
              angular.new_zeros(padded_nodes, width, inputs).index_copy(0, slots, angular))
    bank = weight.index_select(0, species)
    packed = packed.reshape(species.numel(), capacity * width, inputs)
    values = (_split_bank(bank, packed) if rows.accelerated and bank.requires_grad
              and torch.is_grad_enabled() else
              torch.bmm(packed, bank.transpose(-2, -1)))
    if bias is not None:
        values = values + bias.index_select(0, species)[:, None, :]
    mapped = values.reshape(padded_nodes, width, weight.shape[1])
    result = _Permute.apply(mapped,slots,padded_nodes,False) if fast else mapped.index_select(0,slots)
    return result.transpose(-2,-1)
