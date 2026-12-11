# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Bounded packing of species rows for differentiable batched channel GEMMs."""

import torch


class PackedSpeciesRows(tuple):
    """Ordinary species-row pairs plus optional immutable packing metadata.

    Rebuild after changing species assignments. The object contains topology
    only; weights and node features are never retained. Excess padding leaves
    ``layout`` unset so callers can use their existing grouped implementation.
    """

    def __new__(cls, rows, nodes, *, padding_limit=2):
        pairs = tuple(rows)
        value = super().__new__(cls, pairs)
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
        target = torch.cat([torch.arange(index.numel(), device=device) + slot * capacity
                            for slot, (_, index) in enumerate(active)])
        slots = torch.empty_like(order).index_copy_(0, order, target)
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
    packed = angular.new_zeros(padded_nodes, width, inputs).index_copy(0, slots, angular)
    bank = weight.index_select(0, species)
    values = torch.bmm(packed.reshape(species.numel(), capacity * width, inputs), bank.transpose(-2, -1))
    if bias is not None:
        values = values + bias.index_select(0, species)[:, None, :]
    return values.reshape(padded_nodes, width, weight.shape[1]).index_select(0, slots).transpose(-2, -1)
