# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""A differentiable ownership boundary for frozen spatial-domain inference."""

import torch


class FeatureVJP(Exception):
    """Expose a projected owner field to its enclosing geometry VJP."""

    def __init__(self, values, gradient):
        super().__init__("owner projection VJP")
        self.values,self.gradient = values,gradient


class DomainExchange:
    def __init__(self, callback, owned_nodes):
        self.callback, self.owned_nodes = callback, owned_nodes

    def __call__(self, values, adjoint):
        return self.callback(values, adjoint)

    def __getattr__(self, name):
        return getattr(self.callback, name)


def node_buffer(exemplar, shape, stage, **options):
    # Ghost node stages are not evaluated in layer-exchange mode. Their
    # outputs/cotangents must start at zero, including before a masked readout.
    allocate = exemplar.new_zeros if getattr(stage, "owned_nodes", shape[0]) < shape[0] else exemplar.new_empty
    return allocate(shape, **options)


def owned_pointer(pointer, owned_nodes):
    """Retain owner CSR rows and leave the unused ghost rows empty."""
    nodes = pointer.numel()-1
    if owned_nodes >= nodes:
        return pointer
    return torch.cat((pointer[:owned_nodes+1], pointer[owned_nodes:owned_nodes+1].expand(nodes-owned_nodes)))


class _GhostFeatures(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, exchange):
        ctx.exchange = exchange
        return exchange(features.contiguous(), False)

    @staticmethod
    def backward(ctx, gradient):
        # The transport sums ghost cotangents into their owners and clears
        # ghost rows: their partial local node evaluations were overwritten.
        return ctx.exchange(gradient.contiguous(), True), None


def exchange_features(features, exchange):
    return features if exchange is None else _GhostFeatures.apply(features, exchange)


def project_owned(function, features, exchange, *, total_nodes=None):
    """Project owner rows, then import the projected boundary field.

    Linear maps commute with the owner-copy exchange. Its reverse therefore
    sums projected cotangents before evaluating the owner's linear adjoint.
    The unsent local feature field remains available for local residuals.
    """
    if exchange is None:
        return function(features)
    owned = exchange.owned_nodes
    projected = function(features[:owned])
    if getattr(exchange, "capacity_vjp", False):
        raise FeatureVJP(projected, exchange.capacity_gradient())
    total = features.size(0) if total_nodes is None else total_nodes
    padded = torch.nn.functional.pad(projected, (0, 0, 0, total-owned))
    return exchange_features(padded, exchange)
