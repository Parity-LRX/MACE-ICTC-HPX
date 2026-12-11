"""Per-layer receiver prefixes for a complete two-hop standalone tile."""

from types import SimpleNamespace

import torch
from torch.nn import functional as F


class DependencyPrefix:
    """Keep the first required node prefix on a complete standalone tile.

    Its projected field is local. Padding outside the dependency prefix is
    constant, so the ordinary engine's existing prefix transpose discards
    those zero-row cotangents without a communication step.
    """

    def __init__(self, nodes):
        self.owned_nodes = nodes

    def __call__(self, values, adjoint):
        return values


def layer_atoms(graph, nodes):
    value = (graph.get("_capacity_layer_atoms") if isinstance(graph, dict) else
             getattr(graph, "_capacity_layer_atoms", None))
    if value is None:
        return None
    if (not isinstance(value, (tuple, list)) or len(value) != 2
            or any(type(n) is not int for n in value)
            or not 0 < value[1] <= value[0] <= nodes):
        raise ValueError("Expected two capacity layer prefixes: 0 < core <= first_needed <= tile atoms")
    return tuple(value)


def atomic_terms(terms, counts, nodes):
    """Only owner readouts contribute, including the first interaction."""
    core = counts[-1]
    return [F.pad(term[:core], (0, nodes-core)) for term in terms]


def scale_adjoint(value, gradient, *, consume=False):
    """A compact readout seeds zero cotangents outside its receiver prefix."""
    if value is None:
        return None
    rows = min(value.size(0), gradient.size(0))
    if consume:
        value[:rows].mul_(gradient[:rows, None].to(value))
        value[rows:].zero_()
        return value
    scale = gradient[:value.size(0)]
    if rows < value.size(0):
        scale = F.pad(scale, (0, value.size(0)-rows))
    return value * scale[:, None].to(value)


def half_prefix(graph, receivers, inputs):
    """Retain physical half bonds touching active receivers, in original order.

    The original graph remains the authority for geometry and force assembly.
    A truncated message CSR never replaces its full force CSR.
    """
    source, receiver = graph._source, graph._receiver
    ids = ((source < receivers) | (receiver < receivers)).nonzero().flatten()
    source, receiver = source[ids], receiver[ids]
    if bool(((source >= inputs) | (receiver >= inputs)).any()):
        raise ValueError("Capacity layer prefix omits a required message neighbor")
    destinations = torch.stack((receiver, source), dim=1).view(-1)
    order = torch.argsort(destinations, stable=True)
    counts = torch.bincount(destinations, minlength=inputs)
    pointer = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    # Keep the full selected incidence list for the analytic transpose.
    message_pointer = torch.cat((pointer[:receivers+1],
        pointer[receivers:receivers+1].expand(inputs-receivers)))
    return SimpleNamespace(edge_ids=ids, _source=source, _receiver=receiver,
        _pointer=pointer, _message_pointer=message_pointer, _incidences=order)
