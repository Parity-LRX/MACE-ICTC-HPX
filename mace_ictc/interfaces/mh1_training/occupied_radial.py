"""Evaluate the unchanged radial interpolant on occupied pair/interval cells.

Only fixed radial-basis data may survive between graphs. Learned coefficients
are rebuilt by ``_make_tables`` from the current canonical parameters.
"""

from __future__ import annotations

import copy

import torch

from mace_ictc.models.generated_csr_forward import topology
from mace_ictc.models.periodic import polynomial


def _basis_signature(model, intervals, lower):
    radial = model.native.radial_embedding
    tensors = (*radial.named_parameters(), *radial.named_buffers())
    versions = tuple((name, id(value), value._version, value.device, value.dtype)
                     for name, value in tensors)
    numbers = model.native.atomic_numbers
    return (id(radial), intervals, lower, float(model.native.r_max),
            id(numbers), numbers._version, versions)


class _FixedBasis:
    @torch.no_grad()
    def __init__(self, model, intervals, lower, cache_bytes):
        self.signature = _basis_signature(model, intervals, lower)
        native = model.native
        device = native.atomic_numbers.device
        self.elements = len(native.atomic_numbers)
        self.radial = copy.deepcopy(native.radial_embedding).double().eval()
        self.radial.requires_grad_(False)
        self.numbers = native.atomic_numbers.detach().clone()
        self.attrs = torch.eye(self.elements, device=device, dtype=torch.float64)
        self.knots = torch.linspace(lower, float(native.r_max), intervals + 1,
                                    device=device, dtype=torch.float64)
        scale = intervals / (float(native.r_max) - lower)
        self.half_width = 0.5 / scale
        equations = self.knots.new_tensor([
            [1, -1, 1, -1, 1, -1], [1, 1, 1, 1, 1, 1],
            [0, 1, -2, 3, -4, 5], [0, 1, 2, 3, 4, 5],
            [0, 0, 2, -6, 12, -20], [0, 0, 2, 6, 12, 20],
        ])
        self.inverse = torch.linalg.inv(equations)
        self.cache_bytes = cache_bytes
        self.cache_keys = torch.empty(0, device=device, dtype=torch.long)
        self.cache_age = torch.empty_like(self.cache_keys)
        self.cache_values = None
        self.clock = 0
        self.last_cache_stats = {}

    @torch.no_grad()
    def _evaluate_jets(self, pair_codes, knot_index):
        left, right = pair_codes // self.elements, pair_codes % self.elements
        index = torch.stack((left, right))
        radii = self.knots.index_select(0, knot_index)

        def values(r):
            basis, cutoff = self.radial(r[:, None], self.attrs, index, self.numbers)
            if cutoff is None:
                cutoff = torch.ones_like(r[:, None])
            return torch.cat((basis, cutoff), -1)

        def slope(r):
            return torch.func.jvp(values, (r,), (torch.ones_like(r),))[1]

        value, first = torch.func.jvp(values, (radii,), (torch.ones_like(radii),))
        _, second = torch.func.jvp(slope, (radii,), (torch.ones_like(radii),))
        return torch.stack((value, first * self.half_width, second * self.half_width**2), dim=1)

    @torch.no_grad()
    def evaluate(self, pair_codes, knot_index):
        # Checkpoint-global pair codes remain valid when a new graph has a
        # different set of compact pair slots.
        keys = pair_codes * self.knots.numel() + knot_index
        self.clock += 1
        if self.cache_keys.numel() and self.cache_bytes:
            positions = torch.searchsorted(self.cache_keys, keys)
            bounded = positions.clamp_max(self.cache_keys.numel() - 1)
            hit = (positions < self.cache_keys.numel()) & (self.cache_keys[bounded] == keys)
            missing = (~hit).nonzero().flatten()
            self.cache_age.index_fill_(0, positions[hit], self.clock)
        else:
            positions = None
            hit = None
            missing = torch.arange(keys.numel(), device=keys.device)
        misses = missing.numel()
        if not misses:
            values = self.cache_values.index_select(0, positions)
        else:
            new = self._evaluate_jets(pair_codes[missing], knot_index[missing])
            if self.cache_values is None or not self.cache_keys.numel():
                values = new
            else:
                values = new.new_empty((keys.numel(), *new.shape[1:]))
                present = hit.nonzero().flatten()
                values.index_copy_(0, present, self.cache_values.index_select(0, positions[present]))
                values.index_copy_(0, missing, new)
            # The budget includes retained keys and ages, in addition to the
            # FP64 fixed jets. Merge buffers are temporary and are not AD state.
            row_bytes = new[0].numel() * new.element_size() + 16
            capacity = self.cache_bytes // row_bytes
            if capacity:
                new_keys = keys[missing]
                ages = torch.full_like(new_keys, self.clock)
                if self.cache_values is not None and self.cache_keys.numel():
                    new_keys = torch.cat((self.cache_keys, new_keys))
                    ages = torch.cat((self.cache_age, ages))
                    new = torch.cat((self.cache_values, new))
                if new_keys.numel() > capacity:
                    keep = ages.topk(capacity, sorted=False).indices
                    new_keys, ages, new = new_keys[keep], ages[keep], new[keep]
                order = new_keys.argsort()
                self.cache_keys = new_keys[order]
                self.cache_age = ages[order]
                self.cache_values = new[order]
        self.last_cache_stats = dict(hits=keys.numel()-misses, misses=misses, rows=self.cache_keys.numel(),
                                    budget_bytes=self.cache_bytes)
        left, right = pair_codes // self.elements, pair_codes % self.elements
        return (left, right, tuple(values[:, i, :-1].contiguous() for i in range(3)),
                tuple(values[:, i, -1:].contiguous() for i in range(3)))


def _local_coordinates(distances, grid):
    """Use the original span, then compute x = 2s*((r-lo)-(span+.5)/s).

    This equals 2*((r-lo)*s-span)-1 in real arithmetic. Subtracting near
    the cell center avoids amplifying FP32 global scaling error by s.
    """
    _, span = polynomial.coordinates(distances.detach(), grid)
    width = distances.new_full((), -1. / grid.scale)
    displacement = torch.addcmul(distances - grid.lower, span.to(distances) + .5, width)
    return torch.where(span >= 0, displacement * (2 * grid.scale), -1.), span


class OccupiedRadialGrid:
    """Graph pair metadata; interval occupancy is resolved for each forward."""

    def __init__(self, model, species, src, dst, intervals, lower, previous=None, *, basis_cache_bytes=64 << 20,
                 fused=False):
        self.model = model
        self.fused = fused
        self.lower, self.cutoff, self.intervals = lower, float(model.native.r_max), intervals
        self.scale = intervals / (self.cutoff - lower)
        self._node_inputs = species, src, dst
        self._configure_nodes()
        elements = len(model.native.atomic_numbers)
        self.pairs, pair = (species[src] * elements + species[dst]).unique(
            sorted=True, return_inverse=True)
        self.pair = pair.int()
        self.pair_count = self.pairs.numel()
        old = getattr(previous, "fixed", None)
        signature = _basis_signature(model, intervals, lower)
        self.fixed = (old if old is not None and old.signature == signature and old.cache_bytes == basis_cache_bytes
                      else _FixedBasis(model, intervals, lower, basis_cache_bytes))

    def _configure_nodes(self):
        # Relabel nodes bijectively, retaining edge order within each CSR
        # row. A graph change constructs a new grid with its own labels.
        species, src, dst = self._node_inputs
        self.node_order = None
        if self.model.training_config.training_execution == "auto":
            permutation = species.argsort(stable=True)
            inverse = torch.empty_like(permutation).scatter_(
                0, permutation, torch.arange(species.numel(), device=species.device))
            src, dst = inverse.index_select(0, src), inverse.index_select(0, dst)
            self.node_order = permutation, inverse, src, dst
        self.ptr, self.order = topology(dst, species.numel())

    def for_distances(self, distances):
        if (self.node_order is not None) != (self.model.training_config.training_execution == "auto"):
            self._configure_nodes()
        # Reloading a checkpoint may update fixed radial buffers in place.
        if self.fixed.signature != _basis_signature(self.model, self.intervals, self.lower):
            self.fixed = _FixedBasis(self.model, self.intervals, self.lower, self.fixed.cache_bytes)
        if distances.dtype == torch.float32 and self.model.training_config.training_execution == "auto":
            coordinate, span = _local_coordinates(distances, self)
        else:
            coordinate, span = polynomial.coordinates(distances, self)
        with torch.no_grad():
            cells = torch.where(span >= 0, self.pair.long() * self.intervals + span.long(), -1)
            unique, inverse = cells.unique(sorted=True, return_inverse=True)
            occupied = unique[unique >= 0]
            offset = (unique[:1] < 0).long()
            index = torch.where(span >= 0, inverse - offset, -1).int()
            if not occupied.numel():
                # Keep one masked row for the density lookup when all edges
                # are outside the cutoff. No gradient uses this dummy cell.
                occupied = cells.new_zeros(1)
            pair_slot = occupied // self.intervals
            lower = pair_slot * (self.intervals + 1) + occupied % self.intervals
            knots, gather = torch.cat((lower, lower + 1)).unique(sorted=True, return_inverse=True)
            pair_codes = self.pairs.index_select(0, knots // (self.intervals + 1))
            left, right, basis, envelope = self.fixed.evaluate(pair_codes, knots % (self.intervals + 1))
        return _OccupiedView(self, coordinate, index, occupied, knots, gather, left, right, basis, envelope)


class _OccupiedView:
    def __init__(self, grid, coordinate, index, cells, knots, gather, left, right, basis, envelope):
        self.node_order = grid.node_order
        self.lower, self.cutoff, self.intervals, self.scale = grid.lower, grid.cutoff, grid.intervals, grid.scale
        self.ptr, self.order = grid.ptr, grid.order
        self.pair_count = grid.pair_count
        self.cell_count, self.knot_count = cells.numel(), knots.numel()
        self.cells, self.knots = cells, knots
        self.left, self.right = left, right
        self.basis, self.envelope, self.inverse = basis, envelope, grid.fixed.inverse
        self.coordinate, self.index = coordinate.float(), index
        self.lower_nodes, self.upper_nodes = gather.split(self.cell_count)
        self.fused = grid.fused
        if self.fused:
            rows = torch.arange(self.cell_count, device=knots.device)
            self.lower_cells = torch.full_like(knots, -1).index_copy_(0, self.lower_nodes, rows)
            self.upper_cells = torch.full_like(knots, -1).index_copy_(0, self.upper_nodes, rows)

    def product_coefficients(self, jet, *, constant=False, adjacent=None):
        from .hermite_jets import ProductCoefficients

        return ProductCoefficients.apply(*jet, *self.envelope, self.lower_nodes, self.upper_nodes,
                                         self.lower_cells, self.upper_cells, self.inverse, constant, adjacent)

    def coefficients(self, jet):
        values = []
        for component in jet:
            values.extend((component.index_select(0, self.lower_nodes),
                           component.index_select(0, self.upper_nodes)))
        data = torch.stack(values, dim=1)
        return (self.inverse @ data).float().contiguous()

    def lookup(self, distances):
        return self.coordinate, self.index
