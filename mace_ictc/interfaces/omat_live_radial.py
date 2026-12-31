# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Current-forward OMat radial/density compression with canonical pullbacks.

Only metadata and bounded, fixed radial basis jets may persist. Any trainable
Agnesi/Bessel module remains fully live. Learned coefficients are constructed
in FP64 on every forward, then consumed by the native FP32 polynomial message
and its force-loss mixed adjoint.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..models.periodic import joint_message, live_message, polynomial
from .mh1_training.radial_jets import Pointwise


def _promoted_state(module):
    # Casting preserves the live canonical parameter graph under the outer
    # functional_call. A detached copy here would silently freeze the basis.
    return {name: value.double() if value.is_floating_point() else value
            for name, value in (*module.named_parameters(), *module.named_buffers())}


def _linear(jet, weight, bias=None, *, schedule):
    weight = weight.double()
    if schedule == "stacked":
        result = F.linear(torch.cat(jet), weight).chunk(3)
    else:
        result = tuple(F.linear(value, weight) for value in jet)
    if bias is not None:
        result = (result[0] + bias.double(), *result[1:])
    return result


def _hidden(jet, layers, *, schedule):
    for layer in layers:
        if isinstance(layer, nn.Linear):
            jet = _linear(jet, layer.weight, layer.bias, schedule=schedule)
        elif isinstance(layer, nn.SiLU) or type(layer).__name__ == "_Normalize2MomSiLU":
            jet = Pointwise.apply(*jet, 0)
            scale = getattr(layer, "_scale", 1.)
            if scale != 1.:
                jet = tuple(value * scale for value in jet)
        else:
            raise ValueError(f"Unsupported OMat live radial layer: {type(layer).__name__}")
    return jet


def _activation(jet, function):
    """Propagate any original elementwise e3nn density activation unchanged."""
    value, slope, curve = jet
    output, first = torch.func.jvp(function, (value,), (slope,))

    def tangent(x):
        return torch.func.jvp(function, (x,), (slope,))[1]

    _, second = torch.func.jvp(tangent, (value,), (slope,))
    _, curvature = torch.func.jvp(function, (value,), (curve,))
    return output, first, second + curvature


def _density(jet, network, *, schedule):
    # OMat's original e3nn FullyConnectedNet owns these canonical weights.
    # Do not substitute the embedding-conditioned MH-1 density network.
    for layer in network:
        if not all(hasattr(layer, key) for key in ("h_in", "var_in", "var_out", "act", "weight")):
            raise ValueError("OMat live density requires an e3nn FullyConnectedNet")
        denominator = math.sqrt(layer.h_in * layer.var_in /
                                (1. if layer.act is not None else layer.var_out))
        jet = _linear(jet, layer.weight.double().T / denominator, schedule=schedule)
        if layer.act is not None:
            jet = _activation(jet, layer.act)
            jet = tuple(value * math.sqrt(layer.var_out) for value in jet)
    return Pointwise.apply(*jet, 1)  # tanh(original_density_fn(radial)^2)


def _learnable_radii(radial):
    transform = getattr(radial, "distance_transform", None)
    radii = getattr(transform, "covalent_radii", None)
    return radii is not None and (radii.requires_grad or
        "covalent_radii" in dict(transform.named_parameters()))


def _tensor_signature(value):
    return (value.data_ptr(), value._version, tuple(value.shape), tuple(value.stride()),
            value.device, value.dtype, value.requires_grad)


class _FixedBasisCache:
    """Bound retained FP64 jets, keys and LRU ages; never retain learned data."""

    def __init__(self, cache_bytes):
        self.cache_bytes = cache_bytes
        self.signature = None
        self.keys = self.ages = self.values = None
        self.refs = ()
        self.clock = self.invalidations = 0
        self.dense_metadata = 0
        self.last_stats = self.stats(0, 0, "not evaluated")

    def stats(self, hits, misses, reason=None):
        tensors = (self.keys, self.ages, self.values)
        return dict(hits=hits, misses=misses, rows=0 if self.values is None else self.values.size(0),
                    layout="dense" if self.dense_metadata else "lru",
                    retained_bytes=sum(x.nbytes for x in tensors if x is not None)+self.dense_metadata,
                    budget_bytes=self.cache_bytes, invalidations=self.invalidations,
                    bypass_reason=reason)

    def clear(self):
        if self.signature is not None:
            self.invalidations += 1
        self.signature = None
        self.keys = self.ages = self.values = None
        self.dense_metadata = 0
        self.refs = ()

    @torch.no_grad()
    def dense(self, indices, metadata, construct):
        """Index every fixed basis knot by exact mean ID and knot ordinal."""
        cold = self.values is None
        if cold:
            table = construct()
            if table.nbytes + metadata > self.cache_bytes:
                raise RuntimeError("Dense radial basis exceeded its admission estimate")
            self.values, self.dense_metadata = table, metadata
        count = indices.numel()
        self.last_stats = self.stats(0, count) if cold else self.stats(count, 0)
        return tuple(part.contiguous() for part in self.values.index_select(0, indices).unbind(dim=1))

    @torch.no_grad()
    def evaluate(self, keys, evaluate):
        self.clock += 1
        if self.keys is not None:
            positions = torch.searchsorted(self.keys, keys)
            bounded = positions.clamp_max(self.keys.numel()-1)
            hit = (positions < self.keys.numel()) & (self.keys[bounded] == keys)
            missing = (~hit).nonzero().flatten()
            self.ages.index_fill_(0, positions[hit], self.clock)
        else:
            positions = hit = None
            missing = torch.arange(keys.numel(), device=keys.device)
        misses = missing.numel()
        if not misses:
            result = self.values.index_select(0, positions)
        else:
            new = torch.stack(evaluate(missing), dim=1)
            if self.keys is None:
                result = new
            else:
                result = new.new_empty((keys.numel(), *new.shape[1:]))
                present = hit.nonzero().flatten()
                result.index_copy_(0, present, self.values.index_select(0, positions[present]))
                result.index_copy_(0, missing, new)
            # Include both int64 metadata arrays in the bound. Returned jets
            # and merge temporaries belong to this forward, not retained state.
            row_bytes = new[0].numel()*new.element_size() + 16
            capacity = self.cache_bytes // row_bytes
            if capacity:
                new_keys = keys.index_select(0, missing)
                if new_keys.numel() > capacity:
                    new_keys, new = new_keys[-capacity:], new[-capacity:]
                ages = torch.full_like(new_keys, self.clock)
                if self.keys is not None:
                    new_keys = torch.cat((self.keys, new_keys))
                    ages = torch.cat((self.ages, ages))
                    new = torch.cat((self.values, new))
                if new_keys.numel() > capacity:
                    keep = ages.topk(capacity, sorted=False).indices
                    new_keys, ages, new = new_keys[keep], ages[keep], new[keep]
                order = new_keys.argsort()
                self.keys, self.ages, self.values = new_keys[order], ages[order], new[order]
        self.last_stats = self.stats(keys.numel()-misses, misses,
                                     "cache disabled" if self.cache_bytes == 0 else None)
        return tuple(result[:, i].contiguous() for i in range(3))


def _compact_codes(codes, size):
    """Sorted unique and inverse for nonnegative codes in a small known range."""
    # Only compact dense domains. Keep sort for sparse or very large domains
    # and avoid concurrent duplicate writes in deterministic mode.
    if (not codes.is_cuda or codes.numel() < 32768 or size > min(65536, codes.numel() // 4)
            or torch.are_deterministic_algorithms_enabled()):
        return codes.unique(sorted=True, return_inverse=True)
    present = torch.zeros(size, device=codes.device, dtype=torch.bool)
    present.index_fill_(0, codes, True)
    ids = present.nonzero().flatten()
    ranks = present.cumsum(0) - 1
    return ids, ranks.index_select(0, codes)


class RadialGrid:
    """Pair metadata; interval occupancy is rebuilt for each set of radii."""

    def __init__(self, model, graph, species, config, *, native_radial=None,
                 basis_cache_bytes=None, previous=None, defer_pairs=False):
        self.lower = float(config.min_bond_A)
        self.cutoff = float(model.core.max_radius)
        self.intervals = config.intervals
        self.layout = config.radial_table_layout
        self.scale = self.intervals / (self.cutoff - self.lower)
        self.elements = model.atomic_numbers.numel()
        source, receiver = graph._source, graph._receiver
        codes = species[source] * self.elements + species[receiver]
        self.ordered_pairs, self._ordered_slots = (_compact_codes(codes, self.elements**2)
            if config.training_execution == "auto" else codes.unique(sorted=True, return_inverse=True))
        self.pairs, self.pair = self.ordered_pairs, self._ordered_slots
        self.share_pairs = config.radial_pair_sharing
        self.optimized = config.training_execution == "auto"
        self._native_radial = native_radial
        self._native_radii_learnable = native_radial is not None and _learnable_radii(native_radial)
        budget = config.radial_basis_cache_bytes if basis_cache_bytes is None else basis_cache_bytes
        if type(budget) is not int or budget < 0:
            raise ValueError("basis_cache_bytes must be a nonnegative integer")
        old_cache = getattr(previous, "fixed", None)
        self.fixed = old_cache if old_cache is not None and old_cache.cache_bytes == budget else _FixedBasisCache(budget)
        self._pair_signature = None
        self.pair_sharing, self.pair_sharing_reason = "ordered", "not requested"
        self.pair_layout_rebuilds = 0
        self.mean_classes = None
        self._mean_ids = self._mean_codes = None
        device = species.device
        geometry = (self.lower, self.cutoff, self.intervals, self.elements, device)
        old_geometry = getattr(previous, "_geometry", None)
        if geometry == old_geometry and all(value._version == 0 for value in
                                            (previous.attrs, previous.radii, previous.inverse)):
            self.attrs, self.radii, self.inverse = previous.attrs, previous.radii, previous.inverse
        else:
            self.attrs = torch.eye(self.elements, device=device, dtype=torch.float64)
            self.radii = torch.linspace(self.lower, self.cutoff, self.intervals + 1,
                                        device=device, dtype=torch.float64)
            equations = self.radii.new_tensor([
                [1, -1, 1, -1, 1, -1], [1, 1, 1, 1, 1, 1],
                [0, 1, -2, 3, -4, 5], [0, 1, 2, 3, 4, 5],
                [0, 0, 2, -6, 12, -20], [0, 0, 2, 6, 12, 20],
            ])
            self.inverse = torch.linalg.inv(equations)
        self._geometry = geometry
        self.last_counts = {}
        if not defer_pairs:
            self.refresh_pairs(model)

    def basis_cache_info(self):
        return dict(self.fixed.last_stats)

    def _basis_signature(self, model):
        radial = model.radial_embedding if self._native_radial is None else self._native_radial
        parameters, buffers = tuple(radial.named_parameters()), tuple(radial.named_buffers())
        if any(value.requires_grad for _, value in parameters):
            return None, (), "trainable radial parameters"
        if any(value.requires_grad for _, value in buffers):
            return None, (), "differentiable radial buffers"
        # Inspect the original registration on every call. Execution parameters
        # may be transient functional bindings; their live native versions are
        # the stable identity, while their actual dtype/device still matter.
        versions = tuple((name, id(value), _tensor_signature(value)) for name, value in (*parameters, *buffers))
        execution = (tuple((name, tuple(value.shape), value.device, value.dtype)
                           for name, value in model.radial_embedding.named_parameters()),
                     tuple((name, _tensor_signature(value)) for name, value in model.radial_embedding.named_buffers()))
        numbers = model.atomic_numbers
        signature = (id(radial), versions, execution, _tensor_signature(numbers),
                     self.lower, self.cutoff, self.intervals, self.scale,
                     _tensor_signature(self.attrs), _tensor_signature(self.radii))
        # Keep fixed storage alive so allocator address reuse cannot impersonate
        # unchanged atomic numbers or buffers. No learned activation is held.
        return signature, (radial, numbers, self.attrs, self.radii,
                           *(value for _, value in (*parameters, *buffers))), None

    @torch.no_grad()
    def refresh_pairs(self, model):
        """Share only fixed Agnesi means, in the actual FP64 fitting dtype.

        Parameter registration is checked even when a copied execution module
        currently has requires_grad=False. Distinct learnable radii with equal
        values have different canonical derivatives and must retain their pairs.
        """
        transform = getattr(model.radial_embedding, "distance_transform", None)
        name = getattr(transform, "original_name", type(transform).__name__)
        radii = getattr(transform, "covalent_radii", None)
        reason = None
        if not self.share_pairs:
            reason = "not requested"
        elif name != "AgnesiTransform" or radii is None:
            reason = "unsupported radial transform"
        elif self._native_radii_learnable or _learnable_radii(model.radial_embedding):
            reason = "learnable covalent radii"
        if reason is not None:
            self.pairs, self.pair = self.ordered_pairs, self._ordered_slots
            self._pair_signature = None
            self.pair_sharing, self.pair_sharing_reason = "ordered", reason
            self.mean_classes = None
            self._mean_ids = self._mean_codes = None
            return

        numbers = model.atomic_numbers.reshape(-1)
        # functional_call supplies a new atomic-number view on each forward;
        # use its storage/version rather than the transient view object's id.
        signature = (radii.data_ptr(), radii._version, radii.dtype, radii.device,
                     numbers.data_ptr(), numbers._version, numbers.dtype, numbers.device,
                     tuple(radii.shape), tuple(numbers.shape))
        if signature == self._pair_signature:
            return
        from ..models.periodic.pair_radial import symmetric_mean_layout

        # This pure layout helper retains indices only. Its FP64 addition is
        # identical to the effective r0 in _promoted_state()/Agnesi.forward.
        layout, representatives = symmetric_mean_layout(radii.index_select(0, numbers.long()).double())
        keys = layout.flatten().index_select(0, self.ordered_pairs)
        active, slots = keys.unique(sorted=True, return_inverse=True)
        codes = representatives[:, 0] * self.elements + representatives[:, 1]
        self.pairs = codes.index_select(0, active.long())
        self.pair = slots.index_select(0, self._ordered_slots)
        self._pair_signature = signature
        self.pair_sharing, self.pair_sharing_reason = "exact_mean", None
        self.mean_classes = representatives.size(0)
        self._mean_ids, self._mean_codes = active.long(), codes
        if self.dense_shape(model) is None:
            self._mean_ids = self._mean_codes = None
        self.pair_layout_rebuilds += 1

    def dense_shape(self, model):
        """Count both the jet payload and the full address/geometry metadata."""
        if not self.optimized or self._mean_codes is None or not self.fixed.cache_bytes:
            return None
        radial = model.radial_embedding
        bessel = getattr(radial, "bessel_fn", None)
        def typename(module):
            return getattr(module, "original_name", type(module).__name__)
        frequencies = getattr(bessel, "bessel_weights", None)
        if (typename(radial) != "RadialEmbeddingBlock" or typename(bessel) != "BesselBasis"
                or not isinstance(frequencies, torch.Tensor) or frequencies.ndim != 1
                or not getattr(radial, "apply_cutoff", True)):
            return None
        width = frequencies.numel()
        rows = self.mean_classes*(self.intervals+1)
        # Reserve a full active-mean index even for tiny initial batches. The
        # same complete fixed table can later serve a different active set.
        metadata = sum(t.nbytes for t in (self.attrs,self.radii,self.inverse,self._mean_codes))
        metadata += self.mean_classes*self._mean_ids.element_size()
        return (rows, width, metadata) if rows*width*24+metadata <= self.fixed.cache_bytes else None

    def for_distances(self, distances):
        # The input remains the native FP32 bond radius. Form the affine
        # interval coordinate in FP64 before casting the small local value:
        # rounding a large FP32 u and then subtracting its integer span loses
        # radius bits and perturbs force-loss parameter gradients.
        coordinate, span = polynomial.coordinates(distances.flatten().double(), self)
        with torch.no_grad():
            cells = torch.where(span >= 0, self.pair * self.intervals + span.long(), -1)
            if self.layout == "occupied":
                if self.optimized:
                    # Reserve zero for bonds outside the cutoff.
                    unique, inverse = _compact_codes(cells + 1, self.pairs.numel() * self.intervals + 1)
                    unique = unique - 1
                else:
                    unique, inverse = cells.unique(sorted=True, return_inverse=True)
                occupied = unique[unique >= 0]
                offset = (unique[:1] < 0).long()
                index = torch.where(span >= 0, inverse - offset, -1).int()
                if not occupied.numel():
                    occupied = cells.new_zeros(1)  # masked dummy row
            else:
                occupied = torch.arange(self.pairs.numel() * self.intervals, device=cells.device)
                index = cells.int()
            lower = occupied // self.intervals * (self.intervals + 1) + occupied % self.intervals
            knots, gather = torch.cat((lower, lower + 1)).unique(sorted=True, return_inverse=True)
            pair = self.pairs.index_select(0, knots // (self.intervals + 1))
            edges = torch.stack((pair // self.elements, pair % self.elements))
            radii = self.radii.index_select(0, knots % (self.intervals + 1))
        self.last_counts = dict(cells=occupied.numel(), knots=knots.numel(), pairs=self.pairs.numel(),
            ordered_pairs=self.ordered_pairs.numel(), pair_sharing=self.pair_sharing,
            pair_sharing_reason=self.pair_sharing_reason, mean_classes=self.mean_classes,
            pair_layout_rebuilds=self.pair_layout_rebuilds)
        return _View(self, coordinate.float(), index, edges, radii, gather, occupied.numel(),
                     pair*(self.intervals+1) + knots % (self.intervals+1), knots)


class _View:
    def __init__(self, grid, coordinate, index, edges, radii, gather, cells, basis_keys, knots):
        self.grid, self.coordinate, self.index = grid, coordinate, index
        self.edges, self.radii = edges, radii
        self.basis_keys = basis_keys
        self.knots = knots
        self.lower, self.upper = gather.split(cells)

    def coefficients(self, jet):
        data = torch.stack(tuple(part.index_select(0, side)
                                 for part in jet for side in (self.lower, self.upper)), dim=1)
        # Keep the complete coefficient construction, including the live final
        # projection, in the jet dtype. An early FP32 cast makes the force-loss
        # pullback cancel large polynomial cotangents in FP32.
        return (self.grid.inverse @ data).contiguous()

    def basis(self, model):
        signature, refs, reason = self.grid._basis_signature(model)
        fixed = self.grid.fixed
        token = getattr(self.grid, "token", None)
        if token is not None and token[1] != torch.cuda.current_stream(self.radii.device).cuda_stream:
            # Never consume or replace a different stream's mutable basis cache.
            self.grid.last_counts["basis_cache"] = fixed.stats(0, self.radii.numel(), "different CUDA stream")
            return self._basis(model, self.edges, self.radii)
        if reason is not None:
            fixed.clear()
            fixed.last_stats = fixed.stats(0, self.radii.numel(), reason)
            result = self._basis(model, self.edges, self.radii)
        else:
            dense = self.grid.dense_shape(model)
            signature = signature, dense
            if signature != fixed.signature:
                fixed.clear()
                fixed.signature, fixed.refs = signature, refs
            if dense is not None:
                span = self.grid.intervals + 1
                ids = self.grid._mean_ids.index_select(0, self.knots // span)
                keys = ids*span + self.knots % span
                result = fixed.dense(keys, dense[2], lambda: self._complete(model, *dense[:2]))
            else:
                result = fixed.evaluate(self.basis_keys, lambda missing: self._basis(model,
                    self.edges.index_select(1, missing), self.radii.index_select(0, missing)))
        self.grid.last_counts["basis_cache"] = self.grid.basis_cache_info()
        return result

    def _complete(self, model, rows, width):
        grid = self.grid
        span = grid.intervals+1
        table = grid.radii.new_empty(rows,3,width)
        # Keep the promoted basis and JVP working set bounded independently
        # of the number of mean classes, elements, and interpolation knots.
        page = max(1,(64 << 20)//(8*max(grid.elements, 3*width)))
        for begin in range(0,rows,page):
            end = min(rows, begin+page)
            row = torch.arange(begin,end,device=grid.radii.device)
            code = grid._mean_codes.index_select(0,row//span)
            edges = torch.stack((code//grid.elements, code%grid.elements))
            jets = self._basis(model, edges, grid.radii.index_select(0,row%span))
            torch.stack(jets, dim=1, out=table[begin:end])
        return table

    def _basis(self, model, edges, radii):
        state = _promoted_state(model.radial_embedding)

        def evaluate(radius):
            value, cutoff = torch.func.functional_call(model.radial_embedding, state,
                (radius[:, None], self.grid.attrs, edges, model.atomic_numbers), strict=True)
            if cutoff is not None:
                raise ValueError("OMat live radial compression requires the original input cutoff")
            return value

        def slope(radius):
            return torch.func.jvp(evaluate, (radius,), (torch.ones_like(radius),))[1]

        value, first = torch.func.jvp(evaluate, (radii,), (torch.ones_like(radii),))
        _, second = torch.func.jvp(slope, (radii,), (torch.ones_like(radii),))
        half_width = .5 / self.grid.scale
        return value, first * half_width, second * half_width**2


def tables(model, grid, distances, *, linear_schedule, projection_schedule="full",
           projection_chunk_bytes=256 << 20, message_schedule="projected", accelerated=False):
    """Build live gate and density coefficients, retaining their parameter graph."""
    from ..models.streamed_gate_message import _folded_weights

    grid.refresh_pairs(model)
    view = grid.for_distances(distances)
    basis = view.basis(model)
    gates, densities, units = [], [], []
    for layer, density in zip(model.core.interactions, model.density_functions, strict=True):
        hidden = _hidden(basis, layer.fc[:-1], schedule=linear_schedule)
        unit, weight, bias = _folded_weights(layer.tp, layer.fc[-1], layer.fc[-1].weight)
        if bias.numel():
            raise ValueError("OMat live radial compression requires unbiased radial projections")
        if message_schedule == "hidden":
            from .omat_radial_coefficients import hermite_coefficients

            # Keep the narrow polynomial in FP64. The paired message applies
            # the original FP32 final weight after per-edge hidden evaluation.
            gates.append((hermite_coefficients(hidden, view.lower, view.upper, grid.inverse), weight))
        elif message_schedule != "projected":
            raise ValueError("message_schedule must be projected or hidden")
        elif projection_schedule == "bounded":
            from .omat_radial_coefficients import hermite_project

            gates.append(hermite_project(hidden, weight, view.lower, view.upper, grid.inverse,
                                        chunk_bytes=projection_chunk_bytes, accelerated=accelerated))
        elif projection_schedule == "full":
            coefficients = view.coefficients(hidden)
            gates.append(F.linear(coefficients, weight.to(coefficients)).float().contiguous())
        else:
            raise ValueError("projection_schedule must be bounded or full")
        units.append(unit)
        densities.append(view.coefficients(_density(basis, density, schedule=linear_schedule)).float())
    density_table = torch.cat(densities, dim=-1)
    return view.coordinate, view.index, tuple(gates), tuple(units), density_values(
        density_table, view.coordinate, view.index)


def density_values(table, coordinate, index):
    """Small density bank with ordinary autograd through its mixed derivative."""
    # One unbind lets autograd stack all coefficient gradients together
    # instead of materializing a full zero-padded bank per degree.
    coefficients = table.index_select(0, index.long().clamp_min(0)).unbind(1)
    value = coefficients[-1]
    x = coordinate[:, None]
    for coefficient in reversed(coefficients[:-1]):
        value = value * x + coefficient
    return torch.where(index[:, None] >= 0, value, 0.)


def prepare_message(spec, *, joint_mixed, adjoint_tile, accelerated=False):
    """Use the shared HPX polynomial half-bond first/mixed adjoints."""
    result = dict(spec, live_gate_degree=5, live_gate_degree_layout=True, live_gate_shards=1,
                  accelerated_training=accelerated, omat_training=accelerated)
    result["live_gate_extensions"] = live_message.prepare(result, 1, adjoint_tile)
    if joint_mixed:
        result["joint_extension"] = joint_message.prepare(result)
    if accelerated and adjoint_tile == 64:
        from .omat_primary import prepare
        result["omat_primary"] = prepare(result)
    result["live_message_function"] = joint_message.Message if joint_mixed else live_message.Message
    return result
