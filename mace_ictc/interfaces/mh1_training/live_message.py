"""Live directional radial tables and message adjoints for MH-1."""

from __future__ import annotations

import copy

import torch
from torch import nn
from torch.nn import functional as F
import triton

from mace_ictc.interfaces.foundation_hp import _blocks
from mace_ictc.interfaces.mh1_inference.node_projection import _rotate
from mace_ictc.models.bond_projection import projection_plan
from mace_ictc.models.foundation_linear import linear_plan
from mace_ictc.models.fused_message import _plan
from mace_ictc.models.generated_csr_forward import topology
from mace_ictc.models.indexing import wide_offsets
from mace_ictc.models.periodic import joint_message, live_message, polynomial

from .packed_gate import TrainingGate
from .radial_jets import LayerNorm, NormalizedSiLU, Pointwise, split_linear_jets


def _linear(jet, module):
    value, slope, curve = F.linear(torch.cat(jet), module.weight.double()).chunk(3)
    if module.bias is not None:
        value = value + module.bias.double()
    return value, slope, curve


def _network(jet, layers, *, fused=False, linear_schedule="stacked", single_warp=False):
    position = 0
    while position < len(layers):
        layer = layers[position]
        if isinstance(layer, nn.Linear):
            jet = (_linear(jet, layer) if linear_schedule == "stacked" else
                   split_linear_jets(jet, layer))
        elif isinstance(layer, nn.LayerNorm) and layer.elementwise_affine:
            bias = layer.bias.double() if layer.bias is not None else None
            if fused and position+1 < len(layers) and isinstance(layers[position+1], nn.SiLU):
                jet = NormalizedSiLU.apply(*jet, layer.weight.double(), bias, layer.eps, single_warp)
                position += 1
            else:
                jet = LayerNorm.apply(*jet, layer.weight.double(), bias, layer.eps)
        elif isinstance(layer, nn.SiLU):
            jet = Pointwise.apply(*jet, 0)
        else:
            raise ValueError(f"Unsupported live radial module {type(layer).__name__}")
        position += 1
    return jet


def _product(left, right):
    h, dh, ddh = left
    c, dc, ddc = right
    return h*c, dh*c+h*dc, ddh*c+2*dh*dc+h*ddc


class RadialGrid:
    def __init__(self, model, species, src, dst, intervals, lower, previous=None):
        native = model.native
        self.lower, self.cutoff, self.intervals = lower, float(native.r_max), intervals
        self.scale = intervals / (self.cutoff - self.lower)
        self.ptr, self.order = topology(dst, species.numel())
        elements = len(native.atomic_numbers)
        pairs, pair = (species[src] * elements + species[dst]).unique(
            sorted=True, return_inverse=True)
        self.pair = pair.int()
        self.pairs = pairs
        self.pair_count = pairs.numel()
        if previous is not None and torch.equal(pairs, previous.pairs):
            self.left, self.right = previous.left, previous.right
            self.basis, self.envelope, self.inverse = previous.basis, previous.envelope, previous.inverse
            return
        self.left = (pairs // elements).repeat_interleave(intervals + 1)
        self.right = (pairs % elements).repeat_interleave(intervals + 1)
        device = species.device
        with torch.no_grad():
            radial = copy.deepcopy(native.radial_embedding).double()
            attrs = torch.eye(elements, device=device, dtype=torch.float64)
            index = torch.stack((self.left, self.right))
            knots = torch.linspace(lower, self.cutoff, intervals+1, dtype=torch.float64, device=device)
            radii = knots.repeat(self.pair_count)

            def evaluate(r):
                basis, cutoff = radial(r[:, None], attrs, index, native.atomic_numbers)
                if cutoff is None:
                    cutoff = torch.ones_like(r[:, None])
                return torch.cat((basis, cutoff), -1)

            def slope(r):
                return torch.func.jvp(evaluate, (r,), (torch.ones_like(r),))[1]

            value, dvalue = torch.func.jvp(evaluate, (radii,), (torch.ones_like(radii),))
            _, ddvalue = torch.func.jvp(slope, (radii,), (torch.ones_like(radii),))
            half_width = 0.5 / self.scale
            jets = (value, dvalue*half_width, ddvalue*half_width**2)
            self.basis = tuple(x[:, :-1].contiguous() for x in jets)
            self.envelope = tuple(x[:, -1:].contiguous() for x in jets)
            # Coefficients in the local [-1, 1] interval coordinate.
            equations = radii.new_tensor([
                [1, -1, 1, -1, 1, -1], [1, 1, 1, 1, 1, 1],
                [0, 1, -2, 3, -4, 5], [0, 1, 2, 3, 4, 5],
                [0, 0, 2, -6, 12, -20], [0, 0, 2, 6, 12, 20],
            ])
            self.inverse = torch.linalg.inv(equations)

    def coefficients(self, jet):
        value, slope, curve = [x.reshape(self.pair_count, self.intervals + 1, -1) for x in jet]
        data = torch.stack((value[:, :-1], value[:, 1:], slope[:, :-1], slope[:, 1:],
                            curve[:, :-1], curve[:, 1:]), dim=2)
        return (self.inverse @ data).flatten(0, 1).float().contiguous()

    def lookup(self, distances):
        coordinate, span = polynomial.coordinates(distances, self)
        index = torch.where(span >= 0, self.pair * self.intervals + span, span)
        return coordinate.float(), index

    def for_distances(self, distances):
        return self


def _density(table, x, index):
    active = index >= 0
    coefficients = table.index_select(0, index.clamp_min(0)).squeeze(-1)
    value = coefficients[:, -1]
    for k in range(coefficients.shape[1] - 2, -1, -1):
        value = value*x + coefficients[:, k]
    return torch.where(active, value, 0.0)[:, None]


class _Rotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, q, channels, to_components):
        inputs = values.contiguous()
        result = torch.empty_like(inputs)
        nodes, magnetic = len(inputs), len(q)
        _rotate[(triton.cdiv(nodes * channels, 128),)](
            inputs, q, result, nodes, channels*magnetic, 0, channels, magnetic, to_components, 128,
            WIDE=wide_offsets(inputs,result))
        ctx.save_for_backward(q)
        ctx.channels, ctx.to_components = channels, to_components
        return result

    @staticmethod
    def backward(ctx, gradient):
        q, = ctx.saved_tensors
        return _Rotate.apply(gradient, q, ctx.channels, not ctx.to_components), None, None, None


def _conditioned_first(grid, source, target, linear):
    radial_width = grid.basis[0].size(1)
    end_source = radial_width + source.size(1)
    weight = linear.weight.double()
    value, slope, curve = F.linear(torch.cat(grid.basis), weight[:, :radial_width]).chunk(3)
    left = F.linear(source, weight[:, radial_width:end_source]).index_select(0, grid.left)
    right = F.linear(target, weight[:, end_source:]).index_select(0, grid.right)
    value = value + left + right
    if linear.bias is not None:
        value = value + linear.bias.double()
    return value, slope, curve


class _LiveHomogeneous(torch.autograd.Function):
    """Keep the fixed cutoff column and omit only its unused input VJP.

    For A = [hidden, cutoff] and Y = A W^T, the hidden cotangent is
    G W[:, :-1], while weight gradients use G^T A, including the complete
    cutoff column. These products themselves stay differentiable, so an
    incoming weight tangent H contributes H A^T to dG^T and G H to dA.
    """
    @staticmethod
    def forward(ctx, hidden, cutoff, matrix):
        ctx.save_for_backward(hidden, cutoff, matrix)
        return F.linear(torch.cat((hidden, cutoff), dim=-1), matrix)

    @staticmethod
    def backward(ctx, gradient):
        hidden, cutoff, matrix = ctx.saved_tensors
        rows = gradient.flatten(0, 1)
        dh = dw = None
        if ctx.needs_input_grad[0]:
            if torch.is_grad_enabled():
                # Preserve the exact projection shape in higher derivatives.
                dh = (rows @ matrix)[:, :-1].reshape_as(hidden)
            else:
                dh = (rows @ matrix[:, :-1].contiguous()).reshape_as(hidden)
        if ctx.needs_input_grad[2]:
            dw = rows.T @ torch.cat((hidden, cutoff), dim=-1).flatten(0, 1)
        return dh, None, dw


def _make_tables(layer, grid, *, adjacent=None):
    native = layer.original
    source = native.source_embedding(layer.species_identity).double()
    target = native.target_embedding(layer.species_identity).double()
    net, density_net = native.conv_tp_weights.net, native.density_fn.net
    fused = getattr(grid, "fused", False)
    linear_schedule = getattr(layer.config, "radial_linear_schedule", "stacked")
    single_warp = getattr(layer.config, "training_execution", "legacy") == "auto"
    hidden = _network(_conditioned_first(grid, source, target, net[0]), net[1:-1], fused=fused,
                      linear_schedule=linear_schedule, single_warp=single_warp)
    # The last homogeneous coordinate carries the final radial linear's bias.
    if fused:
        coefficients = grid.product_coefficients(hidden, constant=True, adjacent=adjacent)
    else:
        value, slope, curve = hidden
        hidden = (torch.cat((value, torch.ones_like(value[:, :1])), 1),
                  torch.cat((slope, torch.zeros_like(slope[:, :1])), 1),
                  torch.cat((curve, torch.zeros_like(curve[:, :1])), 1))
        coefficients = grid.coefficients(_product(hidden, grid.envelope))
    weight = layer.projection[-1].weight
    if (fused and single_warp and coefficients.size(-1) == 65 and coefficients.dtype == torch.float32
            and coefficients.is_cuda and coefficients.numel() > 1 << 22
            and all(not v.requires_grad for v in grid.envelope)):
        gates = _LiveHomogeneous.apply(coefficients[..., :-1], coefficients[..., -1:].detach(), weight)
    else:
        gates = F.linear(coefficients, weight).contiguous()
    density = _network(_conditioned_first(grid, source, target, density_net[0]), density_net[1:], fused=fused,
                       linear_schedule=linear_schedule, single_warp=single_warp)
    density = Pointwise.apply(*density, 1)
    return gates, (grid.product_coefficients(density) if fused else grid.coefficients(_product(density, grid.envelope)))


class _LiveProjection:
    """Build each channel map from the current canonical linear parameters."""
    def __init__(self, layer):
        self.linear = layer.original.linear_1
        channels = layer.channels
        device = self.linear.weight.device
        inputs, outputs = linear_plan(self.linear)
        indices = {}
        for path in layer.native_paths:
            degree = path[2]
            offset = layer.tp.path_offset[layer.tp.paths.index(path)] * channels
            indices.setdefault(degree, []).extend(range(offset, offset+channels))
        seen = dict.fromkeys(indices, 0)
        input_rows = []
        for cin, magnetic, _ in inputs:
            degree = (magnetic - 1) // 2
            offset = seen[degree]
            input_rows.append(indices[degree][offset:offset+cin])
            seen[degree] += cin
        if any(seen[degree] != len(order) for degree, order in indices.items()):
            raise ValueError("The canonical linear does not cover all native tensor-product paths")
        self.blocks = []
        for cout, magnetic, instructions in outputs:
            channels_in = []
            paths = []
            for i_in, _, weight_slice, shape, scale in instructions:
                channels_in.extend(input_rows[i_in])
                paths.append((weight_slice, shape, scale))
            degree = (magnetic - 1) // 2
            if len(channels_in) != len(set(channels_in)):
                raise ValueError("The native linear has repeated instructions for one path")
            self.blocks.append((degree, cout, len(indices[degree]),
                                torch.tensor(channels_in, device=device, dtype=torch.long), tuple(paths),
                                getattr(layer, f"q_{degree}")))

    def weights(self):
        values = []
        for _, cout, cin, order, paths, _ in self.blocks:
            matrix = self.linear.weight.new_zeros((cin, cout))
            if paths:
                live = torch.cat([self.linear.weight[sl].view(shape) * scale for sl, shape, scale in paths])
                matrix.index_copy_(0, order, live)
            values.append(matrix)
        return values

    def degree_blocks(self, packed):
        nodes = len(packed)
        widths = tuple((2*d+1)*cin*nodes for d, _, cin, _, _, _ in self.blocks)
        return tuple(source.view(-1, row[2]) @ w for source, row, w in
                     zip(packed.view(-1).split(widths), self.blocks, self.weights(), strict=True))

    def __call__(self, packed, offsets):
        nodes = len(packed)
        outputs = []
        for (degree, cout, cin, _, _, q), weight in zip(self.blocks, self.weights(), strict=True):
            magnetic = 2 * degree + 1
            start = nodes * offsets[degree]
            source = packed.view(-1).narrow(0, start, nodes * magnetic * cin)
            components = source.view(nodes * magnetic, cin) @ weight
            outputs.append(_Rotate.apply(components.view(nodes, magnetic * cout), q, cout, False))
        return torch.cat(outputs, dim=1)


class LiveMessages:
    def __init__(self, convolution, layer, *, tabulate):
        self.convolution = convolution
        self.degree = None
        sample = convolution.tp.weight
        self.activation = TrainingGate(layer.equivariant_nonlin, layer.linear_2.weight)
        if tabulate:
            tp = convolution.tp
            plan = dict(_plan(tp, sorted(convolution.input_degrees), sample.device, True),
                        inference_degree_layout=True, generated_layout="fused_pack", csr_accumulator_limit=24)
            projection = projection_plan(tp, tp._get_bond_projectors(sample.device, sample.dtype),
                                         sample.device, sample.dtype)
            self.spec = dict(plan=plan, projection=projection, live_gate_degree=5,
                             live_gate_degree_layout=True, live_gate_shards=1, directed_edges=True)
            self.projection = _LiveProjection(convolution)
            if sample.dtype == torch.float32 and sample.is_cuda:
                from .degree_gate import degree_plan
                self.degree = degree_plan(layer, self.projection, plan["ooffset"])
            self._extensions = {}
            self._configure_extensions()

    def _configure_extensions(self, *, adjacent=False):
        plan = self.spec["plan"]
        enabled = (self.degree is not None and self.convolution.config.training_execution == "auto"
                   and plan["c"] == 128 and (plan["xdim"], plan["odim"], plan["p"]) in
                   ((128, 2048, 4), (512, 5120, 10)))
        key = (enabled, adjacent)
        if key not in self._extensions:
            spec = dict(self.spec, mh1_training=enabled, adjacent=adjacent)
            spec["live_gate_extensions"] = live_message.prepare(spec, 1, 32)
            spec["joint_extension"] = joint_message.prepare(spec)
            self._extensions[key] = spec
        # A previous autograd context owns its spec. Never overwrite it on
        # auto/legacy switches or update its coefficient permutation.
        self.spec = self._extensions[key]
        return self.spec

    def use_degrees(self, projected):
        # Configuration may have changed since prepare_training_graph or
        # with_graph. The plan has no live weights or cached activations.
        config = self.convolution.config
        return (self.degree is not None and config.training_execution == "auto"
                and config.density_normalization == "fused"
                and config.training_message_linear_layout == "native"
                and projected.is_cuda and projected.dtype == torch.float32
                and not torch.is_autocast_enabled("cuda"))

    def __call__(self, projected, harmonics, radial, cutoff, species, src, dst, owned, *, grid, degree=False):
        layer = self.convolution
        if cutoff is not None:
            return layer(projected, harmonics, radial, cutoff, species, src, dst, owned)
        plan = self.spec["plan"]
        adjacent = None
        if (degree and layer.config.training_execution == "auto" and getattr(grid, "node_order", None) is not None
                and grid.fused and plan["c"] == 128 and (plan["xdim"], plan["odim"], plan["p"]) in
                ((128, 2048, 4), (512, 5120, 10))):
            from .hermite_jets import adjacent_layout
            adjacent = adjacent_layout(grid, plan["c"] * plan["p"])
        gates, density_table = _make_tables(layer, grid, adjacent=adjacent)
        coordinate, index = grid.lookup(radial.view(-1))
        density_edge = _density(density_table, coordinate, index)
        if adjacent is not None:
            coordinate, index = adjacent.coordinate, adjacent.index
        inputs = _blocks(projected, layer.input_degrees)
        features = torch.cat([
            _Rotate.apply(inputs[degree].flatten(1), getattr(layer, f"q_{degree}"), layer.channels, True)
            for degree in sorted(inputs)
        ], dim=1)
        angular = torch.cat(harmonics, dim=1).contiguous()
        # Keep exact CSR ordering for both forward and tangent.  In the
        # independent edge VJPs, group accesses to costly polynomial tables.
        spec = self._configure_extensions(adjacent=adjacent is not None)
        if layer.config.training_execution == "auto" and gates.nbytes > 48 << 20:
            rows = gates.size(0) * (4 if adjacent is not None else 1)
            keys = species.index_select(0, dst) * (rows + 1) + index
            spec = dict(spec, parameter_order=keys.argsort())
        paths = joint_message.Message.apply(features, angular, coordinate, index, gates, layer.tp.weight,
                                            src, dst, grid.ptr, grid.order, spec)
        message = (self.projection.degree_blocks(paths) if degree
                   else self.projection(paths, self.spec["plan"]["ooffset"]))
        density = density_edge.new_zeros((owned, 1)).index_add(0, dst, density_edge)
        return message, density
