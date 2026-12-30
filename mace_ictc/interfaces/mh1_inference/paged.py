"""Frozen MH-1, with gate and force buffers bounded by one directed-edge page."""

from __future__ import annotations

import copy

import torch
from torch.nn import functional as F
import triton
import triton.language as tl

from mace_ictc._defaults import DEFAULT_RADIAL_LOWER_A
from mace_ictc.hp import direction_harmonics
from mace_ictc.interfaces.foundation_hp import _blocks
from mace_ictc.models.bond_projection import projection_plan
from mace_ictc.models.fused_message import _channel_node, _normal_feature_gradient, _plan
from mace_ictc.models.generated_cartesian_message import generated_adjoint
from mace_ictc.models.generated_csr_forward import forward as csr_forward, topology
from mace_ictc.models.indexing import wide_offsets
from ..ghost_features import node_buffer, project_owned, owned_pointer
from ..layer_prefix import layer_atoms, atomic_terms, scale_adjoint
from ..frozen_policy import plan_call


@triton.jit
def _lookup(R, P, T, OUT, DERIV, length, lower, scale, upper,
            intervals: tl.constexpr, width: tl.constexpr, cols: tl.constexpr,
            backward: tl.constexpr, rows: tl.constexpr, WIDE: tl.constexpr=False):
    block = tl.program_id(0)
    if WIDE:
        block = block.to(tl.int64)
        length = tl.cast(length, tl.int64)
    edge = block * rows + tl.arange(0, rows)
    channel = tl.program_id(1) * cols + tl.arange(0, cols)
    radius = tl.load(R + edge, edge < length, other=0.)
    coordinate = (radius - lower) * scale
    interval = tl.maximum(tl.minimum(tl.floor(coordinate).to(tl.int32), intervals - 1), 0)
    t = (coordinate - interval).to(tl.float32)
    pair = tl.load(P + edge, edge < length, other=0)
    if WIDE:
        pair = pair.to(tl.int64)
    address = ((pair * intervals + interval) * (6 * width))[:, None] + channel[None, :]
    valid = (edge[:, None] < length) & (channel[None, :] < width)
    a = tl.load(T + address, valid, 0)
    b = tl.load(T + address + width, valid, 0)
    c = tl.load(T + address + 2 * width, valid, 0)
    d = tl.load(T + address + 3 * width, valid, 0)
    e = tl.load(T + address + 4 * width, valid, 0)
    f = tl.load(T + address + 5 * width, valid, 0)
    x = t[:, None]
    offset = tl.where(channel[None, :] < width-1,
        edge[:, None]*(width-1) + channel[None, :], length*(width-1) + edge[:, None])
    tl.store(OUT + offset, tl.where(radius[:, None] < upper, ((((f*x + e)*x + d)*x + c)*x + b)*x + a, 0.), valid)
    if backward:
        tl.store(DERIV + offset, tl.where(radius[:, None] < upper, ((((5.*f*x + 4.*e)*x + 3.*d)*x + 2.*c)*x + b)*scale, 0.), valid)


@triton.jit
def _radial_adjoint(DH, HPRIME, DENSITY, DPRIME, OUT, edges, width: tl.constexpr, cols: tl.constexpr, rows: tl.constexpr,
                     WIDE: tl.constexpr=False):
    block = tl.program_id(0)
    if WIDE:
        block = block.to(tl.int64)
    row = block * rows + tl.arange(0, rows)
    col = tl.arange(0, cols)
    index = row[:, None] * width + col[None, :]
    active = (row[:, None] < edges) & (col[None, :] < width)
    h = tl.load(DH + index, active, other=0.)
    derivative = tl.load(HPRIME + index, active, other=0.)
    density = tl.load(DENSITY + row, row < edges, other=0.)
    density_derivative = tl.load(DPRIME + row, row < edges, other=0.)
    summed = tl.sum(h * derivative, axis=1) + density * density_derivative
    tl.store(OUT + row, summed, row < edges)


class _SiLU(torch.nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class _LayerNorm(torch.nn.Module):
    def __init__(self, source):
        super().__init__()
        self.eps = source.eps
        self.register_buffer("weight", source.weight)
        self.register_buffer("bias", source.bias)

    def forward(self, x):
        centered = x - x.mean(dim=-1, keepdim=True)
        inv = torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + self.eps)
        return centered * inv * self.weight + self.bias


def _table_modules(module):
    if isinstance(module, torch.nn.SiLU):
        return _SiLU()
    if isinstance(module, torch.nn.LayerNorm):
        assert len(module.normalized_shape) == 1 and module.weight is not None
        return _LayerNorm(module)
    for name, child in list(module.named_children()):
        setattr(module, name, _table_modules(child))
    return module


class _PairRadial:
    def __init__(self, model, convolution, pairs, *, intervals, lower, full, host=False):
        self.intervals = intervals
        self.lower = lower
        self.r_max = float(model.native.r_max)
        self.scale = intervals / (self.r_max - lower)
        self.width = (convolution.projection[-1].out_features if full else convolution.hidden_width + 1) + 1
        if pairs.numel() == 0:
            self.coefficients = convolution.projection[-1].weight.new_empty((0, intervals, 6, self.width))
            return
        weight = convolution.projection[-1].weight.detach().double()
        device = pairs.device
        embed = copy.deepcopy(model.native.radial_embedding).double()
        hidden = _table_modules(copy.deepcopy(convolution.radial_hidden).double())
        density = _table_modules(copy.deepcopy(convolution.density_fn).double())
        source = convolution.source_table.double()
        target = convolution.target_table.double()
        uniform = torch.linspace(lower, self.r_max, intervals + 1, device=device, dtype=torch.float64)
        numbers = model.native.atomic_numbers
        attrs = torch.eye(len(numbers), device=device, dtype=torch.float64)
        # Build directly into the final bank. In particular a host-backed
        # bank never has a full-sized allocation on the device.
        self.coefficients = torch.empty(
            (pairs.numel(), intervals, 6, self.width), dtype=torch.float32,
            device="cpu" if host else device)
        dr = 1 / self.scale
        for begin in range(0, pairs.numel(), 4):
            keys = pairs[begin:begin + 4]
            s, t = (keys // len(numbers)).repeat_interleave(intervals + 1), (keys % len(numbers)).repeat_interleave(intervals + 1)
            ids = torch.stack((s, t))
            left, right = source[s], target[t]

            def evaluate(radius):
                radial, cutoff = embed(radius[:, None], attrs, ids, numbers)
                if cutoff is None:
                    cutoff = torch.ones_like(radius[:, None])
                features = torch.cat((radial, left, right), 1)
                h = hidden(features)
                rho = torch.tanh(density(features).square())
                hidden_values = torch.cat((h, torch.ones_like(cutoff)), 1) * cutoff
                values = F.linear(hidden_values, weight) if full else hidden_values
                return torch.cat((values, rho * cutoff), 1)

            radius = uniform.repeat(keys.numel())
            def deriv(r):
                return torch.func.jvp(evaluate, (r,), (torch.ones_like(r),))[1]

            value, derivative = torch.func.jvp(evaluate, (radius,), (torch.ones_like(radius),))
            _, second = torch.func.jvp(deriv, (radius,), (torch.ones_like(radius),))
            value = value.reshape(-1, intervals + 1, self.width)
            derivative = derivative.reshape_as(value) * dr
            curvature = second.reshape_as(value) * (dr * dr)
            a, b, c = value[:, :-1], derivative[:, :-1], curvature[:, :-1] * 0.5
            delta = value[:, 1:] - a - b - c
            slope = derivative[:, 1:] - b - 2*c
            bend = curvature[:, 1:] - 2*c
            d = 10*delta - 4*slope + 0.5*bend
            e = -15*delta + 7*slope - bend
            f = 6*delta - 3*slope + 0.5*bend
            self.coefficients[begin:begin + len(keys)].copy_(
                torch.stack((a, b, c, d, e, f), dim=2).float())

    def evaluate(self, radius, key, *, backward=False):
        edges = radius.numel()
        width = self.width - 1
        output = self.coefficients.new_empty(edges * self.width)
        derivative = torch.empty_like(output) if backward else output
        if edges:
            tile = min(128, triton.next_power_of_2(self.width))
            _lookup[(triton.cdiv(edges, 16), triton.cdiv(self.width, tile))](
                radius, key, self.coefficients, output, derivative, edges, self.lower, self.scale, self.r_max,
                self.intervals, self.width, tile, backward, 16,
                WIDE=wide_offsets(self.coefficients, output), num_warps=4)
        boundary = edges * width
        return (output[:boundary].view(edges, width), output[boundary:].view(edges, 1)), (
            derivative[:boundary].view(edges, width), derivative[boundary:].view(edges, 1))


def _pair_ids(species, src, dst, elements):
    # Keys use the checkpoint's type IDs in directed order, including halo
    # senders. Rebuild the inverse on every bind even if the key set repeats.
    keys = species[src] * elements + species[dst]
    pairs, inverse = torch.unique(keys, sorted=True, return_inverse=True)
    return pairs, inverse.int()


class _Graph:
    def __init__(self, graph, half, species, elements, chunk):
        self.src, self.dst = graph["edge_index"]
        self.half = half
        self.species = species
        self.half_shifts = graph["shifts"][half.representatives].double()
        self.page = chunk
        self.owned_nodes = graph.get("owned_nodes", species.numel())
        self.layer_atoms = layer_atoms(graph, species.numel())
        pair_data = graph.get("_mh1_pairs")
        self.pairs, self.pair_index = (pair_data if pair_data is not None else
                                      _pair_ids(species, self.src, self.dst, elements))
        self.csr = topology(self.dst, species.numel(), with_order_hint=True)
        self.csr = (owned_pointer(self.csr[0], self.owned_nodes), self.csr[1], self.dst.new_ones(1))
        self.odd_components = torch.tensor([False] + [True]*3 + [False]*5 + [True]*7,
                                           device=species.device)

    def slices(self):
        return (slice(start, min(start + self.page, self.src.numel()))
                for start in range(0, self.src.numel(), self.page))

    def orient(self, x, sl):
        return torch.where(self.odd_components, x * self.half.parity[sl], x).contiguous()

    def layer_view(self, receivers, inputs):
        """Reuse full half-bond geometry with a receiver-filtered directed CSR."""
        from types import SimpleNamespace

        ids = (self.dst < receivers).nonzero().flatten()
        view = copy.copy(self)
        view.src, view.dst = self.src[ids], self.dst[ids]
        if bool((view.src >= inputs).any()):
            raise ValueError("MH1 layer prefix omits a required source feature")
        view.half = SimpleNamespace(edges=self.half.edges, gather=self.half.gather[ids],
                                    parity=self.half.parity[ids])
        view.pair_index = self.pair_index[ids]
        view.owned_nodes, view.input_nodes = receivers, inputs
        view.csr = topology(view.dst, inputs, with_order_hint=True)
        view.csr = (owned_pointer(view.csr[0], receivers), view.csr[1], view.dst.new_ones(1))
        view.source_csr = topology(view.src, inputs)
        return view


class _Layer:
    def __init__(self, model, convolution, graph, intervals, min_distance, full=False, radial=None,
                 host=False):
        self.full = full and bool(intervals)
        self.convolution = convolution
        self.graph = graph
        self.attrs = torch.eye(len(model.native.atomic_numbers), device=graph.species.device)
        self.embedding = model.native.radial_embedding
        self.atomic_numbers = model.native.atomic_numbers
        self.radial = (radial if radial is not None else
                       _PairRadial(model, convolution, graph.pairs, intervals=intervals,
                                   lower=min_distance, full=self.full, host=host)
                       if intervals else None)
        self.weight = convolution.tp.weight.detach()
        self.gate = convolution.projection[-1].weight.detach()
        self.hidden_width = self.gate.size(1)
        tp = convolution.tp
        sample = self.gate
        self.projection = projection_plan(
            tp, tp._get_bond_projectors(sample.device, sample.dtype), sample.device, sample.dtype)
        assert self.projection["keys"] == [0, 1, 2, 3]
        self.plan = dict(_plan(tp, sorted(convolution.input_degrees), sample.device, True),
            generated_layout="fused_pack", generated_specialized_adjoint=True, generated_geometry_streaming=True,
            inference_degree_layout=True, unit_weights=True, csr_slice_search=True, csr_accumulator_limit=24)
        self.mask = sample.new_empty(0)

    def project_gates(self, values, plan):
        gates = values if self.full else F.linear(values, self.gate)
        return gates.reshape(-1, plan["p"], plan["c"])

    def exact(self, r, sl):
        z = self.graph.species
        src = z[self.graph.src[sl]]
        dst = z[self.graph.dst[sl]]
        radial, cutoff = self.embedding(r.float()[:, None], self.attrs,
                                        torch.stack((src, dst)), self.atomic_numbers)
        if cutoff is None:
            cutoff = torch.ones_like(r.float()[:, None])
        h, density = self.convolution.radial_formula(radial, cutoff, src, dst)
        return torch.cat((h, density), dim=1)

    def values(self, r, sl):
        if self.radial is None:
            value = self.exact(r, sl)
            return value[:, :-1], value[:, -1:]
        value, _ = self.radial.evaluate(r, self.graph.pair_index[sl])
        return value


def _project_message(raw, layer):
    plan = layer.plan
    conv = layer.convolution
    n = raw.shape[0]
    parts = []
    for degree in range(plan["lmax"] + 1):
        magnetic = 2 * degree + 1
        start = plan["ooffset"][degree] * n
        matrix = getattr(conv, f"message_matrix_{degree}")
        width = matrix.size(1)
        block = raw.view(-1)[start:start + n * magnetic * width].view(n, magnetic, width)
        projected = F.linear(block, matrix).transpose(-2, -1)
        parts.append((projected @ getattr(conv, f"q_{degree}")).flatten(1))
    return torch.cat(parts, dim=1)


def _project_message_adjoint(compact, layer):
    plan = layer.plan
    conv = layer.convolution
    n = compact.shape[0]
    raw = compact.new_empty(n, plan["odim"])
    next_channel = 0
    for degree in range(plan["lmax"] + 1):
        magnetic = 2 * degree + 1
        start = plan["ooffset"][degree] * n
        matrix = getattr(conv, f"message_matrix_{degree}")
        channels, packed_width = matrix.shape
        part = compact[:, next_channel:next_channel + magnetic * channels].reshape(n, channels, magnetic)
        next_channel += magnetic * channels
        coefficient = getattr(conv, f"q_{degree}")
        rows = (part @ coefficient.T).transpose(1, 2).reshape(-1, channels).contiguous()
        target = raw.view(-1)[start:start + n * magnetic * packed_width].view(-1, packed_width)
        torch.mm(rows, matrix, out=target)
    return raw


class _PagedMessage(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, harmonics, distances, layer):
        graph, p, projection = layer.graph, layer.plan, layer.projection
        x = _channel_node(features, p)
        message = x.new_zeros(x.shape[0], p["odim"])
        density = x.new_zeros(x.shape[0], 1, dtype=torch.float64)
        for sl in graph.slices():
            half = graph.half.gather[sl]
            features_radial, density_value = layer.values(distances[half], sl)
            gate = layer.project_gates(features_radial, p)
            sh = graph.orient(harmonics[half], sl)
            csr_forward(x, sh, layer.weight, gate, graph.src[sl], layer.mask, message,
                        p, projection, graph.csr, sl.start)
            density.index_add_(0, graph.dst[sl], density_value.double())
        ctx.layer = layer
        ctx.save_for_backward(x, harmonics, distances)
        return _project_message(message, layer), density.float()

    @staticmethod
    def backward(ctx, message_adjoint, density_adjoint):
        layer = ctx.layer
        graph, p, projection = layer.graph, layer.plan, layer.projection
        x, harmonics, distances = ctx.saved_tensors
        dx = torch.zeros_like(x) if ctx.needs_input_grad[0] else None
        dsh_full = torch.zeros_like(harmonics)
        dr_full = torch.zeros_like(distances)
        message_adjoint = _project_message_adjoint(message_adjoint, layer)
        for sl in graph.slices():
            half = graph.half.gather[sl]
            r = distances[half]
            sh = graph.orient(harmonics[half], sl)
            if layer.radial is None:
                with torch.enable_grad():
                    r = r.detach().requires_grad_(True)
                    combined = layer.exact(r, sl)
                    values = combined[:, :-1]
            else:
                (values, _), (d_values, d_density) = layer.radial.evaluate(r, graph.pair_index[sl], backward=True)
            gate = layer.project_gates(values, p)
            dsh, dg = generated_adjoint(x, sh, layer.weight, gate, graph.src[sl], graph.dst[sl],
                layer.mask, message_adjoint, dx, p, projection, (dx is not None, True, True))
            dh = dg.reshape(dg.size(0), -1)
            if not layer.full:
                dh = dh @ layer.gate
            dc = density_adjoint[graph.dst[sl]]
            if layer.radial is None:
                (dr,) = torch.autograd.grad(combined, r, torch.cat((dh, dc), dim=1))
            else:
                dr = torch.empty_like(r)
                _radial_adjoint[(triton.cdiv(r.numel(), 4),)](dh, d_values, dc, d_density, dr,
                    r.numel(), dh.size(1), triton.next_power_of_2(dh.size(1)), 4,
                    WIDE=wide_offsets(dh, d_values), num_warps=4)
            dsh_full.index_add_(0, half, graph.orient(dsh, sl))
            dr_full.index_add_(0, half, dr)
            del dg, dh, gate, dsh, sh, values
        return _normal_feature_gradient(dx, p) if dx is not None else None, dsh_full, dr_full, None


class _NodeStage:
    def __init__(self, model, graph, attrs, head, node_page, index):
        self.interaction = model.native.interactions[index]
        self.contraction = model.products[index]
        self.product = model.native.products[index]
        self.readout = model.native.readouts[index]
        self.attrs, self.species, self.head = attrs, graph.species, head
        self.head_index = model.head_index
        self.page = node_page
        self.owned_nodes = graph.owned_nodes
        self.energy_nodes = graph.layer_atoms[-1] if graph.layer_atoms is not None else self.owned_nodes

    def slices(self):
        return (slice(start, min(start + self.page, self.owned_nodes))
                for start in range(0, self.owned_nodes, self.page))

    def evaluate(self, message, density, previous, projected, sl):
        part = self.interaction
        feature = message / (density * part.beta + part.alpha) + part.linear_res(projected)
        feature = part.reshape(part.linear_2(part.equivariant_nonlin(feature)))
        feature = self.product.linear(self.contraction(feature, self.attrs[sl], self.species[sl]))
        if self.product.use_sc:
            feature = feature + part.skip_tp(previous)
        count = max(0, min(sl.stop, self.energy_nodes)-sl.start)
        if count == 0:
            energy = feature[:, 0].double() * 0.
        else:
            energy = self.readout(feature[:count], self.head[sl][:count])[:, self.head_index].double()
            if count < feature.size(0):
                energy = F.pad(energy, (0, feature.size(0)-count))
        return feature, energy


class _NodeUpdate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, message, density, previous, projected, stage):
        ctx.set_materialize_grads(False)
        ctx.stage = stage
        inputs = message, density, previous, projected
        ctx.save_for_backward(*inputs)
        feature_end = None
        energies = node_buffer(message, (message.size(0),), stage, dtype=torch.float64)
        evaluator = getattr(stage, "frozen_vjp", stage).evaluate
        for sl in stage.slices():
            feature, energy = evaluator(*(x[sl] for x in inputs), sl)
            if feature_end is None:
                feature_end = node_buffer(feature, (message.size(0), feature.size(1)), stage)
            feature_end[sl].copy_(feature)
            energies[sl].copy_(energy)
        return feature_end, energies

    @staticmethod
    def backward(ctx, dfeatures, denergy):
        saved = ctx.saved_tensors
        needed = ctx.needs_input_grad[:4]
        gradients = [node_buffer(x, x.shape, ctx.stage) if flag else None for x,flag in zip(saved, needed)]
        for sl in ctx.stage.slices():
            if hasattr(ctx.stage, "frozen_vjp"):
                if torch.is_grad_enabled():
                    raise RuntimeError("Frozen node fusion supports inference first derivatives")
                _, result = ctx.stage.frozen_vjp.vjp(*(x[sl] for x in saved), sl, needed,
                    None if dfeatures is None else dfeatures[sl], None if denergy is None else denergy[sl])
                for dest, value in zip(gradients, result, strict=True):
                    if dest is not None:
                        dest[sl].zero_() if value is None else dest[sl].copy_(value)
                del result
                continue
            with torch.enable_grad():
                local = [x[sl].detach().requires_grad_(flag) for x,flag in zip(saved, needed)]
                values = ctx.stage.evaluate(*local, sl)
                active = [(output, gradient[sl]) for output,gradient in zip(values, (dfeatures, denergy))
                          if gradient is not None]
                result = torch.autograd.grad(tuple(x for x,_ in active),
                    [x for x,flag in zip(local, needed) if flag], tuple(g for _,g in active), allow_unused=True)
            for dest, value in zip((x for x in gradients if x is not None), result):
                if value is None:
                    dest[sl].zero_()
                else:
                    dest[sl].copy_(value)
            del local, result, active, values
        return *gradients, None


class _LastEnergy(torch.autograd.Function):
    """Compute the last node-stage adjoints when its tiles are still resident."""
    @staticmethod
    def forward(ctx, message, density, previous, projected, stage):
        inputs = message, density, previous, projected
        needed = ctx.needs_input_grad[:4]
        gradients = [node_buffer(x, x.shape, stage) if flag else None for x, flag in zip(inputs, needed)]
        energies = node_buffer(message, (message.size(0),), stage, dtype=torch.float64)
        for sl in stage.slices():
            if hasattr(stage, "frozen_vjp"):
                energy, result = stage.frozen_vjp.vjp(*(x[sl] for x in inputs), sl, needed, last=True)
                energies[sl].copy_(energy)
                for dst, value in zip(gradients, result, strict=True):
                    if dst is not None:
                        dst[sl].zero_() if value is None else dst[sl].copy_(value)
                del energy, result
                continue
            with torch.enable_grad():
                local = [x[sl].detach().requires_grad_(flag) for x, flag in zip(inputs, needed)]
                _, energy = stage.evaluate(*local, sl)
                result = torch.autograd.grad(energy.sum(),
                    [x for x, flag in zip(local, needed) if flag], allow_unused=True)
            energies[sl].copy_(energy.detach())
            for dst, value in zip((x for x in gradients if x is not None), result):
                if value is None:
                    dst[sl].zero_()
                else:
                    dst[sl].copy_(value)
            del local, result, energy, _
        ctx.save_for_backward(*gradients)
        ctx.consume_gradients = bool(getattr(stage, "consume_energy_gradients", False))
        return energies

    @staticmethod
    def backward(ctx, grad):
        if ctx.consume_gradients and not torch.is_grad_enabled():
            # Frozen OMat computes exactly one energy-sum VJP. These fresh
            # buffers have no other consumer; scale them without a second
            # complete node-gradient allocation. Other callers keep the
            # general, nonmutating backward below.
            gradients = ctx.saved_tensors
            for value in gradients:
                if value is not None:
                    scale_adjoint(value, grad, consume=True)
            return *gradients, None
        return *(scale_adjoint(g, grad) for g in ctx.saved_tensors), None


def _reuse_bank(reuse, model, intervals, lower, full, pairs, host):
    if (reuse is None or reuse.model is not model or reuse.intervals != intervals
            or reuse.r_min != lower or not torch.equal(reuse.graph.pairs, pairs)):
        return False
    device = torch.device("cpu") if host else pairs.device
    return all(bool(layer.full) == bool(full) and layer.radial is not None
               and layer.radial.coefficients.device == device for layer in reuse.layers)


class PagedMH1:
    def __init__(self, model, graph, half, *, chunk, intervals, node_page, full,
                 lower=DEFAULT_RADIAL_LOWER_A, reuse=None, host=False):
        self.model = model
        self.positions = graph["positions"]
        species = graph.get("_mh1_species")
        self.graph = _Graph(graph, half, graph["node_attrs"].argmax(1) if species is None else species,
                            len(model.native.atomic_numbers), chunk)
        self.species = self.graph.species
        self.attrs = graph["node_attrs"]
        self.heads = torch.full_like(self.species, model.head_index)
        assert len(model.native.readouts) == len(model.convolutions)
        if self.graph.layer_atoms is not None and len(model.convolutions) != 2:
            raise ValueError("Capacity layer prefixes require exactly two MH1 interactions")
        layer_graphs = ([self.graph.layer_view(count, self.species.numel() if index == 0 else
                                               self.graph.layer_atoms[index-1])
                         for index, count in enumerate(self.graph.layer_atoms)]
                        if self.graph.layer_atoms is not None else [self.graph]*len(model.convolutions))
        self.node_stages = [_NodeStage(model, layer_graphs[index], self.attrs, self.heads, node_page, index)
                            for index in range(len(model.convolutions))]
        self.r_min = lower
        reusable = _reuse_bank(reuse, model, intervals, lower, full, self.graph.pairs, host)
        self.layers = [_Layer(model, layer, layer_graphs[index], intervals, lower, full,
                              reuse.layers[index].radial if reusable else None, host=host)
                       for index, layer in enumerate(model.convolutions)]
        self.intervals = intervals
        self.exact_layers = ([_Layer(model, layer, layer_graphs[index], 0, lower)
                              for index, layer in enumerate(model.convolutions)]
                             if intervals else self.layers)
        self.blocked_spline = False
        banks = [layer.radial.coefficients for layer in self.layers if layer.radial is not None]
        self.radial_storage = dict(active_pairs=self.graph.pairs.numel(),
                                   host_bytes=sum(t.nbytes for t in banks if not t.is_cuda),
                                   device_bytes=sum(t.nbytes for t in banks if t.is_cuda),
                                   workspace_bytes=0, reused=reusable)

    @plan_call
    def __call__(self, positions=None, *, owned_mask=None, stress=False, return_details=False,
                 feature_exchange=None):
        from . import _require_autocast_disabled
        from ...models.fp32_policy import strict_fp32

        _require_autocast_disabled()
        strict_fp32()
        model = self.model
        native = model.native
        g = self.graph
        if (g.layer_atoms is not None and feature_exchange is not None
                and not getattr(feature_exchange, "capacity_boundary_prefix", False)):
            raise ValueError("Standalone layer prefixes cannot be combined with MPI feature exchange")
        positions = self.positions if positions is None else positions
        v = (positions[g.half.edges[1]].double() - positions[g.half.edges[0]].double()
             + g.half_shifts).detach().requires_grad_(True)
        radii = v.norm(dim=-1)
        # One range check per call; short bonds keep the unmodified radial network.
        layer_plans = self.exact_layers if self.intervals and bool((radii < self.r_min).any()) else self.layers
        harmonics = torch.cat(direction_harmonics((v / radii[:, None].clamp_min(1e-12)).float(),
                                                  model.edge_lmax, policy="generated"), dim=1)
        if owned_mask is None and not return_details:
            pair = native.pair_repulsion_fn(radii[:, None], self.attrs, g.half.edges, native.atomic_numbers)
            pair_total = 2 * pair.double().sum()
        features = model.embedding_table[self.species]
        energies = []
        for index, (conv, layer, stage) in enumerate(zip(model.convolutions, layer_plans, self.node_stages, strict=True)):
            from ..ghost_features import FeatureVJP

            try:
                if g.layer_atoms is not None and index:
                    features = features[:g.layer_atoms[index-1]]
                projected = project_owned(stage.interaction.linear_up, features, feature_exchange if index else None)
            except FeatureVJP as boundary:
                from .ownership import projection_vjp

                return projection_vjp(self,boundary,v,stress,return_details)
            blocks = {l: value @ getattr(conv, f"q_{l}").T
                      for l, value in _blocks(projected, conv.input_degrees).items()}
            packed = torch.cat([blocks[l].flatten(1) for l in sorted(blocks)], dim=1)
            message, density = _PagedMessage.apply(packed, harmonics, radii, layer)
            if stage is self.node_stages[-1]:
                energy = _LastEnergy.apply(message, density, features, projected, stage)
            else:
                features, energy = _NodeUpdate.apply(message, density, features, projected, stage)
            energies.append(energy)
            del packed, blocks, message, density, projected
        if g.layer_atoms is not None:
            energies = atomic_terms(energies, g.layer_atoms, self.species.numel())
        node_interaction = native.scale_shift(torch.stack(energies).sum(0), self.heads)
        atomic = None
        if owned_mask is None and not return_details:
            full_interaction = node_interaction.sum() + native.scale_shift.scale[model.head_index].double() * pair_total
        else:
            from .ownership import local_energy

            full_interaction, atomic = local_energy(self, radii, node_interaction, owned_mask)
        (dv,) = torch.autograd.grad(full_interaction, v)
        forces = v.new_zeros(self.species.numel(), 3)
        forces.index_add_(0, g.half.edges[0], dv)
        forces.index_add_(0, g.half.edges[1], -dv)
        if return_details:
            from .ownership import outputs

            return outputs(full_interaction, forces, atomic, v, dv, stress, plan=self)
        return full_interaction, forces.float()
