# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Paged FP32 half-bond tensor products with direct radial evaluation."""

import torch
import torch.nn.functional as F

from .csr import prepare_exact
from .message_projection import _components, _join_projected, project, transpose
from .moments import _moments, _project_moments, _vjp
from ..indexing import wide_offsets


def radial_hidden(fc, basis, weights):
    hidden = basis
    for index, weight in enumerate(weights):
        hidden = fc[2 * index + 1](F.linear(hidden.to(weight), weight))
    return hidden.float()


def _replay_radial(fc, basis, weights):
    with torch.enable_grad():
        inputs = basis.detach().requires_grad_()
        hidden = radial_hidden(fc, inputs, weights)
    return inputs, hidden


class RadialEmbedding(torch.autograd.Function):
    """Replay the analytic Bessel embedding in bounded pages during its VJP."""

    @staticmethod
    def forward(ctx, distance, embed, basis_size, page_edges):
        ctx.save_for_backward(distance)
        ctx.embed, ctx.page_edges = embed, page_edges
        basis = distance.new_empty(distance.numel(), basis_size)
        for start in range(0, distance.numel(), page_edges):
            page = slice(start, start + page_edges)
            basis[page] = embed(distance[page])
        return basis

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            raise RuntimeError("Exact periodic inference supports first derivatives")
        distance, = ctx.saved_tensors
        result = torch.empty_like(distance)
        for start in range(0, distance.numel(), ctx.page_edges):
            page = slice(start, start + ctx.page_edges)
            with torch.enable_grad():
                x = distance[page].detach().requires_grad_()
                values = ctx.embed(x)
            result[page] = torch.autograd.grad(values, x, grad[page])[0]
        return result, None, None, None


class _FirstMoments(torch.autograd.Function):
    @staticmethod
    def forward(ctx, basis, harmonics, graph, odd, fc, weights, page_edges):
        ctx.save_for_backward(basis, harmonics, graph._source, graph._receiver, graph._node_type)
        species = len(graph._species)
        ctx.spec = odd, fc, weights, page_edges, species
        width = harmonics.size(1)
        result = harmonics.new_zeros(graph.num_atoms, width, species, 64)
        for start in range(0, basis.size(0), page_edges):
            page = slice(start, start + page_edges)
            hidden = radial_hidden(fc, basis[page], weights)
            _moments[graph.num_atoms, species](hidden, harmonics[page], graph._pointer,
                graph._incidences, graph._sender_type, result, species, width, odd,
                page_start=start, page_size=hidden.size(0),
                WIDE=wide_offsets(result,hidden,harmonics[page],graph._incidences), num_warps=4)
        return result

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            raise RuntimeError("Exact periodic inference supports first derivatives")
        basis, harmonics, source, receiver, types = ctx.saved_tensors
        odd, fc, weights, page_edges, species = ctx.spec
        need_basis, need_harmonics = ctx.needs_input_grad[:2]
        grad_basis = torch.empty_like(basis) if need_basis else None
        grad_harmonics = torch.empty_like(harmonics) if need_harmonics else None
        grad = grad.contiguous()
        for start in range(0, basis.size(0), page_edges):
            page = slice(start, start + page_edges)
            if need_basis:
                inputs, hidden = _replay_radial(fc, basis[page], weights)
            else:
                hidden = radial_hidden(fc, basis[page], weights)
            dh, dy = _vjp(hidden, harmonics[page], grad, source[page], receiver[page], types,
                          species, odd, need_basis, need_harmonics)
            if need_basis:
                grad_basis[page] = torch.autograd.grad(hidden, inputs, dh)[0]
            if need_harmonics:
                grad_harmonics[page] = dy
        return grad_basis, grad_harmonics, None, None, None, None, None


def first_message(graph, harmonics, specs, odd, weights, basis, fc, radial_weights, page_edges):
    """Aggregate first-layer moments without retaining a hidden vector per bond."""
    moments = _FirstMoments.apply(basis, harmonics, graph, odd, fc, radial_weights, page_edges)
    return _project_moments(graph, moments, specs, weights, None, None, 1., fuse_angular=True)


def _degree_parts(spec):
    plan, channels = spec["plan"], spec["plan"]["c"]
    parts = []
    for degree in range(len(spec["message_weights"])):
        magnetic = 2 * degree + 1
        offset = plan["ooffset"][degree]
        paths = [row for row in plan["path_specs"] if row[-1] == magnetic]
        ids = spec["unit"].new_tensor([row[0] for row in paths], dtype=torch.int64)
        radial = spec["radial_weight"].view(plan["p"], channels, -1).index_select(0, ids)
        unit = spec["unit"].index_select(0, ids)
        local_plan = dict(plan, p=len(paths), odim=magnetic * len(paths) * channels,
            path_specs=tuple((index, *row[1:5], row[5] - offset, magnetic) for index, row in enumerate(paths)),
            ooffset={degree: 0}, counts={degree: len(paths)})
        parts.append(dict(spec, plan=local_plan, unit=unit, radial_weight=radial.flatten(0, 1), degree=degree))
    return tuple(parts)


def _degree_workspace(x, parts):
    return x.new_empty(x.size(0) * max(part["plan"]["odim"] for part in parts))


def _degree_view(workspace, nodes, part):
    width = part["plan"]["odim"]
    return workspace[:nodes * width].view(nodes, width)


def _forward_paths(x, harmonics, radial, source, receiver, pointer, incidences, spec, output):
    plan = spec["plan"]
    extension = prepare_exact(spec, degree=spec.get("degree"))
    output.zero_()
    unit, weight = spec["unit"], spec["radial_weight"]
    hidden_weights = spec["radial_hidden_weights"][spec["radial_index"]]
    width = spec["page_edges"]
    empty, hint = x.new_empty(0), source.new_empty(0)
    for start in range(0, source.numel(), width):
        page = slice(start, start + width)
        hidden = radial_hidden(spec["radial_mlp"], radial[page], hidden_weights)
        gate = F.linear(hidden, weight).view(-1, plan["p"], plan["c"])
        extension.csr_forward(x, harmonics[page], unit, gate, source[page], receiver[page], empty,
                              pointer, incidences, hint, output, start, True)
        del gate, hidden


def _backward_paths(x, harmonics, radial, source, receiver, v, dx, dy, dr, spec, *, add_radial):
    plan = spec["plan"]
    extension = prepare_exact(spec, degree=spec.get("degree"))
    weight = spec["radial_weight"]
    hidden_weights = spec["radial_hidden_weights"][spec["radial_index"]]
    width = spec["page_edges"]
    for start in range(0, source.numel(), width):
        page = slice(start, start + width)
        inputs, hidden = _replay_radial(spec["radial_mlp"], radial[page], hidden_weights)
        gate = F.linear(hidden.detach(), weight).view(-1, plan["p"], plan["c"])
        extension.bond_adjoint(x, harmonics[page], gate, source[page], receiver[page],
                               v, dx, dy[page], gate)
        hidden_grad = gate.view(-1, weight.size(0)) @ weight
        radial_grad, = torch.autograd.grad(hidden, inputs, hidden_grad)
        if add_radial:
            dr[page].add_(radial_grad)
        else:
            dr[page].copy_(radial_grad)
        del gate, hidden, hidden_grad


class Message(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, harmonics, radial, source, receiver, pointer, incidences, spec):
        plan = spec["plan"]
        weights = spec["message_weights"]
        split_degrees = (len(weights) > 1 and all(plan["counts"].get(degree, 0) for degree in range(len(weights)))
                         and x.size(0) * plan["odim"] * x.element_size() > (128 << 20))
        ctx.save_for_backward(x, harmonics, radial, source, receiver)
        ctx.spec = spec
        ctx.parts = _degree_parts(spec) if split_degrees else ()
        if not ctx.parts:
            paths = x.new_empty(x.size(0), plan["odim"])
            _forward_paths(x, harmonics, radial, source, receiver, pointer, incidences, spec, paths)
            return project(paths, weights, plan)

        blocks = []
        workspace = _degree_workspace(x, ctx.parts)
        for part, weight in zip(ctx.parts, weights, strict=True):
            paths = _degree_view(workspace, x.size(0), part)
            _forward_paths(x, harmonics, radial, source, receiver, pointer, incidences, part, paths)
            blocks.append(F.linear(paths.view(-1, weight.size(1)), weight))
        del paths, workspace
        return _join_projected(blocks, weights, x.size(0))

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            raise RuntimeError("Exact periodic inference supports first derivatives")
        x, harmonics, radial, source, receiver = ctx.saved_tensors
        spec, parts = ctx.spec, ctx.parts
        weights = spec["message_weights"]
        dx, dy, dr = torch.zeros_like(x), torch.zeros_like(harmonics), torch.empty_like(radial)
        if parts:
            workspace = _degree_workspace(x, parts)
            for degree, (part, component, weight) in enumerate(zip(parts, _components(grad, weights), weights, strict=True)):
                v = _degree_view(workspace, x.size(0), part)
                torch.mm(component, weight, out=v.view(-1, weight.size(1)))
                _backward_paths(x, harmonics, radial, source, receiver, v, dx, dy, dr, part, add_radial=degree > 0)
        else:
            v = transpose(grad, weights, spec["plan"])
            _backward_paths(x, harmonics, radial, source, receiver, v, dx, dy, dr, spec, add_radial=False)
        return dx, dy, dr, *(None,) * 5
