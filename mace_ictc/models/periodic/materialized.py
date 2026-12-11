# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Frozen direct half-bond messages with cached gates and explicit first VJPs."""

import torch
import triton

from .csr import prepare_exact
from .message_projection import project, transpose


def degree_parts(spec):
    """Prepare frozen degree projections without retaining full-node TP paths."""
    plan, channels = spec["plan"], spec["plan"]["c"]
    parts = []
    gates = spec["gate"].view(plan["p"], channels, -1)
    for degree, weight in enumerate(spec["message_weights"]):
        magnetic, offset = 2*degree+1, plan["ooffset"][degree]
        paths = tuple(path for path in plan["path_specs"] if path[-1] == magnetic)
        indices = spec["unit"].new_tensor([path[0] for path in paths], dtype=torch.long)
        if not paths or weight.size(1) != len(paths)*channels:
            raise ValueError("Each degree requires its complete frozen projection")
        local = dict(plan, odim=magnetic*len(paths)*channels, p=len(paths),
                     counts={degree: len(paths)}, ooffset={degree: 0}, path_specs=tuple(
                         (i, *path[1:5], path[5]-offset, magnetic) for i, path in enumerate(paths)))
        part = dict(spec, plan=local, unit=spec["unit"].index_select(0, indices),
                    gate=gates.index_select(0, indices).flatten(0, 1).contiguous())
        parts.append((part, weight, magnetic))
    return tuple(parts)


class _DegreeMessage(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, hidden, source, receiver, pointer, incidences, parts):
        from .message_projection import _store_projected

        nodes = x.size(0)
        width = sum(weight.size(0)*magnetic for _,weight,magnetic in parts)
        scratch = x.new_empty(nodes*max(weight.size(1)*magnetic for _,weight,magnetic in parts))
        output = x.new_empty(nodes, width)
        empty, hint = x.new_empty(0), source.new_empty(0)
        offset = 0
        for spec, weight, magnetic in parts:
            plan, extension = spec["plan"], prepare_exact(spec)
            paths = scratch[:nodes*magnetic*weight.size(1)].view(nodes, -1)
            paths.zero_()
            page = min(spec["page_edges"], source.numel())
            gates = hidden.new_empty(page, spec["gate"].size(0))
            for start in range(0, source.numel(), spec["page_edges"]):
                stop = min(start+spec["page_edges"], source.numel())
                local = gates[:stop-start]
                torch.mm(hidden[start:stop], spec["gate"].T, out=local)
                extension.csr_forward(x, y[start:stop], spec["unit"], local.view(-1,plan["p"],plan["c"]),
                    source[start:stop], receiver[start:stop], empty, pointer, incidences, hint, paths, start, True)
                del local
            del gates
            block = paths.view(nodes*magnetic, weight.size(1)) @ weight.T
            size = weight.size(0)*magnetic
            if nodes:
                _store_projected[(triton.cdiv(nodes*size,512),)](
                    block, output, nodes, width, weight.size(0), magnetic, offset, 512, num_warps=4)
            del block
            offset += size
        ctx.save_for_backward(x,y,hidden,source,receiver)
        ctx.parts = parts
        return output

    @staticmethod
    def backward(ctx, gradient):
        from .message_projection import _components

        if torch.is_grad_enabled():
            raise RuntimeError("Frozen degree messages support first derivatives")
        x,y,hidden,source,receiver = ctx.saved_tensors
        nx,ny,nh = ctx.needs_input_grad[:3]
        dx = torch.zeros_like(x) if nx else None
        dy = torch.zeros_like(y) if ny else None
        dh = torch.zeros_like(hidden) if nh else None
        parts, nodes = ctx.parts, x.size(0)
        scratch = x.new_empty(nodes*max(weight.size(1)*magnetic for _,weight,magnetic in parts))
        empty = x.new_empty(0)
        weights = tuple(weight for _,weight,_ in parts)
        for (spec,weight,magnetic),component in zip(parts,_components(gradient,weights)):
            plan, extension = spec["plan"], prepare_exact(spec)
            cotangent = scratch[:nodes*magnetic*weight.size(1)].view(nodes*magnetic,weight.size(1))
            torch.mm(component,weight,out=cotangent)
            cotangent = cotangent.view(nodes,-1)
            page = min(spec["page_edges"],source.numel())
            gates = hidden.new_empty(page,spec["gate"].size(0))
            for start in range(0,source.numel(),spec["page_edges"]):
                stop=min(start+spec["page_edges"],source.numel())
                local=gates[:stop-start]
                torch.mm(hidden[start:stop],spec["gate"].T,out=local)
                gate=local.view(-1,plan["p"],plan["c"])
                dg=torch.empty_like(gate) if nh else empty
                extension.materialized_adjoint(x,y[start:stop],gate,source[start:stop],receiver[start:stop],
                    cotangent,dx if nx else empty,dy[start:stop] if ny else empty,dg)
                if nh:
                    dh[start:stop].addmm_(dg.flatten(1),spec["gate"])
                del dg, gate, local
            del gates
        return dx,dy,dh,*(None,)*5


class _Message(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, hidden, gate_weight, source, receiver, pointer, incidences, spec):
        plan = spec["plan"]
        output = x.new_zeros(x.size(0), plan["odim"])
        cached = spec.get("cache_gates", True)
        page = min(spec["page_edges"], hidden.size(0))
        gates = hidden.new_empty(hidden.size(0) if cached else page, gate_weight.size(0))
        empty, hint = x.new_empty(0), source.new_empty(0)
        extension = prepare_exact(spec)
        for start in range(0, source.numel(), spec["page_edges"]):
            stop = min(start + spec["page_edges"], source.numel())
            local = gates[start:stop] if cached else gates[:stop-start]
            torch.mm(hidden[start:stop], gate_weight.T, out=local)
            gate = local.view(stop-start, plan["p"], plan["c"])
            extension.csr_forward(x, y[start:stop], spec["unit"], gate,
                source[start:stop], receiver[start:stop], empty, pointer, incidences,
                hint, output, start, True)
        ctx.save_for_backward(x, y, hidden, gate_weight, source, receiver,
                              gates if cached else hidden.new_empty(0))
        ctx.spec = spec
        return output

    @staticmethod
    def backward(ctx, cotangent):
        if torch.is_grad_enabled():
            raise RuntimeError("Frozen materialized messages support force inference, not second derivatives")
        x, y, hidden, weight, source, receiver, gates = ctx.saved_tensors
        nx, ny, nh = ctx.needs_input_grad[:3]
        dx = torch.zeros_like(x) if nx else None
        # Multiple channel tiles contribute to each harmonic cotangent.
        dy = torch.zeros_like(y) if ny else None
        dh = torch.empty_like(hidden) if nh else None
        empty, spec = x.new_empty(0), ctx.spec
        plan, extension = spec["plan"], prepare_exact(spec)
        cotangent = cotangent.contiguous()
        if not spec.get("cache_gates", True):
            gates = hidden.new_empty(min(spec["page_edges"], source.numel()), weight.size(0))
        for start in range(0, source.numel(), spec["page_edges"]):
            stop = min(start + spec["page_edges"], source.numel())
            if spec.get("cache_gates", True):
                gate = gates[start:stop].view(stop-start, plan["p"], plan["c"])
            else:
                local = gates[:stop-start]
                torch.mm(hidden[start:stop], weight.T, out=local)
                gate = local.view(stop-start, plan["p"], plan["c"])
            dg = torch.empty_like(gate) if nh else empty
            extension.materialized_adjoint(x, y[start:stop], gate, source[start:stop], receiver[start:stop],
                cotangent, dx if nx else empty, dy[start:stop] if ny else empty, dg)
            if nh:
                torch.mm(dg.flatten(1), weight, out=dh[start:stop])
            del dg, gate
        return dx, dy, dh, *(None,) * 6


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, paths, spec):
        ctx.spec = spec
        # Frozen projections need their weights, not the large primal paths.
        ctx.save_for_backward(*spec["message_weights"])
        return project(paths, spec["message_weights"], spec["plan"])

    @staticmethod
    def backward(ctx, cotangent):
        return transpose(cotangent, ctx.saved_tensors, ctx.spec["plan"]), None


def message(x, harmonics, hidden, graph, spec):
    if spec.get("degree_workspace", False):
        if "degree_parts" not in spec:
            spec["degree_parts"] = degree_parts(spec)
        return _DegreeMessage.apply(x, harmonics, hidden, graph._source, graph._receiver,
                                    getattr(graph, "_message_pointer", graph._pointer), graph._incidences,
                                    spec["degree_parts"])
    paths = _Message.apply(x, harmonics, hidden, spec["gate"], graph._source, graph._receiver,
                           getattr(graph, "_message_pointer", graph._pointer), graph._incidences, spec)
    return _Projection.apply(paths, spec)
