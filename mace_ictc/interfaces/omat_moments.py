# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Page frozen first-message moments and their exact linear transpose."""
from types import SimpleNamespace

import torch
import triton

from ..models.periodic.moments import _moments, _moment_adjoint, _project_moments
from ..models.indexing import wide_offsets


def _adjoint_edge_pages(graph, page, active):
    """Visit each incident half bond once per owner page, in page order."""
    cache = getattr(graph, "_omat_moment_edge_pages", None)
    if cache is not None and cache[:2] == (page, active):
        return cache[2]
    boundaries = list(range(0, active, page)) + [active]
    pointer_rows = torch.tensor(boundaries, device=graph.device, dtype=torch.long)
    offsets = graph._pointer.index_select(0, pointer_rows).cpu().tolist()
    pages = []
    for index, start in enumerate(boundaries[:-1]):
        stop = boundaries[index+1]
        codes = graph._incidences[offsets[index]:offsets[index+1]]
        bonds = codes // 2
        other = graph._receiver[bonds]
        # Even codes are receiver incidences. Keep a source incidence only
        # when the receiver lies outside this page, avoiding duplicate writes.
        keep = (codes % 2 == 0) | (other < start) | (other >= stop)
        pages.append(bonds[keep])
    result = tuple(pages)
    graph._omat_moment_edge_pages = page, active, result
    return result


class _FirstMessage(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coordinate, interval, harmonics, graph, bank, specs, odd, weights, page, owned_nodes,
                indexed_edges, receiver_prefix, cached):
        nodes, magnetic, species = graph.num_atoms, harmonics.size(1), len(graph._species)
        active = nodes if owned_nodes is None else owned_nodes
        width = sum(projector.size(0)*weight.size(0) for (_,_,projector),weight in zip(specs,weights))
        if cached is None:
            output = harmonics.new_empty(active,width)
            for start in range(0,active,page):
                count=min(page,(active if receiver_prefix else nodes)-start)
                used=min(count,active-start)
                values=harmonics.new_empty(count,magnetic,species,64)
                _moments[count,species](bank.first,harmonics,graph._pointer,graph._incidences,
                    graph._sender_type,values,species,magnetic,odd,coordinate,interval,bank.degree,
                    node_start=start,WIDE=wide_offsets(values,harmonics),num_warps=4)
                # Retain the original final-page GEMM dimensions and order. Only
                # the owned output prefix is retained; wholly ghost pages vanish.
                output[start:start+used].copy_(_project_moments(SimpleNamespace(num_atoms=count),values,
                                                               specs,weights,None,None,1.)[:used])
                del values
        else:
            # Only the primal is replayed. Save the current sweep's geometry
            # below so its original linear transpose remains in the force tape.
            output = cached
        ctx.save_for_backward(coordinate,interval,harmonics,graph._source,graph._receiver,graph._node_type)
        ctx.bank,ctx.specs,ctx.odd,ctx.weights,ctx.page = bank,specs,odd,weights,page
        ctx.nodes,ctx.species,ctx.active=nodes,species,active
        ctx.receiver_prefix=receiver_prefix
        ctx.edge_pages = _adjoint_edge_pages(graph,page,active) if indexed_edges else None
        return output

    @staticmethod
    def backward(ctx, gradient):
        if torch.is_grad_enabled():
            raise RuntimeError("Frozen paged moments support first derivatives")
        coordinate,interval,harmonics,source,receiver,node_type=ctx.saved_tensors
        nodes,species,magnetic=ctx.nodes,ctx.species,harmonics.size(1)
        dr,dy=torch.zeros_like(coordinate),torch.zeros_like(harmonics)
        for page_index,start in enumerate(range(0,ctx.active,ctx.page)):
            count=min(ctx.page,(ctx.active if ctx.receiver_prefix else nodes)-start)
            used=min(count,ctx.active-start)
            values=harmonics.new_empty(count,magnetic,species,64)
            column,component=0,0
            for (_,_,projection),weight in zip(ctx.specs,ctx.weights):
                width,channels=projection.size(0),weight.size(0)
                part=gradient[start:start+used,column:column+channels*width]
                if used<count:
                    part=torch.nn.functional.pad(part,(0,0,0,count-used))
                part=part.reshape(count,channels,width)
                part=(part @ projection.to(part).T).transpose(1,2)
                update=(part.reshape(count*width,channels).to(weight) @ weight).reshape(count,width,species,64)
                values[:,component:component+width].copy_(update)
                del update,part
                column+=channels*width
                component+=width
            ids = None if ctx.edge_pages is None else ctx.edge_pages[page_index]
            work = source.numel() if ids is None else ids.numel()
            if work:
                _moment_adjoint[(triton.cdiv(work,4),)](
                    ctx.bank.first,harmonics,values,source,receiver,node_type,dr,dy,
                    source.numel(),nodes,species,magnetic,ctx.odd,True,True,coordinate,interval,ctx.bank.degree,
                    node_start=start,node_size=count,accumulate=True,
                    edge_ids=ids,edge_count=work,WIDE=wide_offsets(values,harmonics),num_warps=4)
            del values
        return dr,None,dy,*(None,)*10


def first_message(graph,harmonics,specs,odd,weights,coordinate,interval,bank,page,*,owned_nodes=None,
                  indexed_edges=True, receiver_prefix=False, cached=None, windows=None):
    """Replay an optional same-evaluation FP32 primal with its exact transpose.

    The caller owns the bounded checkpoint and must provide rows from the
    identical graph, model, page schedule and geometry within this evaluation.
    No geometry-dependent values are retained on the plan between calls.
    """
    if cached is not None:
        active = graph.num_atoms if owned_nodes is None else owned_nodes
        width = sum(projector.size(0)*weight.size(0) for (_,_,projector),weight in zip(specs,weights))
        if (not torch.is_tensor(cached) or cached.shape != (active,width)
                or cached.device != harmonics.device or cached.dtype != harmonics.dtype
                or cached.requires_grad or not cached.is_contiguous()):
            raise ValueError("Expected an independent, detached first-message checkpoint with matching rows and precision")
    if windows is not None:
        active = graph.num_atoms if owned_nodes is None else owned_nodes
        selected = windows.for_prefix(active)
        if selected is not None:
            return selected(harmonics, coordinate, interval, bank, active=active, cached=cached)
    return _FirstMessage.apply(coordinate,interval,harmonics,graph,bank,specs,odd,weights,page,owned_nodes,
                               indexed_edges,receiver_prefix,cached)
