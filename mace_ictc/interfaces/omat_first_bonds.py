# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Bounded first projection on physical half bonds for frozen OMat.

Agnesi radial functions depend on both elements. When the dense moment
contraction costs more than the occupied bonds, keep that dependence in
the original 64-wide hidden values. One gate page serves as its own
cotangent after the paired derivative has consumed its primal channels.
"""

from __future__ import annotations

from dataclasses import dataclass
from .frozen_policy import getenv

import torch
import triton
import triton.language as tl

from ..models.periodic.csr import prepare_exact
from ..models.periodic.materialized import _Projection
from ..models.periodic.message_projection import _store_projected
from .omat_first_windows import enabled


@dataclass(frozen=True)
class BondPage:
    edges: int
    rows: int
    workspace_bytes: int
    budget_bytes: int
    moment_macs: int
    bond_macs: int
    projection: str


def first_macs(nodes, active, edges, species, channels, *, cache_gates):
    """Compare FP32 projection work on the actual receiver and bond views.

    Materialized projection covers all rows, including zero-padded halo
    receivers. Its gate GEMM is replayed only when gates were not saved.
    """
    moments = 2 * active * 16 * channels * species * 64
    bonds = (2 if cache_gates else 3) * edges * (4 * channels) * 64
    return moments, bonds + 2 * nodes * 16 * channels * channels


def bond_page(nodes, active, edges, species, channels, gate_page, limit=None):
    """Compare the large FP32 GEMMs, including the reverse projection.

    The moment bank already incorporates the final channel map. The bond
    path recomputes its gate in reverse and separately projects the 16
    magnetic components. The new gate and optional tiled projection
    arenas have disjoint lifetimes. A legacy projection keeps its existing
    allocation schedule and requires no new projection arena.
    """
    if min(nodes, active, edges, species, channels, gate_page) <= 0:
        return None
    gate = 4 * channels
    moments, bonds = first_macs(nodes, active, edges, species, channels, cache_gates=False)
    if moments <= bonds:
        return None
    budget = 4 * min(gate_page, edges) * gate
    if limit is not None:
        budget = min(budget, limit)
    count = budget // (4 * gate)
    # Keep the original GEMM dimensions if the widest plane fits the
    # existing gate page. The original projection runs only after the
    # gates have been released, and before reverse gates are allocated.
    full = limit is None and 4 * nodes * 7 * channels <= budget
    rows = nodes if full else min(nodes, min(256 << 20, budget) // (4 * 7 * channels))
    if count < 1 or rows < 1:
        return None
    return BondPage(count, rows, 4 * max(count * gate, rows * 7 * channels),
                    budget, moments, bonds, "original" if full else "tiled")


def prepare(owner, *, active=None, view=None):
    graph = owner.graph
    if not enabled(graph) or owner.selection["selected"] not in ("hidden", "live"):
        return None
    # Aliasing gate/dGate trades runtime for a smaller allocation. Keep
    # the standard materialized message unless explicitly requested.
    policy = getenv("HPX_OMAT_FIRST_BOND_PAGES", "0")
    if policy not in ("0", "1"):
        raise ValueError("HPX_OMAT_FIRST_BOND_PAGES must be 0 or 1")
    if policy == "0":
        return None
    spec = owner.specs[0]
    plan = spec["plan"]
    c = plan["c"]
    if (spec.get("degree_workspace", False) or spec["gate"].shape != (4*c, 64)
            or plan["p"] != 4 or plan["xdim"] != c or plan["odim"] != 16*c
            or len(spec["message_weights"]) != 4
            or any(plan["counts"].get(l) != 1 or plan["ooffset"][l] != l*l*c
                   or w.shape != (c, c) or w.requires_grad or w.dtype != torch.float32
                   for l, w in enumerate(spec["message_weights"]))
            or spec["gate"].requires_grad or spec["gate"].dtype != torch.float32):
        return None
    if active is None:
        active = graph.num_atoms
    view = graph if view is None else view
    limit = getenv("HPX_OMAT_FIRST_WORKSPACE_BYTES")
    page = bond_page(graph.num_atoms, active, view._source.numel(), len(graph._species),
                     c, spec["page_edges"], None if limit is None else int(limit))
    return None if page is None else FirstBonds(view, spec, page)


@triton.jit
def _gather(FLAT, OUT, stride0, stride1, size, offset: tl.constexpr,
            C: tl.constexpr, M: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    row, c = i // C, i % C
    column = offset + c * M + row % M
    value = tl.load(FLAT + (row // M) * stride0 + column * stride1, i < size, 0.)
    tl.store(OUT + i, value, i < size)


class FirstBonds:
    """Graph-local metadata, with no saved gates, path outputs or workspaces."""

    def __init__(self, graph, spec, page):
        self.graph, self.spec, self.page = graph, spec, page

    def __call__(self, x, y, hidden):
        if (x.requires_grad or x.dtype != torch.float32 or y.dtype != torch.float32
                or hidden.dtype != torch.float32 or hidden.shape != (self.graph._source.numel(), 64)
                or torch.is_autocast_enabled("cuda") or torch.backends.cuda.matmul.allow_tf32):
            raise ValueError("Expected frozen FP32 OMat first features and native radial activations")
        # Keep the projection on its own autograd node. Its input gradient
        # can die before the edge adjoint allocates radial/angular buffers.
        paths = _BondMessage.apply(x, y, hidden, self)
        if self.page.projection == "original":
            return _Projection.apply(paths, self.spec)
        return _BondProjection.apply(paths, self)

    def _project(self, value, reverse):
        weights = self.spec["message_weights"]
        # The raw degree planes and the final output have the same size.
        # Project through a single bounded plane without a list of full
        # transposes followed by torch.cat. Accept strided force seeds.
        n, c = value.size(0), self.spec["plan"]["c"]
        result = value.new_empty(n, 16*c)
        work = value.new_empty(self.page.rows*7, c)
        flat, raw = (value, result) if reverse else (result, value)
        for ell, weight in enumerate(weights):
            m, offset = 2*ell+1, ell*ell*c
            plane = raw.view(-1).narrow(0,n*offset,n*m*c).view(n*m,c)
            for start in range(0,n,self.page.rows):
                count = min(n-start,self.page.rows)
                target = flat[start:start+count]
                source = plane[m*start:m*(start+count)]
                temp = work[:m*count]
                grid = (triton.cdiv(count*m*c,512),)
                if reverse:
                    _gather[grid](target,temp,*target.stride(),count*m*c,offset,c,m,512)
                    torch.mm(temp,weight,out=source)
                else:
                    torch.mm(source,weight.T,out=temp)
                    _store_projected[grid](temp,target,count,16*c,c,m,offset,512)
        return result

    def forward(self, x, y, hidden):
        spec, graph, count = self.spec, self.graph, self.page.edges
        extension = prepare_exact(spec)
        c = spec["plan"]["c"]
        paths = x.new_zeros(x.size(0),16*c)
        gates = x.new_empty(count,4*c)
        empty, hint = x.new_empty(0), graph._source.new_empty(0)
        ptr = getattr(graph, "_message_pointer", graph._pointer)
        for start in range(0,len(hidden),count):
            sl = slice(start,min(start+count,len(hidden)))
            local = gates[:sl.stop-start]
            torch.mm(hidden[sl],spec["gate"].T,out=local)
            extension.csr_forward(x,y[sl],spec["unit"],local.view(-1,4,c),
                graph._source[sl],graph._receiver[sl],empty,ptr,graph._incidences,hint,paths,start,True)
            del local
        del gates
        return paths

    def reverse(self, x, y, hidden, cotangent):
        spec, graph, count = self.spec, self.graph, self.page.edges
        extension = prepare_exact(spec)
        c = spec["plan"]["c"]
        cotangent = cotangent.contiguous()
        empty = x.new_empty(0)
        dy, dh = torch.zeros_like(y), torch.empty_like(hidden)
        gates = x.new_empty(count,4*c)
        for start in range(0,len(hidden),count):
            sl = slice(start,min(start+count,len(hidden)))
            local = gates[:sl.stop-start]
            torch.mm(hidden[sl],spec["gate"].T,out=local)
            gate = local.view(-1,4,c)
            # In paired<false,true> one lane owns each (bond,path,channel).
            # It consumes that gate for BOTH endpoints before writing dGate
            # to the same address. No other lane reads that element.
            extension.materialized_adjoint(x,y[sl],gate,graph._source[sl],graph._receiver[sl],
                                           cotangent,empty,dy[sl],gate)
            torch.mm(local,spec["gate"],out=dh[sl])
        return dy,dh


class _BondProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, paths, plan):
        ctx.plan = plan
        return plan._project(paths, False)

    @staticmethod
    def backward(ctx, gradient):
        return ctx.plan._project(gradient, True), None


class _BondMessage(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, hidden, plan):
        ctx.plan = plan
        ctx.save_for_backward(x,y,hidden)
        return plan.forward(x,y,hidden)

    @staticmethod
    def backward(ctx, gradient):
        if torch.is_grad_enabled():
            raise RuntimeError("Frozen OMat bonds support first derivatives")
        dy,dh = ctx.plan.reverse(*ctx.saved_tensors,gradient)
        return None,dy,dh,None
