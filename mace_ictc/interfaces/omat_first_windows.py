# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Windowed first message for frozen OMat table, hidden and live inference.

The CSR and radial metadata use the graph's compact sender IDs. Receiver
selectors instead use the checkpoint's indices, even on a page missing
species. No receiver-by-sender bank or graph-wide moment tensor is saved.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

from .frozen_policy import getenv
from .omat_grouped_moments import _extension


@dataclass(frozen=True)
class FirstWindow:
    rows: int
    senders: int
    workspace_bytes: int
    budget_bytes: int


_COLUMN_BYTES = 4 * 16 * 64


def _fixed_bytes(channels):
    # Packed projection, one selector block, and one int64 receiver order.
    return 4 * (16 + 7) * channels + 8


def window_size(nodes, page, species, channels, budget):
    """Bound the explicit temporary tensors, excluding input/output and BLAS.

    Keep enough rows for the projection GEMMs. When the requested page is
    too large even for a single sender, reduce its receiver span first.
    Neither the model vocabulary nor species missing on one page constrain
    which senders are visited. The CUDA y-grid limit applies per launch.
    """
    if min(nodes, page, species, channels) <= 0:
        raise ValueError("First moment dimensions must be positive")
    fixed = _fixed_bytes(channels)
    column = _COLUMN_BYTES
    if budget < fixed + column:
        raise ValueError("OMat first workspace is too small for one receiver and one sender")
    rows = min(page, nodes, budget // (fixed + column))
    senders = min(species, 65535, (budget // rows - fixed) // column)
    needed = rows * (fixed + senders * column)
    return FirstWindow(rows, senders, needed, budget)


def bounded_size(active, page, species, channels, limit, *, gate_bytes=None):
    """Borrow only an existing first-message allocation.

    The table route always had a [rows,16,S,64] moment page. Hidden
    and live routes instead had a gate chunk, with the net loan computed
    before preparing their new frozen weights. Neither loan is additive.
    """
    if active == 0:
        return FirstWindow(0, 0, 0, 0)
    loan = (min(active, page) * species * _COLUMN_BYTES
            if gate_bytes is None else gate_bytes)
    if loan < _fixed_bytes(channels) + _COLUMN_BYTES:
        return None
    return window_size(active, page, species, channels, min(limit, loan))


def _local_window(graph, active, channels, size):
    """Trade receiver rows for wider sender GEMMs within the admitted loan."""
    n = graph.num_atoms
    if (active != n or getattr(graph, "_frozen_local", True) is not True
            or getattr(graph, "_capacity_layer_atoms", None) is not None
            or getattr(graph, "_owned_nodes", n) != n):
        return size
    target = int(getenv("HPX_OMAT_FIRST_SENDER_SPAN", "0"))
    if target < 0:
        raise ValueError("HPX_OMAT_FIRST_SENDER_SPAN must be nonnegative")
    # Preserve short pages and keep at least 1024 rows for the projection.
    # A target is a preference, never an increase in the sender/receiver loan.
    fixed = _fixed_bytes(channels)
    species = len(graph._species)
    target = min(target, species, 65535, (size.budget_bytes // 1024 - fixed) // _COLUMN_BYTES)
    if size.rows < 1024 or target <= size.senders:
        return size
    rows = size.budget_bytes // (fixed + target * _COLUMN_BYTES)
    return window_size(active, min(rows, size.rows), species, channels, size.budget_bytes)


def gate_workspace(spec, nodes, species, channels, edges):
    """Net bytes freed by retiring the first materialized gate chunk.

    Count physical half bonds in the old layer view, not incidences or
    the graph's full edge count. Take no credit for old projection
    scratch, cached gates beyond that chunk or hidden-table activations.
    """
    chunk = 4 * min(edges, spec["page_edges"]) * spec["gate"].size(0)
    # Include contiguous copies of the four (2*l+1)^2 angular maps.
    weights = 4 * (4 * channels * 64 * species + 1 + 9 + 25 + 49)
    wider_output = 4 * nodes * max(0, 16 * channels - spec["plan"]["odim"])
    return max(0, chunk - weights - wider_output)


def prefix_graph(graph, view, active):
    """Reuse the direct message's half_prefix view, with no new CSR.

    half_prefix keeps every bond touching a receiver below active and
    preserves interleaved incidence order. Thus the sender-type prefix
    is unchanged even though edge IDs in view._incidences are local.
    _message_pointer ends at that common prefix, excluding halo rows.
    """
    return SimpleNamespace(device=graph.device, num_atoms=graph.num_atoms,
        num_bonds=view.edge_ids.numel(), _owned_nodes=active, _species=graph._species, _frozen_local=False,
        _pointer=view._message_pointer, _incidences=view._incidences,
        _sender_type=graph._sender_type)


def enabled(graph):
    policy = getenv("HPX_OMAT_FIRST_WINDOWS", "1")
    if policy not in ("0", "1"):
        raise ValueError("HPX_OMAT_FIRST_WINDOWS must be 0 or 1")
    # The existing one-to-three sender kernel keeps its register-resident path.
    return policy == "1" and graph.num_atoms > 0 and len(graph._species) > 3


def prepare(graph, page, specs, weights, odd, *, active=None, gate_bytes=None):
    if not enabled(graph):
        return None
    if len(specs) != 4 or len(weights) != 4:
        return None
    c, species = weights[0].size(0), len(graph._species)
    if (graph._sender_type is None or graph._sender_type.dtype != torch.int32
            or any(ell != i or q.shape != (2*i+1, 2*i+1)
                   or w.shape != (c, 64*species) or q.dtype != torch.float32
                   or w.dtype != torch.float32 or q.requires_grad or w.requires_grad
                   for i, ((_, ell, q), w) in enumerate(zip(specs, weights, strict=True)))):
        return None
    limit = min(256 << 20, torch.cuda.get_device_properties(graph.device).total_memory // 128)
    budget = min(limit, int(getenv("HPX_OMAT_FIRST_WORKSPACE_BYTES", str(limit))))
    if active is None:
        active = getattr(graph, "_owned_nodes", graph.num_atoms)
    size = bounded_size(active, page, species, c, budget, gate_bytes=gate_bytes)
    if size is None or not size.rows:
        return None
    local = _local_window(graph, active, c, size)
    return FirstWindows(graph, tuple(q.contiguous() for _, _, q in specs), weights, odd, local,
                        table_loan=gate_bytes is None, prefix_size=size)


@triton.jit
def _transfer(P, ORDER, Q, FLAT, S0, S1, PAGE, BASE, C: tl.constexpr, START: tl.constexpr,
              M: tl.constexpr, REVERSE: tl.constexpr, B: tl.constexpr):
    # P is a contiguous [rows * M,C] slice in a receiver subpage. FLAT
    # remains in the original node page's layout, including degree-major
    # circuit inputs. Gradient views can have non-unit or zero strides.
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, B)
    packed = P + row * (M*C) + c
    if Q is None:
        for j in tl.static_range(M):
            k = ((START*PAGE + (BASE+row)*M + j)*C + c)
            ptr = FLAT + (k // (16*C))*S0 + (k % (16*C))*S1
            if REVERSE:
                tl.store(packed + j*C, tl.load(ptr, c<C, 0.), c<C)
            else:
                tl.store(ptr, tl.load(packed + j*C, c<C, 0.), c<C)
    else:
        node = tl.load(ORDER + row)
        flat = FLAT + node*S0 + (START*C + c*M)*S1
        for j in tl.static_range(M):
            acc = tl.full((B,), 0., tl.float32)
            for k in tl.static_range(M):
                if REVERSE:
                    x = tl.load(flat+k*S1, c<C, 0.)
                    q = tl.load(Q+j*M+k)
                else:
                    x = tl.load(packed+k*C, c<C, 0.)
                    q = tl.load(Q+k*M+j)
                acc += x*q
            if REVERSE:
                tl.store(packed+j*C, acc, c<C)
            else:
                tl.store(flat+j*S1, acc, c<C)


def _receiver_chunks(rows, cap):
    """Return bounded slices in the existing degree circuit's species order."""
    groups, indices, used = [], [], 0
    for element, index in rows:
        offset = 0
        while offset < index.numel():
            count = min(cap-used, index.numel()-offset)
            groups.append((element, used, used+count))
            indices.append(index[offset:offset+count])
            offset += count
            used += count
            if used == cap:
                yield groups, indices
                groups, indices, used = [], [], 0
    if used:
        yield groups, indices


class FirstWindows:
    """Immutable projection metadata. Workspace and receiver orders are call-local."""

    def __init__(self, graph, projections, weights, odd, size, *, table_loan, prefix_size=None):
        self.graph, self.projections, self.weights = graph, projections, weights
        self.odd, self.size = odd, size
        self.channels = weights[0].size(0)
        self.species = len(graph._species)
        self.table_loan = table_loan
        self.prefix_size = size if prefix_size is None else prefix_size

    def for_prefix(self, active):
        # A feature exchange may supply fewer owners than were present
        # when the graph was bound. Do not mutate an in-flight VJP plan.
        if not self.table_loan or active == 0 or active == self.graph.num_atoms:
            return self
        size = self.prefix_size
        if active < size.rows:
            size = bounded_size(active, size.rows, self.species, self.channels, size.budget_bytes)
        if size == self.size:
            return self
        if size is None:
            return None
        return FirstWindows(self.graph, self.projections, self.weights, self.odd, size,
                            table_loan=True)

    def __call__(self, harmonics, radial, interval, bank, *, active, output_rows=None, cached=None, folded=None):
        if output_rows is None:
            output_rows = active
        if not 0 <= active <= output_rows <= self.graph.num_atoms:
            raise ValueError("Invalid OMat receiver prefix")
        if (harmonics.shape != (self.graph.num_bonds,16) or harmonics.dtype != torch.float32
                or radial.dtype != torch.float32 or harmonics.device != self.graph.device
                or radial.device != harmonics.device or not harmonics.is_contiguous()
                or harmonics.data_ptr() % 16 or not radial.is_contiguous()
                or torch.is_autocast_enabled("cuda") or torch.backends.cuda.matmul.allow_tf32):
            raise ValueError("Expected contiguous native FP32 OMat moments")
        if bank is None:
            if interval is not None or radial.shape != (self.graph.num_bonds,64):
                raise ValueError("Expected 64 live radial hidden channels")
        elif (bank.degree not in (3,5,7) or bank.first.shape[-2:] != (bank.degree+1,64)
              or radial.numel() != self.graph.num_bonds or interval.shape != radial.shape
              or interval.dtype != torch.int32 or interval.device != harmonics.device
              or not interval.is_contiguous() or not bank.first.is_contiguous()):
            raise ValueError("Incompatible first OMat radial table")
        return _WindowMessage.apply(radial, interval, harmonics, self, bank, active, output_rows, cached, folded)

    def _layout(self, packed, temp, flat, order, base, groups, folded, reverse):
        n, c = order.numel(), self.channels
        degree_pages = getattr(folded, "degree_pages", False)
        for ell, q in enumerate(self.projections):
            m, start = 2*ell+1, ell*ell
            target = packed.narrow(0, start*n, m*n)
            stage = target if folded is None else temp[:m*n]
            args = (stage, order, None if degree_pages else q, flat, *flat.stride(), len(flat),
                    base, c, start, m, reverse, triton.next_power_of_2(c))
            if reverse:
                _transfer[(n,)](*args, num_warps=4)
            if folded is not None:
                # Keep the selector before normalization, applying it once to
                # the sum over senders. This avoids a quadratic folded bank.
                selector = folded.stage.layer.message_selector.weights[str(ell)]
                for element, begin, end in groups:
                    sl = slice(begin*m, end*m)
                    if reverse:
                        torch.mm(stage[sl], selector[element], out=target[sl])
                    else:
                        torch.mm(target[sl], selector[element].T, out=stage[sl])
            if not reverse:
                _transfer[(n,)](*args, num_warps=4)

    def _chunk(self, graph, h, radial, interval, bank, flat, folded, start, order, base, groups, dr, dy):
        reverse = dr is not None
        n, c = order.numel(), self.channels
        packed = h.new_empty(n*16,c)
        temp = None if folded is None else h.new_empty(n*7,c)
        if reverse:
            self._layout(packed, temp, flat, order, base, groups, folded, True)
        if bank is None:
            # Live hidden activations use the same CSR, parity and channel
            # reduction. The degree-zero kernel returns dHidden, not dr.
            degree, table = 0, radial
            coord, idx = radial.view(-1)[:0], graph._sender_type[:0]
        else:
            degree, table, coord, idx = bank.degree, bank.first, radial, interval
        ext = _extension(degree, self.odd)
        buffer = h.new_empty(n*16*self.size.senders*64)
        for sender in range(0, self.species, self.size.senders):
            span = min(self.size.senders, self.species-sender)
            width = 64*span
            values = buffer[:n*16*width].view(n,16,span,64)
            args = (table,h,graph._pointer,graph._incidences,graph._sender_type,order,
                    coord,idx,values,start)
            if not reverse:
                ext.grouped_forward_window(*args, True, sender)
            for ell,w in enumerate(self.weights):
                begin, count = n*ell*ell, n*(2*ell+1)
                source = values.view(-1,width).narrow(0,begin,count)
                target = packed.narrow(0,begin,count)
                weight = w.narrow(1,64*sender,width)
                if reverse:
                    torch.mm(target,weight,out=source)
                elif sender == 0:
                    torch.mm(source,weight.T,out=target)
                else:
                    target.addmm_(source,weight.T)
            if reverse:
                ext.grouped_reverse_window(*args,dr,dy,False,sender)
        if not reverse:
            self._layout(packed, temp, flat, order, base, groups, folded, False)

    def apply(self, h, radial, interval, bank, flat, active, folded, dr=None, dy=None):
        if not active:
            return
        cap = self.size.rows
        if folded is None:
            order = torch.arange(min(cap,active), device=h.device, dtype=torch.long)
            for start in range(0,active,cap):
                stop = min(active,start+cap)
                self._chunk(self.graph,h,radial,interval,bank,flat[start:stop],None,start,
                            order[:stop-start],0,None,dr,dy)
        else:
            for sl,rows in folded.stage.pages.values():
                base = 0
                for groups,indices in _receiver_chunks(rows,cap):
                    order = indices[0] if len(indices)==1 else torch.cat(indices)
                    self._chunk(self.graph,h,radial,interval,bank,flat[sl],folded,sl.start,
                                order,base,groups,dr,dy)
                    base += order.numel()
                    del order


class _WindowMessage(torch.autograd.Function):
    @staticmethod
    def forward(ctx, radial, interval, h, plan, bank, active, output_rows, cached, folded):
        if cached is None:
            out = h.new_empty(output_rows,16*plan.channels)
            out[active:].zero_()
            plan.apply(h,radial,interval,bank,out,active,folded)
        else:
            out = cached
        ctx.save_for_backward(radial,interval,h)
        ctx.plan, ctx.bank, ctx.active, ctx.folded = plan, bank, active, folded
        return out

    @staticmethod
    def backward(ctx, gradient):
        if torch.is_grad_enabled():
            raise RuntimeError("Frozen OMat moments support first derivatives")
        radial,interval,h = ctx.saved_tensors
        dr,dy = torch.zeros_like(radial),torch.zeros_like(h)
        ctx.plan.apply(h,radial,interval,ctx.bank,gradient,ctx.active,ctx.folded,dr,dy)
        return dr,None,dy,*(None,)*6
