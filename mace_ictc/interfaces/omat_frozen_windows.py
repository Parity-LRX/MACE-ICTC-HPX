# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Bounded projection and receiver scheduling for complete frozen OMat graphs."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch
import triton

from .frozen_policy import getenv
from .omat_first_windows import FirstWindow, FirstWindows, _COLUMN_BYTES, _fixed_bytes, _transfer
from .omat_grouped_moments import _extension


@dataclass(frozen=True)
class WindowSchedule:
    size: FirstWindow
    resident_bytes: int
    terminal_rows: int


def schedule(n, page, species, channels, budget, *, fold, order):
    """Debit every persistent tensor from both live sets where it coexists."""
    if not (fold or order) or min(n, page, species, channels, budget) <= 0:
        return None
    # Each of four projections can acquire one [C, 64*S] matrix per receiver
    # species. Test this cost before allocating any of the quadratic bank.
    resident = (4*4*channels*64*species**2 if fold else 0) + (8*n if order else 0)
    # Keep a single-degree transfer buffer for noncontiguous reverse seeds.
    fixed = 8+4*7*channels if fold else _fixed_bytes(channels)
    per_row = fixed+species*_COLUMN_BYTES
    rows = min(n, page, (budget-resident)//per_row)
    if rows < 1024:
        return None
    # Rebalance the original terminal work pages after charging the bank.
    stride = 4*42*channels
    limit = min(page, 32768, 15*n//42)
    pages = (n+limit-1)//limit
    old = (n+pages-1)//pages
    reduced = old - (resident+stride-1)//stride
    if reduced < 1024:
        return None
    pages = (n+reduced-1)//reduced
    cap = (n+pages-1)//pages
    size = FirstWindow(rows, species, resident+per_row*rows, budget)
    return WindowSchedule(size, resident, cap)


class _FoldedWindows(FirstWindows):
    """Use one all-sender GEMM per receiver group in the degree page."""

    def _chunk(self, graph, h, radial, interval, bank, flat, folded, start, order, base, groups, dr, dy):
        n, c, width = order.numel(), self.channels, 64*self.species
        values = h.new_empty(n,16,self.species,64)
        ext = _extension(bank.degree, self.odd)
        args = (bank.first,h,graph._pointer,graph._incidences,graph._sender_type,order,
                radial,interval,values,start)
        reverse = dr is not None
        if not reverse:
            ext.grouped_forward_window(*args, True, 0)
        moments = values.view(-1, width)
        nodes = flat.view(-1,c) if flat.is_contiguous() else None
        scratch = h.new_empty(n*7,c) if nodes is None else None
        for ell, maps in enumerate(self.folded_weights):
            m, first = 2*ell+1, ell*ell
            if nodes is None:
                transfer = (scratch, order, None, flat, *flat.stride(), len(flat),
                            base, c, first, m, reverse, triton.next_power_of_2(c))
                if reverse:
                    _transfer[(n,)](*transfer, num_warps=4)
                target = scratch
            else:
                target = nodes.narrow(0, first*len(flat)+base*m, n*m)
            source = moments.narrow(0, first*n, n*m)
            for z, begin, end in groups:
                sl = slice(begin*m,end*m)
                if reverse:
                    torch.mm(target[sl], maps[z], out=source[sl])
                else:
                    torch.mm(source[sl], maps[z].T, out=target[sl])
            if nodes is None and not reverse:
                _transfer[(n,)](*transfer, num_warps=4)
        if reverse:
            ext.grouped_reverse_window(*args, dr, dy, False, 0)


@torch.no_grad()
def install(folded, table, owner):
    """Only private folded and terminal stages may use the extra constants."""
    original = folded.windows
    if (original is None or not original.table_loan or not folded.degree_pages
            or not table.frozen_local or not owner.frozen_local or table.layer_atoms is not None
            or original.size.senders != original.species or original.channels != 128
            or getenv("HPX_OMAT_TERMINAL_DEGREE", "0") != "1"):
        return
    from .omat_node_vjp import FrozenOMatNodeVJP

    n, last = table.graph.num_atoms, table.stages[1]
    node = getattr(last, "frozen_vjp", None)
    # A terminal opt-out removes the workspace that pays for the constants.
    if (not isinstance(node, FrozenOMatNodeVJP) or not node.fused_normalization or not node.fused_readout
            or node.linear or node.channels != 128 or not isfinite(node.average) or node.average <= 0
            or node.plan["input_size"] != 16 or tuple(node.plan["sizes"]) != (1,)
            or node.plan["final"]["sizes"][3] != 1 or 0 not in last.pages):
        return
    joint = table.parts[0][0]
    if (folded.output_rows != n or not getattr(joint, "wide_reverse", False)
            or any(stage.owned_nodes != n or stage.energy_nodes != n or len(stage.species) != n
                   for stage in (folded.stage, last))):
        return
    fold = getenv("HPX_OMAT_WINDOW_FOLD", "0") == "1"
    order = (getenv("HPX_OMAT_RECEIVER_ORDER", "0") == "1"
             and getattr(joint, "receiver_order_args", None) is not None)
    plan = schedule(n, folded.page, original.species, original.channels, original.size.budget_bytes,
                    fold=fold, order=order)
    if plan is None:
        return
    cls = _FoldedWindows if fold else FirstWindows
    windows = cls(table.graph, original.projections, original.weights, original.odd, plan.size,
                  table_loan=True, prefix_size=original.prefix_size)
    if fold:
        selector = folded.stage.layer.message_selector.weights
        windows.folded_weights = tuple({z: selector[str(ell)][z] @ w for z, _ in owner.rows}
                                       for ell, w in enumerate(original.weights))
    if order:
        from .omat_receiver_order import ordered_joint

        last.ordered_joint = ordered_joint(joint, last.species, plan.terminal_rows)
    folded.windows = windows
    last.window_schedule = plan
