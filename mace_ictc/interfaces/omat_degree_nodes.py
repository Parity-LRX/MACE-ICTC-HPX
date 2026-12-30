# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Frozen OMat first projection in page-local degree-major order.

For degree l the page holds a [N*(2*l+1), 128] matrix in species order.
The first circuit reads this layout and its VJP writes the same layout.
All other node arrays, including energies and densities, stay in node order.
"""

from __future__ import annotations

from functools import lru_cache
import importlib.util
from math import isfinite
import os
from pathlib import Path
import sys
import tempfile

import torch

from .omat_first_fused import FoldedFirstMessage, _order
from .omat_node_vjp import FrozenOMatNodeVJP
from .omat_normalized_circuit import _source as _normalized_source


def _replace(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Unexpected frozen OMat circuit boundary {old!r}")
    return source.replace(old, new)


def _source(plan):
    """Retain the normalization, species bank and generated CG polynomial."""
    source = _normalized_source(plan)
    source = _replace(source, "IDX,Y,RHO,DRHO,N,", "IDX,Y,RHO,DRHO,RANK,Q,N,")
    source = _replace(source, "    scale=_mul(inv,AVG)",
                      "    scale=_mul(inv,AVG)\n"
                      "    sorted_row=tl.load(RANK+tl.program_id(0).to(tl.int64))")
    qbase = 0
    for ell in range(4):
        start, m = ell * ell, 2 * ell + 1
        # As in _rotate_rows, use the original FP32 matrix, including tiny
        # coefficients and explicit zeros. Do not combine it with the later
        # basis change across the two rounded normalization multiplies.
        packed = [f"({start}*N+sorted_row*{m}+{j})*C+c" for j in range(m)]
        loads = [f"first{start+k}=tl.load(X+{a},valid,0.)" for k, a in enumerate(packed)]
        for j in range(m):
            i = start + j
            old = f"n*C*16+{start}*C+c*{m}+{j}"
            forward = loads.copy() if j == 0 else []
            forward.append(f"raw{i}=tl.full((BLOCK,),0.,tl.float32)")
            forward.extend(f"raw{i}+=first{start+k}*tl.load(Q+{qbase+k*m+j})"
                           for k in range(m))
            source = _replace(source, f"raw{i}=tl.load(X+{old},valid,0.)",
                              "\n    ".join(forward))
            # The existing generated transpose has already produced dn_i in
            # natural order. Finish d(normalization) before Q^T. The density
            # reduction continues to use the original dn_i and pre_i.
            normalized = f"_mul(_mul(dn{i},scale),1./AVG)"
            reverse = [f"dfirst{i}={normalized}"]
            if j == m - 1:
                for k in range(m):
                    reverse.append("rotated=tl.full((BLOCK,),0.,tl.float32)")
                    reverse.extend(f"rotated+=dfirst{start+t}*tl.load(Q+{qbase+k*m+t})"
                                   for t in range(m))
                    reverse.append(f"tl.store(Y+{packed[k]},rotated,valid)")
            source = _replace(source, f"tl.store(Y+{old},{normalized},valid)",
                              "\n        ".join(reverse))
        qbase += m * m
    return source


@lru_cache(maxsize=16)
def _kernel(source):
    # Triton reads the generated Python source when compiling a specialization.
    root = Path(os.environ.get("TRITON_CACHE_DIR", Path.home() / ".triton/cache"))
    folder = root / "independent_circuits"
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, prefix="omat_degree_",
                                     suffix=".py", delete=False) as file:
        file.write(source)
        path = Path(file.name)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.circuit


class _DegreeNodeVJP(FrozenOMatNodeVJP):
    """Same readout, SC, and residual as the folded executor, new boundary."""

    def __init__(self, original, projections, ranks):
        # The original stage reference is already a weak proxy to the private
        # folded stage. Retain no reference to the parent message or table.
        self.__dict__.update(vars(original))
        self.first_q = torch.cat([q.view(-1) for q in projections])
        self.ranks = ranks
        self.first_kernel = _kernel(_source(self.plan))
        self.fused_normalization = True

    def _input(self, message, density, rows):
        # Carry the page permutation alongside rho for this invocation only.
        return message, (density, self.ranks[id(rows)])

    def _circuit(self, features, species, density=None, grad=None):
        rho, rank = density
        n, c = len(features), self.channels
        if (features.shape != (n, 16*c) or not features.is_contiguous()
                or species.shape != (n,) or rho.shape != (n, 1) or rank.shape != (n,)
                or any(t.dtype != torch.float32 or t.device != self.bank.device
                       for t in (features, rho))
                or species.dtype != torch.int64 or not species.is_contiguous()
                or species.device != self.bank.device):
            raise ValueError("Expected a complete frozen OMat first degree page")
        reverse = grad is not None
        width = c * self.plan["final"]["sizes"][3]
        if reverse and (grad.shape != (n, width) or grad.dtype != features.dtype
                        or grad.device != features.device):
            raise ValueError("Incompatible OMat first degree cotangent")
        result = torch.empty_like(features) if reverse else features.new_empty(n, width)
        drho = rho.new_empty(n, 1) if reverse else None
        if n:
            g = grad.contiguous() if reverse else features
            self.first_kernel[(n,)](features, self.bank, g, features, self.bank, species,
                result, rho, drho, rank, self.first_q, n, c, rho.stride(0), self.average,
                int(reverse), False, False, c, False, num_warps=4, enable_fp_fusion=True)
        return (result, drho) if reverse else result


class DegreeFirstMessage(FoldedFirstMessage):
    """Opt in to degree-major pages only on the private folded first stage."""

    @torch.no_grad()
    def __init__(self, table, owner):
        super().__init__(table, owner)
        self.degree_pages = False
        op = self.stage.frozen_vjp
        if (not self.packed or type(op) is not FrozenOMatNodeVJP
                or not op.linear or not op.selector_folded or self.channels != 128
                or op.plan["input_size"] != 16 or len(self.projections) != 4
                or not isfinite(op.average) or op.average <= 0.
                or not op.bank.is_cuda or torch.version.hip or not op.bank.is_contiguous()
                or any(t.requires_grad or t.dtype != torch.float32 or t.device != op.bank.device
                       for t in (op.bank, *self.projections))):
            return
        ranks = {}
        for sl, rows in self.stage.pages.values():
            # rows belongs to the immutable stage. Its identity is shared by
            # _page and project, including when a page omits entire species.
            order = _order(rows)
            n = sl.stop - sl.start
            if (order.shape != (n,) or order.dtype != torch.int64
                    or order.device != op.bank.device or n >= 2**31 // self.channels):
                return
            rank = torch.empty(n, device=order.device, dtype=torch.int64)
            rank.scatter_(0, order, torch.arange(n, device=order.device))
            ranks[id(rows)] = rank
        self.ranks = ranks
        self.stage.frozen_vjp = _DegreeNodeVJP(op, self.projections, ranks)
        self.degree_pages = True
        if self.windows is not None:
            from .omat_frozen_windows import install

            install(self, table, owner)

    def project(self, values, flat, rows, order, *, reverse):
        if not self.degree_pages:
            return super().project(values, flat, rows, order, reverse=reverse)
        n, c, width = len(values), self.channels, self.species * 64
        rank = self.ranks[id(rows)]
        if (values.shape != (n, 16, self.species, 64) or not values.is_contiguous()
                or flat.shape != (n, 16*c) or not flat.is_contiguous() or len(rank) != n):
            raise ValueError("Expected a contiguous OMat first projection page")
        moments = values.view(-1, width)
        nodes = flat.view(-1, c)
        for degree, bank in enumerate(self.weights):
            m = 2 * degree + 1
            begin = n * degree * degree
            for z, index in rows:
                end = begin + index.numel() * m
                if reverse:
                    torch.mm(nodes[begin:end], bank[z], out=moments[begin:end])
                else:
                    torch.mm(moments[begin:end], bank[z].T, out=nodes[begin:end])
                begin = end
        # The CSR-only transpose ignores this existing read-only view.
        return rank if reverse else None
