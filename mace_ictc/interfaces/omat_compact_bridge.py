# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Frozen OMat bridge with one angular map and four strided channel maps.

Store the scalar and three vector components as four C-wide planes per node.
This keeps the scalar readout unchanged and lets the second layer's projection
and its transpose use the same component layout without an interleaving pass.
"""

from copy import copy
from math import fsum, isfinite
import weakref

import torch
import triton
import triton.language as tl

from .omat_degree_nodes import _DegreeNodeVJP, _kernel, _replace
from .omat_frozen_bridge import _Bridge, _First
from .omat_normalized_circuit import _source as _normalized_source


_C = 128


def _composed_basis(first_q, basis):
    """Compose the two stored angular factors once, retaining every coefficient."""
    if len(basis) != 16 or any(len(row) != 16 for row in basis):
        return None
    fixed = first_q.detach().cpu().tolist()
    if not all(isfinite(v) for v in fixed) or not all(isfinite(v) for row in basis for v in row):
        return None
    # Row convention r A B. Each product of two FP32 constants is exactly
    # representable in binary64. Round the sums to FP32 before code generation.
    product = []
    offset = 0
    for ell in range(4):
        start, m = ell * ell, 2 * ell + 1
        product.extend([fsum(fixed[offset + k*m + t] * basis[start + t][j] for t in range(m))
                        for j in range(16)] for k in range(m))
        offset += m*m
    q = torch.tensor(product, dtype=torch.float32, device="cpu").tolist()
    if any(not isfinite(v) or (v == 0. and old != 0.)
           for row, original in zip(q, product, strict=True)
           for v, old in zip(row, original, strict=True)):
        return None
    return tuple(tuple(row) for row in q)


def _source(plan, basis):
    """Use the original normalized circuit with the composed input basis.

    The two FP32 normalization multiplies now precede the single basis map.
    Its transpose supplies both the density derivative and the input VJP.
    This changes rounding relative to the two separately applied matrices.
    """
    source = _normalized_source(dict(plan, basis_input=basis))
    # Keep the degree executor's kernel signature. Q has already been folded.
    source = _replace(source, "IDX,Y,RHO,DRHO,N,", "IDX,Y,RHO,DRHO,RANK,Q,N,")
    source = _replace(source, "    scale=_mul(inv,AVG)",
                      "    scale=_mul(inv,AVG)\n"
                      "    sorted_row=tl.load(RANK+tl.program_id(0).to(tl.int64))")
    for ell in range(4):
        start, m = ell * ell, 2 * ell + 1
        packed = [f"({start}*N+sorted_row*{m}+{j})*C+c" for j in range(m)]
        loads = [f"first{start+k}=tl.load(X+{a},valid,0.)" for k, a in enumerate(packed)]
        for j in range(m):
            i = start + j
            old = f"n*C*16+{start}*C+c*{m}+{j}"
            forward = loads.copy() if j == 0 else []
            forward.append(f"raw{i}=first{i}")
            source = _replace(source, f"raw{i}=tl.load(X+{old},valid,0.)",
                              "\n    ".join(forward))
            normalized = f"_mul(_mul(dn{i},scale),1./AVG)"
            reverse = [f"dfirst{i}={normalized}"]
            if j == m - 1:
                for k in range(m):
                    reverse.append(f"rotated=dfirst{start+k}")
                    reverse.append(f"tl.store(Y+{packed[k]},rotated,valid)")
            source = _replace(source, f"tl.store(Y+{old},{normalized},valid)",
                              "\n        ".join(reverse))
    # The output order and the incoming cotangent order must agree.
    for j in range(3):
        old = f"n*C*4+1*C+c*3+{j}"
        new = f"n*C*4+{j+1}*C+c"
        for expr in ("tl.store(Y+", "tl.load(G+"):
            source = _replace(source, expr + old + ",", expr + new + ",")
    return source


@triton.jit
def _add_scalar(Y, BIAS, SPECIES, C: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, C)
    address = Y + n*(4*C) + i
    z = tl.load(SPECIES + n)
    tl.store(address, tl.load(address) + tl.load(BIAS + z*C + i))


class _Planes:
    """Four strided FP32 products between node-major [N,4,C] states."""

    def __init__(self, mapping):
        self.matrices, self.bias = mapping.matrices, mapping.bias
        self.channels = _C
        self.input_order = self.output_order = 1

    def apply(self, x, species, *, adjoint=False):
        n = len(x)
        if (x.shape != (n, 4*_C) or x.dtype != torch.float32 or x.device != self.matrices[0].device
                or species.shape != (n,) or species.device != x.device or species.dtype != torch.long
                or not species.is_contiguous() or torch.is_autocast_enabled("cuda")):
            raise ValueError("Expected a frozen FP32 OMat component-major bridge state")
        y = x.new_empty(n, 4*_C)
        if n:
            # Accept strided cotangents. Each product writes a disjoint plane.
            for j in range(4):
                w = self.matrices[int(j != 0)]
                src = x.narrow(1, j*_C, _C)
                out = y.narrow(1, j*_C, _C)
                torch.mm(src, w if adjoint else w.T, out=out)
            if not adjoint and self.bias is not None:
                _add_scalar[(n,)](y, self.bias, species, _C, num_warps=4)
        return y


def _supported(bridge):
    if (not isinstance(bridge, _Bridge) or getattr(bridge, "component_major", False)
            or not getattr(bridge.folded, "degree_pages", False)
            or torch.is_autocast_enabled("cuda") or torch.version.hip):
        return False
    graph = getattr(bridge.folded, "graph", None)
    if graph is None:
        return False
    n = graph.num_atoms
    if (getattr(graph, "_frozen_local", True) is not True
            or getattr(graph, "_capacity_layer_atoms", None) is not None
            or getattr(graph, "_owned_nodes", n) != n or bridge.folded.output_rows != n
            or any(stage.owned_nodes != n or stage.energy_nodes != n for stage in
                   (bridge.folded.stage, bridge.last))):
        return False
    first = bridge.folded.stage.frozen_vjp
    donor = getattr(getattr(first, "_circuit", None), "__self__", None)
    if (not isinstance(first, _First) or type(donor) is not _DegreeNodeVJP
            or first.channels != _C or not first.selector_folded or not first.fused_normalization
            or not bridge.last.frozen_vjp.fused_readout or donor.first_q.shape != (84,)
            or donor.plan["input_size"] != 16 or tuple(donor.plan["sizes"]) != (1, 3)
            or donor.plan["final"]["sizes"][3] != 4):
        return False
    mapping = bridge.projection
    if (mapping.implementation != "cublas" or mapping.input_order != 0 or mapping.output_order != 1
            or len(mapping.matrices) != 2 or any(w.shape != (_C, _C) for w in mapping.matrices)):
        return False
    tensors = (donor.first_q, *mapping.matrices)
    if mapping.bias is not None:
        if mapping.bias.shape != (first.bank.size(0), _C):
            return False
        tensors += (mapping.bias,)
    return all(t.is_cuda and t.device == first.bank.device and t.dtype == torch.float32
               and not t.requires_grad and t.is_contiguous() for t in tensors)


@torch.no_grad()
def specialize_bridge(bridge):
    """Return a private complete-local specialization or the original bridge."""
    if not _supported(bridge):
        return bridge
    donor = copy(bridge.folded.stage.frozen_vjp._circuit.__self__)
    basis = _composed_basis(donor.first_q, donor.plan["basis_input"])
    if basis is None:
        return bridge
    try:
        code = _source(donor.plan, basis)
    except (ValueError, RuntimeError):
        # A different circuit generator layout keeps its original executor.
        return bridge
    donor.first_kernel = _kernel(code)
    # Keep the original folded executor and every ordinary fallback unchanged.
    result = copy(bridge)
    result.folded = copy(bridge.folded)
    stage = result.folded.stage = copy(bridge.folded.stage)
    first = stage.frozen_vjp = copy(stage.frozen_vjp)
    first.stage = donor.stage = weakref.proxy(stage)
    first._input, first._circuit = donor._input, donor._circuit
    first.first_kernel = donor.first_kernel
    result.projection = _Planes(bridge.projection)
    result.component_major = True
    result.first_q_variant = "compose"
    return result
