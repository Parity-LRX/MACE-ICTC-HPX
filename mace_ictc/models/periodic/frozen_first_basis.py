# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Optional first-layer transforms for frozen ordinary periodic inference.

The first radial table has one gate per degree and channel. Its scalar
factor and the half-bond parity sign commute with the magnetic projection
Q_l. Therefore sum_e(g_e H_e Q_l) B can use sum_e(g_e H_e) (Q_l B)
with the SC input basis B. The generated circuit transposes the same
composed basis in its VJP. Moving Q_l after the sum changes FP32 rounding.
"""

from copy import copy
from functools import lru_cache
from math import fsum, isfinite

import torch


def _composed_basis(first_q, basis, degree):
    """Form block_diag(Q_l) @ B, rounding each sum once to FP32."""
    size = (degree + 1)**2
    if (len(basis) != size or any(len(row) != size for row in basis)
            or first_q.shape != (sum((2*l+1)**2 for l in range(degree+1)),)
            or first_q.dtype != torch.float32 or first_q.requires_grad):
        return None
    fixed = first_q.detach().cpu().tolist()
    if not all(map(isfinite, fixed)) or not all(isfinite(v) for row in basis for v in row):
        return None
    # Products of stored FP32 constants are exactly representable in FP64.
    # Preserve tiny nonzero coefficients, including off-diagonal entries.
    product = []
    offset = 0
    for ell in range(degree+1):
        start, width = ell*ell, 2*ell+1
        for k in range(width):
            product.append([fsum(fixed[offset+k*width+t] * basis[start+t][j]
                                 for t in range(width)) for j in range(size)])
        offset += width*width
    rounded = torch.tensor(product, device="cpu", dtype=torch.float32).tolist()
    if any(not isfinite(v) or (v == 0. and exact != 0.)
           for row, original in zip(rounded, product, strict=True)
           for v, exact in zip(row, original, strict=True)):
        return None
    return tuple(tuple(row) for row in rounded)


@lru_cache(maxsize=None)
def _codegen_plan(pair, final, compact, basis, output):
    # factorized_circuit._kernel uses id(plan) in the generated module path.
    # Keep this tiny descriptor alive for the lifetime of each cached kernel.
    # Only the immutable code-generation constants are retained here.
    return dict(pair=None if pair is None else dict(entries=pair[0], sizes=pair[1]),
                final=dict(entries=final[0], sizes=final[1]), input_size=len(basis),
                compact_adjoints=compact, basis_input=basis, basis_output=output)


def prepare_first_basis(circuit, owner, first_q):
    """Return an independent first circuit for unrotated harmonics, or None.

    Call after ordinary frozen circuit preparation. The original circuit,
    SC owner, validated factorization and projected species bank are shared
    read-only. Callers keep the original path for restricted owner domains.
    """
    from ..factorized_circuit import _kernel
    from ..pure_cartesian_ictd_fix import ICTDBridgeUSymmetricContractionSO3
    from ..reference_u_residency import constant_key
    from .frozen_inference import _Circuit

    if (type(circuit) is not _Circuit or type(owner) is not ICTDBridgeUSymmetricContractionSO3
            or owner.training or any(p.requires_grad for p in owner.parameters())
            or owner.lmax not in (1, 2, 3) or owner.channels != circuit.channels
            or not isinstance(first_q, torch.Tensor) or first_q.device != circuit.bank.device
            or not first_q.is_cuda or circuit.bank.dtype != torch.float32
            or circuit.bank.requires_grad or torch.is_autocast_enabled("cuda")):
        return None
    cached = getattr(owner, "_factorized_u_cache", None)
    if (cached is None or cached[1] is None
            or cached[0] != constant_key(owner, first_q.device, torch.float32)):
        return None
    plan = cached[1]
    projected = getattr(owner, "_frozen_projected_bank", None)
    if projected is not None and (projected[0] is not plan or projected[3] is not circuit.bank):
        return None
    if (plan["input_size"] != (owner.lmax+1)**2
            or circuit.input_size != plan["input_size"] * circuit.channels
            or circuit.output_size != plan["final"]["sizes"][3] * circuit.channels
            or not circuit.bank.is_contiguous()
            or circuit.bank.shape[1:] != (circuit.channels, plan["final"]["sizes"][2])):
        return None
    composed = _composed_basis(first_q, plan["basis_input"], owner.lmax)
    if composed is None:
        return None
    pair, final = plan["pair"], plan["final"]
    derived = _codegen_plan(None if pair is None else (pair["entries"], pair["sizes"]),
                            (final["entries"], final["sizes"]),
                            bool(plan.get("compact_adjoints", False)), composed, plan["basis_output"])
    result = copy(circuit)
    result.kernel = _kernel(derived, species_banked=True, basis_fused=True)
    return result


def vector_harmonics_kernel(angular):
    """Select the existing four-wide L3 forward stores without changing the plan."""
    if (angular is None or angular.get("lmax") != 3 or angular.get("hdim") != 16
            or torch.version.hip or torch.is_autocast_enabled("cuda")):
        return None
    source = getattr(angular.get("kernel"), "src", None)
    if not isinstance(source, str):
        return None
    from ...interfaces.omat_angular import _kernel, tl

    return _kernel(source) if hasattr(tl, "join") else None
