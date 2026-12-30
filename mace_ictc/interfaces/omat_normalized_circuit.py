# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Frozen OMat contraction with its diagonal density normalization.

This is an inference-only source specialization. The shared trainable CG
generator is left untouched. One block owns all channels of one receiver so
that its density cotangent needs neither atomics nor a graph-sized tape.
"""
from __future__ import annotations

import importlib.util
from math import isfinite
import os
from pathlib import Path
import sys
import tempfile

import torch
import triton

from ..models.factorized_circuit import _generate, _sum


_KERNELS = {}


def _source(plan):
    """Keep the generated polynomial and replace only its boundary loads/stores."""
    size = plan["input_size"]
    if size != 16:
        raise ValueError("Normalized OMat circuit requires angular degrees zero through three")
    basis = plan["basis_input"], plan["basis_output"]
    source = _generate(plan["pair"], plan["final"], size,
        bool(plan.get("compact_adjoints", False)), species_banked=True, basis=basis)
    signature = "IDX,Y,N,C:tl.constexpr,MODE:tl.constexpr"
    if source.count(signature) != 1:
        raise RuntimeError("Unexpected frozen circuit signature")
    source = source.replace(signature,
        "IDX,Y,RHO,DRHO,N,C:tl.constexpr,RSTRIDE:tl.constexpr,AVG:tl.constexpr,MODE:tl.constexpr")
    header = ("from triton.language.extra.cuda import libdevice\n\n"
        "@triton.jit\n"
        "def _mul(x, y):\n"
        "    return tl.inline_asm_elementwise(\"mul.rn.f32 $0, $1, $2;\", \"=f,f,f\", "
        "[x,y], dtype=tl.float32, is_pure=True, pack=1)\n\n")
    marker = "\n@triton.jit\ndef circuit"
    if source.count(marker) != 1:
        raise RuntimeError("Unexpected generated circuit header")
    source = source.replace(marker, "\n" + header + "@triton.jit\ndef circuit")
    marker = "    n=row//C;c=row%C;valid=row<N*C"
    if source.count(marker) != 1:
        raise RuntimeError("Unexpected generated receiver indexing")
    source = source.replace(marker, marker + "\n"
        "    inv=libdevice.rcp_rn(tl.load(RHO+tl.program_id(0).to(tl.int64)*RSTRIDE)+1.)\n"
        "    scale=_mul(inv,AVG)")
    indices = []
    for ell in range(4):
        mag = 2 * ell + 1
        for j in range(mag):
            i = ell * ell + j
            address = f"n*C*16+{ell*ell}*C+c*{mag}+{j}"
            indices.append(address)
            old = (f"u{i}=tl.load(X+((n*16+{i})*C+c if PACKED==2 else "
                   f"(row*16+{i} if PACKED else {address})),valid,0.)")
            if source.count(old) != 1:
                raise RuntimeError("Unexpected generated circuit input")
            source = source.replace(old, f"raw{i}=tl.load(X+{address},valid,0.)\n"
                f"    pre{i}=_mul(raw{i},1./AVG)\n"
                f"    u{i}=_mul(pre{i},scale)")
    q = plan["basis_input"]
    for i, address in enumerate(indices):
        value = _sum(f"{float(q[i][j])!r}*d{j}" for j in range(size) if q[i][j] != 0.)
        old = (f"        tl.store(Y+((n*16+{i})*C+c if PACKED==2 else "
               f"(row*16+{i} if PACKED else {address})),{value},valid)")
        if source.count(old) != 1:
            raise RuntimeError("Unexpected generated circuit input cotangent")
        # The polynomial transpose remains in FP32. Each boundary multiply
        # uses the same separate rounding as the original normalization kernel.
        source = source.replace(old, f"        dn{i}={value}\n"
            f"        tl.store(Y+{address},_mul(_mul(dn{i},scale),1./AVG),valid)")
    # Insert the one-per-receiver density reduction immediately after the
    # final input cotangent, before the generator's bank-gradient branch.
    last_address = indices[-1]
    anchor = (f"        tl.store(Y+{last_address},"
              "_mul(_mul(dn15,scale),1./AVG),valid)\n")
    if source.count(anchor) != 1:
        raise RuntimeError("Unexpected final circuit cotangent")
    reduction = "\n".join(
        ["        density_terms=_mul(dn0,pre0)"] +
        [f"        density_terms=density_terms+_mul(dn{i},pre{i})" for i in range(1, size)] +
        ["        density_sum=tl.sum(density_terms,0)",
         "        density_grad=-_mul(_mul(density_sum,AVG),_mul(inv,inv))",
         "        tl.store(DRHO+tl.program_id(0),density_grad)"])
    source = source.replace(anchor, anchor + reduction + "\n")
    return source


def _kernel(plan):
    pair = plan["pair"]
    signature = (None if pair is None else (tuple(pair["sizes"]), pair["entries"]),
        tuple(plan["final"]["sizes"]), plan["final"]["entries"],
        plan["basis_input"], plan["basis_output"], bool(plan.get("compact_adjoints", False)))
    if signature in _KERNELS:
        return _KERNELS[signature]
    folder = Path(os.environ.get("TRITON_CACHE_DIR", Path.home()/".triton/cache"))/"independent_circuits"
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, prefix="omat_normalized_",
                                     suffix=".py", delete=False) as file:
        file.write(_source(plan))
        path = Path(file.name)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _KERNELS[signature] = module.circuit
    return module.circuit


def normalized_circuit(message, density, bank, species, plan, average, grad=None):
    """Evaluate a frozen polynomial or its message/density transpose."""
    n, c = len(message), bank.size(1)
    if (c != 128 or message.shape != (n, c * 16) or not message.is_contiguous()
            or message.dtype != torch.float32 or not message.is_cuda
            or density.shape != (n, 1) or (n > 0 and density.stride(1) != 1)
            or density.dtype != torch.float32 or density.device != message.device
            or bank.requires_grad or bank.dtype != torch.float32 or not bank.is_contiguous()
            or bank.device != message.device or species.shape != (n,)
            or species.dtype != torch.int64 or not species.is_contiguous()
            or species.device != message.device or not isfinite(average) or average <= 0):
        raise ValueError("Expected a frozen FP32 OMat receiver page")
    reverse = grad is not None
    if reverse and (grad.shape != (n, c * plan["final"]["sizes"][3])
                    or grad.dtype != message.dtype or grad.device != message.device):
        raise ValueError("Expected an FP32 OMat contraction cotangent")
    output = (torch.empty_like(message) if reverse else
              message.new_empty(n, c * plan["final"]["sizes"][3]))
    drho = density.new_empty(n, 1) if reverse else None
    if n:
        g = message if grad is None else grad.contiguous()
        _kernel(plan)[(n,)](message, bank, g, message, bank, species, output,
            density, drho, n, c, density.stride(0), float(average), int(reverse),
            False, False, c, False, num_warps=4, enable_fp_fusion=True)
    return (output, drho) if reverse else output
