# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""An optional one-pass last scalar contraction and readout for MH-1.

The scalar polynomial acts independently on each channel. Evaluate it and
its local derivative together, reduce its 16 hidden outputs, then scale the
stored derivatives by the channel seeds. No per-node Jacobian is spilled to
a global tensor. This changes FP32 reduction and multiplication order.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
import tempfile

import torch
from ..frozen_policy import getenv

from ...models.factorized_circuit import _literal, _sum
from .frozen_degree import _DegreeVJP, _block


_KERNELS = {}


def _source(pair, final):
    groups = {}
    prefixes = {}
    width = pair["sizes"][3]
    for a, b, _, left, coefficient in pair["entries"]:
        prefixes.setdefault(left, []).append((a, b, _literal(coefficient)))
    for left, right, path, output, coefficient in final["entries"]:
        assert output == 0
        groups.setdefault(left, []).append((right, path, _literal(coefficient)))

    source = [
        "import triton",
        "import triton.language as tl",
        "",
        "@triton.jit",
        "def terminal(X,A,W,T,B,E,DX,DB,N,SCALE:tl.constexpr,IN_PLACE:tl.constexpr=False):",
    ]

    def emit(expression):
        source.append("    " + expression)

    emit("n=tl.program_id(0).to(tl.int64)")
    emit("c=tl.arange(0,512)")
    emit("j=tl.arange(0,16)")
    for ell in range(4):
        m = 2*ell+1
        for k in range(m):
            i = ell*ell+k
            emit(f"r{i}=({ell*ell}*N+n*{m}+{k})*512+c")
            emit(f"x{i}=tl.load(X+r{i})")
            emit(f"d{i}=tl.full((512,),0.,tl.float32)")
    emit("x16=tl.full((512,),1.,tl.float32)")
    paths = final["sizes"][2]
    for k in range(paths):
        emit(f"w{k}=tl.load(A+c*{paths}+{k})")
    emit("value=tl.full((512,),0.,tl.float32)")
    for left, terms in groups.items():
        identity = left >= width
        lhs = f"x{left-width}" if identity else _sum(
            f"{coef}*x{a}*x{b}" for a, b, coef in prefixes[left])
        rhs = _sum(f"{coef}*w{path}*x{right}" for right, path, coef in terms)
        emit(f"u={lhs}")
        emit(f"v={rhs}")
        emit("value+=u*v")
        if identity:
            if left-width != 16:
                emit(f"d{left-width}+=v")
        else:
            for a, b, coef in prefixes[left]:
                emit(f"d{a}+={coef}*v*x{b}")
                emit(f"d{b}+={coef}*v*x{a}")
        for right, path, coef in terms:
            if right != 16:
                emit(f"d{right}+=u*({coef}*w{path})")
    emit("weight=tl.load(W+j[:,None]*512+c[None,:])")
    emit("hidden=tl.sum(weight*value[None,:],1)+tl.load(B+n*528+512+j)")
    emit("sig=tl.sigmoid(hidden)")
    emit("tail=tl.load(T+j)")
    emit("energy=(hidden*sig*SCALE).to(tl.float64)*tail.to(tl.float64)")
    emit("tl.store(E+n,tl.sum(energy,0))")
    emit("dh=(sig+hidden*sig*(1.-sig))*SCALE*tail")
    emit("if DB is not None:")
    emit("    tl.store(DB+n*528+512+j,dh)")
    emit("seed=tl.sum(weight*dh[:,None],0)")
    emit("if IN_PLACE:")
    emit("    tl.debug_barrier()")
    for i in range(16):
        emit(f"tl.store(DX+r{i},d{i}*seed)")
    return "\n".join(source)+"\n"


def _kernel(plan):
    pair, final = plan["pair"], plan["final"]
    key = (tuple(pair["sizes"]), pair["entries"], tuple(final["sizes"]), final["entries"])
    if key in _KERNELS:
        return _KERNELS[key]
    cache = Path(os.environ.get("TRITON_CACHE_DIR", Path.home() / ".triton/cache"))
    folder = cache / "independent_circuits"
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, prefix="mh1_terminal_",
                                     suffix=".py", delete=False) as file:
        file.write(_source(pair, final))
        path = Path(file.name)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _KERNELS[key] = module.terminal
    return module.terminal


def _pages(sample, c):
    """Two 16-component fields, shifted by the widest (l=3) block."""
    n = len(sample)
    storage = sample.new_empty((23, n, c))
    return storage[:16].view(n, 16, c), storage[7:].view(n, 16, c)


def _shift_linear(op, low, high, *, transpose):
    # Moving right, start at the rightmost degree. Moving left, start at
    # the leftmost. Each GEMM reads and writes disjoint storage, since
    # every block is at most seven components. The only overwritten rows
    # are from previously completed GEMMs on the current stream. Never
    # submit these four dependent operations as a grouped GEMM.
    src, dst = (high, low) if transpose else (low, high)
    c = op.channels
    for i in (range(4) if transpose else range(3, -1, -1)):
        start, _, mag = op.groups[i]
        x = _block(src, start, mag*c, c)
        y = _block(dst, start, mag*c, c)
        torch.mm(x, op.matrices[i][int(transpose)], out=y)


class _Terminal(_DegreeVJP):
    def __init__(self, original, warps):
        self.__dict__.update(vars(original))
        self.kernel = _kernel(self.stage.contraction.plan)
        self.transposed = self.last_weight.T.contiguous()
        self.warps = warps
        self.shift_workspace = getenv("HPX_MH1_SHIFT_WORKSPACE", "0") == "1"

    def vjp(self, message, density, previous, projected, sl, needed, dfeature=None,
            denergy=None, *, last=False):
        if (not last or dfeature is not None or denergy is not None or message.ndim != 3
                or not previous.is_contiguous() or previous.size(1) != 528):
            return super().vjp(message, density, previous, projected, sl, needed,
                               dfeature, denergy, last=last)
        if self.shift_workspace:
            residual = self._res(projected)
            gated, native = _pages(message, self.channels)
            self._gate(message, residual, density, gated, density, False)
            _shift_linear(self, gated, native, transpose=False)
        else:
            native, residual = self._pre(message, density, projected)
        bank = self.stage.contraction.bank
        energy = native.new_empty(len(message), dtype=torch.float64)
        # One program owns the entire node and computes its scalar energy
        # before storing the derivatives. Other nodes have disjoint rows.
        g = native if self.shift_workspace else torch.empty_like(native)
        dprevious = torch.zeros_like(previous) if needed[2] else None
        self.kernel[(len(message),)](
            native, bank, self.transposed, self.readout.tail, previous, energy, g, dprevious,
            len(message), self.readout.scale, self.shift_workspace,
            num_warps=self.warps, enable_fp_fusion=True)
        del native
        if self.shift_workspace:
            _shift_linear(self, gated, g, transpose=True)
            return energy, self._gate_vjp(message, density, residual, gated, needed, dprevious)
        return energy, self._pullback(message, density, residual, g, needed, dprevious)


def specialize_terminal(op, warps):
    plan = op.stage.contraction.plan
    bank = op.stage.contraction.bank
    pair, final = plan["pair"], plan["final"]
    if (op.channels != 512 or op.skip_start != 512 or op.skip_channels != 16
            or op.last_weight.shape != (512, 16) or op.readout.tail.numel() != 16
            or tuple(plan["sizes"]) != (1,) or pair is None
            or tuple(pair["sizes"][:3]) != (16, 16, 1)
            or final["sizes"][1] != 17 or final["sizes"][3] != 1
            or bank.shape != (1, 512, final["sizes"][2]) or not bank.is_contiguous()
            or any(x.requires_grad or x.dtype != torch.float32 or not x.is_cuda
                   for x in (bank, op.readout.tail, op.last_weight))):
        return op
    if warps not in (4, 8, 16):
        raise ValueError("Expected 4, 8 or 16 terminal warps")
    return _Terminal(op, warps)
