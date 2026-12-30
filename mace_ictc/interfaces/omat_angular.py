# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Four-component stores for the frozen OMat L3 direction harmonics.

Reuse the active Cartesian direction plan, including its FP32 polynomial
expressions, constants and first adjoint. Only the forward stores change.
"""

from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import re
import sys
import tempfile

import torch
import triton
import triton.language as tl

from ..models import generated_direction_harmonics as angular


def _vector_source(source):
    """Recognize the original generated layout before specializing its stores."""
    rows = [line.strip() for line in source.splitlines()]
    first = "e=tl.program_id(0).to(tl.int64)*BLOCK+tl.arange(0,BLOCK)"
    if rows.count(first) != 1 or "if MODE!=0:" not in rows:
        return None
    body = rows[rows.index(first):rows.index("if MODE!=0:")]
    stores = [re.fullmatch(r"tl\.store\(Y\+e\*16\+(\d+),(.+),valid\)", row)
              for row in rows if row.startswith("tl.store(Y")]
    if (not body or len(stores) != 16
            or any(not m or int(m[1]) != i for i, m in enumerate(stores))):
        return None
    body.append("lane=tl.arange(0,4)")
    for start in range(0, 16, 4):
        for j in range(start, start + 4):
            body.append(f"v{j}={stores[j][2]}")
        # join appends a dimension. Interleave even and odd components last,
        # so each contiguous vector is in the original angular order.
        a, b, c, d = (f"v{j}" for j in range(start, start + 4))
        body.append(f"pack=tl.join(tl.join({a},{c}),tl.join({b},{d}))")
        body.append("pack=tl.reshape(pack,(BLOCK,4))")
        body.append(f"tl.store(Y+e[:,None]*16+{start}+lane[None,:],pack,valid[:,None])")
    lines = ["import triton", "import triton.language as tl", "", "@triton.jit",
             "def omat_direction_vec4(N,Y,E,BLOCK:tl.constexpr):"]
    return "\n".join(lines + ["    " + line for line in body]) + "\n"


@lru_cache(maxsize=8)
def _kernel(source):
    code = _vector_source(source)
    if code is None:
        return None
    root = Path(os.environ.get("TRITON_CACHE_DIR", Path.home() / ".triton/cache"))
    folder = root / "omat_direction"
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, mode="w", prefix="hpx_direction_vec4_",
                                     suffix=".py", delete=False) as handle:
        handle.write(code)
        path = Path(handle.name)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.omat_direction_vec4


class _Direction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, direction, plan, kernel):
        ctx.plan = plan
        ctx.save_for_backward(direction, *plan["constants"])
        out = direction.new_empty((len(direction), 16))
        if len(direction):
            kernel[(triton.cdiv(len(direction), 256),)](
                direction.contiguous(), out, len(direction), 256,
                num_warps=4, enable_fp_fusion=True)
        return out

    @staticmethod
    def backward(ctx, gradient):
        if torch.is_grad_enabled():
            raise RuntimeError("Frozen OMat harmonics support inference first derivatives")
        direction, *_ = ctx.saved_tensors
        return angular._raw(direction, ctx.plan, 1, gradient), None, None


def harmonics(direction, lmax):
    """Called by the complete local frozen executor after its ownership checks."""
    if not direction.is_cuda or direction.dtype != torch.float32:
        return angular._native(direction, {"lmax": lmax})
    plan = angular._plan(direction, lmax)
    if plan is None:
        return angular._native(direction, {"lmax": lmax})
    if (lmax == 3 and plan["hdim"] == 16 and direction.ndim == 2
            and direction.size(1) == 3 and hasattr(tl, "join") and not torch.version.hip
            and not torch.is_autocast_enabled("cuda")):
        source = getattr(plan["kernel"], "src", None)
        kernel = _kernel(source) if isinstance(source, str) else None
        if kernel is not None:
            return _Direction.apply(direction, plan, kernel)
    return angular._Harmonics.apply(direction, plan)
