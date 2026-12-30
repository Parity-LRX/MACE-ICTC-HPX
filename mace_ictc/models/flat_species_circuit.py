# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Species circuits with live weights and basis maps on block-flat features."""

import torch

from .adjoint_requirements import required_gradients
from .factorized_circuit import _kernel
from .monomial_operator import triton
from .species_circuit import _BANK_GRAD_WORKSPACE_BYTES, reduce_bank, reference


def _raw(x, bank, index, plan, mode=0, grad=None, tangent=None, bank_tangent=None):
    nodes, channels = x.size(0), bank.size(1)
    paths, components = plan["final"]["sizes"][2:]
    if mode == 2 and paths > 32 and not plan.get("compact_adjoints", False):
        from .partitioned_circuit import compact_plan

        plan = compact_plan(plan)
    g = x if grad is None else grad.contiguous()
    h = x if tangent is None else tangent.contiguous()
    ha = bank if bank_tangent is None else bank_tangent.contiguous()
    kernel = _kernel(plan, species_banked=True, basis_fused=True)

    def launch(features, cotangent, direction, species, output):
        count = features.size(0)
        if count:
            kernel[(triton.cdiv(count * channels, 128),)](features, bank, cotangent, direction, ha, species,
                output, count, channels, mode, tangent is not None, bank_tangent is not None, 128,
                2 if plan.get("components") else False,
                num_warps=4, enable_fp_fusion=True)

    if mode == 2:
        from .species_circuit import _tile_rows

        tile = max(256, (_BANK_GRAD_WORKSPACE_BYTES // (paths * channels * x.element_size())) // 256 * 256)
        optimized = plan.get("training_execution", "auto") != "legacy"
        order = _tile_rows(index, bank.size(0), tile) if optimized else None
        out = torch.zeros_like(bank)
        for start in range(0, nodes, tile):
            end = min(nodes, start + tile)
            scratch = x.new_empty(paths, end - start, channels)
            launch(x[start:end], g[start:end], h[start:end], index[start:end], scratch)
            out.add_(reduce_bank(scratch, index[start:end], bank.size(0),
                                 accelerated=optimized, ordered=None if order is None else order[start//tile]))
            del scratch
        return out

    out = torch.empty_like(x) if mode == 1 else x.new_empty(nodes, channels * components)
    launch(x, g, h, index, out)
    return out


def _reference(x, bank, index, plan):
    from .pure_cartesian_ictd_fix import _so3_flat_to_mace_features

    channels = bank.size(1)
    lmax = int(plan["input_size"]**.5) - 1
    native = ((x.reshape(x.size(0),-1,channels).transpose(1,2) if plan.get("components")
               else _so3_flat_to_mace_features(x, channels, lmax)) @ plan["q"])
    parts = reference(native, bank, index, plan).split(plan["sizes"], dim=-1)
    return torch.cat([(part @ q.T).reshape(x.size(0), channels * part.size(-1))
                      for part, q in zip(parts, plan["qout"])], dim=-1)


class _Adjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bank, grad, index, plan, needed):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, bank, grad, index)
        ctx.plan, ctx.needed = plan, needed
        return (_raw(x, bank, index, plan, 1, grad) if needed[0] else None,
                _raw(x, bank, index, plan, 2, grad) if needed[1] else None)

    @staticmethod
    def backward(ctx, tangent, bank_tangent):
        x, bank, grad, index = ctx.saved_tensors
        plan = ctx.plan
        nx, nw, ng = required_gradients((x, bank, grad), ctx.needs_input_grad[:3])
        if torch.is_grad_enabled():
            local = tuple(t.clone() for t in (x, bank, grad))
            targets = tuple(t for t, need in zip(local[:2], ctx.needed) if need)
            first = torch.autograd.grad(_reference(*local[:2], index, plan), targets, local[2], create_graph=True)
            incoming = (v for v, need in zip((tangent, bank_tangent), ctx.needed) if need)
            terms = [(value * direction).sum() for value, direction in zip(first, incoming) if direction is not None]
            if not terms:
                return (None,) * 6
            needs = nx, nw, ng
            active = [value for value, need in zip(local, needs) if need]
            deriv = iter(torch.autograd.grad(sum(terms), active, create_graph=True, allow_unused=True))
            return *(next(deriv) if need else None for need in needs), None, None, None
        active = tangent is not None or bank_tangent is not None
        dx = _raw(x, bank, index, plan, 1, grad, tangent, bank_tangent) if nx and active else None
        dw = _raw(x, bank, index, plan, 2, grad, tangent) if nw and tangent is not None else None
        dg = _raw(x, bank, index, plan, 3, tangent=tangent, bank_tangent=bank_tangent) if ng and active else None
        return dx, dw, dg, None, None, None


class _Circuit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bank, index, plan):
        ctx.save_for_backward(x, bank, index)
        ctx.plan = plan
        return _raw(x, bank, index, plan)

    @staticmethod
    def backward(ctx, grad):
        x, bank, index = ctx.saved_tensors
        plan = ctx.plan
        needed = required_gradients((x, bank), ctx.needs_input_grad[:2])
        if torch.is_grad_enabled():
            dx, dw = _Adjoint.apply(x, bank, grad, index, plan, needed)
        else:
            dx = _raw(x, bank, index, plan, 1, grad) if needed[0] else None
            dw = _raw(x, bank, index, plan, 2, grad) if needed[1] else None
        return dx, dw, None, None


def flat_species_circuit(x, bank, index, plan):
    if (triton is None or not x.is_cuda or torch.version.hip or x.dtype != torch.float32
            or plan["q"].requires_grad or any(q.requires_grad for q in plan["qout"])):
        return None
    if index.shape != (x.size(0),) or index.device != x.device or index.dtype != torch.int64:
        raise ValueError("Species indices must be int64 [N] on the feature device")
    torch._assert_async(((index >= 0) & (index < bank.size(0))).all(), "Species index outside the coefficient bank")
    return _Circuit.apply(x.contiguous(), bank.contiguous(), index.contiguous(), plan)
