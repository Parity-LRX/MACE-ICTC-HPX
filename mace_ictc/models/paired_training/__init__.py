# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Eager half-bond messages with live radial parameters and double backward.

These explicit-radial kernels retain current-forward gates only when requested.
No learned value survives its autograd graph. The initial tile-based adjoint
requires complete 32- or 64-channel tiles; the periodic polynomial evaluator
remains the general route for channel tails and arbitrary interaction stacks.
"""

import torch

from .message import Message

__all__ = ["Message", "prepare_layer"]


def prepare_layer(layer, *, edge_chunk_size=65536, adjoint_tile=64,
                  cache_gates=True, joint_mixed=True, warps=1):
    from ..bond_projection import projection_plan
    from ..fp32_policy import strict_fp32
    from ..fused_message import _plan
    from .adjoint import compile_adjoint
    from .csr import compile_csr

    sample, tp = layer.fc[-1].weight, layer.tp
    if not sample.is_cuda or sample.dtype != torch.float32 or tp.weight.requires_grad:
        raise ValueError("Explicit half-bond training requires CUDA FP32 and fixed TP path weights")
    if adjoint_tile not in (32, 64) or tp.channels % adjoint_tile:
        raise ValueError("The explicit-radial adjoint requires complete 32- or 64-channel tiles")
    if type(edge_chunk_size) is not int or edge_chunk_size < 1:
        raise ValueError("edge_chunk_size must be a positive integer")
    if type(cache_gates) is not bool or type(joint_mixed) is not bool:
        raise TypeError("cache_gates and joint_mixed must be bools")
    strict_fp32()
    plan = dict(_plan(tp, range(layer.input_lmax + 1), sample.device, True),
        edge_chunk_size=edge_chunk_size, generated_layout=tp._generated_layout,
        generated_blocks=tp._generated_blocks, generated_schedule=tp._generated_schedule,
        generated_specialized_adjoint=tp._generated_specialized_adjoint,
        generated_geometry_streaming=tp._generated_geometry_streaming,
        generated_channel_tile=tp._generated_channel_tile,
        generated_second_roles=True, generated_second_channel_tile=tp._generated_second_channel_tile,
        inference_degree_layout=True, csr_accumulator_limit=tp._csr_accumulator_limit, unit_weights=True)
    projection = projection_plan(tp, tp._get_bond_projectors(sample.device, sample.dtype), sample.device, sample.dtype)
    parity = sample.new_tensor([(-1) ** degree for degree in projection["keys"]
                               for _ in range(2 * degree + 1)]).unsqueeze(0)
    return dict(tp=tp, plan=plan, projection=projection, parity=parity,
        extension=compile_csr(plan, projection, warps),
        fused_adjoint=compile_adjoint(plan, projection, adjoint_tile),
        cache_gates=cache_gates, joint_mixed=joint_mixed)
