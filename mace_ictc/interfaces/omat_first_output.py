# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Direct page writes for the complete local frozen OMat bridge.

The composed first circuit already produces the bridge's component-major
state. Write its output and input adjoints directly into their final slices.
The ordinary node executor handles all other layouts and partial gradients.
"""

import torch

from .omat_degree_nodes import DegreeFirstMessage, _DegreeNodeVJP
from .omat_frozen_bridge import _Bridge, _First, _first_energy


_C = 128


def _run_page(op, message, density, sl, out, drho=None, de=None, df=None):
    # The bridge binds both methods to its private degree executor. Only
    # that donor owns the kernel with this composition and angular layout.
    donor = op._circuit.__self__
    species, rows, n = op._page(sl, message, density)
    x, pair = op._input(message, density, rows)
    rho, rank = pair
    reverse = drho is not None
    if reverse:
        # The bridge forms the joint cotangent without modifying either
        # incoming seed. It handles absent, strided and broadcast seeds.
        _, _, grad = op._product_vjp(x, None, species, rows, n, (True, True, False, False),
                                     df, de, False, pair)
    else:
        grad = x
    donor.first_kernel[(n,)](x, donor.bank, grad, x, donor.bank, species, out, rho, drho,
        rank, donor.first_q, n, _C, rho.stride(0), donor.average, int(reverse),
        False, False, _C, False, num_warps=4, enable_fp_fusion=True)


class _FirstOut(torch.autograd.Function):
    @staticmethod
    def forward(ctx, message, density, stage):
        ctx.set_materialize_grads(False)
        ctx.stage = stage
        ctx.save_for_backward(message, density)
        state = message.new_empty(len(message), 4*_C)
        energy = message.new_empty(len(message), dtype=torch.float64)
        op = stage.frozen_vjp
        for sl in stage.slices():
            _run_page(op, message[sl], density[sl], sl, state[sl])
            n = sl.stop - sl.start
            _first_energy[(n,)](state[sl], op.weight, op.energy_bias,
                                stage.species[sl], energy[sl], _C, num_warps=4)
        return state, energy

    @staticmethod
    def backward(ctx, df, de):
        if torch.is_grad_enabled():
            raise RuntimeError("Frozen OMat nodes support inference first derivatives")
        message, density = ctx.saved_tensors
        dm = torch.empty_like(message)
        dr = density.new_empty(density.shape)
        for sl in ctx.stage.slices():
            _run_page(ctx.stage.frozen_vjp, message[sl], density[sl], sl, dm[sl], dr[sl],
                      None if de is None else de[sl], None if df is None else df[sl])
        return dm, dr, None


def first_update(message, density, previous, projected, bridge):
    """Return (state, energy) or None for the caller's ordinary node update.

    The table supplies a bridge only for a frozen graph without feature
    exchange or layer prefixes. The first message has already folded the
    selector, so previous and projected must have no requested adjoints.
    """
    if (type(bridge) is not _Bridge or not getattr(bridge, "component_major", False)
            or getattr(bridge, "first_q_variant", None) != "compose"
            or type(bridge.folded) is not DegreeFirstMessage or not bridge.folded.degree_pages
            or torch.version.hip or torch.is_autocast_enabled("cuda")
            or not torch.is_grad_enabled() or torch.is_inference_mode_enabled()):
        return None
    if (message.ndim != 2 or not message.is_cuda or not message.is_contiguous()
            or message.dtype != torch.float32 or density.dtype != torch.float32
            or density.device != message.device or not message.requires_grad
            or not density.requires_grad or previous.requires_grad or projected.requires_grad):
        return None
    n = len(message)
    folded, last = bridge.folded, bridge.last
    stage, graph = folded.stage, folded.graph
    if (not n or message.shape != (n, 16*_C) or density.shape != (n, 1)
            or density.stride(1) != 1 or folded.output_rows != n or graph.num_atoms != n
            or getattr(graph, "_frozen_local", True) is not True
            or getattr(graph, "_capacity_layer_atoms", None) is not None
            or getattr(graph, "_owned_nodes", n) != n
            or any(s.owned_nodes != n or s.energy_nodes != n for s in (stage, last))
            or stage.species is not last.species or stage.species.shape != (n,)
            or stage.species.device != message.device or stage.species.dtype != torch.int64
            or not stage.species.is_contiguous()):
        return None
    op = getattr(stage, "frozen_vjp", None)
    terminal = getattr(last, "frozen_vjp", None)
    donor = getattr(getattr(op, "_circuit", None), "__self__", None)
    if (type(op) is not _First or type(donor) is not _DegreeNodeVJP
            or getattr(op._input, "__self__", None) is not donor
            or not op.selector_folded or not op.linear or not op.fused_normalization
            or op.channels != _C or donor.channels != _C
            or getattr(terminal, "channels", None) != _C or not terminal.fused_readout
            or op.weight.requires_grad or op.weight.dtype != torch.float64
            or op.weight.numel() != _C or op.weight.device != message.device
            or donor.bank.device != message.device or donor.bank.requires_grad
            or donor.bank.dtype != torch.float32 or not donor.bank.is_contiguous()
            or donor.plan["input_size"] != 16 or donor.plan["final"]["sizes"][3] != 4):
        return None
    # A partial page map would leave rows of the uninitialized result
    # unwritten. Check the complete partition before launching any page.
    end = 0
    for sl, rows in stage.pages.values():
        rank = donor.ranks.get(id(rows))
        if (sl.start != end or sl.stop <= end or sl.stop > n or sl.step not in (None, 1)
                or rank is None or rank.shape != (sl.stop-end,) or not rank.is_contiguous()
                or rank.dtype != torch.int64 or rank.device != message.device):
            return None
        end = sl.stop
    if end != n:
        return None
    return _FirstOut.apply(message, density, stage)
