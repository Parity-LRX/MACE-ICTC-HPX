# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Compose the three consumers of the frozen OMat first product.

Only the complete local two-layer table uses this bridge. Its intermediate
state is the raw [scalar, vector] contraction, before the first product map
and the species-dependent scalar offset. The two FP64 readout maps and the
FP32 next-layer projection absorb that map and offset independently.
"""

from __future__ import annotations

import copy
import weakref

import torch
import triton
import triton.language as tl

from ..models.periodic.frozen_inference import _ChannelMap
from .omat_node_vjp import FrozenOMatNodeVJP


@triton.jit
def _first_energy(X, W, BIAS, TYPES, ENERGY, C: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, C)
    x = tl.load(X + n * (4*C) + i).to(tl.float64)
    e = tl.sum(x * tl.load(W + i), 0)
    if BIAS is not None:
        e += tl.load(BIAS + tl.load(TYPES + n))
    tl.store(ENERGY + n, e)


@triton.jit
def _first_gradient(DX, W, SEED, OUT, C: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, 4*C)
    offset = n * (4*C) + i
    g = tl.load(W + i, i < C, 0.) * tl.load(SEED + n).to(tl.float64)
    value = g.to(tl.float32)
    if DX is not None:
        value += tl.load(DX + offset)
    tl.store(OUT + offset, value)


class _First(FrozenOMatNodeVJP):
    """Retain the donor's folded or degree-major input layout and circuit."""

    def __init__(self, stage, matrix, offset):
        donor = copy.copy(stage.frozen_vjp)
        donor.stage = weakref.proxy(stage)
        self.__dict__.update(vars(donor))
        self._input, self._circuit = donor._input, donor._circuit
        w = donor.weight.reshape(-1)
        self.weight = (w @ matrix).mul_(donor.path_scale).contiguous()
        self.energy_bias = None if offset is None else (offset @ w).contiguous()

    @torch.no_grad()
    def evaluate(self, message, density, previous, projected, sl):
        species, rows, count = self._page(sl, message, density)
        normalized, rho = self._input(message.contiguous(), density, rows)
        state = self._circuit(normalized, species, rho)
        energy = state.new_empty(count, dtype=torch.float64)
        if count:
            _first_energy[(count,)](state, self.weight, self.energy_bias, species, energy,
                                    self.channels, num_warps=4)
        return state, energy

    def _product_vjp(self, normalized, previous, species, rows, count, needed, dfeature,
                     denergy, last, density=None):
        if last or count != len(normalized):
            raise ValueError("The first OMat bridge stage requires complete local pages")
        # The downstream feature cotangent is already in contraction order.
        # Add the scalar energy seed without modifying the caller's tensor.
        gsc = None
        if needed[0] or needed[1]:
            grad = None if dfeature is None else dfeature.contiguous()
            if denergy is None:
                gsc = grad if grad is not None else normalized.new_zeros(count, 4*self.channels)
            else:
                gsc = normalized.new_empty(count, 4*self.channels)
                if count:
                    _first_gradient[(count,)](grad, self.weight, denergy.contiguous(), gsc,
                                              self.channels, num_warps=4)
        return None, None, gsc


class _Project(torch.autograd.Function):
    """Linear map from raw SC to the second message's packed input."""

    @staticmethod
    def forward(ctx, state, operator, species):
        ctx.operator, ctx.species = operator, species
        return operator.apply(state, species)

    @staticmethod
    def backward(ctx, gradient):
        if torch.is_grad_enabled():
            raise RuntimeError("The frozen OMat bridge supports inference first derivatives")
        return ctx.operator.apply(gradient, ctx.species, adjoint=True), None, None


class _Bridge:
    def __init__(self, folded, last, up):
        # Keep the normal and folded stages intact for ownership and exchange.
        self.folded = copy.copy(folded)
        first = self.folded.stage = copy.copy(folded.stage)
        self.last = copy.copy(last)
        terminal = self.last.frozen_vjp = copy.copy(last.frozen_vjp)
        terminal.stage = weakref.proxy(self.last)
        original = first.frozen_vjp
        p = original.product.matrices
        scalar = p[0].double()
        offset = None if first.sc0 is None else first.sc0.float()
        offset64 = None if offset is None else offset.double()
        first.frozen_vjp = _First(first, scalar, offset64)

        # U_l (s P_l x_l) with a species offset U_0 sc0 only for l=0.
        # Keep neural matrix composition in FP32. The changed rounding order
        # is checked on the final energy, forces, and input cotangents.
        weights = tuple((u @ matrix).mul_(original.path_scale)
                        for u, matrix in zip(up, p, strict=True))
        bias = None if offset is None else (offset @ up[0].T).contiguous()
        self.projection = _ChannelMap(weights, bias=bias, input_order=0, output_order=1,
                                      implementation="cublas")

        # The existing readout_skip includes the first hidden weight. It acts
        # on the first product's scalar channels only. Keep the complete bank.
        skip = terminal.readout_skip
        terminal.readout_skip = (skip @ scalar).mul_(original.path_scale).contiguous()
        if offset64 is not None:
            terminal.readout_bias = (skip @ offset64.unsqueeze(-1)).squeeze(-1).contiguous()

    def project(self, state):
        return _Project.apply(state, self.projection, self.folded.stage.species)


@torch.no_grad()
def make_bridge(table):
    """Return a private complete-local bridge, or None for an ordinary plan."""
    folded = getattr(table, "folded_first", None)
    if (folded is None or table.layer_atoms is not None or len(table.stages) != 2
            or getattr(table.graph, "_owned_nodes", table.graph.num_atoms) != table.graph.num_atoms):
        return None
    first, last = folded.stage, table.stages[1]
    n = table.graph.num_atoms
    if (folded.output_rows != n or first.species is not last.species
            or any(st.owned_nodes != n or st.energy_nodes != n or len(st.species) != n
                   for st in (first, last))):
        return None
    a, b = (getattr(st, "frozen_vjp", None) for st in (first, last))
    if (not isinstance(a, FrozenOMatNodeVJP) or not isinstance(b, FrozenOMatNodeVJP)
            or not a.linear or not getattr(a, "selector_folded", False)
            or b.linear or not b.fused_readout or last.sc0 is not None
            or a.channels != 128 or b.channels != 128 or a.weight.numel() != 128
            or tuple(a.plan["sizes"]) != (1, 3) or tuple(b.plan["sizes"]) != (1,)
            or a.product.bias is not None or a.product.input_order or a.product.output_order):
        return None
    layer = last.layer.linear_up
    adapters = getattr(layer, "adapters", None)
    if (adapters is None or getattr(layer, "channels", None) != 128
            or len(adapters) != 2 or any(type(op) is not torch.nn.Linear or op.bias is not None
                                       for op in adapters.values())):
        return None
    up = tuple(op.weight for op in adapters.values())
    p = a.product.matrices
    if len(p) != 2 or any(t.shape != (128, 128) for t in (*up, *p)):
        return None
    h, z = b.weight.size(0), b.bank.size(0)
    if (a.bank.size(0) != z or b.readout_skip.shape != (z, h, 128)
            or b.readout_product.shape != (h, 128) or b.tail.numel() != h
            or (first.sc0 is not None and first.sc0.shape != (z, 128))):
        return None
    fp32 = (*p, *up, a.bank, b.bank)
    fp64 = (a.weight, b.readout_skip, b.readout_product, b.tail)
    device = a.bank.device
    if (device.type != "cuda" or any(t.dtype != torch.float32 for t in fp32)
            or any(t.dtype != torch.float64 for t in fp64)
            or any(t.device != device or t.requires_grad for t in (*fp32, *fp64))
            or (first.sc0 is not None and (first.sc0.requires_grad or first.sc0.device != device))
            or any(m.training or any(t.requires_grad for t in m.parameters())
                   for st in (first, last) for m in (st.layer, st.product, st.readout))):
        return None
    bridge = _Bridge(folded, last, up)
    from .frozen_policy import getenv

    if getenv("HPX_OMAT_BRIDGE_PLANES", "0") == "1":
        # Import here to keep the original bridge available during module
        # initialization. Unsupported layouts return that original bridge.
        from .omat_compact_bridge import specialize_bridge

        bridge = specialize_bridge(bridge)
    return bridge
