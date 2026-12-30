# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Compact interface between two frozen MH-1 stages on a complete local graph.

The first contraction feeds a linear readout, a second-layer projection and
a skip into the last readout. Compose their coefficients once. No full-width
intermediate feature field or its cotangent crosses the layer boundary.
"""
from __future__ import annotations

import copy
import weakref

import torch
from ..frozen_policy import getenv
import triton
import triton.language as tl

from .frozen_degree import _DegreeProjection, _DegreeVJP
from .packed_node import PackedLinear


@triton.jit
def _bridge_fields(M, X, TYPES, B, W, E0, F, E,
                   C: tl.constexpr, D: tl.constexpr, H: tl.constexpr,
                   REVERSE: tl.constexpr):
    # The four matrix results are [scalar, hidden, vector_x, vector_y, vector_z].
    # The interaction expects [scalar, channel-major vector, hidden].
    n = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, C)
    row = n * (4 * D + H)
    j = tl.where(i < D, i, D + H + (i - D) % 3 * D + (i - D) // 3)
    if REVERSE:
        tl.store(M + row + j, tl.load(F + row + i))
        h = tl.load(F + row + 4 * D + i, i < H, 0.)
        tl.store(M + row + D + i, h, i < H)
    else:
        z = tl.load(TYPES + n)
        b = B + z * (D + H)
        v = tl.load(M + row + j) + tl.load(b + i, i < D, 0.)
        tl.store(F + row + i, v)
        h = tl.load(M + row + D + i, i < H, 0.) + tl.load(b + D + i, i < H, 0.)
        tl.store(F + row + 4 * D + i, h, i < H)
        x = tl.load(X + n * 4 * C + i).to(tl.float64)
        w = tl.load(W + i).to(tl.float64)
        tl.store(E + n, tl.sum(x * w, 0) + tl.load(E0 + z))


class _BridgeProduct:
    """Frozen maps from SC output to next projection, last skip and energy."""

    def __init__(self, plan, first, last):
        product = first.product.linear
        up = last.interaction.linear_up
        tail = last.frozen_vjp.last_skip
        head = first.frozen_vjp.readout.weight
        self.c = first.frozen_vjp.channels
        self.d = up.rows[0][3]
        self.h = tail.size(1)
        self.output_width = 4 * self.d + self.h
        targets = torch.cat((up.rows[0][-1], tail), dim=1)
        self.scalar = (product.rows[0][-1] @ targets).contiguous()
        self.vector = (product.rows[1][-1] @ up.rows[1][-1]).contiguous()
        self.energy = (product.rows[0][-1] @ head).flatten().contiguous()
        # First skip depends only on element identity. Its index is the full
        # checkpoint type, not the compact species index of the SC kernel.
        skip = plan.model.embedding_table @ first.interaction.skip_tp.rows[0][-1]
        self.bias = (skip @ targets).contiguous()
        self.e0 = (skip.double() * head.flatten().double()).sum(1)
        self.types = plan.species

    def _maps(self, x, mixed, transpose):
        for lane in range(4):
            weight = self.scalar if lane == 0 else self.vector
            offset = lane * self.d + (self.h if lane else 0)
            block = mixed.narrow(1, offset, weight.size(1))
            if transpose:
                torch.mm(block, weight.T, out=x[:, lane])
            else:
                torch.mm(x[:, lane], weight, out=block)

    def evaluate(self, x, sl):
        n = len(x)
        mixed = x.new_empty((n, self.output_width))
        self._maps(x, mixed, False)
        features = torch.empty_like(mixed)
        energy = x.new_empty((n,), dtype=torch.float64)
        _bridge_fields[(n,)](mixed, x, self.types[sl], self.bias, self.energy, self.e0,
            features, energy, self.c, self.d, self.h, False, num_warps=4, enable_fp_fusion=False)
        return features, energy

    def adjoint(self, sample, dfeature, denergy):
        n = len(sample)
        g = sample.new_empty((n, 4, self.c))
        if dfeature is None:
            g.zero_()
        else:
            mixed = sample.new_empty((n, self.output_width))
            _bridge_fields[(n,)](mixed, g, self.types, self.bias, self.energy, self.e0,
                dfeature.contiguous(), self.e0, self.c, self.d, self.h, True, num_warps=4)
            self._maps(g, mixed, True)
        if denergy is not None:
            g[:, 0].addcmul_(denergy[:, None].to(g), self.energy[None, :])
        return g


class _SpeciesResidual:
    """All checkpoint species, indexed by full type ID, for one frozen plan."""

    @staticmethod
    def _signature(model, stage):
        part = stage.interaction
        tensors = model.embedding_table, part.linear_up.rows[0][-1], part.linear_res.rows[0][-1]
        if any(t.requires_grad or t.dtype != torch.float32 or not t.is_cuda or t.is_inference()
               for t in tensors):
            return None
        return tuple((t._version, t.data_ptr(), t.shape, t.stride(), t.device) for t in tensors)

    def __init__(self, model, stage, types, signature):
        self.model = weakref.proxy(model)
        self.types = types
        self.signature = signature
        # Preserve the two FP32 products, including their intermediate rounding.
        projected = stage.interaction.linear_up.apply_linear(model.embedding_table)
        self.table = stage.frozen_vjp._res(projected)

    @classmethod
    def make(cls, plan, stage):
        up = stage.interaction.linear_up
        residual = stage.interaction.linear_res
        c = stage.frozen_vjp.channels
        d = up.output_width
        if (not isinstance(up, PackedLinear) or up.biased or len(up.rows) != 1
                or up.rows[0][:5] != (0, 0, c, d, 1)
                or len(residual.rows) != 1 or residual.rows[0][:5] != (0, 0, d, 4*c, 1)
                or plan.model.embedding_table.shape != (len(plan.model.native.atomic_numbers), c)):
            return None
        signature = cls._signature(plan.model, stage)
        return None if signature is None else cls(plan.model, stage, plan.species, signature)

    def lookup(self, stage):
        if self._signature(self.model, stage) != self.signature:
            raise RuntimeError("Frozen MH-1 residual weights changed. Rebuild the inference plan.")
        return self.table, self.types


class _BridgeVJP(_DegreeVJP):
    def __init__(self, stage, product):
        self.__dict__.update(vars(stage.frozen_vjp))
        self.stage = weakref.proxy(stage)
        self.product_linear = product

    def _sc(self, x, sl, gradient=None):
        # Keep the SC output directly in [N, 4, C] for both matrix directions.
        n, c = len(x), self.channels
        bank = self.stage.contraction.bank
        out = x.new_empty((n, 4 if gradient is None else 16, c))
        self.circuit[(triton.cdiv(n * c, 128),)](
            x, bank, x if gradient is None else gradient, x, bank, self.stage.species[sl],
            out, n, c, int(gradient is not None), False, False, 128,
            num_warps=4, enable_fp_fusion=True)
        return out

    def evaluate(self, message, density, previous, projected, sl):
        native, _ = self._pre(message, density, projected)
        return self.product_linear.evaluate(self._sc(native, sl), sl)

    def vjp(self, message, density, previous, projected, sl, needed, dfeature=None,
            denergy=None, *, last=False):
        if last or needed[2] or needed[3]:
            raise RuntimeError("The MH-1 bridge requires frozen first-stage input fields")
        native, residual = self._pre(message, density, projected)
        gsc = self.product_linear.adjoint(message, dfeature, denergy)
        gnative = self._sc(native, sl, gsc)
        del native, gsc
        return None, self._pullback(message, density, residual, gnative, needed)


def _supports_bridge(plan, first, last):
    if (plan.graph.layer_atoms is not None or plan.graph.owned_nodes != len(plan.species)
            or not all(isinstance(getattr(stage, "frozen_vjp", None), _DegreeVJP)
                       and isinstance(stage.path_projection, _DegreeProjection)
                       and stage.energy_nodes == stage.owned_nodes == len(plan.species)
                       for stage in (first, last))):
        return False
    a, b = first.frozen_vjp, last.frozen_vjp
    c = a.channels
    if (not a.readout.linear or a.readout.offset != 0 or a.readout.c != c
            or not first.product.use_sc or not last.product.use_sc
            or b.last_weight is None or b.last_skip is None or b.skip_start != 0
            or b.skip_channels != c or not 0 < b.last_skip.size(1) <= c
            or tuple(first.contraction.plan["sizes"]) != (1, 3)
            or plan.model.embedding_table.requires_grad
            or plan.model.embedding_table.size(1) != c or not plan.species.is_contiguous()):
        return False
    product = first.product.linear
    up = last.interaction.linear_up
    skip = first.interaction.skip_tp
    if not all(isinstance(op, PackedLinear) and not op.biased for op in (product, up, skip)):
        return False
    d = c // 4
    return (c == 512 and up.output_width == 4*d and up.input_width == 4*c
            and product.output_width == skip.output_width == 4*c
            and [row[:5] for row in product.rows] == [(0, 0, c, c, 1), (c, c, c, c, 3)]
            and [row[:5] for row in up.rows] == [(0, 0, c, d, 1), (c, d, c, d, 3)]
            and [row[:5] for row in skip.rows] == [(0, 0, c, c, 1)])


@torch.no_grad()
def make_bridge(plan):
    """Return independent stage views for an eligible direct two-layer call."""
    if len(plan.node_stages) != 2 or not _supports_bridge(plan, *plan.node_stages):
        return None
    first, last = (copy.copy(stage) for stage in plan.node_stages)
    product = _BridgeProduct(plan, first, last)
    first.frozen_vjp = _BridgeVJP(first, product)
    if (getenv("HPX_MH1_SPECIES_RESIDUAL", "0") == "1"
            and int(getenv("HPX_MH1_NODE_CACHE_BYTES", "0")) > 0):
        first.frozen_vjp.species_residual = _SpeciesResidual.make(plan, first)
    terminal = copy.copy(last.frozen_vjp)
    terminal.stage = weakref.proxy(last)
    terminal.skip_start = 4 * product.d
    terminal.skip_channels = product.h
    terminal.last_skip = torch.eye(product.h, dtype=product.scalar.dtype, device=product.scalar.device)
    warps = int(getenv("HPX_MH1_TERMINAL_WARPS", "0"))
    if warps:
        from .frozen_terminal import specialize_terminal

        terminal = specialize_terminal(terminal, warps)
    last.frozen_vjp = terminal
    for stage in (first, last):
        stage.path_projection = copy.copy(stage.path_projection)
        stage.path_projection.stage = weakref.proxy(stage)
    return first, last
