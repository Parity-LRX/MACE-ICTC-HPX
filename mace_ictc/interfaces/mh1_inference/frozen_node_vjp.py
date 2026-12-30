# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Bounded first-derivative node execution for frozen MH-1 weights.

This is deliberately separate from the live training operators. Intermediate
node VJPs reconstruct only the input of the polynomial: its output is not
needed by a linear readout or by the transpose of a frozen linear map.
"""
from __future__ import annotations

import torch
from ..frozen_policy import getenv
import weakref
import triton
import triton.language as tl

from ...models.factorized_circuit import _raw
from .packed_node import PackedLinear, PackedReshape


@triton.jit
def _readout_tail(H, W, E, DH, N, K: tl.constexpr, SCALE: tl.constexpr,
                  DTYPE64: tl.constexpr, BK: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BK)
    h = tl.load(H + n * K + k, k < K, 0.)
    w = tl.load(W + k, k < K, 0.)
    if DTYPE64:
        h = h.to(tl.float64)
        w = w.to(tl.float64)
    sig = 1. / (1. + tl.exp(-h))
    value = h * sig * SCALE
    tl.store(E + n, tl.sum(value.to(tl.float64) * w.to(tl.float64), 0))
    deriv = (sig + h * sig * (1. - sig)) * SCALE * w
    tl.store(DH + n * K + k, deriv, k < K)


@triton.jit
def _norm(X, R, D, Y, N, S: tl.constexpr, BETA: tl.constexpr,
          ALPHA: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    n = i // S
    d = tl.load(D + n, n < N, 0.) * BETA + ALPHA
    x = tl.load(X + i, n < N, 0.)
    r = tl.load(R + i, n < N, 0.)
    tl.store(Y + i, x / d + r, n < N)


@triton.jit
def _norm_vjp(X, D, G, DX, DD, N, S: tl.constexpr, BETA: tl.constexpr,
              ALPHA: tl.constexpr, BS: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, BS)
    d = tl.load(D + n) * BETA + ALPHA
    x = tl.load(X + n * S + j, j < S, 0.)
    g = tl.load(G + n * S + j, j < S, 0.)
    dx = g / d
    tl.store(DX + n * S + j, dx, j < S)
    tl.store(DD + n, tl.sum(-dx * (x / d) * BETA, 0))


class SelectedReadout:
    """Keep the checkpoint's complete head bank, execute one selected head."""
    def __init__(self, readout, head):
        self.linear = hasattr(readout, 'linear')
        if self.linear:
            op = readout.linear
            if not isinstance(op, PackedLinear) or len(op.rows) != 1 or op.biased:
                raise ValueError('Expected one unbiased scalar readout block')
            self.offset, _, self.c, _, magnetic, weight = op.rows[0]
            if magnetic != 1:
                raise ValueError('Energy readout must be scalar')
            self.weight = weight[:, head:head+1].contiguous()
        else:
            if hasattr(readout, 'linear_mid'):
                raise ValueError('Frozen readout fusion does not support an intermediate biased layer')
            first, last = readout.linear_1, readout.linear_2
            if (not isinstance(first, PackedLinear) or not isinstance(last, PackedLinear)
                    or len(first.rows) != 1 or len(last.rows) != 1 or first.biased or last.biased):
                raise ValueError('Expected two unbiased scalar readout blocks')
            self.offset, _, self.c, hidden, magnetic, w1 = first.rows[0]
            heads = int(getattr(readout, 'num_heads', 1))
            if magnetic != 1 or hidden % heads:
                raise ValueError('Unsupported readout head layout')
            per_head = hidden // heads
            sl = slice(head * per_head, (head + 1) * per_head) if heads > 1 else slice(0, hidden)
            self.weight = w1[:, sl].contiguous()
            self.tail = last.rows[0][-1][sl, head].contiguous()
            acts = readout.non_linearity.acts
            if len(acts) != 1 or getattr(acts[0], 'f', None) is not torch.nn.functional.silu:
                raise ValueError('Unsupported frozen readout activation')
            self.scale = 1.0 if acts[0]._is_id else float(acts[0].cst)

    def energy_gradient(self, feature, *, gradient=True):
        scalar = feature[:, self.offset:self.offset+self.c]
        if self.linear:
            energy = feature.new_empty(len(feature), dtype=torch.float64)
            _linear_energy[(len(feature),)](feature, self.weight, energy, len(feature), feature.stride(0),
                self.offset, self.c, triton.next_power_of_2(self.c), enable_fp_fusion=False)
            grad = self.weight.T.expand(len(feature), -1) if gradient else None
        else:
            hidden = scalar @ self.weight
            energy = hidden.new_empty(len(hidden), dtype=torch.float64)
            dh = torch.empty_like(hidden)
            _readout_tail[(len(hidden),)](hidden, self.tail, energy, dh, len(hidden),
                self.tail.numel(), self.scale, False, triton.next_power_of_2(self.tail.numel()),
                enable_fp_fusion=False, num_warps=4)
            grad = dh @ self.weight.T if gradient else None
        if gradient and (self.offset or feature.size(1) != self.c):
            full = torch.zeros_like(feature)
            full[:, self.offset:self.offset+self.c].copy_(grad)
            grad = full
        return energy, grad


class FrozenNodeVJP:
    def __init__(self, stage):
        self.stage = weakref.proxy(stage)
        part = stage.interaction
        if not isinstance(part.reshape, PackedReshape):
            raise ValueError('Frozen node VJP requires packed node operators')
        if any(p.requires_grad for p in (*part.parameters(), *stage.product.parameters(), *stage.readout.parameters())):
            raise ValueError('Frozen node VJP cannot be attached to training weights')
        self.readout = SelectedReadout(stage.readout, stage.head_index)
        self.channels, self.angular, self.groups = part.reshape.description
        self.beta, self.alpha = float(part.beta), float(part.alpha)
        self.layout_gemm = getenv('HPX_FROZEN_NODE_GEMM', '0') == '1'
        if self.layout_gemm:
            from .frozen_linear import FrozenLinear
            self.linear_res = FrozenLinear(part.linear_res)
            self.linear_2 = FrozenLinear(part.linear_2)
            self.product_linear = FrozenLinear(stage.product.linear)
            self.skip_linear = FrozenLinear(part.skip_tp)
        else:
            self.linear_res, self.linear_2 = part.linear_res, part.linear_2
            self.product_linear, self.skip_linear = stage.product.linear, part.skip_tp
        self.last_weight = None
        linear = stage.product.linear
        if (not self.readout.linear and len(linear.rows) == 1 and not linear.biased
                and linear.rows[0][:2] == (0, 0) and linear.rows[0][4] == 1
                and linear.input_width == linear.rows[0][2] and self.readout.offset == 0):
            self.last_weight = (linear.rows[0][-1] @ self.readout.weight).contiguous()
            self.last_skip = None
            if stage.product.use_sc:
                skip = part.skip_tp
                if len(skip.rows) != 1 or skip.biased or skip.rows[0][4] != 1:
                    self.last_weight = None
                else:
                    self.skip_start, _, self.skip_channels, _, _, weight = skip.rows[0]
                    self.last_skip = (weight @ self.readout.weight).contiguous()

    def _tail(self, hidden):
        energy = hidden.new_empty(len(hidden), dtype=torch.float64)
        dh = torch.empty_like(hidden)
        _readout_tail[(len(hidden),)](hidden, self.readout.tail, energy, dh, len(hidden),
            self.readout.tail.numel(), self.readout.scale, False,
            triton.next_power_of_2(self.readout.tail.numel()), enable_fp_fusion=False, num_warps=4)
        return energy, dh

    def _pre(self, message, density, projected):
        part = self.stage.interaction
        res = self.linear_res.apply_linear(projected)
        normalized = torch.empty_like(message)
        if len(message):
            _norm[(triton.cdiv(message.numel(), 256),)](message, res, density, normalized,
                len(message), message.size(1), self.beta, self.alpha, 256,
                enable_fp_fusion=False)
        del res
        gated = part.equivariant_nonlin.evaluate(normalized)
        if self.layout_gemm:
            native = self.linear_2.apply_native(gated, part.reshape.description)
            return native, normalized
        flat = self.linear_2.apply_linear(gated)
        del gated
        native = flat.new_empty(len(flat), self.channels, self.angular)
        for offset, angular, count in self.groups:
            native[:, :, angular:angular+count].copy_(flat[:, offset:offset+self.channels*count].view(len(flat), self.channels, count))
        del flat
        return native, normalized

    def _contract(self, native, sl, grad=None):
        contraction = self.stage.contraction
        if grad is not None:
            parts = []
            offset = 0
            for count in contraction.plan['sizes']:
                parts.append(grad[:, offset:offset+self.channels*count].view(len(grad), self.channels, count))
                offset += self.channels * count
            return _raw(native, contraction.bank, contraction.plan, 1, torch.cat(parts, -1), idx=self.stage.species[sl])
        out = _raw(native, contraction.bank, contraction.plan, idx=self.stage.species[sl])
        return torch.cat([part.flatten(1) for part in out.split(contraction.plan['sizes'], -1)], -1)

    def evaluate(self, message, density, previous, projected, sl):
        native, _ = self._pre(message, density, projected)
        feature = self.product_linear.apply_linear(self._contract(native, sl))
        if self.stage.product.use_sc:
            feature.add_(self.skip_linear.apply_linear(previous))
        count = max(0, min(sl.stop, self.stage.energy_nodes)-sl.start)
        energy = feature.new_zeros(len(feature), dtype=torch.float64)
        if count:
            energy[:count].copy_(self.readout.energy_gradient(feature[:count], gradient=False)[0])
        return feature, energy

    def vjp(self, message, density, previous, projected, sl, needed, dfeature=None, denergy=None,
            *, last=False):
        stage, part = self.stage, self.stage.interaction
        native, normalized = self._pre(message, density, projected)
        count = max(0, min(sl.stop, stage.energy_nodes)-sl.start)
        if last and self.last_weight is not None and dfeature is None:
            hidden = self._contract(native, sl) @ self.last_weight
            if self.last_skip is not None:
                previous_scalars = previous[:, self.skip_start:self.skip_start+self.skip_channels]
                hidden.add_(previous_scalars @ self.last_skip)
            energy = hidden.new_zeros(len(hidden), dtype=torch.float64)
            dh = torch.zeros_like(hidden)
            if count:
                e, g = self._tail(hidden[:count])
                energy[:count].copy_(e)
                dh[:count].copy_(g)
                del e, g
            del hidden
            if denergy is not None:
                dh.mul_(denergy[:, None].to(dh))
            gsc = dh @ self.last_weight.T
            dprevious = None
            if needed[2] and self.last_skip is not None:
                dprevious = torch.zeros_like(previous)
                dprevious[:, self.skip_start:self.skip_start+self.skip_channels].copy_(dh @ self.last_skip.T)
            del dh
        elif last or (denergy is not None and not self.readout.linear):
            feature = self.product_linear.apply_linear(self._contract(native, sl))
            if stage.product.use_sc:
                feature.add_(self.skip_linear.apply_linear(previous))
            energy = feature.new_zeros(len(feature), dtype=torch.float64)
            gout = torch.zeros_like(feature)
            if count:
                e, ge = self.readout.energy_gradient(feature[:count])
                energy[:count].copy_(e)
                gout[:count].copy_(ge)
                del e, ge
            del feature
        else:
            # Intermediate readout is linear: no SC forward or node output is
            # needed when reconstructing the VJP at the real node inputs.
            gout = message.new_zeros(len(message), stage.product.linear.output_width)
            if count and (last or denergy is not None):
                gout[:count, self.readout.offset:self.readout.offset+self.readout.c].copy_(self.readout.weight.T)
            energy = None
        if not (last and self.last_weight is not None and dfeature is None):
            if denergy is not None:
                gout.mul_(denergy[:, None].to(gout))
            if dfeature is not None:
                gout.add_(dfeature)
            dprevious = self.skip_linear.apply_linear(gout, transpose=True) if needed[2] and stage.product.use_sc else None
            gsc = self.product_linear.apply_linear(gout, transpose=True)
            del gout
        gnative = self._contract(native, sl, gsc)
        del native, gsc
        return energy, self._pullback(message, density, normalized, gnative, needed, dprevious)

    def _pullback(self, message, density, normalized, gnative, needed, dprevious=None):
        part = self.stage.interaction
        if self.layout_gemm:
            ggate = self.linear_2.apply_native(gnative, part.reshape.description, transpose=True)
            del gnative
        else:
            gflat = message.new_empty(len(message), self.channels * self.angular)
            for offset, angular, count in self.groups:
                gflat[:, offset:offset+self.channels*count].view(len(message), self.channels, count).copy_(gnative[:, :, angular:angular+count])
            del gnative
            ggate = self.linear_2.apply_linear(gflat, transpose=True)
            del gflat
        gnorm = part.equivariant_nonlin.evaluate(normalized, ggate)
        del normalized, ggate
        dmessage, ddensity = torch.empty_like(message), torch.empty_like(density)
        if len(message):
            _norm_vjp[(len(message),)](message, density, gnorm, dmessage, ddensity, len(message),
                message.size(1), self.beta, self.alpha, triton.next_power_of_2(message.size(1)),
                enable_fp_fusion=False, num_warps=4)
        dprojected = self.linear_res.apply_linear(gnorm, transpose=True) if needed[3] else None
        return tuple(value if flag else None for value, flag in
                     zip((dmessage, ddensity, dprevious, dprojected), needed, strict=True))


@triton.jit
def _linear_energy(X, W, E, N, S: tl.constexpr, OFFSET: tl.constexpr,
                   C: tl.constexpr, BC: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BC)
    x = tl.load(X + n * S + OFFSET + c, c < C, 0.).to(tl.float64)
    w = tl.load(W + c, c < C, 0.).to(tl.float64)
    tl.store(E + n, tl.sum(x * w, 0))
