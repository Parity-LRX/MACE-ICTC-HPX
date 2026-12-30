# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""First-order OMat table nodes with bounded, page-local selector GEMMs.

Only the first layer needs a species selector. Its linear readout and product
transpose need no contraction output in backward. The final layer instead
computes the FP64 scalar readout and its input gradient together.
"""
from __future__ import annotations

import weakref
from .frozen_policy import getenv

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..models.factorized_contraction import _plan, _projected_bank
from ..models.flat_species_circuit import _raw
from ..models.foundation_linear import linear_plan
from ..models.periodic.frozen_inference import (
    _ChannelMap, _final_readout, _linear_readout, _linear_readout_adjoint,
)
from ..models.pure_cartesian_ictd_fix import (
    ElementConditionedLinearSO3, ICTDBridgeUProductBasisBlockSO3,
    MACEStyleScalarReadoutSO3, _Normalize2MomSiLU,
)
from ..models.pure_cartesian_ictd_layers import EquivariantScalarReadoutSO3, _fp64_readout_weight
from ..models.reference_u_residency import offload_reference_u
from ..models.species_linear import grouped_species_linear


@triton.jit
def _selector_layout(X, Y, ORDER, RHO, NORMALIZED, DRHO,
                     STRIDE: tl.constexpr, WIDTH: tl.constexpr, OFFSET: tl.constexpr,
                     C: tl.constexpr, M: tl.constexpr, AVG: tl.constexpr,
                     PACK: tl.constexpr, REVERSE: tl.constexpr, REDUCE: tl.constexpr,
                     BLOCK: tl.constexpr):
    # The species sort is a permutation, including on incomplete final pages.
    # No per-node weight expansion, padded GEMM rows or atomic scatter.
    row = tl.program_id(0).to(tl.int64)
    node = tl.load(ORDER + row)
    i = tl.arange(0, BLOCK)
    valid = i < C * M
    flat = node * WIDTH + OFFSET
    if PACK:
        src = flat + (i % C) * M + i // C
        dst = row * (C * M) + i
    else:
        src = row * (C * M) + (i % M) * C + i // M
        dst = flat + i
    value = tl.load(X + src, valid, 0.)
    if PACK == REVERSE:
        inv = libdevice.rcp_rn(tl.load(RHO + node * STRIDE) + 1.)
        if REDUCE:
            # d/d rho (s * avg/(rho+1)) = -normalized/(rho+1).
            # Degree launches are ordered and each writes every row once.
            x = tl.load(NORMALIZED + src, valid, 0.)
            update = -tl.sum(value * x, 0) * inv
            if OFFSET != 0:
                update += tl.load(DRHO + node)
            tl.store(DRHO + node, update)
        value *= inv * AVG
    else:
        value *= 1. / AVG
    tl.store(Y + dst, value, valid)


@triton.jit
def _residual_norm(X, RHO, G, Y, DRHO, STRIDE: tl.constexpr, WIDTH: tl.constexpr,
                   AVG: tl.constexpr, REVERSE: tl.constexpr, BLOCK: tl.constexpr):
    node = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, BLOCK)
    index = node * WIDTH + i
    x = tl.load(X + index, i < WIDTH, 0.) * (1. / AVG)
    inv = libdevice.rcp_rn(tl.load(RHO + node * STRIDE) + 1.)
    if REVERSE:
        g = tl.load(G + index, i < WIDTH, 0.)
        value = (g * (inv * AVG)) * (1. / AVG)
        tl.store(DRHO + node, -(tl.sum(g * x, 0) * AVG) * (inv * inv))
    else:
        value = x * (inv * AVG)
    tl.store(Y + index, value, i < WIDTH)


@triton.jit
def _last_readout(PREV, SC, SPECIES, SKIP, PRODUCT, TAIL, SEED, ENERGY, DPREV, DSC,
                  STRIDE: tl.constexpr, C: tl.constexpr, H: tl.constexpr,
                  BC: tl.constexpr, BH: tl.constexpr, ACTIVATION: tl.constexpr,
                  SEEDED: tl.constexpr, NEED_PREV: tl.constexpr, NEED_SC: tl.constexpr,
                  BIAS=None, COMPACT: tl.constexpr = False):
    # Only the scalar prefix participates in the residual. Each frozen matrix
    # already includes the first readout layer, so neither forward nor reverse
    # needs a [nodes, channels] product/skip sum.
    n = tl.program_id(0).to(tl.int64)
    z = tl.load(SPECIES + n)
    i, j = tl.arange(0, BC), tl.arange(0, BH)
    valid = (j[:, None] < H) & (i[None, :] < C)
    offset = j[:, None] * C + i[None, :]
    a = tl.load(PREV + n * STRIDE + i, i < C, 0.).to(tl.float64)
    b = tl.load(SC + n * C + i, i < C, 0.).to(tl.float64)
    skip = tl.load(SKIP + z * H * C + offset, valid, 0.)
    product = tl.load(PRODUCT + offset, valid, 0.)
    hidden = tl.sum(skip * a[None, :] + product * b[None, :], axis=1)
    if BIAS is not None:
        hidden += tl.load(BIAS + z * H + j, j < H, 0.)
    exp = libdevice.exp(-tl.abs(hidden))
    sigmoid = tl.where(hidden >= 0., 1. / (1. + exp), exp / (1. + exp))
    tail = tl.load(TAIL + j, j < H, 0.)
    scale = tl.full((), ACTIVATION, tl.float64)
    tl.store(ENERGY + n, tl.sum(tail * hidden * sigmoid, 0) * scale)
    if SEEDED:
        scale *= tl.load(SEED + n).to(tl.float64)
    dh = tail * sigmoid * (1. + hidden * (1. - sigmoid)) * scale
    if NEED_PREV:
        stride = C if COMPACT else STRIDE
        tl.store(DPREV + n * stride + i, tl.sum(dh[:, None] * skip, axis=0), i < C)
    if NEED_SC:
        tl.store(DSC + n * C + i, tl.sum(dh[:, None] * product, axis=0), i < C)


def _product_map(product):
    """Keep e3nn's common path multiplier *after* each FP32 GEMM."""
    inputs, outputs = linear_plan(product.linear)
    c = product.channels
    if len(inputs) != len(outputs) or len(outputs) != product.target_lmax + 1:
        raise ValueError("Expected matching product input/output degrees")
    weights, scales = [], []
    for degree, (channels, width, paths) in enumerate(outputs):
        if (len(paths) != 1 or paths[0][0] != degree or paths[0][3] != (c, c)
                or inputs[degree][:2] != (c, 2*degree+1) or (channels, width) != inputs[degree][:2]):
            raise ValueError("Expected one square product linear per OMat degree")
        _, _, sl, shape, scale = paths[0]
        weights.append(product.linear.weight[sl].view(shape).T)
        scales.append(scale)
    if len(set(scales)) != 1:
        raise ValueError("Expected a shared OMat product path scale")
    return _ChannelMap(tuple(weights), implementation="cublas"), scales[0]


def _composed_readout(product, first, weight, skip, matrix, scale):
    """Share the frozen FP64 maps across graph plans on the same CUDA stream."""
    # Key the original checkpoint tensors, not temporary casts or the
    # transposed copy in a graph plan. No closure or page state enters this
    # cache. A different stream builds its own maps in stream order.
    sources = (product.linear.weight, skip, first.weight)
    source = getattr(first, "_energy_weight_fp64", None)
    if source is not None:
        sources += (source,)
    try:
        versions = tuple((id(t), t.data_ptr(), t._version, t.shape, t.dtype, t.device) for t in sources)
    except RuntimeError:
        # Inference tensors without a version counter cannot be cached.
        versions = None
    maps = {}
    if versions is not None:
        signature = versions, getattr(first, "_energy_weight_version", None), scale
        cached = getattr(product, "_frozen_omat_readout", None)
        if cached is not None and cached[0] == signature:
            maps = cached[1]
        else:
            product._frozen_omat_readout = signature, maps
    stream = weight.device, torch.cuda.current_stream(weight.device).cuda_stream
    if stream not in maps:
        maps[stream] = ((weight[None] @ skip.double()).contiguous(),
                        (weight @ matrix.double()).mul_(scale))
    return maps[stream]


class FrozenOMatNodeVJP:
    """Frozen, single-head density interaction on one OMat node page."""

    @torch.no_grad()
    def __init__(self, stage):
        # Stages own this operator. A strong back-reference would keep a retired
        # page's species, one-hot attributes and row indices alive until GC.
        self.stage = weakref.proxy(stage)
        layer, product, readout = stage.layer, stage.product, stage.readout
        if any(m.training or any(p.requires_grad for p in m.parameters())
               for m in (layer, product, readout)) or stage.readout_scale.requires_grad:
            raise ValueError("OMat node fusion requires frozen evaluation weights")
        if (not isinstance(product, ICTDBridgeUProductBasisBlockSO3)
                or product.channels != layer.channels or product.lmax != layer.target_lmax
                or not all(isinstance(m, torch.nn.Identity) for m in (
                    layer.message_norm, layer.sc_norm, layer.message_output_scale, layer.sc_output_scale))):
            raise ValueError("Unsupported frozen OMat node layout or normalization")
        self.channels = layer.channels
        self.average = float(layer.avg_num_neighbors)
        self.fused_normalization = (getenv("HPX_OMAT_NORMALIZED_CIRCUIT", "0") == "1"
                                    and self.channels == 128)
        self.product, self.path_scale = _product_map(product)
        self.linear = isinstance(readout, EquivariantScalarReadoutSO3)
        self.fused_readout = not self.linear and getenv("HPX_FROZEN_NODE_READOUT_FUSION", "0") == "1"
        self.readout_kernel = _last_readout
        if self.linear:
            selector = layer.message_selector
            if (layer.use_self_connection or layer.self_connection is not None
                    or not isinstance(selector, ElementConditionedLinearSO3)
                    or selector.bias is not None or selector.lmax != product.lmax
                    or readout.readout.bias is not None):
                raise ValueError("Expected an unbiased OMat first selector and scalar readout")
            self.selector = tuple(selector.weights[str(l)] for l in range(product.lmax+1))
            self.weight = (_fp64_readout_weight(readout.readout) * stage.readout_scale).contiguous()
        else:
            skip = layer.self_connection
            if (not layer.use_self_connection or layer.sc_lmax != 0 or product.target_lmax != 0
                    or not isinstance(skip, ElementConditionedLinearSO3) or skip.bias is not None
                    or not isinstance(readout, MACEStyleScalarReadoutSO3)
                    or not isinstance(readout.activation, _Normalize2MomSiLU)
                    or readout.linear_1.bias is not None or readout.linear_2.bias is not None):
                raise ValueError("Expected an OMat scalar residual and normalized SiLU readout")
            self.skip = skip.weights["0"]
            self.weight = _fp64_readout_weight(readout.linear_1).contiguous()
            self.tail = (_fp64_readout_weight(readout.linear_2) * stage.readout_scale).contiguous()
            self.activation = readout.activation._scale
            if self.fused_readout:
                # These matrices depend only on the frozen checkpoint. Keep
                # the full element bank and compose in readout precision.
                self.readout_skip, self.readout_product = _composed_readout(
                    product, readout.linear_1, self.weight, self.skip, self.product.matrices[0], self.path_scale)
                if (self.channels == 128 and self.weight.size(0) == 16
                        and getenv("HPX_OMAT_FP32_HIDDEN_READOUT", "0") == "1"):
                    from .omat_frozen_readout import last_readout

                    self.readout_kernel = last_readout

        owner = product.symmetric_contractions
        if (not getattr(owner, "_factorized_contraction", False)
                or not getattr(owner, "_species_circuit", False)
                or not getattr(owner, "_factorized_circuit", False)
                or getattr(owner, "_partitioned_circuit", False)
                or getattr(owner, "_staged_circuit", False)
                or getattr(owner, "_deployment_contraction", None) is not None):
            raise ValueError("OMat node fusion requires the generated indexed bridge-U circuit")
        x = product.linear.weight.new_empty(1, self.channels, (product.lmax+1)**2)
        if (not x.is_cuda or torch.version.hip or x.dtype != torch.float32
                or stage.species.dtype != torch.int64 or stage.species.device != x.device
                or stage.species.ndim != 1 or not stage.species.is_contiguous()):
            raise ValueError("Expected CUDA FP32 weights and contiguous int64 OMat species")
        plan = _plan(owner, x)
        if plan is None:
            raise ValueError("SC constants do not reconstruct within the generated-plan precision budget")
        offload_reference_u(owner, x, requested=True)
        self.bank = _projected_bank(owner, plan, x).contiguous()
        if getattr(owner, "_compact_circuit_adjoints", False):
            from ..models.partitioned_circuit import compact_plan

            plan = compact_plan(plan)
        self.plan = plan
        if (plan["input_size"] != x.size(2)
                or plan["sizes"] != [2*l+1 for l in range(product.target_lmax+1)]):
            raise ValueError("Incompatible OMat contraction degrees")
        torch._assert_async(((stage.species >= 0) & (stage.species < self.bank.size(0))).all(),
                            "Species index outside the coefficient bank")

    def _normalize(self, message, density, rows, grad=None, normalized=None):
        reverse = grad is not None
        n, width = message.shape
        output = message.new_empty(n, width)
        drho = density.new_empty(n, 1) if reverse else None
        if not n:
            return output, drho
        if not self.linear or getattr(self, "selector_folded", False):
            _residual_norm[(n,)](message, density, grad, output, drho, density.stride(0),
                width, self.average, reverse, triton.next_power_of_2(width),
                enable_fp_fusion=False, num_warps=4)
            return output, drho

        # Compact only the current page. One temporary for each GEMM operand,
        # reused across the degrees, even for very unbalanced species counts.
        order = rows[0][1] if len(rows) == 1 else torch.cat([index for _, index in rows])
        c = self.channels
        scratch = message.new_empty(2, n*(2*len(self.selector)-1), c)
        for degree, bank in enumerate(self.selector):
            m = 2*degree + 1
            packed, result = scratch[:, :n*m].unbind()
            args = (order, density, normalized, drho, density.stride(0), width, degree*degree*c, c, m,
                    self.average)
            block = triton.next_power_of_2(m*c)
            _selector_layout[(n,)](grad if reverse else message, packed, *args, True, reverse,
                                    reverse, block, enable_fp_fusion=False, num_warps=4)
            start = 0
            for species, index in rows:
                stop = start + index.numel()*m
                weight = bank[species]
                torch.mm(packed[start:stop], weight if reverse else weight.T, out=result[start:stop])
                start = stop
            _selector_layout[(n,)](result, output, *args, False, reverse, False, block,
                                    enable_fp_fusion=False, num_warps=4)
        return output, drho

    def _circuit(self, features, species, density=None, grad=None):
        if density is not None:
            from .omat_normalized_circuit import normalized_circuit

            return normalized_circuit(features, density, self.bank, species,
                                      self.plan, self.average, grad)
        return _raw(features, self.bank, species, self.plan, int(grad is not None), grad)

    def _input(self, message, density, rows):
        if (self.fused_normalization and self.plan["input_size"] == 16
                and (not self.linear or getattr(self, "selector_folded", False))):
            return message, density
        return self._normalize(message, density, rows)[0], None

    def _features(self, normalized, previous, species, rows, density=None):
        value = self._circuit(normalized, species, density)
        feature = self.product.apply(value, species).mul_(self.path_scale)
        if not self.linear:
            scalar = previous[:, :self.channels, None]
            feature.add_(grouped_species_linear(scalar, self.skip, rows).squeeze(-1))
        if self.stage.sc0 is not None:
            feature[:, :self.channels].add_(self.stage.sc0[species].to(feature))
        return feature

    def _readout(self, feature, count, denergy=None):
        energy = feature.new_zeros(len(feature), dtype=torch.float64)
        c = self.channels
        gradient = None
        if not self.linear:
            gradient = torch.empty_like(feature) if count == len(feature) else torch.zeros_like(feature)
        if count:
            if self.linear:
                _linear_readout[(count,)](feature, self.weight, energy, c, feature.size(1),
                    triton.next_power_of_2(c), 1., True, WIDE=True)
            else:
                hidden = self.weight.size(0)
                # The optional multiplier in this kernel is applied only to
                # the FP64 readout adjoint, before its final cast to FP32.
                seed = energy if denergy is None else denergy[:count].contiguous()
                _final_readout[(count,)](feature, self.weight, self.tail, seed, energy,
                    gradient, c, hidden, triton.next_power_of_2(c), triton.next_power_of_2(hidden),
                    1., 1., 0., self.activation, denergy is not None, WIDE=True)
        return energy, gradient

    def _page(self, sl, message, density):
        page, rows = self.stage.pages[sl.start]
        if (page != sl or message.shape != (sl.stop-sl.start, self.channels*self.plan["input_size"])
                or density.shape != (len(message), 1)):
            raise ValueError("Expected a complete OMat message and density page")
        count = max(0, min(sl.stop, self.stage.energy_nodes) - sl.start)
        return self.stage.species[sl], rows, count

    def _last(self, normalized, previous, species, count, needed, denergy, density=None):
        c, h = self.channels, self.weight.size(0)
        n = len(normalized)
        energy = normalized.new_zeros(n, dtype=torch.float64)
        dprevious = previous.new_zeros(previous.shape) if needed[2] else None
        gsc = None
        if needed[0] or needed[1]:
            gsc = normalized.new_empty(n, c) if count == n else normalized.new_zeros(n, c)
        if count:
            value = self._circuit(normalized, species, density)
            seed = None if denergy is None else denergy[:count].contiguous()
            self.readout_kernel[(count,)](previous.contiguous(), value, species, self.readout_skip,
                self.readout_product, self.tail, seed, energy, dprevious, gsc, previous.size(1),
                c, h, triton.next_power_of_2(c), triton.next_power_of_2(h), self.activation,
                seed is not None, dprevious is not None, gsc is not None,
                getattr(self, "readout_bias", None), num_warps=4)
        return energy, dprevious, gsc

    @torch.no_grad()
    def evaluate(self, message, density, previous, projected, sl):
        species, rows, count = self._page(sl, message, density)
        normalized, circuit_density = self._input(message.contiguous(), density, rows)
        feature = self._features(normalized, previous, species, rows, circuit_density)
        return feature, self._readout(feature, count)[0]

    @torch.no_grad()
    def vjp(self, message, density, previous, projected, sl, needed, dfeature=None, denergy=None,
            *, last=False):
        species, rows, count = self._page(sl, message, density)
        message = message.contiguous()
        normalized, circuit_density = self._input(message, density, rows)
        if self.fused_readout and last and dfeature is None:
            energy, dprevious, gsc = self._last(normalized, previous, species, count, needed,
                                              denergy, circuit_density)
        else:
            energy, dprevious, gsc = self._product_vjp(normalized, previous, species, rows, count,
                                                      needed, dfeature, denergy, last, circuit_density)
        dmessage = drho = None
        if gsc is not None:
            if circuit_density is not None:
                dmessage, drho = self._circuit(message, species, circuit_density, gsc)
            else:
                grad = self._circuit(normalized, species, grad=gsc)
                dmessage, drho = self._normalize(message, density, rows, grad, normalized)
            del gsc
        # OMat has no projected-input dependence. The shared wrapper fills a
        # requested but unused input with zeros, as for allow_unused=True.
        return energy, (dmessage if needed[0] else None, drho if needed[1] else None, dprevious, None)

    def _product_vjp(self, normalized, previous, species, rows, count, needed, dfeature,
                     denergy, last, density=None):
        energy = gout = None
        if last or (not self.linear and denergy is not None):
            feature = self._features(normalized, previous, species, rows, density)
            energy, gout = self._readout(feature, count, denergy)
            del feature
        if gout is None:
            # No SC forward for the intermediate VJP. An absent energy seed
            # means zero for a projection-only backward and one for a last sum.
            gout = (normalized.new_zeros(len(normalized), self.product.output_size)
                    if dfeature is None else dfeature.clone(memory_format=torch.contiguous_format))
            if count and (last or denergy is not None):
                seed = denergy[:count].contiguous() if denergy is not None else gout
                _linear_readout_adjoint[(triton.cdiv(count*self.channels, 128),)](
                    gout, self.weight, seed, count, self.channels, gout.size(1), 1.,
                    denergy is not None, 128, WIDE=True)
        elif dfeature is not None:
            gout.add_(dfeature)
        dprevious = None
        if not self.linear and needed[2]:
            dprevious = torch.zeros_like(previous)
            dprevious[:, :self.channels].copy_(
                grouped_species_linear(gout[:, :, None], self.skip.mT, rows).squeeze(-1))
        gsc = None
        if needed[0] or needed[1]:
            gsc = self.product.apply(gout.mul_(self.path_scale), species, adjoint=True)
        return energy, dprevious, gsc
