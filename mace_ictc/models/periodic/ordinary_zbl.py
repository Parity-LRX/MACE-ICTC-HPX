# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Ordinary checkpoint ZBL on reciprocal periodic half bonds.

The ordinary wrapper assigns half the directed pair value to each endpoint.
Its two directions therefore contribute one full pair value per endpoint.
This term is added after the network's scale and shift. A coordinate adjoint
must weight its radial derivative by the sum of the two endpoint seeds.
"""

from math import isfinite

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..zbl import (
    ZBLConfig, ZBLRepulsionWrapper, _COULOMB_EV_ANGSTROM,
    _ZBL_COEFF, _ZBL_EXP, _ZBL_SCREENING_PREFAC,
)
from .native_launch import launch


def _snapshot(config):
    values = tuple(float(v) for v in (config.inner_cutoff, config.outer_cutoff,
                                      config.exponent, config.energy_scale))
    if not all(map(isfinite, values)):
        raise ValueError("Ordinary ZBL requires finite cutoffs, exponent and energy scale")
    result = ZBLConfig(bool(config.enabled), *values)
    result.validate()
    return result


def unwrap_zbl(model):
    """Separate the one known ordinary wrapper without changing the model."""
    if type(model) is not ZBLRepulsionWrapper:
        if isinstance(model, ZBLRepulsionWrapper):
            raise ValueError("Unknown ZBL wrapper subclass cannot use the ordinary half-bond schedule")
        return model, None
    core = model.base_model
    if isinstance(core, ZBLRepulsionWrapper):
        raise ValueError("Nested ZBL wrappers are unsupported")
    if not model.zbl_enabled:
        return core, None
    config = _snapshot(ZBLConfig(True, model.zbl_inner_cutoff, model.zbl_outer_cutoff,
                                 model.zbl_exponent, model.zbl_energy_scale))
    cutoff = float(core.max_radius)
    if not isfinite(cutoff) or config.outer_cutoff > cutoff:
        raise ValueError("ZBL outer cutoff must not exceed the finite backbone cutoff")
    return core, config


@triton.jit
def _pair(radius, zs, zt, PAIR, SPECIES: tl.constexpr, INNER: tl.constexpr,
          OUTER: tl.constexpr, DERIVATIVE: tl.constexpr):
    # The packed header holds the original four FP64 weights and exponents.
    # Never route these constants through Triton's runtime scalar arguments.
    index = 8 + (zs.to(tl.int64)*SPECIES + zt.to(tl.int64))*2
    length = tl.load(PAIR+index)
    prefactor = tl.load(PAIR+index+1)
    minimum = tl.full((), 1.e-12, tl.float64)
    r = tl.maximum(radius.to(tl.float64), minimum)
    x = libdevice.div_rn(r, length)
    phi = tl.full(radius.shape, 0., tl.float64)
    if DERIVATIVE:
        slope = tl.full(radius.shape, 0., tl.float64)
    for k in tl.static_range(4):
        exponent = tl.load(PAIR+4+k)
        term = tl.load(PAIR+k)*libdevice.exp(-exponent*x)
        phi += term
        if DERIVATIVE:
            slope -= exponent*term

    inner = tl.full((), INNER, tl.float64)
    outer = tl.full((), OUTER, tl.float64)
    width = tl.full((), OUTER-INNER, tl.float64)
    u = tl.minimum(tl.maximum(libdevice.div_rn(r-inner, width), 0.), 1.)
    polynomial = ((-6.*u+15.)*u-10.)*u*u*u+1.
    switch = tl.where(r<=inner, 1., tl.where(r>=outer, 0., polynomial))
    value = libdevice.div_rn(prefactor*phi, r)
    if DERIVATIVE:
        # dS/du = -30 u^2 (1-u)^2, zero at both endpoints.
        ds = libdevice.div_rn(-30.*u*u*(1.-u)*(1.-u), width)
        dv = libdevice.div_rn(prefactor*libdevice.div_rn(slope, length)-value, r)
        # torch.clamp passes the gradient through at equality.
        return tl.where((radius>=minimum) & (r<outer), dv*switch+value*ds, 0.)
    else:
        return tl.where(r<outer, value*switch, 0.)


@triton.jit
def radial_term(radius, zs, zt, PAIR, SPECIES: tl.constexpr, INNER: tl.constexpr,
                OUTER: tl.constexpr):
    """Physical dV/dr before the endpoint seeds for a vector of half bonds."""
    slope = tl.full(radius.shape, 0., tl.float64)
    active = ((radius>=tl.full((), 1.e-12, tl.float64)) &
              (radius<tl.full((), OUTER, tl.float64)))
    if tl.max(active.to(tl.int32), axis=0)!=0:
        # The final block may contain padded lanes without an endpoint.
        slope = _pair(radius, tl.where(active, zs, 0), tl.where(active, zt, 0),
                      PAIR, SPECIES, INNER, OUTER, True)
    return slope


@triton.jit
def _append(PTR, ARCS, SRC, DST, R, TYPES, PAIR, ATOMIC, RS, TS, AS,
            SPECIES: tl.constexpr, INNER: tl.constexpr, OUTER: tl.constexpr,
            BLOCK: tl.constexpr):
    node = tl.program_id(0).to(tl.int64)
    begin, end = tl.load(PTR+node), tl.load(PTR+node+1)
    z = tl.load(TYPES+node*TS)
    lane = tl.arange(0, BLOCK)
    total = tl.full((BLOCK,), 0., tl.float64)
    for first in range(begin, end, BLOCK):
        slot = first+lane
        arc = tl.load(ARCS+slot, slot<end, 0)
        edge = arc//2
        radius = tl.load(R+edge*RS, slot<end, 0.).to(tl.float64)
        active = (slot<end) & (radius<tl.full((), OUTER, tl.float64))
        if tl.max(active.to(tl.int32), axis=0)!=0:
            other = tl.where((arc & 1)==0, tl.load(SRC+edge, active, 0),
                             tl.load(DST+edge, active, 0))
            neighbor = tl.load(TYPES+other*TS, active, 0)
            pair = _pair(radius, z, neighbor, PAIR, SPECIES, INNER, OUTER, False)
            total += tl.where(active, pair, 0.)
    tl.store(ATOMIC+node*AS, tl.load(ATOMIC+node*AS)+tl.sum(total, axis=0))


class OrdinaryZBL:
    """Snapshot model-order constants only. No graph, radius or activation cache."""

    def __init__(self, numbers, config, device):
        config = _snapshot(config)
        if not config.enabled:
            raise ValueError("Disabled ordinary ZBL requires no pair evaluator")
        self.numbers = tuple(int(number) for number in numbers)
        self.species = len(self.numbers)
        if not self.species or min(self.numbers)<0 or self.species != len(set(self.numbers)):
            raise ValueError("Expected distinct nonnegative model atomic numbers")
        self.inner, self.outer = config.inner_cutoff, config.outer_cutoff
        # Generate a small immutable species table once. Averaging the two
        # evaluation orders of Z_i Z_j makes the result independent of the
        # orientation chosen by the half-list builder.
        z = torch.tensor(self.numbers, dtype=torch.float64, device="cpu")
        powers = z.clamp_min(1.).pow(config.exponent)
        length = _ZBL_SCREENING_PREFAC / (powers[:, None]+powers[None, :])
        factor = (config.energy_scale*_COULOMB_EV_ANGSTROM*z[:, None])*z[None, :]
        factor = .5*factor+.5*factor.T
        pairs = torch.stack((length, factor), dim=-1)
        if not torch.isfinite(pairs).all() or (length<=0.).any():
            raise ValueError("Ordinary ZBL parameters cannot be represented in FP64")
        header = z.new_tensor((*_ZBL_COEFF, *_ZBL_EXP))
        self.pair_params = torch.cat((header, pairs.flatten())).to(device)

    @torch.no_grad()
    def atomic_add(self, graph, radius, types, atomic, owned_nodes=None, recorder=None):
        """Append unmasked FP64 energies only to the requested owner prefix."""
        count = graph.num_atoms if owned_nodes is None else owned_nodes
        if (not 0<=count<=graph.num_atoms or atomic.ndim!=1
                or len(atomic) not in (count, graph.num_atoms)
                or atomic.dtype!=torch.float64 or (count>1 and atomic.stride(0)==0)
                or radius.shape!=(graph.num_bonds,) or radius.dtype not in (torch.float32, torch.float64)
                or types.shape!=(graph.num_atoms,) or types.dtype not in (torch.int32, torch.int64)
                or any(t.device!=graph.device for t in (radius, types, atomic, self.pair_params))):
            raise ValueError("Invalid ordinary ZBL half-bond buffers or owner extent")
        if count and graph.num_bonds:
            if graph._pointer is None or graph._incidences is None:
                raise ValueError("Ordinary ZBL requires the full endpoint CSR")
            launch(_append, (count,), graph._pointer, graph._incidences, graph._source,
                   graph._receiver, radius, types, self.pair_params, atomic,
                   radius.stride(0), types.stride(0), atomic.stride(0),
                   self.species, self.inner, self.outer, 64,
                   num_warps=2, enable_fp_fusion=False, recorder=recorder)
        return atomic

    def torch_atomic(self, graph, vectors, types=None):
        """Differentiable FP64 energies for exact and short-bond evaluation."""
        if vectors.shape!=(graph.num_bonds, 3) or vectors.device!=graph.device:
            raise ValueError("Expected one physical vector per ordinary half bond")
        if types is None:
            elements, _ = graph._model_species(self.numbers)
            types = graph._native_model_types(elements)
        src, dst = graph._source, graph._receiver
        packed = self.pair_params
        pair = packed[8:].view(self.species, self.species, 2)
        length, prefactor = pair[types[src], types[dst]].unbind(-1)
        # Clamp before sqrt to keep the zero-distance second derivative finite.
        r = vectors.double().square().sum(-1).clamp_min(1.e-24).sqrt()
        x = r/length
        phi = torch.zeros_like(r)
        for k in range(4):
            phi = phi + packed[k]*torch.exp(-packed[k+4]*x)
        u = ((r-self.inner)/(self.outer-self.inner)).clamp(0., 1.)
        polynomial = ((-6.*u+15.)*u-10.)*u*u*u+1.
        switch = torch.where(r<=self.inner, 1., torch.where(r>=self.outer, 0., polynomial))
        values = (prefactor*phi/r)*switch
        atomic = values.new_zeros(graph.num_atoms)
        return atomic.index_add(0, src, values).index_add(0, dst, values)
