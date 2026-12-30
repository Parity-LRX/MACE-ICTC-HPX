# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Page-local OMat second projection, normalized contraction and frozen VJP.

The packed path matrix occupies planes [2,42) of a single workspace.
Forward replaces consumed path rows by degree projections. Reverse uses
the opposite order to replace the seeded degree gradients by path rows.
Only unit cotangents survive this call. Each incoming energy cotangent
scales its own receiver before the sender/edge transpose.
"""
from __future__ import annotations

from math import isfinite
from .frozen_policy import getenv

import torch
import triton
import triton.language as tl

from .layer_prefix import scale_adjoint
from .omat_degree_nodes import _kernel, _replace
from .omat_joint_message import JointMessage
from .omat_node_vjp import FrozenOMatNodeVJP, _last_readout
from .omat_normalized_circuit import _source as _normalized_source


_C = 128
_WIDTH = 42
_PATH = (2, 4, 13, 28, 42)
_DEGREE = (0, 1, 4, 9, 16)


def _circuit(node):
    """Change the input and transpose addresses of the HPX scalar circuit."""
    kernel = getattr(node, "_terminal_kernel", None)
    if kernel is None:
        source = _normalized_source(node.plan)
        for ell in range(4):
            start, m = ell*ell, 2*ell+1
            for j in range(m):
                i = start+j
                old = f"n*C*16+{start}*C+c*{m}+{j}"
                new = f"({start}*N+n*{m}+{j})*C+c"
                source = _replace(source, f"raw{i}=tl.load(X+{old},valid,0.)",
                                  f"raw{i}=tl.load(X+{new},valid,0.)")
                value = f"_mul(_mul(dn{i},scale),1./AVG)"
                source = _replace(source, f"tl.store(Y+{old},{value},valid)",
                                  f"tl.store(Y+{new},{value},valid)")
        # The node owns executable code only. No input, page or graph is
        # retained by this cache.
        node._terminal_kernel = kernel = _kernel(source)
    return kernel


@triton.jit
def _seed(DM, SEED, OUTPUT, N, STRIDE, C: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, C)
    scale = tl.load(SEED+n*STRIDE).to(tl.float32)
    for ell in tl.static_range(4):
        for k in tl.static_range(2*ell+1):
            addr = (ell*ell*N+n*(2*ell+1)+k)*C+c
            tl.store(OUTPUT+addr, tl.load(DM+addr)*scale)


@triton.jit
def _previous(DP, SEED, OUTPUT, STRIDE, C: tl.constexpr):
    # The scalar readout uses only the first C channels. Materialize the
    # three missing vector components when the caller asks for its VJP.
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, C)
    scale = tl.load(SEED+row*STRIDE).to(tl.float32)
    output = OUTPUT+row*(4*C)+c
    tl.store(output, tl.load(DP+row*C+c)*scale)
    for i in tl.static_range(1, 4):
        tl.store(output+i*C, 0.*scale)


def _scaled_previous(dprevious, seed):
    if dprevious is None or dprevious.size(1)!=_C:
        return scale_adjoint(dprevious,seed)
    result = dprevious.new_empty(len(dprevious),4*_C)
    _previous[(len(dprevious),)](dprevious,seed,result,seed.stride(0),_C,num_warps=4)
    return result


def _projection(work, parts, n, reverse, source=None):
    # In units of n*C the output slices [0,1), [1,4), [4,9), [9,16)
    # all end before or exactly at the start of their input path slices.
    # No GEMM aliases either operand or any still-live adjacent degree.
    stride = n*_C
    components = work if source is None else source
    for ell in (range(3,-1,-1) if reverse else range(4)):
        weight = parts[ell][3]
        path = work[_PATH[ell]*stride:_PATH[ell+1]*stride].view(-1,weight.size(1))
        degree = components[_DEGREE[ell]*stride:_DEGREE[ell+1]*stride].view(-1,_C)
        if reverse:
            torch.mm(degree, weight, out=path)
        else:
            torch.mm(path, weight.T, out=degree)


def _page(work, node, species, density, previous, energy, dmessage, drho, dprevious):
    kernel = _circuit(node)
    n, h = len(energy), node.weight.size(0)
    stride = n*_C
    message = work[:16*stride]
    # The projection consumed all raw paths. Reuse their dead storage
    # for the scalar contraction and its seed, even on partial VJPs.
    value = work[16*stride:17*stride]
    reverse = dmessage is not None or drho is not None
    grad = work[17*stride:18*stride] if reverse else None
    kernel[(n,)](message, node.bank, message, message, node.bank, species, value,
        density, None, n, _C, density.stride(0), node.average, 0, False, False, _C,
        False, num_warps=4, enable_fp_fusion=True)
    readout = getattr(node, "readout_kernel", _last_readout)
    readout[(n,)](previous, value, species, node.readout_skip,
        node.readout_product, node.tail, None, energy, dprevious, grad, previous.size(1),
        _C, h, _C, triton.next_power_of_2(h), node.activation, False,
        dprevious is not None, reverse, getattr(node, "readout_bias", None),
        dprevious is not None and dprevious.size(1)==_C, num_warps=4)
    if reverse:
        if dmessage is None:
            dmessage = work[18*stride:34*stride]
        if drho is None:
            drho = work[34*stride:34*stride+n]
        kernel[(n,)](message, node.bank, grad, message, node.bank, species, dmessage,
            density, drho, n, _C, density.stride(0), node.average, 1, False, False, _C,
            False, num_warps=4, enable_fp_fusion=True)


class _TerminalEnergy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, coordinate, interval, source, receiver, pointer, arcs,
                density, previous, parts, node, species, cap):
        n = len(x)
        stage_grads = ctx.needs_input_grad
        transpose = any(stage_grads[:3])
        energy = x.new_empty(n, dtype=torch.float64)
        dmessage = x.new_empty(n,16*_C) if transpose else None
        drho = density.new_empty(n,1) if stage_grads[8] else None
        ctx.previous_width = previous.size(1)
        dprevious = None
        if stage_grads[9]:
            compact = ctx.previous_width==_C or getenv("HPX_OMAT_COMPACT_PREVIOUS", "0")=="1"
            dprevious = previous.new_empty(n,_C) if compact else torch.zeros_like(previous)
        joint = parts[0][0]
        args = (x,y,coordinate,interval,source,receiver,joint.offsets,*(p[2] for p in parts))
        work = x.new_empty(cap*_WIDTH*_C)
        for start in range(0,n,cap):
            stop = min(n,start+cap)
            count = stop-start
            sl = slice(start,stop)
            paths = work[2*count*_C:_WIDTH*count*_C]
            joint.extension.joint_forward(*args,pointer,arcs,paths,start,count,-1,joint.channels)
            _projection(work, parts, count, False)
            _page(work,node,species[sl],density[sl],previous[sl],energy[sl],
                  None if dmessage is None else dmessage[sl],
                  None if drho is None else drho[sl],
                  None if dprevious is None else dprevious[sl])
        inputs = (x,y,coordinate,interval,source,receiver,pointer,arcs)
        ctx.save_for_backward(*(inputs if transpose else (None,)*8),dmessage,drho,dprevious)
        ctx.parts = parts if transpose else None
        ctx.cap = cap
        return energy

    @staticmethod
    def backward(ctx, seed):
        if torch.is_grad_enabled():
            raise RuntimeError("Frozen OMat tables support first derivatives")
        x,y,coordinate,interval,source,receiver,pointer,arcs,dm,drho,dprevious = ctx.saved_tensors
        dx = dy = dr = None
        if dm is not None:
            parts, cap = ctx.parts, ctx.cap
            joint = parts[0][0]
            args = (x,y,coordinate,interval,source,receiver,joint.offsets,*(p[2] for p in parts))
            dx,dy,dr = torch.zeros_like(x),torch.zeros_like(y),torch.zeros_like(coordinate)
            work = x.new_empty(cap*_WIDTH*_C)
            for start in range(0,len(x),cap):
                stop = min(len(x),start+cap)
                count = stop-start
                paths = work[2*count*_C:_WIDTH*count*_C]
                if joint.seeded:
                    # The channel map never mixes receivers. Its transpose
                    # can act directly on the saved unit gradient. Apply
                    # this row's seed to V before any cross-receiver sum.
                    _projection(work,parts,count,True,dm[start:stop].view(-1))
                    joint.extension.joint_seeded(*args,paths,dx,dy,dr,pointer,arcs,seed[start:stop],
                                                 count,0,start,_C)
                else:
                    _seed[(count,)](dm[start:stop],seed[start:stop],work,count,seed.stride(0),
                                    _C,num_warps=4)
                    _projection(work,parts,count,True)
                    joint.extension.joint_backward(*args,paths,dx,dy,dr,pointer,arcs,count,0,start,_C)
            joint.finish_harmonics(dy)
            # The last view keeps the complete path allocation alive.
            # Release it before allocating scaled per-node cotangents.
            del paths, work
        # The original last-energy convention rounds each seed to its
        # target FP32 dtype. Keep the saved unit gradients reusable.
        values = tuple(value if need else None for value,need in
                       zip((dx,dy,dr),ctx.needs_input_grad[:3],strict=True))
        # A bridge may already expose the residual as a standalone scalar
        # field. Its transpose expects exactly that width at this boundary.
        residual = (scale_adjoint(dprevious,seed) if ctx.previous_width==_C
                    else _scaled_previous(dprevious,seed))
        return (*values,None,None,None,None,None,scale_adjoint(drho,seed),
                residual,None,None,None,None)


def terminal_energy(x,y,coordinate,interval,source,receiver,pointer,arcs,density,previous,parts,stage):
    """Return None for any layout outside the complete local frozen contract."""
    n = len(x)
    node = getattr(stage,"frozen_vjp",None)
    if (n<4 or len(parts)!=4 or not isinstance(node,FrozenOMatNodeVJP)
            or node.linear or not node.fused_normalization or not node.fused_readout
            or node.channels!=_C or node.plan["input_size"]!=16
            or tuple(node.plan["sizes"])!=(1,) or node.plan["final"]["sizes"][3]!=1
            or stage.owned_nodes!=n or stage.energy_nodes!=n or len(stage.species)!=n
            or not isfinite(node.average) or node.average<=0 or 0 not in stage.pages):
        return None
    joint = parts[0][0]
    if (not isinstance(joint,JointMessage) or not joint.wide_reverse
            or x.shape!=(n,4*_C) or previous.shape not in ((n,_C),(n,4*_C)) or not x.is_cuda
            or density.shape!=(n,1) or density.stride(1)!=1 or density.device!=x.device
            or density.dtype!=torch.float32 or stage.species.shape!=(n,)
            or stage.species.dtype!=torch.int64 or stage.species.device!=x.device
            or not stage.species.is_contiguous() or node.bank.requires_grad
            or any(a.dtype!=torch.float32 or a.device!=x.device or not a.is_contiguous()
                   for a in (x,y,coordinate,previous,node.bank))):
        return None
    page = stage.pages[0][0].stop
    limit = min(page,32768,15*n//_WIDTH)
    if not limit:
        return None
    pages = (n+limit-1)//limit
    cap = (n+pages-1)//pages
    schedule = getattr(stage, "window_schedule", None)
    if schedule is not None:
        cap = schedule.terminal_rows
        ordered = getattr(stage, "ordered_joint", None)
        if ordered is not None:
            parts = ((ordered, *parts[0][1:]), *parts[1:])
    return _TerminalEnergy.apply(x,y,coordinate,interval,source,receiver,pointer,arcs,
                                 density,previous,parts,node,stage.species,cap)
