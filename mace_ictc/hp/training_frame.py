# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Optional one-frame spatial ordering for ordinary force-loss training only."""
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from ..models.operator_plans import supports_triton_cuda
from .periodic_graph import PeriodicGraph


@dataclass(frozen=True)
class Frame:
    graph: PeriodicGraph
    positions: torch.Tensor
    rank: torch.Tensor

    def evaluate(self, plan, cell):
        result = plan.energy_and_forces(self.graph, self.positions, cell, create_graph=True)
        return dict(result, forces=result["forces"].index_select(0,self.rank),
                    atomic_energy=result["atomic_energy"].index_select(0,self.rank))


def supports(plan):
    model = plan.model
    return (plan._accelerated_training and plan._spec.get("joint_adjoint")
            and plan._spec.get("fp64_training") and plan._species_linear_schedule == "batched"
            and supports_triton_cuda(plan._device)
            and model.channels == 64 and model.ictd_fix_edge_lmax == 3
            and len(model.interactions) == 2 and model.interactions[1].input_lmax == 1
            and model.max_radius == 6.0 and plan._radial.cutoff == 6.0
            and (plan._spec["live_gate_degree"],plan._radial.intervals) in ((5,128),(3,768),(3,1536)))


@triton.jit
def _morton(P,C,ORDER,N,B:tl.constexpr):
    i=tl.program_id(0).to(tl.int64)*B+tl.arange(0,B)
    key=tl.full((B,),0,tl.int32)
    for axis in tl.static_range(3):
        f=tl.full((B,),0.,tl.float32)
        for c in tl.static_range(3):
            f+=tl.load(P+3*i+c,i<N,0.)*tl.load(C+3*c+axis)
        x=((f-tl.floor(f))*1024.).to(tl.int32)&1023
        x=(x | (x << 16)) & 0x030000FF
        x=(x | (x <<  8)) & 0x0300F00F
        x=(x | (x <<  4)) & 0x030C30C3
        x=(x | (x <<  2)) & 0x09249249
        key|=x<<axis
    tl.store(ORDER+i,key,i<N)

@triton.jit
def _live_filter(P,C,L,S,D,KEEP,SHORT,E,LOW:tl.constexpr,CUT:tl.constexpr,B:tl.constexpr):
    e=tl.program_id(0).to(tl.int64)*B+tl.arange(0,B)
    mask=e<E
    src=tl.load(S+e,mask,0)
    dst=tl.load(D+e,mask,0)
    square=tl.full((B,),0.,tl.float64)
    for k in tl.static_range(3):
        x=tl.load(P+3*dst+k,mask,0.).to(tl.float64)-tl.load(P+3*src+k,mask,0.).to(tl.float64)
        for axis in tl.static_range(3):
            x+=tl.load(C+axis*3+k).to(tl.float64)*tl.load(L+3*e+axis,mask,0).to(tl.float64)
        square+=x*x
    # A float constexpr comparison would first round the radius to FP32.
    # Express both bounds in 1e-5 A units before the FP64 comparison.
    hi = tl.full((B,),CUT,tl.int32).to(tl.float64)
    lo = tl.full((B,),LOW,tl.int32).to(tl.float64)
    scaled = square * 100000.0 * 100000.0
    tl.store(KEEP+e,scaled<=hi*hi,mask)
    tl.store(SHORT+e,(scaled<=lo*lo)|(square!=square)|(square==float("inf")),mask)


@torch.no_grad()
def directed(plan, positions, cell, atomic_numbers, batch, edge_src, edge_dst, shifts, device):
    """Reorder the current frame after validation. Never cache a filtered graph."""
    def build(z, groups, src, dst, lattice):
        n, e = z.numel(), src.numel()
        if (not 8192 <= n < (1 << 31) or e < 16*n or positions.shape != (n,3)
                or cell.shape != (1,3,3) or positions.dtype != torch.float32 or cell.dtype != torch.float32
                or positions.device != z.device or cell.device != z.device
                or cell.requires_grad or positions.requires_grad
                or not positions.is_contiguous() or not cell.is_contiguous()):
            return None
        # Each validated GPU shift has magnitude below 512. Bound coordinate
        # and cell magnitudes so FP64 roundoff stays inside the 1e-5 A margin.
        bad = ~((positions.abs().amax() <= 1.e5) & (cell.abs().amax() <= 1.e5))
        inv,info = torch.linalg.inv_ex(cell[0])
        bad |= (info!=0) | ~(inv.abs().amax() <= 1.e5)
        keep=torch.empty_like(src,dtype=torch.bool)
        short=torch.empty_like(keep)
        lower,cut=plan._radial.lower,plan._radial.cutoff
        _live_filter[(triton.cdiv(e,256),)](positions,cell,lattice,src,dst,keep,short,e,
                                          round(lower*100000)+1,round(cut*100000)+1,256)
        if bool(bad | short.any()):
            return None
        active=keep.nonzero().flatten()
        if active.numel() < 16*n:
            return None
        src,dst,lattice=(v.index_select(0,active) for v in (src,dst,lattice))
        key=torch.empty_like(z,dtype=torch.int32)
        _morton[(triton.cdiv(n,128),)](positions,inv.contiguous(),key,n,128)
        order=key.argsort()
        rank=torch.empty_like(order).scatter_(0,order,torch.arange(n,device=z.device))
        src,dst=rank[src],rank[dst]
        reverse=src>dst
        lo,hi=torch.minimum(src,dst),torch.maximum(src,dst)
        lattice=torch.where(reverse[:,None],-lattice,lattice)
        edges=lo.int().argsort(stable=True)
        graph = PeriodicGraph._from_validated_half_bonds(z[order],groups,lo[edges],hi[edges],lattice[edges],
                                                         num_graphs=1,split_species=True)
        return Frame(graph,positions[order],rank)
    with torch.cuda.device(plan._device):
        return PeriodicGraph._pair_training_directed(atomic_numbers,batch,edge_src,edge_dst,shifts,
                                                     device=device,frame_builder=build)
