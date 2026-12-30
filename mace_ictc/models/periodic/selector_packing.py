# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Pack/unpack directly between raw degree-major and node-major selector banks."""
import torch
import triton
import triton.language as tl

from ..packed_species import _split_bank


@triton.jit
def _copy(X, BANK, INDEX, N, NPACK, START:tl.constexpr, WIDTH:tl.constexpr,
          M:tl.constexpr, C:tl.constexpr, NODE:tl.constexpr, PACK:tl.constexpr, B:tl.constexpr):
    i=tl.program_id(0).to(tl.int64)*B+tl.arange(0,B)
    slot=i//(M*C)
    inside=slot<NPACK
    node=tl.load(INDEX+slot,inside,-1)
    valid=inside & (node>=0) & (node<N)
    if NODE:
        xidx=node.to(tl.int64)*WIDTH+START+(i%C)*M+(i//C)%M
    else:
        xidx=START*N.to(tl.int64)+node.to(tl.int64)*(M*C)+i%(M*C)
    if PACK:
        tl.store(BANK+i,tl.load(X+xidx,valid,0.),inside)
    else:
        tl.store(X+xidx,tl.load(BANK+i,valid,0.),valid)


def _copy_all(layout,raw,blocks,node,pack):
    inverse,capacity,count,c,levels=layout
    n=raw.size(0)
    for degree,b in enumerate(blocks):
        m=2*degree+1
        _copy[(triton.cdiv(b.numel(),512),)](
            raw,b,inverse,n,capacity*count,degree**2*c,levels**2*c,m,c,node,pack,512,num_warps=4)


class _Pack(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,layout,node):
        ctx.layout,ctx.node,ctx.n=layout,node,x.size(0)
        inverse,cap,species,c,levels=layout
        blocks=tuple(x.new_empty(species,cap*(2*l+1),c) for l in range(levels))
        _copy_all(layout,x.contiguous(),blocks,node,True)
        return blocks

    @staticmethod
    def backward(ctx,*blocks):
        return _Unpack.apply(ctx.layout,ctx.node,ctx.n,*blocks),None,None


class _Unpack(torch.autograd.Function):
    @staticmethod
    def forward(ctx,layout,node,n,*blocks):
        ctx.layout,ctx.node=layout,node
        inverse,cap,species,c,levels=layout
        out=blocks[0].new_empty(n,levels**2*c)
        _copy_all(layout,out,tuple(b.contiguous() for b in blocks),node,False)
        return out

    @staticmethod
    def backward(ctx,grad):
        return None,None,None,*_Pack.apply(grad,ctx.layout,ctx.node)


def folded(x,weights,selector,rows,average):
    species,slots,cap=rows.layout
    n,c=x.size(0),weights[0].size(1)
    size=species.numel()
    if cap>=512 and cap%4 and size<64:
        aligned=(cap+127)//128*128
        if size*aligned<=2*n:
            slots=slots+(slots//cap)*(aligned-cap)
            cap=aligned
    inv=torch.full((cap*size,),-1,dtype=torch.int64,device=x.device)
    inv.index_copy_(0,slots,torch.arange(n,device=x.device))
    layout=(inv,cap,size,c,len(weights))
    blocks=_Pack.apply(x,layout,False)
    out=[]
    for l,(w,v) in enumerate(zip(weights,blocks)):
        bank=selector.weights[str(l)].index_select(0,species)@w/max(average,1e-8)
        out.append(_split_bank(bank,v))
    return _Unpack.apply(layout,True,n,*out)
