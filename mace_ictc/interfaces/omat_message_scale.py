# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Fuse row scaling's wide first and mixed pullbacks."""
import torch
import triton
import triton.language as tl


@triton.jit
def _address(row,col):
    band = col//128
    start = tl.where(band<1,0,tl.where(band<4,1,tl.where(band<9,4,9)))
    width = tl.where(band<1,1,tl.where(band<4,3,tl.where(band<9,5,7)))
    return (start*tl.num_programs(0).to(tl.int64)+row*width+band-start)*128 + col%128


@triton.jit
def _forward(X,A,Y):
    row=tl.program_id(0).to(tl.int64)
    col=tl.arange(0,2048)
    value=tl.load(X+_address(row,col))
    tl.store(Y+row*2048+col,value*tl.load(A+row))


@triton.jit
def _first(X, A, V, DX, DA, W:tl.constexpr, BLOCK:tl.constexpr, DEGREE:tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    idx = row * W + col
    addr = _address(row,col) if DEGREE else idx
    x = tl.load(X + addr, col < W, 0.)
    v = tl.load(V + idx, col < W, 0.)
    a = tl.load(A + row)
    tl.store(DX + addr, v * a, col < W)
    tl.store(DA + row, tl.sum(v*x,0))


@triton.jit
def _mixed(X, A, V, TX, TA, DX, DA, DV, W:tl.constexpr, BLOCK:tl.constexpr, DEGREE:tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    idx = row * W + col
    addr = _address(row,col) if DEGREE else idx
    x = tl.load(X + addr, col < W, 0.)
    v = tl.load(V + idx, col < W, 0.)
    a = tl.load(A + row)
    tx = tl.load(TX + addr, col < W, 0.)
    ta = tl.load(TA + row)
    tl.store(DX + addr, v*ta, col < W)
    tl.store(DA + row, tl.sum(v*tx,0))
    tl.store(DV + idx, tx*a + x*ta, col < W)


def unpack(x):
    n=len(x)
    return torch.cat([a.view(n,-1) for a in x.reshape(-1).split([n*i*128 for i in (1,3,5,7)])],1)


def pack(x):
    return torch.cat([a.flatten() for a in x.split([i*128 for i in (1,3,5,7)],1)]).view_as(x)


class _Adjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,a,v,degree):
        ctx.save_for_backward(x,a,v)
        ctx.degree=degree
        ctx.set_materialize_grads(False)
        dx,da = torch.empty_like(x),torch.empty_like(a)
        _first[(x.size(0),)](x,a,v,dx,da,x.size(1),triton.next_power_of_2(x.size(1)),degree,enable_fp_fusion=False)
        return dx,da

    @staticmethod
    def backward(ctx,tx,ta):
        x,a,v = ctx.saved_tensors
        if torch.is_grad_enabled() or tx is None or ta is None:
            if ctx.degree:
                x = unpack(x)
                tx = None if tx is None else unpack(tx)
            dv = None if tx is None else a*tx
            if ta is not None:
                dv = x*ta if dv is None else dv+x*ta
            return (None if ta is None else pack(v*ta) if ctx.degree else v*ta,
                    None if tx is None else (v*tx).sum(1,keepdim=True),dv,None)
        dx,da,dv = torch.empty_like(x), torch.empty_like(a), torch.empty_like(v)
        _mixed[(x.size(0),)](x,a,v,tx.contiguous(),ta.contiguous(),dx,da,dv,x.size(1),
                             triton.next_power_of_2(x.size(1)), ctx.degree,enable_fp_fusion=False)
        return dx,da,dv,None


class _Scale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, degree):
        ctx.save_for_backward(x, a)
        ctx.degree=degree
        if degree:
            out=torch.empty_like(x)
            _forward[(x.size(0),)](x,a,out)
            return out
        return x * a

    @staticmethod
    def backward(ctx,v):
        x,a = ctx.saved_tensors
        return *_Adjoint.apply(x,a,v.contiguous(),ctx.degree),None


def scale(x, a, degree=False):
    if (x.is_cuda and x.is_contiguous() and a.is_contiguous() and a.device==x.device
            and x.ndim == 2 and a.shape == (x.size(0),1) and x.dtype == a.dtype == torch.float32
            and x.size(0) and 0 < x.size(1) <= 4096 and (not degree or x.size(1)==2048)):
        return _Scale.apply(x,a,degree)
    return (unpack(x) if degree else x)*a
