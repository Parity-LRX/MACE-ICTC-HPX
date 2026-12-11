"""Frozen species circuits with basis transforms fused into generated FP32 code.

The circuit reads the original features and stores block-flat outputs directly.
First feature adjoints use the same layout. Higher derivatives use the original
polynomial; trainable banks remain on the differentiable ordinary route.
"""
import torch
from .monomial_operator import triton


def _raw(x,bank,index,plan,mode=0,grad=None):
    from .factorized_circuit import _kernel
    n,c,_=x.shape
    out=torch.empty_like(x) if mode==1 else x.new_empty(n,c*plan['final']['sizes'][3])
    if out.numel():
        compiled=_kernel(plan,True,True)[(triton.cdiv(n*c,128),)](
            x,bank,x if grad is None else grad,x,bank,index,out,n,c,mode,False,False,128,
            num_warps=4,enable_fp_fusion=True)
        plan.setdefault('frozen_circuit_resources',{})[mode]={
            'registers':getattr(compiled,'n_regs',None),'spills':getattr(compiled,'n_spills',None)}
    return out


class _Fused(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,bank,index,plan):
        ctx.save_for_backward(x,bank,index);ctx.plan=plan
        return _raw(x,bank,index,plan)

    @staticmethod
    def backward(ctx,grad):
        x,bank,index=ctx.saved_tensors;plan=ctx.plan
        if torch.is_grad_enabled():
            from .species_circuit import reference
            local=x.clone();output=reference(local@plan['q'],bank,index,plan)
            parts=output.split(plan['sizes'],-1)
            output=torch.cat([(part@matrix.T).reshape(x.shape[0],x.shape[1]*part.shape[-1])
                              for part,matrix in zip(parts,plan['qout'])],-1)
            dx=torch.autograd.grad(output,local,grad,create_graph=True)[0]
        else:dx=_raw(x,bank,index,plan,1,grad.contiguous())
        return dx,None,None,None


def fused(x,bank,index,plan):
    if (triton is None or not x.is_cuda or torch.version.hip or x.dtype!=torch.float32
            or bank.requires_grad or plan['q'].requires_grad
            or any(q.requires_grad for q in plan['qout'])):
        return None
    if index.shape!=(x.shape[0],) or index.device!=x.device or index.dtype!=torch.int64:
        raise ValueError('Species indices must be int64 [N] on the feature device')
    torch._assert_async(((index>=0)&(index<bank.shape[0])).all(),'Species index outside the coefficient bank')
    return _Fused.apply(x.contiguous(),bank.contiguous(),index.contiguous(),plan)
