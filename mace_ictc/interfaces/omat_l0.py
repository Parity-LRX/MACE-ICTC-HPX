# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Compose L0 projections on occupied, ordered species/interval rows."""
from functools import lru_cache
import torch
from ..models.adjoint_requirements import required_gradients


@lru_cache(None)
def extension():
    from torch.utils.cpp_extension import load_inline
    from .omat_projection_tiles import _CODE
    declaration = ("void ordered(std::vector<torch::Tensor>,int64_t);\n"
                   "void gemm(torch::Tensor,torch::Tensor,torch::Tensor,int64_t);")
    return load_inline(name="ictc_omat_projected_v3",cuda_sources=_CUDA+_CODE,
        cpp_sources=declaration,functions=["ordered","gemm"],extra_cflags=["-O3"],extra_cuda_cflags=["-O3"])


def canonical_source(core):
    # OMat's validated one-hot species set compact_idx. This core takes
    # weight.T[compact_idx] directly for type-indexed products and its first
    # interaction passes those rows unchanged to the scalar adapter. A
    # representative row therefore has exactly the same parameter Jacobian.
    from torch import nn
    from ..models.pure_cartesian_ictd_fix import (
        PureCartesianICTDFix, ICTDResidualInteractionBlock, ICTDBridgeUProductBasisBlockSO3,
    )
    if (type(core) is not PureCartesianICTDFix or type(core.node_embedding) is not nn.Linear
            or any(type(product) is not ICTDBridgeUProductBasisBlockSO3 for product in core.products)
            or not core.interactions or type(core.interactions[0]) is not ICTDResidualInteractionBlock):
        return False
    adapters = core.interactions[0].linear_up.adapters
    if tuple(adapters) != ("0",) or type(adapters["0"]) is not nn.Linear:
        return False
    adapter = adapters["0"]
    return (adapter.in_features == adapter.out_features == 128 and adapter.bias is None
            and not adapter._forward_hooks and not adapter._forward_pre_hooks
            and not core.interactions[0]._forward_pre_hooks)


def supported(spec,x,h,g,index,coordinate):
    if (x.ndim,h.ndim,g.ndim,index.ndim,coordinate.ndim) != (2,2,3,1,1):
        return False
    paths = spec["plan"]["path_specs"]
    # The stride between successive input components is irrelevant for a
    # scalar source. Every output must otherwise be the original harmonic.
    if (len(paths)!=4 or any((p,ni,xb,bb,base,m)!=(i,1,0,i*i,i*i*128,2*i+1)
            for i,(p,ni,xb,bb,_,base,m) in enumerate(paths))
            or spec["projection"]["static_rows"]!=tuple(((k,1.),) for k in range(16))):
        return False
    return (0<x.size(0)<2**20 and 0<h.size(0)<2**26 and 0<g.size(0)<=4096
            and x.size(1)==128 and h.size(1)==16 and g.shape[1:]==(6,512)
            and index.dtype==torch.int32 and index.is_contiguous() and index.device==x.device
            and h.size(0)==index.numel()==coordinate.numel()
            and x.is_cuda and all(t.is_contiguous() and t.device==x.device and t.dtype==torch.float32
                                  for t in (x,h,g,coordinate)))


def project(x, layer, rows, g, index, graph):
    active, slots, capacity = rows.layout
    species = slots // capacity
    size, cells = active.numel(), g.size(0)
    if size>12 or not 0<cells<=4096 or not index.numel():
        return None
    s, d = species[graph._source], species[graph._receiver]
    pair = torch.stack((d*size+s,s*size+d),1).flatten()
    ij = index.to(torch.int64).repeat_interleave(2)
    keys = pair*cells+ij.clamp_min(0)
    from .omat_live_radial import _compact_codes
    unique, inverse = _compact_codes(keys, size * size * cells)
    target = unique//(cells*size)
    counts = torch.zeros(size,device=x.device,dtype=torch.long).scatter_add_(0,target,torch.ones_like(target))
    padded = ((int(counts.max())+7)//8)*8
    if size*padded>5461 or size*padded>=len(x)//2:
        return None
    address = torch.arange(unique.numel(),device=x.device)+target*padded-(counts.cumsum(0)-counts).index_select(0,target)
    map = torch.where(ij>=0,address.index_select(0,inverse),-1).int()
    reps = torch.stack([idx[0] for _,idx in rows if idx.numel()])
    embedding=x.index_select(0,reps).index_select(0,(unique//cells)%size)
    value=g.index_select(0,unique%cells).reshape(-1,6,4,128)*embedding[:,None,None,:]
    data=x.new_zeros(size*padded,6,4,128).index_copy_(0,address,value)
    data=data.view(size,padded*6,4,128).transpose(1,2).contiguous()
    bank=[]
    for degree in range(4):
        w=layer.message_linear.weights[str(degree)]
        sel=layer.message_selector.weights[str(degree)].index_select(0,active)
        bank.append((sel @ w)/max(layer.avg_num_neighbors,1.e-8))
    matrix=torch.stack(bank,1)
    from ..models.packed_species import _split_bank
    mapped=_split_bank(matrix.flatten(0,1),data.flatten(0,1))
    table=mapped.view(size,4,padded*6,128).transpose(1,2).contiguous().view(size*padded,6,512)
    return table,map


def _first(saved,v):
    h,r= saved[:2]
    dh,dr=torch.zeros_like(h),torch.zeros_like(r)
    extension().ordered([*saved, v.contiguous(),dh,dr],1)
    return dh,dr


def _params(saved,v,w,ty,tr):
    table=saved[2]
    dt=torch.zeros_like(table)
    empty=table.new_empty(0)
    extension().ordered([*saved,v.contiguous(), w.contiguous() if w is not None else empty,
                         ty.contiguous() if ty is not None else empty,
                         tr.contiguous() if tr is not None else empty,dt],3)
    return dt


class _Adjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx,h,r,table,index,s,d,ptr,arcs,v,carry,needs):
        saved=(h,r,table,index,s,d,ptr,arcs)
        ctx.save_for_backward(*saved,v)
        ctx.carry=carry
        ctx.set_materialize_grads(False)
        dy,dr=_first(saved,v) if any(needs[:2]) else (None,None)
        return (dy if needs[0] else None,dr if needs[1] else None,
                _params(saved,v,v,None,None) if needs[2] else None)

    @staticmethod
    def backward(ctx,ty,tr,tt):
        *saved,v=ctx.saved_tensors
        if torch.is_grad_enabled() or any(required_gradients(saved[:2],ctx.needs_input_grad[:2])):
            raise RuntimeError("Only parameter derivatives are supported.")
        if ty is None and tr is None and tt is None:
            return (None,)*11
        dv=torch.empty_like(v,memory_format=torch.contiguous_format)
        if tt is not None:
            extension().ordered([*saved[:2],tt.contiguous(),*saved[3:],dv],0)
            if ty is None and tr is None:
                return None,None,None,None,None,None,None,None,dv,None,None
        ty=torch.zeros_like(saved[0]) if ty is None else ty.contiguous()
        tr=torch.zeros_like(saved[1]) if tr is None else tr.contiguous()
        out=torch.empty_like(dv) if tt is not None else dv
        extension().ordered([*saved,out,ty,tr],2)
        if tt is not None:
            dv.add_(out)
        state,node=ctx.carry
        task=torch._C._current_graph_task_id()
        try:
            follow=torch._C._will_engine_execute_node(node)
        except (RuntimeError,AttributeError,AssertionError):
            follow=False
        if follow and task not in state:
            # A second adjoint in the same task computes its mixed table
            # derivative directly. The engine accumulates it with this VJP
            # and the direct output derivative, which is consumed once.
            state[task]=(v,ty,tr)
            torch.autograd.Variable._execution_engine.queue_callback(lambda:state.pop(task,None))
            dt=None
        else:
            dt=_params(saved,v,None,ty,tr)
        return None,None,dt,None,None,None,None,None,dv,None,None


class Message(torch.autograd.Function):
    @staticmethod
    def forward(ctx,h,r,table,index,s,d,ptr,arcs):
        saved=h,r,table,index,s,d,ptr,arcs
        ctx.save_for_backward(*saved)
        ctx.state={}
        result=h.new_empty(len(ptr)-1,2048)
        extension().ordered([*saved,result],0)
        return result

    @staticmethod
    def backward(ctx,v):
        saved=ctx.saved_tensors
        ny,nr,ng=required_gradients(saved[:3],ctx.needs_input_grad[:3])
        if torch.is_grad_enabled():
            dy,dr,dt=_Adjoint.apply(*saved,v,(ctx.state,ctx),(ny,nr,ng))
        else:
            from ..models.periodic.joint_message import _take_mixed
            pending=_take_mixed(ctx.state)
            if pending is not None:
                original,ty,tr=pending
                dt=_params(saved,original,v,ty,tr)
                dy=dr=None
            else:
                dy,dr=_first(saved,v) if ny or nr else (None,None)
                dt=_params(saved,v,v,None,None) if ng else None
        return dy,dr,dt,None,None,None,None,None


_CUDA=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

template<bool tangent>
__device__ __forceinline__ float2 evaluate(const float* p,float x){
    float g=p[5*512],dg=0.f;
    #pragma unroll
    for(int k=4;k>=0;k--) {
       if constexpr(tangent) dg=fmaf(dg,x,g);
       g=fmaf(g,x,p[k*512]);
    }
    return make_float2(g,dg);
}

template<bool tangent>
__global__ void forward(int n,const float* __restrict__ H,const float* __restrict__ R,
   const float* __restrict__ G,const int* __restrict__ J,const int64_t* __restrict__ PTR,
   const int64_t* __restrict__ A,float* __restrict__ O,const float* __restrict__ TH,
   const float* __restrict__ TR){
    const int node=blockIdx.x*4+threadIdx.x/32,c=blockIdx.y*32+threadIdx.x%32;
    if(node>=n)return;
    float acc[16]={};
    for(int i=PTR[node];i<PTR[node+1];i++){
        const int arc=A[i],e=arc/2,row=J[arc];
        if(row<0)continue;
        const float x=R[e];
        #pragma unroll
        for(int p=0;p<4;p++){
            float2 gs=evaluate<tangent>(G+row*3072+p*128+c,x);
            float sign=(p&arc&1)?-1.f:1.f,g=gs.x*sign;
            #pragma unroll
            for(int k=p*p;k<(p+1)*(p+1);k++){
                if constexpr(tangent) acc[k]+=g*TH[e*16+k]+(gs.y*TR[e]*sign)*H[e*16+k];
                else acc[k]+=g*H[e*16+k];
            }
        }
    }
    #pragma unroll
    for(int k=0;k<16;k++) O[(node*16+k)*128+c]=acc[k];
}

__device__ __forceinline__ float reduce(float x){
    #pragma unroll
    for(int k=16;k>0;k/=2)x+=__shfl_down_sync(0xffffffff,x,k);
    return x;
}

__global__ void edge(int ne,const float* __restrict__ H,const float* __restrict__ R,
   const float* __restrict__ G,const int* __restrict__ J,const int64_t* __restrict__ S,
   const int64_t* __restrict__ D,const float* __restrict__ V,float* DH,float* DR){
    const int e=blockIdx.x,c=threadIdx.x;
    const int a=J[2*e],b=J[2*e+1];
    if(a<0)return;
    const float x=R[e];
    const int u=D[e]*2048+c,v=S[e]*2048+c;
    float dr=0.f;
    #pragma unroll
    for(int p=0;p<4;p++){
        float2 g=evaluate<true>(G+a*3072+p*128+c,x);
        float2 t=evaluate<true>(G+b*3072+p*128+c,x);
        float sign=(p&1)?-1.f:1.f;
        float da=0.f,db=0.f;
        #pragma unroll
        for(int k=p*p;k<(p+1)*(p+1);k++){
            const float vh=V[u+k*128],wh=V[v+k*128]*sign;
            float h=H[e*16+k];
            da+=h*vh;db+=h*wh;
            float dh=reduce(g.x*vh+t.x*wh);
            if(c%32==0)atomicAdd(DH+e*16+k,dh);
        }
        dr+=g.y*da+t.y*db;
    }
    dr=reduce(dr);
    if(c%32==0)atomicAdd(DR+e,dr);
}

template<bool mixed>
__global__ void parameters(int n,const float* __restrict__ H,const float* __restrict__ R,
   const int* __restrict__ J,const int64_t* __restrict__ PTR,const int64_t* __restrict__ A,
   const float* __restrict__ V,const float* __restrict__ W,const float* __restrict__ TH,
   const float* __restrict__ TR,float* DT){
    const int node=blockIdx.x*4+threadIdx.x/32,c=blockIdx.y*32+threadIdx.x%32;
    if(node>=n)return;
    float v[16],w[16];
    #pragma unroll
    for(int k=0;k<16;k++){
        const int pos=(node*16+k)*128+c;
        v[k]=mixed?V[pos]:0.f;
        w[k]=W?W[pos]:0.f;
    }
    for(int i=PTR[node];i<PTR[node+1];i++){
        const int arc=A[i],e=arc/2,row=J[arc];
        if(row<0)continue;
        const float r=R[e],tr=mixed?TR[e]:0.f;
        #pragma unroll
        for(int p=0;p<4;p++){
            float sign=(p&arc&1)?-1.f:1.f;
            float base=0.f,dg=0.f;
            #pragma unroll
            for(int k=p*p;k<(p+1)*(p+1);k++){
                float h=H[e*16+k];
                dg+=w[k]*h;
                if constexpr(mixed){dg+=v[k]*TH[e*16+k];base+=v[k]*h;}
            }
            float power=1.f,prev=0.f;
            float slope=sign*base*tr;
            #pragma unroll
            for(int k=0;k<6;k++){
                atomicAdd(DT+row*3072+k*512+p*128+c,fmaf(sign*dg,power,slope*(k*prev)));
                prev=power;power*=r;
            }
        }
    }
}
void ordered(std::vector<torch::Tensor> t,int64_t mode) {
    TORCH_CHECK(mode>=0&&mode<=3&&t.size()==(mode==0?9:mode==3?13:11));
    for (int i=0;i<t.size();++i) {
        const auto& a=t[i];
        TORCH_CHECK(a.is_cuda()&&a.device()==t[0].device()&&a.is_contiguous());
        TORCH_CHECK(a.scalar_type()==(i==3?at::kInt:(i>=4&&i<=7)?at::kLong:at::kFloat));
    }
    const int64_t rows=t[6].numel()-1,bonds=t[1].numel();
    TORCH_CHECK(rows>0&&rows<(1<<20)&&bonds>0&&bonds<(1<<26));
    TORCH_CHECK(t[0].dim()==2&&t[0].size(0)==bonds&&t[0].size(1)==16&&t[1].dim()==1);
    TORCH_CHECK(t[2].dim()==3&&t[2].size(0)>0&&t[2].size(0)<=5461&&t[2].size(1)==6&&t[2].size(2)==512);
    TORCH_CHECK(t[3].numel()==2*bonds);
    for(int i=3;i<=7;++i) TORCH_CHECK(t[i].dim()==1);
    TORCH_CHECK(t[4].numel()==bonds&&t[5].numel()==bonds&&t[7].numel()==2*bonds);
    TORCH_CHECK(t[8].dim()==2&&t[8].size(0)==rows&&t[8].size(1)==2048);
    if(mode==1||mode==2)TORCH_CHECK(t[9].sizes()==t[0].sizes()&&t[10].sizes()==t[1].sizes());
    if(mode==3)TORCH_CHECK((!t[9].numel()||t[9].sizes()==t[8].sizes())&&t[12].sizes()==t[2].sizes()&&
            ((!t[10].numel()&&!t[11].numel())||(t[10].sizes()==t[0].sizes()&&t[11].sizes()==t[1].sizes())));
    const c10::cuda::CUDAGuard guard(t[0].device());
    auto stream=at::cuda::getCurrentCUDAStream();
    auto f=[&](int k){return k<t.size()&&t[k].numel()?t[k].data_ptr<float>():nullptr;};
    int n=t[6].numel()-1,ne=t[1].numel();
    const int* j=t[3].data_ptr<int>();
    const int64_t *p=t[6].data_ptr<int64_t>(), *a=t[7].data_ptr<int64_t>();
    const dim3 grid((n+3)/4,4);
    if(mode==0)forward<false><<<grid,128,0,stream>>>(n,f(0),f(1),f(2),j,p,a,f(8),nullptr,nullptr);
    else if(mode==1)edge<<<ne,128,0,stream>>>(ne,f(0),f(1),f(2),j,t[4].data_ptr<int64_t>(),t[5].data_ptr<int64_t>(),f(8),f(9),f(10));
    else if(mode==2)forward<true><<<grid,128,0,stream>>>(n,f(0),f(1),f(2),j,p,a,f(8),f(9),f(10));
    else if(f(10))parameters<true><<<grid,128,0,stream>>>(n,f(0),f(1),j,p,a,f(8),f(9),f(10),f(11),f(12));
    else parameters<false><<<grid,128,0,stream>>>(n,f(0),f(1),j,p,a,f(8),f(9),nullptr,nullptr,f(12));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""
