# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Complete-local cubic first message using the existing factored buffers.

Each receiver warp visits all active degrees. A separate half-bond warp
combines both endpoint cotangents, overwrites dH and adds to the radial seed.
The selector and its transpose operate separately on this in-place FP32 field.
"""
from functools import lru_cache
from os import getenv

import torch


def prepare(plan):
    """Only called after prepare_factored establishes full-local eligibility."""
    mode = getenv("HPX_ORDINARY_FIRST_FACTORED_CUDA", "1")
    if mode not in ("0", "1"):
        raise ValueError("HPX_ORDINARY_FIRST_FACTORED_CUDA must be 0 or 1")
    if (mode == "0" or not plan.consume_first or plan.channels not in (64, 128)
            or plan.degree not in (1, 2, 3)
            or plan.radial_degree != 3 or plan.radial_width != 64 or torch.version.hip
            or torch.cuda.get_device_capability(plan.spline.device) < (8, 0)
            or plan.receivers >= 1 << 31 or plan.graph.num_bonds >= 4 * (1 << 31) - 3):
        return None
    return _extension()


_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <type_traits>

namespace {
constexpr unsigned FULL = 0xffffffffu;
constexpr int WARPS = 4;

// Each warp owns 32 channels. Its register field is independent
// of the number of active elements. Only graph-local IDs index the factors.
template<int C, int D>
__global__ void factored_receivers(
        const float* __restrict__ R, const float* __restrict__ A,
        const float* __restrict__ X, const int32_t* __restrict__ J,
        const float* __restrict__ H, const int64_t* __restrict__ ptr,
        const int64_t* __restrict__ arcs, const int32_t* __restrict__ senders,
        float* __restrict__ out, int64_t nodes, int intervals, int species) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t node = int64_t(blockIdx.x)*WARPS+warp;
    if (node >= nodes) return;
    const int c = 32*blockIdx.y+lane;
    const int64_t end = ptr[node+1];
    constexpr int HD = D*D;
    union Angles {
        float4 packed[4][32];
        float scalar[HD][32];
    };
    __shared__ Angles angles[WARPS];
    float result[HD] = {};
    for (int64_t begin=ptr[node]; begin<end; begin+=32) {
        const int64_t j = begin+lane;
        int cell = -1, sender = 0;
        float x = 0.f;
        if (j < end) {
            const int64_t arc = arcs[j], edge = arc >> 1;
            cell = J[edge];
            if (cell >= 0) {
                x = X[edge];
                sender = senders[j];
                // Odd spherical components occupy [1,4) and [9,16).
                if constexpr (HD==16) {
                    #pragma unroll
                    for (int k=0; k<4; ++k) {
                        float4 v = reinterpret_cast<const float4*>(H)[4*edge+k];
                        if (arc & 1) {
                            if (k==3) v.x=-v.x;
                            if (k!=1) { v.y=-v.y; v.z=-v.z; v.w=-v.w; }
                        }
                        angles[warp].packed[k][lane]=v;
                    }
                } else {
                    // HD=9 rows have no per-edge float4 alignment guarantee.
                    #pragma unroll
                    for (int m=0; m<HD; ++m) {
                        const float v = H[HD*edge+m];
                        angles[warp].scalar[m][lane] = ((arc&1) && m>=1 && m<4) ? -v : v;
                    }
                }
            }
        }
        unsigned mask = __ballot_sync(FULL, cell >= 0);
        __syncwarp();
        while (mask) {
            const int slot = __ffs(mask)-1;
            mask &= mask-1;
            const int i = __shfl_sync(FULL,cell,slot);
            const int z = __shfl_sync(FULL,sender,slot);
            const float u = __shfl_sync(FULL,x,slot);
            float h[HD];
            if constexpr (HD==16) {
                #pragma unroll
                for (int k=0; k<4; ++k) {
                    const float4 v = angles[warp].packed[k][slot];
                    h[4*k]=v.x; h[4*k+1]=v.y; h[4*k+2]=v.z; h[4*k+3]=v.w;
                }
            } else {
                #pragma unroll
                for (int m=0; m<HD; ++m) h[m]=angles[warp].scalar[m][slot];
            }
            #pragma unroll
            for (int l=0; l<D; ++l) {
                const float* p = R+(int64_t(l)*intervals+i)*4*C+c;
                float g = __fmaf_rn(p[3*C],u,p[2*C]);
                g = __fmaf_rn(g,u,p[C]);
                g = __fmaf_rn(g,u,p[0])*A[(l*species+z)*C+c];
                #pragma unroll
                for (int m=l*l; m<(l+1)*(l+1); ++m)
                    result[m]=__fmaf_rn(g,h[m],result[m]);
            }
        }
        __syncwarp();
    }
    #pragma unroll
    for (int m=0; m<HD; ++m) out[(node*HD+m)*C+c]=result[m];
}

// Butterfly reduction assigns one component to each of the low 16 lanes.
template<int Bit>
__device__ __forceinline__ void reduce_components(float (&v)[16], int lane) {
    #pragma unroll
    for (int m=0; m<Bit; ++m) {
        const float keep = (lane & Bit) ? v[m+Bit] : v[m];
        const float send = (lane & Bit) ? v[m] : v[m+Bit];
        v[m] = keep + __shfl_xor_sync(FULL,send,Bit);
    }
    if constexpr (Bit>1) reduce_components<Bit/2>(v,lane);
}

template<int C, int D>
__global__ void factored_bonds(
        const float2* __restrict__ R, const float2* __restrict__ A,
        const float* __restrict__ X, const int32_t* __restrict__ J,
        const float* __restrict__ H, const int64_t* __restrict__ source,
        const int64_t* __restrict__ target, const int64_t* __restrict__ types,
        const float2* __restrict__ G, float* __restrict__ DH, float* __restrict__ DR,
        int64_t edges, int intervals, int species) {
    constexpr int HD=D*D, pairs=C/2;
    const int lane=threadIdx.x&31;
    const int64_t edge=int64_t(blockIdx.x)*WARPS+(threadIdx.x>>5);
    if (edge>=edges) return;
    const int i=J[edge];
    if (i<0) {
        if (lane<HD) DH[HD*edge+lane]=0.f;
        return;
    }
    const int64_t s=source[edge], t=target[edge];
    const int zs=types[s], zt=types[t];
    const float u=X[edge];
    float angular[16]={}, dx=0.f, dy=0.f;
    #pragma unroll
    for (int strip=0;strip<pairs;strip+=32) {
      const int column=strip+lane;
      #pragma unroll
      for (int l=0;l<D;++l) {
        const float2* p=R+(int64_t(l)*intervals+i)*4*pairs+column;
        const float2 a=p[0], b=p[pairs], c=p[2*pairs], d=p[3*pairs];
        const float2 f=A[(l*species+zs)*pairs+column];
        float2 r=A[(l*species+zt)*pairs+column];
        if (l&1) { r.x=-r.x; r.y=-r.y; }
        const float gx2=__fmaf_rn(d.x,u,c.x), gy2=__fmaf_rn(d.y,u,c.y);
        const float gx1=__fmaf_rn(gx2,u,b.x), gy1=__fmaf_rn(gy2,u,b.y);
        const float gx=__fmaf_rn(gx1,u,a.x), gy=__fmaf_rn(gy1,u,a.y);
        const float sx=__fmaf_rn(__fmaf_rn(d.x,u,gx2),u,gx1);
        const float sy=__fmaf_rn(__fmaf_rn(d.y,u,gy2),u,gy1);
        #pragma unroll
        for (int m=l*l;m<(l+1)*(l+1);++m) {
            const float2 gt=G[(t*HD+m)*pairs+column], gs=G[(s*HD+m)*pairs+column];
            const float x=__fmaf_rn(gt.x,f.x,gs.x*r.x);
            const float y=__fmaf_rn(gt.y,f.y,gs.y*r.y);
            const float h=H[edge*HD+m];
            dx=__fmaf_rn(x*sx,h,dx);
            dy=__fmaf_rn(y*sy,h,dy);
            const float g=__fmaf_rn(x,gx,y*gy);
            angular[m]=strip==0 ? g : angular[m]+g;
        }
      }
    }
    reduce_components<8>(angular,lane);
    const float dh=angular[0]+__shfl_xor_sync(FULL,angular[0],16);
    float dr=dx+dy;
    #pragma unroll
    for (int k=16;k>0;k>>=1) dr+=__shfl_down_sync(FULL,dr,k);
    if (lane<HD) DH[edge*HD+lane]=dh;
    if (!lane) DR[edge]+=dr;
}
} // namespace

using Tensor = torch::Tensor;
void factored(Tensor spline, Tensor factors, Tensor x, Tensor j, Tensor h,
              Tensor ptr, Tensor arcs, Tensor senders, Tensor source, Tensor target,
              Tensor types, Tensor field, Tensor dh, Tensor dr, bool reverse) {
    TORCH_CHECK(x.is_cuda(), "Expected CUDA first message");
    const c10::cuda::CUDAGuard guard(x.device());
    auto check = [&](const Tensor& t, at::ScalarType dtype) {
        TORCH_CHECK(t.device()==x.device() && t.scalar_type()==dtype && t.is_contiguous(),
                    "Invalid factored first-message operand");
    };
    for (const auto& t : {spline,factors,x,h,field,dh,dr}) check(t,at::kFloat);
    for (const auto& t : {ptr,arcs,source,target,types}) check(t,at::kLong);
    check(j,at::kInt);
    check(senders,at::kInt);
    TORCH_CHECK(spline.dim()==3 && factors.dim()==3, "Expected rank-three factored tables");
    const int64_t depth=spline.size(0), channels=spline.size(2);
    TORCH_CHECK(depth>=2 && depth<=4 && (channels==64 || channels==128)
                && spline.size(1)>0 && spline.size(1)%4==0 && spline.numel()<(1LL<<31)
                && factors.size(0)==depth && factors.size(2)==channels
                && factors.size(1)>0 && factors.size(1)<=65535, "Factored first table layout");
    const int64_t n=types.numel(), e=x.numel();
    const int64_t hd=depth*depth;
    TORCH_CHECK(n>0 && n<(1LL<<31) && e>0 && e<=WARPS*((1LL<<31)-1)
                && ptr.numel()==n+1 && arcs.numel()==2*e && senders.numel()==2*e
                && source.numel()==e && target.numel()==e && j.numel()==e
                && field.numel()==hd*channels*n && h.numel()==hd*e
                && (!reverse || (dh.numel()==hd*e && dr.numel()==e)), "Factored first graph shape");
    TORCH_CHECK((hd!=16 || !(reinterpret_cast<uintptr_t>(h.data_ptr<float>())&15))
                && !(reinterpret_cast<uintptr_t>(field.data_ptr<float>())&7)
                && !(reinterpret_cast<uintptr_t>(spline.data_ptr<float>())&7)
                && !(reinterpret_cast<uintptr_t>(factors.data_ptr<float>())&7), "Factored first alignment");
    const auto stream=at::cuda::getCurrentCUDAStream();
    const int intervals=spline.size(1)/4, species=factors.size(1);
    auto run = [&](auto channel_tag, auto depth_tag) {
      constexpr int C=decltype(channel_tag)::value, D=decltype(depth_tag)::value;
      if (reverse) {
        factored_bonds<C,D><<<(e+WARPS-1)/WARPS,32*WARPS,0,stream>>>(
            reinterpret_cast<const float2*>(spline.data_ptr<float>()),
            reinterpret_cast<const float2*>(factors.data_ptr<float>()),
            x.data_ptr<float>(),j.data_ptr<int32_t>(),h.data_ptr<float>(),
            source.data_ptr<int64_t>(),target.data_ptr<int64_t>(),types.data_ptr<int64_t>(),
            reinterpret_cast<const float2*>(field.data_ptr<float>()),
            dh.data_ptr<float>(),dr.data_ptr<float>(),e,intervals,species);
      } else {
        const dim3 grid((n+WARPS-1)/WARPS,C/32);
        factored_receivers<C,D><<<grid,32*WARPS,0,stream>>>(
            spline.data_ptr<float>(),factors.data_ptr<float>(),x.data_ptr<float>(),j.data_ptr<int32_t>(),
            h.data_ptr<float>(),ptr.data_ptr<int64_t>(),
            arcs.data_ptr<int64_t>(),senders.data_ptr<int32_t>(),field.data_ptr<float>(),n,intervals,species);
      }
    };
    auto dispatch = [&](auto c) {
        if (depth==2) run(c,std::integral_constant<int,2>{});
        else if (depth==3) run(c,std::integral_constant<int,3>{});
        else run(c,std::integral_constant<int,4>{});
    };
    if (channels==64) dispatch(std::integral_constant<int,64>{});
    else dispatch(std::integral_constant<int,128>{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


@lru_cache(maxsize=1)
def _extension():
    from torch.utils.cpp_extension import load_inline

    decl = "#include <torch/extension.h>\nvoid factored(" + "torch::Tensor,"*14 + "bool);\n"
    return load_inline(name="ictc_factored_c64_c128_r3_v2", cpp_sources=decl, cuda_sources=_CUDA,
                       functions=["factored"], extra_cflags=["-O3"],
                       extra_cuda_cflags=["-O3", "--ptxas-options=-v"])
