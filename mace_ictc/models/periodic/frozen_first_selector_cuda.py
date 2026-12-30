# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""In-place receiver selector for the complete-local factored first layer."""
from functools import lru_cache
from os import getenv


def prepare(plan):
    """Share the eligible CUDA edge evaluator's shape and ownership checks."""
    mode = getenv("HPX_ORDINARY_FIRST_SELECTOR_CUDA", "1")
    if mode not in ("0", "1"):
        raise ValueError("HPX_ORDINARY_FIRST_SELECTOR_CUDA must be 0 or 1")
    if mode == "0" or plan._cuda is None:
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
template<int C> struct Tile {
    // At most eight nodes of degree 3, plus one K tile of the selector.
    // The row padding keeps the shared transpose bank-local.
    alignas(16) float field[56][C+4];
    alignas(16) float weights[8][C+4];
};

template<int C, int L, bool Reverse>
__device__ __forceinline__ void plane(
        Tile<C>& tile, float* __restrict__ field, const float* __restrict__ q,
        const int64_t* __restrict__ order, int64_t first, int64_t end, int hd) {
    constexpr int M=2*L+1, N=L<2 ? 16 : 8;
    constexpr int ROWS=M*N/8;
    const int lane=threadIdx.x%(C/4), group=threadIdx.x/(C/4);
    // A CTA owns an entire receiver/degree plane across all channels.
    // Stage every source before reusing its storage for the transformed field.
    int64_t offset[ROWS];
    #pragma unroll
    for (int i=0;i<ROWS;++i) {
        const int row=group+8*i;
        const int64_t index=first+row/M;
        const bool valid=index<end;
        const int64_t node=valid ? order[index] : 0;
        const int64_t base=(node*hd+L*L)*C;
        offset[i]=valid ? base : -1;
        if constexpr (Reverse) {
            // Input [node, channel, component], contiguous across a warp.
            #pragma unroll
            for (int j=0;j<4;++j) {
                const int flat=(row%M)*C+lane+j*(C/4);
                tile.field[(row/M)*M+flat%M][flat/M]=valid ? field[base+flat] : 0.f;
            }
        } else {
            *reinterpret_cast<float4*>(&tile.field[row][4*lane])=
                valid ? reinterpret_cast<const float4*>(field+base+(row%M)*C)[lane]
                      : make_float4(0.f,0.f,0.f,0.f);
        }
    }
    float4 acc[ROWS]={};
    #pragma unroll 1
    for (int k=0;k<C;k+=8) {
        if constexpr (Reverse) {
            *reinterpret_cast<float4*>(&tile.weights[group][4*lane])=
                reinterpret_cast<const float4*>(q+(k+group)*C)[lane];
        } else {
            const int r=threadIdx.x/8, s=threadIdx.x%8;
            #pragma unroll
            for (int j=0;j<4;++j) {
                const int c=r+j*(C/4);
                tile.weights[s][c]=q[c*C+k+s];
            }
        }
        __syncthreads();
        #pragma unroll
        for (int j=0;j<8;++j) {
            const float4 w=*reinterpret_cast<const float4*>(&tile.weights[j][4*lane]);
            #pragma unroll
            for (int i=0;i<ROWS;++i) {
                const float x=tile.field[group+8*i][k+j];
                acc[i].x=__fmaf_rn(x,w.x,acc[i].x);
                acc[i].y=__fmaf_rn(x,w.y,acc[i].y);
                acc[i].z=__fmaf_rn(x,w.z,acc[i].z);
                acc[i].w=__fmaf_rn(x,w.w,acc[i].w);
            }
        }
        __syncthreads();
    }
    if constexpr (!Reverse) {
        #pragma unroll
        for (int i=0;i<ROWS;++i)
            *reinterpret_cast<float4*>(&tile.field[group+8*i][4*lane])=acc[i];
        __syncthreads();
    }
    #pragma unroll
    for (int i=0;i<ROWS;++i) {
        const int row=group+8*i;
        if (offset[i]>=0) {
            if constexpr (Reverse) {
                reinterpret_cast<float4*>(field+offset[i]+(row%M)*C)[lane]=acc[i];
            } else {
                #pragma unroll
                for (int j=0;j<4;++j) {
                    const int flat=(row%M)*C+lane+j*(C/4);
                    field[offset[i]+flat]=tile.field[(row/M)*M+flat%M][flat/M];
                }
            }
        }
    }
}

template<int C, bool Reverse>
__global__ void receiver_selector(
        float* __restrict__ field, const float* __restrict__ weights,
        const int64_t* __restrict__ order, const int64_t* __restrict__ blocks,
        int depth, int species) {
    __shared__ Tile<C> tile;
    // All degrees share the same 16-node receiver descriptors. At degrees
    // 2 and 3 use two independent 8-node subtiles with the same selector.
    const int64_t* desc=blocks+int64_t(blockIdx.x)*3;
    const int slot=blockIdx.y;
    const int l=slot<2 ? slot : 1+slot/2;
    const int64_t first=desc[0]+(slot>=2 ? 8*(slot&1) : 0), end=desc[1];
    if (first>=end) return;
    const float* q=weights+(l*species+desc[2])*C*C;
    const int hd=depth*depth;
    if (l==0) plane<C,0,Reverse>(tile,field,q,order,first,end,hd);
    if (l==1) plane<C,1,Reverse>(tile,field,q,order,first,end,hd);
    if (l==2) plane<C,2,Reverse>(tile,field,q,order,first,end,hd);
    if (l==3) plane<C,3,Reverse>(tile,field,q,order,first,end,hd);
}
} // namespace

using Tensor = torch::Tensor;
void transform(Tensor field, Tensor q, Tensor order, Tensor blocks, bool reverse) {
    TORCH_CHECK(field.is_cuda(), "Expected CUDA selector field");
    const c10::cuda::CUDAGuard guard(field.device());
    auto check = [&](const Tensor& t, at::ScalarType dtype) {
        TORCH_CHECK(t.device()==field.device() && t.scalar_type()==dtype && t.is_contiguous(),
                    "Invalid receiver selector operand");
    };
    check(field,at::kFloat); check(q,at::kFloat);
    check(order,at::kLong); check(blocks,at::kLong);
    TORCH_CHECK(q.dim()==4 && order.dim()==1 && blocks.dim()==2 && blocks.size(1)==3,
                "Expected receiver selector table and packed receiver tiles");
    const int64_t depth=q.size(0), species=q.size(1), c=q.size(2);
    const int64_t n=order.numel(), b=blocks.size(0);
    TORCH_CHECK(depth>=2 && depth<=4 && species>3 && species<=65535
                && (c==64 || c==128) && q.size(3)==c && n>0 && n<(1LL<<31)
                && b>0 && b<=n && field.numel()==n*depth*depth*c
                && !(reinterpret_cast<uintptr_t>(field.data_ptr<float>())&15)
                && !(reinterpret_cast<uintptr_t>(q.data_ptr<float>())&15), "Invalid selector layout");
    const dim3 grid(b,2*(depth-1));
    const auto stream=at::cuda::getCurrentCUDAStream();
    auto run = [&](auto count) {
        constexpr int C=decltype(count)::value;
        if (reverse)
            receiver_selector<C,true><<<grid,2*C,0,stream>>>(
                field.data_ptr<float>(),q.data_ptr<float>(),order.data_ptr<int64_t>(),
                blocks.data_ptr<int64_t>(),depth,species);
        else
            receiver_selector<C,false><<<grid,2*C,0,stream>>>(
                field.data_ptr<float>(),q.data_ptr<float>(),order.data_ptr<int64_t>(),
                blocks.data_ptr<int64_t>(),depth,species);
    };
    if (c==64) run(std::integral_constant<int,64>{});
    else run(std::integral_constant<int,128>{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


@lru_cache(maxsize=1)
def _extension():
    from torch.utils.cpp_extension import load_inline

    decl = "#include <torch/extension.h>\nvoid transform(" + "torch::Tensor,"*4 + "bool);\n"
    return load_inline(name="ictc_factored_receiver_v1", cpp_sources=decl, cuda_sources=_CUDA,
                       functions=["transform"], extra_cflags=["-O3"],
                       extra_cuda_cflags=["-O3", "--ptxas-options=-v"])
