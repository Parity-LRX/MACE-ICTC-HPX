# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Page-local OMat first moments and their directed CSR transpose.

Each warp owns 32 of the 64 radial features at a receiver. Keeping all
sender-species accumulators live avoids searching or reordering incidences.
The transpose similarly holds all angular cotangents in registers, scattering
one warp-reduced update per directed incidence into the half-bond geometry.
"""
from functools import lru_cache


def _reduction():
    """A butterfly transpose leaves one harmonic sum in each pair of lanes."""
    code = [f"float v{i}=dy[{i}];" for i in range(16)]
    for half in (8, 4, 2, 1):
        for i in range(half):
            code.append(f"""{{
                const bool high = lane & {2*half};
                const float keep=high ? v{i+half} : v{i};
                const float send=high ? v{i} : v{i+half};
                v{i}=keep+__shfl_xor_sync(0xffffffff,send,{2*half});
            }}""")
    return "\n".join(code)


_KERNEL = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__device__ __forceinline__ int64_t component(int64_t row, int m, int64_t n) {
    const int l=m<1 ? 0 : m<4 ? 1 : m<9 ? 2 : 3;
    return l*l*n + row*(2*l+1) + m-l*l;
}

template<bool Reverse>
__global__ void direct_moments(const float* __restrict__ table, const float* __restrict__ Y,
        const int64_t* __restrict__ ptr, const int64_t* __restrict__ arcs,
        const int32_t* __restrict__ type, const int64_t* __restrict__ order,
        float* __restrict__ V, const float* __restrict__ R, const int32_t* __restrict__ J,
        float* __restrict__ DR, float* __restrict__ DY,
        int64_t start, int64_t rows) {
    const int64_t row=int64_t(blockIdx.x)*2+threadIdx.x/64;
    if (row>=rows) return;
    const int lane=threadIdx.x%32, q=threadIdx.x%64;
    const int64_t node=start+order[row];
    const int64_t begin=ptr[node], end=ptr[node+1];
    float state[Z][16];
    #pragma unroll
    for (int z=0; z<Z; ++z) {
        #pragma unroll
        for (int m=0; m<16; ++m)
            state[z][m]=Reverse ? V[(component(row,m,rows)*Z+z)*64+q] : 0.f;
    }
    for (int64_t base=begin; base<end; base+=32) {
        const int64_t i=base+lane;
        int64_t code=0;
        int cell=-1, sender=0;
        float local=0.f;
        if (i<end) {
            code=arcs[i];
            sender=type[i];
            cell=J[code>>1];
            local=R[code>>1];
        }
        const int count=end-base < 32 ? int(end-base) : 32;
        #pragma unroll 1
        for (int j=0; j<count; ++j) {
            const int64_t index=__shfl_sync(0xffffffff,cell,j);
            if (index<0) continue;
            const int64_t arc=__shfl_sync(0xffffffff,code,j), e=arc>>1;
            const int species=__shfl_sync(0xffffffff,sender,j);
            const float x=__shfl_sync(0xffffffff,local,j);
            const float* a=table+index*(DEG+1)*64+q;
            float h=a[DEG*64], slope=0.f;
            #pragma unroll
            for (int k=DEG-1; k>=0; --k) {
                if constexpr (Reverse) slope=fmaf(slope,x,h);
                h=fmaf(h,x,a[k*64]);
            }
            const float sign=(arc&1) ? -1.f : 1.f;
            float dy[16], dh=0.f;
            // Uniform branch over a statically unrolled species loop, so
            // no data-dependent register-array index enters the kernel.
            #pragma unroll
            for (int z=0; z<Z; ++z) {
                if (species!=z) continue;
                #pragma unroll
                for (int m=0; m<16; ++m) {
                    const float parity=(ODD>>m)&1 ? sign : 1.f;
                    const float y=Y[e*16+m];
                    if constexpr (Reverse) {
                        const float g=state[z][m]*parity;
                        dh=fmaf(g,y,dh);
                        dy[m]=g*h;
                    } else {
                        state[z][m]=fmaf(h,y*parity,state[z][m]);
                    }
                }
            }
            if constexpr (Reverse) {
                REDUCTION
                v0+=__shfl_xor_sync(0xffffffff,v0,1);
                float dr=dh*slope;
                #pragma unroll
                for (int step=16; step>0; step>>=1)
                    dr+=__shfl_down_sync(0xffffffff,dr,step);
                if (!(lane&1)) atomicAdd(DY+e*16+lane/2,v0);
                if (!lane) atomicAdd(DR+e,dr);
            }
        }
    }
    if constexpr (!Reverse) {
        #pragma unroll
        for (int z=0; z<Z; ++z) {
            #pragma unroll
            for (int m=0; m<16; ++m)
                V[(component(row,m,rows)*Z+z)*64+q]=state[z][m];
        }
    }
}

using Tensor=torch::Tensor;
void moments(Tensor table, Tensor y, Tensor ptr, Tensor arcs, Tensor type, Tensor order, Tensor v,
             Tensor r, Tensor j, Tensor dr, Tensor dy, int64_t start, bool reverse) {
    const c10::cuda::CUDAGuard guard(y.device());
    auto check=[&](const Tensor& t, at::ScalarType dtype) {
        TORCH_CHECK(t.is_contiguous() && t.device()==y.device() && t.scalar_type()==dtype,
                    "Invalid packed first-moment tensor");
    };
    for (const auto& a : {table,y,v,r}) check(a,at::kFloat);
    for (const auto& a : {ptr,arcs,order}) check(a,at::kLong);
    for (const auto& a : {type,j}) check(a,at::kInt);
    const int64_t edges=r.numel(), n=order.numel();
    TORCH_CHECK(y.numel()==edges*16 && j.numel()==edges && arcs.numel()==2*edges &&
                type.numel()==2*edges && table.numel()%(64*(DEG+1))==0, "OMat first CSR layout");
    TORCH_CHECK(start>=0 && start+n<ptr.numel() && n<(1LL<<31) && v.numel()==n*16*Z*64,
                "Invalid first moment page");
    if (reverse) {
        check(dr,at::kFloat);
        check(dy,at::kFloat);
        TORCH_CHECK(dr.sizes()==r.sizes() && dy.sizes()==y.sizes(),"Invalid moment adjoint shapes");
    }
    if (!n) return;
    const auto stream=at::cuda::getCurrentCUDAStream();
    #define ARGS table.data_ptr<float>(), y.data_ptr<float>(), ptr.data_ptr<int64_t>(), \
         arcs.data_ptr<int64_t>(), type.data_ptr<int32_t>(), order.data_ptr<int64_t>(), \
         v.data_ptr<float>(), r.data_ptr<float>(), j.data_ptr<int32_t>()
    if (reverse)
        direct_moments<true><<<(n+1)/2,128,0,stream>>>(
             ARGS, dr.data_ptr<float>(), dy.data_ptr<float>(), start, n);
    else
        direct_moments<false><<<(n+1)/2,128,0,stream>>>(ARGS,nullptr,nullptr,start,n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


@lru_cache(maxsize=None)
def extension(species, degree, odd):
    from torch.utils.cpp_extension import load_inline

    if not 1 <= species <= 3 or degree not in (3, 5, 7) or not 0 <= odd < 65536:
        raise ValueError("Unsupported direct OMat moment dimensions")
    parameters = f"constexpr int Z={species}, DEG={degree}, ODD={odd};\n"
    source = _KERNEL.replace("REDUCTION", _reduction()).replace(
        "__device__ __forceinline__", parameters + "__device__ __forceinline__", 1)
    args = ", ".join(["torch::Tensor"]*11 + ["int64_t", "bool"])
    return load_inline(name=f"ictc_omat_direct_moments_z{species}_d{degree}_o{odd}",
                       cpp_sources=f"#include <torch/extension.h>\nvoid moments({args});\n",
                       cuda_sources=source, functions=["moments"],
                       extra_cflags=["-O3"], extra_cuda_cflags=["-O3"])
