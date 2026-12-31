# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Bounded FP64 products with a narrow tile and mixed input/output storage."""
from functools import lru_cache

import torch

from ..models.operator_plans import supports_triton_cuda


@lru_cache(None)
def _fp32_to_fp64_ratio(index):
    """Query the CUDA driver once per visible device ordinal."""
    import ctypes
    import sys

    # torch.cuda.get_device_properties does not expose this driver attribute.
    # Keep the paged FP64 implementation if the optional query is unavailable.
    CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO = 87
    try:
        driver = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
        # A metadata probe may run before PyTorch has initialized the driver.
        if driver.cuInit(0) != 0:
            return None
        device, ratio = ctypes.c_int(), ctypes.c_int()
        if driver.cuDeviceGet(ctypes.byref(device), index) != 0:
            return None
        if driver.cuDeviceGetAttribute(ctypes.byref(ratio),
                CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO, device) != 0:
            return None
        return ratio.value
    except (AttributeError, OSError):
        return None


def supported(weight, cells, chunk_cells):
    if not (weight.is_cuda and weight.dtype == torch.float32 and weight.ndim == 2 and weight.shape[1] == 64
            and weight.size(0) in (512, 1280) and 2048 <= cells < (2**31-8192)//(weight.size(0)*6)
            and 6*cells <= 65535*64 and chunk_cells*6 >= 128*64 and not torch.version.hip
            and supports_triton_cuda(weight.device)):
        return False
    # PTX m8n8k4.f64 requires SM80+. Even there, the assembler can emulate
    # MMA on devices with low FP64 throughput. Use the scalar throughput ratio
    # as a performance heuristic (CUDA Programming Guide, Compute Capabilities).
    ratio = _fp32_to_fp64_ratio(weight.device.index)
    return ratio is not None and 0 < ratio <= 4


def extension():
    from .omat_l0 import extension as load
    return load()


_CODE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

// One CTA owns a 64x64 tile. The K steps are accumulated in FP64, including
// for the FP32 coefficient gradient and the FP32 projected coefficient bank.
template<int mode, typename AT, typename CT>
__global__ void product(const AT* __restrict__ X, const double* __restrict__ W, CT* __restrict__ Y,
                        int M,int N,int K) {
#if __CUDA_ARCH__ >= 800
    constexpr int BK=16;
    constexpr bool weight=(mode==2);
    constexpr int pitch=weight ? 68 : 20;
    __shared__ double a[64*20],b[64*20];
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    const int u=(warp/2)*32+lane/4,v=(warp%2)*32+lane/4;
    const int mm=blockIdx.y*64,nn=blockIdx.x*64;
    double acc[4][4][2]={};
    const int span=(K+gridDim.z*BK-1)/(gridDim.z*BK)*BK;
    const int begin=blockIdx.z*span, end=begin+span;
    for(int k=begin;k<end;k+=BK){
        #pragma unroll
        for(int i=threadIdx.x;i<64*BK;i+=128){
            if constexpr(weight){
                const int p=k+i/64,offset=i/64*pitch+i%64;
                a[offset]=p<K?double(X[p*M+mm+i%64]):0.;
                b[offset]=p<K?W[p*N+nn+i%64]:0.;
            } else {
                const int p=i/BK,q=k+i%BK,offset=p*pitch+i%BK;
                a[offset]=mm+p<M?double(X[(mm+p)*K+q]):0.;
                b[offset]=W[(nn+p)*K+q];
            }
        }
        __syncthreads();
        #pragma unroll
        for(int off=0;off<BK;off+=4) {
            double ax[4],bx[4];
            #pragma unroll
            for(int i=0;i<4;i++) {
                const int q=off+lane%4;
                ax[i]=a[weight?q*pitch+u+8*i:(u+8*i)*pitch+q];
                bx[i]=b[weight?q*pitch+v+8*i:(v+8*i)*pitch+q];
            }
            #pragma unroll
            for(int i=0;i<4;i++){
                #pragma unroll
                for(int j=0;j<4;j++) {
                    asm("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1}, {%2}, {%3}, {%0,%1};"
                        : "+d"(acc[i][j][0]),"+d"(acc[i][j][1]) : "d"(ax[i]),"d"(bx[j]));
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<4;i++) {
        const int row=mm+u+8*i;
        if(row>=M) continue;
        #pragma unroll
        for(int j=0;j<4;j++){
            const int col=nn+(warp%2)*32+8*j+(lane%4)*2;
            CT* base=Y+(blockIdx.z*M+row)*N+col;
            if constexpr(mode==0) *reinterpret_cast<float2*>(base)=make_float2(acc[i][j][0],acc[i][j][1]);
            else *reinterpret_cast<double2*>(base)=make_double2(acc[i][j][0],acc[i][j][1]);
        }
    }
#else
    const int span=(K+gridDim.z*16-1)/(gridDim.z*16)*16;
    const int begin=blockIdx.z*span;
    for(int i=threadIdx.x;i<4096;i+=blockDim.x){
        const int row=blockIdx.y*64+i/64,col=blockIdx.x*64+i%64;
        if(row>=M)continue;
        double acc=0.;
        for(int k=begin;k<begin+span&&k<K;k++)
            acc=fma(double(X[mode==2?k*M+row:row*K+k]),W[mode==2?k*N+col:col*K+k],acc);
        Y[(blockIdx.z*M+row)*N+col]=CT(acc);
    }
#endif
}

void gemm(torch::Tensor x,torch::Tensor w,torch::Tensor y,int64_t mode) {
    TORCH_CHECK(mode>=0&&mode<=2&&x.is_cuda()&&w.is_cuda()&&y.is_cuda()&&x.dim()==2&&w.dim()==2);
    TORCH_CHECK(x.scalar_type()==(mode==0?at::kDouble:at::kFloat)&&w.scalar_type()==at::kDouble);
    TORCH_CHECK(y.scalar_type()==(mode==0?at::kFloat:at::kDouble));
    TORCH_CHECK(x.numel()<(1LL<<31)&&y.numel()<(1LL<<31));
    TORCH_CHECK(reinterpret_cast<uintptr_t>(y.data_ptr())%(mode==0?8:16)==0);
    TORCH_CHECK(x.size(0)>0&&x.size(0)<=65535*64);
    const c10::cuda::CUDAGuard guard(x.device());
    const int rows=x.size(0),columns=x.size(1);
    auto stream=at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(x.is_contiguous()&&w.is_contiguous()&&y.is_contiguous());
    TORCH_CHECK(x.device()==w.device()&&w.device()==y.device());
    if (mode==0){
        TORCH_CHECK(columns==64&&w.size(1)==64&&(w.size(0)==512||w.size(0)==1280)
                    &&y.dim()==2&&y.size(0)==rows&&y.size(1)==w.size(0));
        dim3 grid(w.size(0)/64,(rows+63)/64);
        product<0><<<grid,128,0,stream>>>(x.data_ptr<double>(),w.data_ptr<double>(),y.data_ptr<float>(),rows,int(w.size(0)),columns);
    } else if(mode==1){
        TORCH_CHECK((columns==512||columns==1280)&&w.size(0)==64&&w.size(1)==columns
                    &&y.dim()==2&&y.size(0)==rows&&y.size(1)==64);
        dim3 grid(1,(rows+63)/64);
        product<1><<<grid,128,0,stream>>>(x.data_ptr<float>(),w.data_ptr<double>(),y.data_ptr<double>(),rows,64,columns);
    } else {
        TORCH_CHECK((columns==512||columns==1280)&&w.size(0)==rows&&w.size(1)==64);
        TORCH_CHECK(y.dim()==3&&y.size(0)==128&&y.size(1)==columns&&y.size(2)==64);
        dim3 grid(1,columns/64,y.size(0));
        product<2><<<grid,128,0,stream>>>(x.data_ptr<float>(),w.data_ptr<double>(),y.data_ptr<double>(),columns,64,rows);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""
