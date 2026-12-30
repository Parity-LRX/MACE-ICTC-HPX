# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Stable sender-species selection for frozen OMat first moments.

One warp owns a (receiver, sender species) row of the existing page. The
ballot gives the next 32 incidences of that species in CSR order. Its set
bits, visited low to high, replace a physical permutation and extra pointers.
Only the current tile of signed harmonics lives in shared memory.
"""
from __future__ import annotations

from functools import lru_cache
from .frozen_policy import getenv

import torch


_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int WARPS = 4;
constexpr int DEG = @DEG@;
constexpr int ODD = @ODD@;
constexpr unsigned FULL = 0xffffffffu;

// Reduce 16 angular cotangents over 32 lanes simultaneously. Each butterfly
// stage assigns one more bit of the component to a lane, keeping the array
// indices compile-time constants. Lanes 0..15 own the final components.
template<int Bit>
__device__ __forceinline__ void angular_sum(float (&d)[16], int lane) {
    #pragma unroll
    for (int m = 0; m < Bit; ++m) {
        const float keep = (lane & Bit) ? d[m+Bit] : d[m];
        const float send = (lane & Bit) ? d[m] : d[m+Bit];
        d[m] = keep + __shfl_xor_sync(FULL, send, Bit);
    }
    if constexpr (Bit > 1) angular_sum<Bit/2>(d, lane);
}

__device__ __forceinline__ int64_t page_index(
    int m, int64_t row, int64_t n, int species, int lane) {
    const int l = m < 1 ? 0 : m < 4 ? 1 : m < 9 ? 2 : 3;
    const int64_t component = l*l*n + row*(2*l+1) + m-l*l;
    return (component * gridDim.y + species) * 64 + lane;
}

template<bool Reverse, bool Pairs=false>
__global__ void omat_grouped_moments(
    const float* __restrict__ table, const float4* __restrict__ y,
    const int64_t* __restrict__ ptr, const int64_t* __restrict__ arcs,
    const int32_t* __restrict__ types, const int64_t* __restrict__ order,
    const float* __restrict__ r, const int32_t* __restrict__ index,
    float* __restrict__ out, int64_t start, int64_t n,
    float* __restrict__ dr, float* __restrict__ dy, int sender_start) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t row = int64_t(blockIdx.x) * WARPS + warp;
    if (row >= n) return;
    const int species = blockIdx.y;
    const int sender = sender_start + species;
    const int64_t node = start + order[row];
    const int64_t end = ptr[node + 1];
    union Harmonics {
        float scalar[WARPS][16][32];
        float4 packed[WARPS][4][32];
    };
    __shared__ Harmonics sh;
    float a[16] = {}, b[16] = {};
    if constexpr (Reverse) {
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            const int64_t address = page_index(m, row, n, species, Pairs ? 2*lane : lane);
            if constexpr (Pairs) {
                const float2 v=*reinterpret_cast<const float2*>(out+address);
                a[m]=v.x;
                b[m]=v.y;
            } else {
                a[m] = out[address];
                b[m] = out[address + 32];
            }
        }
    }
    for (int64_t first = ptr[node]; first < end; first += 32) {
        const int64_t j = first + lane;
        int64_t code = 0;
        int cell = -1;
        float x = 0.f;
        if (j < end && types[j] == sender) {
            code = arcs[j];
            const int64_t edge = code >> 1;
            // Degree zero consumes the live [E,64] hidden activations.
            // Carry the actual 64-bit edge in code, never in the int cell.
            if constexpr (DEG == 0) cell = 0;
            else cell = index[edge];
            if (cell >= 0) {
                if constexpr (DEG != 0) x = r[edge];
                const float sign = (code & 1) ? -1.f : 1.f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 v = y[edge * 4 + k];
                    const float4 h = make_float4(
                        (ODD & (1 << (4*k  ))) ? sign * v.x : v.x,
                        (ODD & (1 << (4*k+1))) ? sign * v.y : v.y,
                        (ODD & (1 << (4*k+2))) ? sign * v.z : v.z,
                        (ODD & (1 << (4*k+3))) ? sign * v.w : v.w);
                    if constexpr (Pairs) {
                        sh.packed[warp][k][lane]=h;
                    } else {
                        sh.scalar[warp][4*k  ][lane] = h.x;
                        sh.scalar[warp][4*k+1][lane] = h.y;
                        sh.scalar[warp][4*k+2][lane] = h.z;
                        sh.scalar[warp][4*k+3][lane] = h.w;
                    }
                }
            }
        }
        unsigned valid = __ballot_sync(FULL, cell >= 0);
        __syncwarp();
        while (valid) {
            const int slot = __ffs(valid) - 1;
            valid &= valid - 1;
            const int64_t i = DEG == 0 ? (__shfl_sync(FULL, code, slot) >> 1)
                                       : __shfl_sync(FULL, cell, slot);
            const float u = __shfl_sync(FULL, x, slot);
            if constexpr (Pairs && !Reverse) {
                // Consecutive channel pairs use one aligned load. Every
                // channel still sees the same Horner and CSR FMA order.
                const float2* pair = reinterpret_cast<const float2*>(table)
                                   + int64_t(i) * (DEG+1)*32 + lane;
                float2 gate=pair[DEG*32];
                #pragma unroll
                for (int d=DEG-1; d>=0; --d) {
                    const float2 c=pair[d*32];
                    gate.x=__fmaf_rn(gate.x,u,c.x);
                    gate.y=__fmaf_rn(gate.y,u,c.y);
                }
                #pragma unroll
                for (int k=0; k<4; ++k) {
                    const float4 h=sh.packed[warp][k][slot];
                    const float q[4]={h.x,h.y,h.z,h.w};
                    #pragma unroll
                    for (int j=0;j<4;++j) {
                        a[4*k+j]=__fmaf_rn(q[j],gate.x,a[4*k+j]);
                        b[4*k+j]=__fmaf_rn(q[j],gate.y,b[4*k+j]);
                    }
                }
                continue;
            }
            const float* p = table + int64_t(i) * (DEG + 1) * 64 + (Pairs ? 2*lane : lane);
            const float2* pair = reinterpret_cast<const float2*>(p);
            float lo = Pairs ? pair[DEG*32].x : p[DEG*64];
            float hi = Pairs ? pair[DEG*32].y : p[DEG*64+32];
            float slo = 0.f, shi = 0.f;
            #pragma unroll
            for (int d = DEG - 1; d >= 0; --d) {
                if constexpr (Reverse) {
                    slo = __fmaf_rn(slo, u, lo);
                    shi = __fmaf_rn(shi, u, hi);
                }
                lo = __fmaf_rn(lo, u, Pairs ? pair[d*32].x : p[d*64]);
                hi = __fmaf_rn(hi, u, Pairs ? pair[d*32].y : p[d*64+32]);
            }
            if constexpr (Reverse) {
                const int64_t arc = __shfl_sync(FULL, code, slot), e = arc >> 1;
                float angular[16], dlo = 0.f, dhi = 0.f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 t = Pairs ? sh.packed[warp][k][slot] : make_float4(0,0,0,0);
                    const float v[4]={t.x,t.y,t.z,t.w};
                    #pragma unroll
                    for (int j=0;j<4;++j) {
                        const int m=4*k+j;
                        const float h = Pairs ? v[j] : sh.scalar[warp][m][slot];
                        dlo = __fmaf_rn(h, a[m], dlo);
                        dhi = __fmaf_rn(h, b[m], dhi);
                        angular[m] = __fmaf_rn(a[m], lo, b[m] * hi);
                    }
                }
                angular_sum<8>(angular, lane);
                const float grad = angular[0] + __shfl_xor_sync(FULL, angular[0], 16);
                float radial = __fmaf_rn(dlo, slo, dhi * shi);
                #pragma unroll
                for (int step = 16; step; step >>= 1)
                    radial += __shfl_down_sync(FULL, radial, step);
                // Each endpoint contributes once, even on different pages.
                // The packed reference instead adds same-page endpoints
                // before reducing channels, so rounding may differ.
                if (lane < 16) {
                    const bool negate = (arc & 1) && ((ODD >> lane) & 1);
                    atomicAdd(dy + e * 16 + lane, negate ? -grad : grad);
                }
                if constexpr (DEG == 0) {
                    // In live mode dr is dHidden, so the radial network
                    // receives one derivative for each of the 64 channels.
                    atomicAdd(dr + e*64 + (Pairs ? 2*lane : lane), dlo);
                    atomicAdd(dr + e*64 + (Pairs ? 2*lane+1 : lane+32), dhi);
                } else if (!lane) atomicAdd(dr + e, radial);
            } else {
                // The IEEE dot in _packed_moments is a serial FP32 FMA chain
                // for each (component, column). Only zero inputs are skipped.
                #pragma unroll
                for (int m = 0; m < 16; ++m) {
                    const float h = sh.scalar[warp][m][slot];
                    a[m] = __fmaf_rn(h, lo, a[m]);
                    b[m] = __fmaf_rn(h, hi, b[m]);
                }
            }
        }
        __syncwarp();
    }
    if constexpr (!Reverse) {
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            const int64_t address = page_index(m, row, n, species, Pairs ? 2*lane : lane);
            if constexpr (Pairs) {
                *reinterpret_cast<float2*>(out+address)=make_float2(a[m],b[m]);
            } else {
                out[address] = a[m];
                out[address + 32] = b[m];
            }
        }
    }
}
}  // namespace

void grouped_forward_window(torch::Tensor table, torch::Tensor y, torch::Tensor ptr,
                     torch::Tensor arcs, torch::Tensor types, torch::Tensor order,
                     torch::Tensor r, torch::Tensor index, torch::Tensor out, int64_t start,
                     bool pairs, int64_t sender_start) {
    const c10::cuda::CUDAGuard guard(y.device());
    const int64_t n = order.numel();
    TORCH_CHECK(sender_start >= 0 && sender_start <= INT32_MAX - out.size(2) &&
                out.size(2) > 0 && out.size(2) <= 65535 &&
                out.numel()==n*16*out.size(2)*64, "Invalid grouped forward window");
    if (!n) return;
    const dim3 grid((n + WARPS - 1) / WARPS, out.size(2));
    if (pairs && !(reinterpret_cast<uintptr_t>(table.data_ptr<float>()) & 7) &&
                 !(reinterpret_cast<uintptr_t>(out.data_ptr<float>()) & 7)) {
        omat_grouped_moments<false,true><<<grid,32*WARPS,0,at::cuda::getCurrentCUDAStream()>>>(
            table.data_ptr<float>(),reinterpret_cast<const float4*>(y.data_ptr<float>()),
            ptr.data_ptr<int64_t>(),arcs.data_ptr<int64_t>(),types.data_ptr<int32_t>(),
            order.data_ptr<int64_t>(),r.data_ptr<float>(),index.data_ptr<int32_t>(),
            out.data_ptr<float>(),start,n,nullptr,nullptr,sender_start);
    } else omat_grouped_moments<false><<<grid, 32 * WARPS, 0, at::cuda::getCurrentCUDAStream()>>>(
        table.data_ptr<float>(), reinterpret_cast<const float4*>(y.data_ptr<float>()),
        ptr.data_ptr<int64_t>(), arcs.data_ptr<int64_t>(), types.data_ptr<int32_t>(),
        order.data_ptr<int64_t>(), r.data_ptr<float>(), index.data_ptr<int32_t>(),
        out.data_ptr<float>(), start, n, nullptr, nullptr, sender_start);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void grouped_reverse_window(torch::Tensor table, torch::Tensor y, torch::Tensor ptr,
                     torch::Tensor arcs, torch::Tensor types, torch::Tensor order,
                     torch::Tensor r, torch::Tensor index, torch::Tensor values,
                     int64_t start, torch::Tensor dr, torch::Tensor dy, bool pairs, int64_t sender_start) {
    const c10::cuda::CUDAGuard guard(y.device());
    const int64_t n = order.numel();
    TORCH_CHECK(sender_start >= 0 && sender_start <= INT32_MAX - values.size(2) &&
                values.size(2) > 0 && values.size(2) <= 65535 &&
                values.numel()==n*16*values.size(2)*64, "Invalid grouped reverse window");
    if (!n) return;
    const dim3 grid((n + WARPS - 1) / WARPS, values.size(2));
    if (pairs && !(reinterpret_cast<uintptr_t>(table.data_ptr<float>()) & 7) &&
                 !(reinterpret_cast<uintptr_t>(values.data_ptr<float>()) & 7)) {
        omat_grouped_moments<true,true><<<grid,32*WARPS,0,at::cuda::getCurrentCUDAStream()>>>(
            table.data_ptr<float>(),reinterpret_cast<const float4*>(y.data_ptr<float>()),
            ptr.data_ptr<int64_t>(),arcs.data_ptr<int64_t>(),types.data_ptr<int32_t>(),
            order.data_ptr<int64_t>(),r.data_ptr<float>(),index.data_ptr<int32_t>(),
            values.data_ptr<float>(),start,n,dr.data_ptr<float>(),dy.data_ptr<float>(),sender_start);
    } else omat_grouped_moments<true><<<grid, 32 * WARPS, 0, at::cuda::getCurrentCUDAStream()>>>(
        table.data_ptr<float>(), reinterpret_cast<const float4*>(y.data_ptr<float>()),
        ptr.data_ptr<int64_t>(), arcs.data_ptr<int64_t>(), types.data_ptr<int32_t>(),
        order.data_ptr<int64_t>(), r.data_ptr<float>(), index.data_ptr<int32_t>(),
        values.data_ptr<float>(), start, n, dr.data_ptr<float>(), dy.data_ptr<float>(), sender_start);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Keep the original all-sender ABI. Each output page addresses sender
// columns locally even when the CSR still contains global compact IDs.
void grouped_forward(torch::Tensor table, torch::Tensor y, torch::Tensor ptr,
                     torch::Tensor arcs, torch::Tensor types, torch::Tensor order,
                     torch::Tensor r, torch::Tensor index, torch::Tensor out, int64_t start, bool pairs) {
    grouped_forward_window(table,y,ptr,arcs,types,order,r,index,out,start,pairs,0);
}

void grouped_reverse(torch::Tensor table, torch::Tensor y, torch::Tensor ptr,
                     torch::Tensor arcs, torch::Tensor types, torch::Tensor order,
                     torch::Tensor r, torch::Tensor index, torch::Tensor values,
                     int64_t start, torch::Tensor dr, torch::Tensor dy, bool pairs) {
    grouped_reverse_window(table,y,ptr,arcs,types,order,r,index,values,start,dr,dy,pairs,0);
}
"""


@lru_cache(maxsize=None)
def _extension(degree, odd):
    """Degree 0 is the live hidden-state ABI, positive degrees are polynomials."""
    from torch.utils.cpp_extension import load_inline

    args = ", ".join(["torch::Tensor"] * 9 + ["int64_t"])
    declaration = (f"void grouped_forward({args}, bool);\n"
                   f"void grouped_reverse({args}, torch::Tensor, torch::Tensor, bool);\n"
                   f"void grouped_forward_window({args}, bool, int64_t);\n"
                   f"void grouped_reverse_window({args}, torch::Tensor, torch::Tensor, bool, int64_t);")
    return load_inline(
        name=f"ictc_omat_grouped_moments_d{degree}_o{odd}_pair_vjp_window",
        cpp_sources="#include <torch/extension.h>\n" + declaration,
        cuda_sources=_CUDA.replace("@DEG@", str(degree)).replace("@ODD@", str(odd)),
        functions=["grouped_forward", "grouped_reverse", "grouped_forward_window", "grouped_reverse_window"],
        extra_cflags=["-O3"], extra_cuda_cflags=["-O3"],
    )


def grouped_moments(plan, harmonics, coordinate, interval, order, values, sl):
    """Fill the degree-major page in stable CSR order."""
    _grouped(plan, harmonics, coordinate, interval, order, values, sl, None, None)


def grouped_reverse(plan, harmonics, coordinate, interval, order, values, sl, dr, dy):
    """Add both directed endpoint contributions into half-bond cotangents."""
    if (dr.shape != coordinate.shape or dy.shape != harmonics.shape
            or any(t.device != harmonics.device or not t.is_contiguous() for t in (dr, dy))):
        raise ValueError("Expected contiguous half-bond gradient buffers")
    _grouped(plan, harmonics, coordinate, interval, order, values, sl, dr, dy)


def _grouped(plan, harmonics, coordinate, interval, order, values, sl, dr, dy):
    graph, bank = plan.graph, plan.bank
    n, z = sl.stop - sl.start, plan.species
    if not n:
        return
    ptr, arcs, types = graph._pointer, graph._incidences, graph._sender_type
    args = bank.first, harmonics, ptr, arcs, types, order, coordinate, interval, values
    if (not plan.packed or n < 0 or not 0 <= sl.start < sl.stop <= graph.num_atoms
            or values.shape != (n, 16, z, 64) or order.shape != (n,)
            or ptr.numel() != graph.num_atoms + 1 or types.numel() != arcs.numel()
            or harmonics.shape != (interval.numel(), 16) or coordinate.numel() != interval.numel()
            or bank.first.shape[-2:] != (bank.degree + 1, 64)
            or any(t.device != harmonics.device or not t.is_contiguous() for t in args)):
        raise ValueError("Expected a contiguous frozen OMat degree-major first-moment page")
    # The grid uses the graph's compact vocabulary, independently of model
    # indices. All 89 OMat elements are admissible, including missing page rows.
    if (not harmonics.is_cuda or harmonics.data_ptr() % 16 or bank.degree not in (3, 5, 7)
            or not 1 <= z <= 65535 or n >= 2**31):
        from .omat_first_fused import _packed_adjoint, _packed_moments

        if dr is None:
            _packed_moments[n, z](bank.first, harmonics, ptr, arcs, types, order, values,
                                  coordinate, interval, sl.start, n, z, plan.odd, bank.degree, num_warps=4)
        elif interval.numel():
            edges = interval.numel()
            rank = torch.empty_like(order)
            rank.scatter_(0, order, torch.arange(n, device=order.device))
            _packed_adjoint[((edges + 3) // 4,)](
                bank.first, harmonics, values, graph._source, graph._receiver, graph._node_type,
                rank, coordinate, interval, dr, dy, edges, sl.start, n, None, edges, z,
                plan.odd, bank.degree, num_warps=4)
        return
    extension = _extension(bank.degree, plan.odd)
    if dr is None:
        extension.grouped_forward(*args, sl.start, getattr(plan, "vector_forward",
            getenv("HPX_OMAT_FIRST_VECTOR", "0") == "1"))
    else:
        extension.grouped_reverse(*args, sl.start, dr, dy, getattr(plan, "vector_reverse",
            getenv("HPX_OMAT_FIRST_VECTOR_REVERSE", "0") == "1"))
