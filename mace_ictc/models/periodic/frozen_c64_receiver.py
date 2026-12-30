# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Receiver precontraction for the local C64 Lh1/Le3 second message VJP.

One 64-thread block contracts the degree-major cotangent V with each
existing angular column once. Both incidences of a half-bond contribute
to its harmonic and radius cotangents. No invocation state is cached.
"""

from functools import lru_cache

from ..generated_cartesian_message import _literal, _sum
from .adjoint import _columns
from .frozen_c64_message import _supported
from .polynomial import _polynomial_helpers


_STASHES = (0, 32, 48)


def prepare(spec, degree, *, stash=48):
    """Return an adjoint extension for the original unmodified base spec.

    The caller selects it only for complete local bilayers without a
    recorder, page, compact receivers or a degree workspace. The forward
    can use any schedule that preserves the original full path layout.
    """
    if type(stash) is not int or stash not in _STASHES:
        raise ValueError(f"Supported receiver stash sizes are {_STASHES}")
    if degree != 3 or not _supported(spec, degree):
        return None
    p, projection = spec["plan"], spec["projection"]
    return _extension(p["path_specs"], tuple(p["ooffset"].items()), tuple(p["counts"].items()),
                      projection["static_rows"], projection["bdim"], stash)


def _emit(specs, offsets, counts, rows, bdim, stash):
    """Form P[p,i,h]=sum_k V[p,k] C[p,i,h,k] for every nonempty (i,h).

    Use the actual path offsets and every entry in the supplied sparse
    columns. The receiver projection order can differ from gate order.
    The first few groups of four values are staged in shared memory.
    """
    columns = _columns(rows, bdim)
    offsets, counts = dict(offsets), dict(counts)
    gather, body = [], []
    staged, used_outputs, seen_angles, seen_packs = [], set(), set(), set()
    components = 0
    for p, ni, xb, bb, stride, ob, m in specs:
        ell = (m-1)//2
        start, pitch = offsets[ell], counts[ell]*64
        path_offset, residue = divmod(ob-start, m)
        if residue or path_offset % 64 or not 0 <= path_offset < pitch:
            raise ValueError("Invalid C64 receiver path offset")
        for k in range(m):
            slot = k*pitch + path_offset
            used_outputs.add((ell, slot))
            gather.append(f"const float v{p}_{k}=V[{start}*N+dst*{m*pitch}+{slot}+c];")
        # A small window of ten cubic gates suffices. Each lane reads
        # its own channel from the original [interval,order,path*64+c] table.
        if p % 4 == 0:
            for q in range(p, min(p+4, 10)):
                body.append(f"const float2 gate{q}=gate_and_slope(coeff+{q*64},r);")
        parity = "sign*" if (ell + (ni-1)//2)%2 else ""
        body.append(f"const float g{p}={parity}gate{p}.x; float dg{p}=0.f;")
        for i in range(ni):
            channel = xb//64+i
            terms = {}
            for k in range(m):
                for h, a in columns[bb + i*stride + k]:
                    terms.setdefault(h, []).append(f"{_literal(a)}*v{p}_{k}")
            if not terms:
                continue
            weights, products = {}, []
            for h, terms_h in terms.items():
                expr = _sum(terms_h)
                if components < stash:
                    pack, field = divmod(components, 4)
                    staged.append(expr)
                    if pack not in seen_packs:
                        body.append(f"const float4 ps{pack}=shared_pack(&P[{pack}][c]);")
                        seen_packs.add(pack)
                    weights[h] = f"ps{pack}.{'xyzw'[field]}"
                else:
                    weights[h] = f"p{p}_{i}_{h}"
                    gather.append(f"const float {weights[h]}={expr};")
                components += 1
                pack, field = divmod(h, 4)
                if pack not in seen_angles:
                    body.append(f"const float4 a{pack}=shared_pack(&angles[k][{pack}]);")
                    seen_angles.add(pack)
                products.append(f"{weights[h]}*a{pack}.{'xyzw'[field]}")
            body.extend(["{", f"const float z={_sum(products)};",
                         f"dx{channel}=fmaf(g{p},z,dx{channel});",
                         f"dg{p}=fmaf(x{channel},z,dg{p});",
                         f"const float gx=g{p}*x{channel};"])
            body.extend(f"dh{h}=fmaf(gx,{value},dh{h});" for h, value in weights.items())
            body.append("}")
        body.append(f"dr=fmaf(dg{p},{parity}gate{p}.y,dr);")
    if len(used_outputs) != 40 or len(staged) != stash:
        raise ValueError("Unexpected C64 projection or shared cotangent layout")
    if stash:
        gather.append(f"__shared__ float4 P[{stash//4}][64];")
        for start in range(0, stash, 4):
            values = ",".join(staged[start:start+4])
            gather.append(f"P[{start//4}][c]=make_float4({values});")
    return "\n".join(gather), "\n".join(body), components


def _source(specs, offsets, counts, rows, bdim, stash):
    from ...interfaces.omat_joint_message import _reduce_angular

    gather, body, components = _emit(specs, offsets, counts, rows, bdim, stash)
    inputs = "\n".join(f"const float x{i}=X[src*256+{i*64}+c]; float dx{i}=0.f;" for i in range(4))
    zeros = "\n".join(f"float dh{h}=0.f;" for h in range(16))
    scatter = "\n".join(f"atomicAdd(DX+src*256+{i*64}+c,dx{i});" for i in range(4))
    # Each incidence is visited by two warps. Neither owns the whole
    # half-bond, even for a self image. Both writers must be additive.
    reduction = _reduce_angular(1)
    if (reduction.count("__shfl_xor_sync") != 16 or reduction.count("atomicAdd(DH+") != 1
            or reduction.count("atomicAdd(DR+") != 1):
        raise RuntimeError("Unexpected angular reduction template")
    cuda = """
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float4 shared_pack(const float4* p) {
    // Force a real shared load at the first consumer. Otherwise ptxas
    // can keep all staged receiver values live through the neighbor loop.
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(p));
    float4 v;
    asm volatile ("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                  : "=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w) : "r"(address) : "memory");
    return v;
}
""" + _polynomial_helpers(3, 640) + f"""
__global__ void c64_receiver_adjoint_kernel(
        const float* __restrict__ X, const float* __restrict__ H, const float* __restrict__ G,
        const float* __restrict__ R, const int32_t* __restrict__ J,
        const int64_t* __restrict__ S, const int64_t* __restrict__ T,
        const int64_t* __restrict__ ptr, const int64_t* __restrict__ arcs,
        const float* __restrict__ V, float* __restrict__ DX, float* __restrict__ DH,
        float* __restrict__ DR, int64_t N) {{
    const int64_t dst=blockIdx.x;
    const int64_t first=ptr[dst],end=ptr[dst+1];
    if (first>=end) return;
    const int c=threadIdx.x, lane=c&31;
    __shared__ int64_t edges[32],senders[32];
    __shared__ int32_t banks[32];
    __shared__ float radii[32];
    __shared__ float4 angles[32][4];
    {gather}
    for (int64_t begin=first; begin<end; begin+=32) {{
        const int count=end-begin<32 ? int(end-begin) : 32;
        if (c<count) {{
            const int64_t arc=arcs[begin+c], e=arc>>1;
            const int32_t bank=J[e];
            edges[c]=bank<0 ? -1 : arc;
            if (bank>=0) {{
                senders[c]=(arc&1) ? T[e] : S[e];
                banks[c]=bank;
                radii[c]=R[e];
            }}
        }}
        __syncthreads();
        for (int group=c; group<count*4; group+=64) {{
            const int slot=group/4, pack=group%4;
            const int64_t arc=edges[slot];
            if (arc>=0) {{
                const float* a=H+(arc>>1)*16+4*pack;
                angles[slot][pack]=(reinterpret_cast<uintptr_t>(a)&15)
                    ? make_float4(a[0],a[1],a[2],a[3]) : __ldg(reinterpret_cast<const float4*>(a));
            }}
        }}
        __syncthreads();
        #pragma unroll 1
        for (int k=0; k<count; ++k) {{
            const int64_t arc=edges[k];
            if (arc<0) continue;
            const int64_t e=arc>>1, src=senders[k];
            const float sign=(arc&1) ? -1.f : 1.f;
            const float* coeff=G+int64_t(banks[k])*2560+c;
            const float r=radii[k];
            {inputs}
            {zeros}
            float dr=0.f;
            {body}
            {scatter}
            {reduction}
        }}
        __syncthreads();
    }}
}}
""" + _BINDING
    return cuda, components


_BINDING = """
void receiver_adjoint(torch::Tensor x,torch::Tensor h,torch::Tensor table,torch::Tensor r,
                      torch::Tensor j,torch::Tensor s,torch::Tensor t,torch::Tensor ptr,
                      torch::Tensor arcs,torch::Tensor v,torch::Tensor dx,torch::Tensor dh,torch::Tensor dr) {
    TORCH_CHECK(x.is_cuda() && x.dim()==2 && x.size(1)==256,"C64 receiver features");
    const c10::cuda::CUDAGuard guard(x.device());
    for (const auto& a:{x,h,table,r,v,dx,dh,dr})
        TORCH_CHECK(a.device()==x.device() && a.scalar_type()==at::kFloat && a.is_contiguous(),
                    "C64 receiver FP32 operand");
    for (const auto& a:{s,t,ptr,arcs})
        TORCH_CHECK(a.device()==x.device() && a.scalar_type()==at::kLong && a.is_contiguous(),
                    "C64 receiver topology");
    const int64_t n=x.size(0), e=s.numel();
    TORCH_CHECK(j.device()==x.device() && j.scalar_type()==at::kInt && j.is_contiguous(),
                "C64 interval indices");
    TORCH_CHECK(n<(1LL<<31) && ptr.numel()==n+1 && arcs.numel()%2==0 && arcs.numel()/2==e
                && t.numel()==e && j.numel()==e && r.numel()==e && dr.numel()==e,
                "Expected a complete C64 incidence graph");
    TORCH_CHECK(v.dim()==2 && v.size(0)==n && v.size(1)==2560 && h.dim()==2 && h.size(0)==e
                && h.size(1)==16 && dx.sizes()==x.sizes() && dh.sizes()==h.sizes()
                && table.dim()==3 && table.size(0)>0 && table.size(1)==4 && table.size(2)==640,
                "C64 full projected cotangents and cubic radial table required");
    if (!n || !e) return;
    auto stream=at::cuda::getCurrentCUDAStream();
    c64_receiver_adjoint_kernel<<<n,64,0,stream>>>(
        x.data_ptr<float>(),h.data_ptr<float>(),table.data_ptr<float>(),r.data_ptr<float>(),
        j.data_ptr<int32_t>(),s.data_ptr<int64_t>(),t.data_ptr<int64_t>(),
        ptr.data_ptr<int64_t>(),arcs.data_ptr<int64_t>(),v.data_ptr<float>(),
        dx.data_ptr<float>(),dh.data_ptr<float>(),dr.data_ptr<float>(),n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


@lru_cache(maxsize=None)
def _extension(specs, offsets, counts, rows, bdim, stash):
    from torch.utils.cpp_extension import load_inline

    cuda, components = _source(specs, offsets, counts, rows, bdim, stash)
    decl = "#include <torch/extension.h>\nvoid receiver_adjoint(" + ",".join(["torch::Tensor"]*13) + ");\n"
    module = load_inline(name=f"ictc_c64_receiver_d3_s{stash}_v1", cpp_sources=decl, cuda_sources=cuda,
                         functions=["receiver_adjoint"], extra_cflags=["-O3"],
                         extra_cuda_cflags=["-O3", "--ptxas-options=-v"])
    module._ictc_receiver_components = components
    module._ictc_receiver_stash = stash
    return module
