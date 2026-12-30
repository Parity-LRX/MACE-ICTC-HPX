# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Block-local geometry projection for frozen periodic messages.

One CTA owns a receiver, a channel tile and several complete paths. Producers
evaluate the original sparse CG columns once per incidence. Channel lanes
broadcast these projections from shared memory and accumulate in CSR order.
The forward-only ABI takes a full unit-weight source graph and overwrites
every requested receiver row, including rows with no active neighbors.
"""

from functools import lru_cache
from hashlib import blake2s

import torch

from ..generated_cartesian_message import _literal, _sum
from .adjoint import _columns
from .csr import _substitute
from .frozen_receiver_message import _compact_mode, _compact_view, _layout


_MAX_SHARED_BYTES = 24*1024


def _storage(ncolumns, window):
    # One float4 per four distinct nonempty columns, plus the source,
    # polynomial interval and coordinate for each incidence.
    packs = max(1, (ncolumns+3)//4)
    return packs, window*(16*packs+16)


def _groups(specs, fields, columns, window):
    # Original path order keeps paths sharing the same input together.
    group, live, used = [], 0, set()
    for spec in specs:
        _, ni, _, bb, stride, _, m = spec
        incoming = {columns[bb+i*stride+k] for i in range(ni) for k in range(m)}
        incoming.discard(())
        # A single validated path has at most 7 x 7 columns, always fitting
        # even the larger window. Split only between complete paths.
        if group and (live + m > fields or _storage(len(used | incoming), window)[1] > _MAX_SHARED_BYTES):
            yield tuple(group)
            group, live, used = [], 0, set()
        group.append(spec)
        live += m
        used.update(incoming)
    if group:
        yield tuple(group)


def prepare(spec, degree, *, tile=64, fields=48, window=16):
    """Return a private spec with a full-write forward, or None to fall back.

    The caller selects full or compact receiver specs and passes each degree
    workspace part separately. The original plan, bank and adjoint are shared.
    """
    if (type(tile) is not int or tile not in (32, 64, 128)
            or type(fields) is not int or fields not in (32, 48, 56, 64)
            or type(window) is not int or window not in (8, 16)):
        raise ValueError("Expected tile 32/64/128, fields 32/48/56/64 and window 8/16")
    options = getattr(spec.get("polynomial_extension"), "_ictc_polynomial_options", {})
    p, projection, table = spec.get("plan"), spec.get("projection"), spec.get("radial_table")
    compact = _compact_mode(spec, options)
    if (degree not in (3, 5, 7) or options.get("degree") != degree or not p or not projection
            or compact is None or spec.get("forward_extension") is not None
            or any(options.get(k) for k in ("native_launch", "directed"))
            or not isinstance(table, torch.Tensor) or not table.is_cuda or table.requires_grad
            or not table.is_contiguous() or table.dtype != torch.float32 or table.ndim != 3
            or not table.size(0) or table.shape[1:] != (degree+1, p["p"]*p["c"])
            or torch.version.hip or torch.is_autocast_enabled("cuda")):
        return None
    # Validate complete disjoint output coverage, input pitches, and actual
    # harmonic degree/parity before enabling the overwrite optimization.
    if _layout(p, projection) is None:
        return None
    ext = _extension(tuple(p["path_specs"]), p["c"], p["xdim"], p["odim"],
                     tuple(p["ooffset"].items()), tuple(p["counts"].items()),
                     projection["static_rows"], projection["bdim"], degree, tile, fields, window)
    if compact:
        ext = _compact_view(ext, "polynomial_forward")
    return dict(spec, forward_extension=ext)


def _emit(group, columns, c, offsets, counts):
    # Preserve both original sums, over h within one projected column and
    # over i within one output. Share only identical complete expressions.
    unique, features, harmonics = {}, set(), set()
    initial, consume, store = [], [], []
    for gate, ni, xb, bb, stride, ob, m in group:
        ell = (m-1)//2
        start, pitch = offsets[ell], counts[ell]*c
        slot = (ob-start)//m
        sign = "sign*" if ((ni-1)//2+ell)%2 else ""
        consume.append(f"const float g{gate}={sign}gate_value(G+row+{gate*c}LL+channel,r);")
        for k in range(m):
            name = f"a{gate}_{k}"
            initial.append(f"float {name}=0.f;")
            terms = []
            for i in range(ni):
                column = columns[bb+i*stride+k]
                if not column:
                    continue
                x = xb+i*c
                features.add(x)
                harmonics.update(h for h, _ in column)
                fresh = column not in unique
                index = unique.setdefault(column, len(unique))
                pack, component = divmod(index, 4)
                if fresh and not component:
                    consume.append(f"const float4 b{pack}=projected[{pack}][j];")
                terms.append(f"x{x}*b{pack}.{'xyzw'[component]}")
            if terms:
                consume.append(f"{name}=fmaf({_sum(terms)},g{gate},{name});")
            address = f"{start}LL*N+dst*{m*pitch}LL+{slot+k*pitch}LL+channel"
            store.append(f"O[{address}]={name};")
    gather = [f"const float h{h}=H[e*HD+{h}];" for h in sorted(harmonics)]
    values = [_sum(f"{_literal(a)}*h{h}" for h, a in column) for column in unique]
    values.extend(["0.f"]*(-len(values)%4))
    for q in range(0, len(values), 4):
        gather.append(f"projected[{q//4}][tid]=make_float4({','.join(values[q:q+4])});")
    xloads = [f"const float x{x}=X[src*XD+{x}LL+channel];" for x in sorted(features)]
    body = _substitute(_TRAVERSE, "@INITIAL@", "\n".join(initial))
    body = _substitute(body, "@GATHER@", "\n".join(gather))
    body = _substitute(body, "@CONSUME@", "\n".join(xloads + consume))
    body = _substitute(body, "@STORE@", "\n".join(store))
    return body, (len(initial), len(unique))


def _source(specs, c, xdim, odim, offsets, counts, rows, bdim, degree, tile, fields, window):
    columns = tuple(map(tuple, _columns(rows, bdim)))
    blocks, groups = [], []
    for i, group in enumerate(_groups(specs, fields, columns, window)):
        body, resource = _emit(group, columns, c, dict(offsets), dict(counts))
        groups.append(resource)
        blocks.append(f"if (blockIdx.z=={i}) {{\n{body}\n}}")
    packs, shared_bytes = _storage(max(cols for _, cols in groups), window)
    if shared_bytes > _MAX_SHARED_BYTES or len(groups) > 65535:
        raise ValueError("Shared forward exceeds the block or grid budget")
    constants = f"""
constexpr int64_t XD={xdim}LL, OD={odim}LL, C={c}LL, HD={len(rows)}LL;
constexpr int64_t PATHS={len(specs)}LL, WIDTH=PATHS*C;
constexpr int DEG={degree}, TILE={tile}, PACKS={packs}, WINDOW={window}, GROUPS={len(groups)};
constexpr int64_t TILES=(C+TILE-1)/TILE;
"""
    kernel = _substitute(_KERNEL, "@BLOCKS@", "\n".join(blocks))
    return _HEADER + constants + kernel + _BINDING, tuple(groups), shared_bytes


_HEADER = """
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <vector>
"""


_KERNEL = """
__device__ __forceinline__ float gate_value(const float* p, float x) {
    float a=p[DEG*WIDTH];
    #pragma unroll
    for (int k=DEG-1; k>=0; --k) a=fmaf(a,x,p[k*WIDTH]);
    return a;
}

__device__ __forceinline__ void barrier() {
    if constexpr (TILE==32) __syncwarp();
    else __syncthreads();
}

__global__ void shared_forward(
        const float* __restrict__ X, const float* __restrict__ H, const float* __restrict__ G,
        const float* __restrict__ R, const int32_t* __restrict__ J,
        const int64_t* __restrict__ S, const int64_t* __restrict__ T,
        const int64_t* __restrict__ ptr, const int64_t* __restrict__ arcs,
        float* __restrict__ O, int64_t N) {
    const int64_t dst=blockIdx.x, first=ptr[dst], end=ptr[dst+1];
    const int tid=threadIdx.x;
    __shared__ int64_t senders[WINDOW];
    __shared__ int32_t banks[WINDOW];
    __shared__ float radii[WINDOW];
    __shared__ float4 projected[PACKS][WINDOW];
    for (int64_t tile=blockIdx.y; tile<TILES; tile+=gridDim.y) {
        const int64_t channel=tile*TILE+tid;
        const bool valid=channel<C;
        @BLOCKS@
    }
}
"""


_TRAVERSE = """
    @INITIAL@
    for (int64_t begin=first; begin<end; begin+=WINDOW) {
        const int count=end-begin<WINDOW ? int(end-begin) : WINDOW;
        // Even invalid channel lanes can produce incidence data.
        if (tid<count) {
            const int64_t arc=arcs[begin+tid], e=arc>>1;
            const int32_t bank=J[e];
            banks[tid]=bank;
            if (bank>=0) {
                const int64_t source=(arc&1) ? T[e] : S[e];
                senders[tid]=2*source+(arc&1);
                radii[tid]=R[e];
                @GATHER@
            }
        }
        barrier();
        if (valid) {
            #pragma unroll 1
            for (int j=0; j<count; ++j) {
                const int32_t bank=banks[j];
                if (bank<0) continue;
                const int64_t row=int64_t(bank)*(DEG+1)*WIDTH, src=senders[j]>>1;
                const float sign=(senders[j]&1) ? -1.f : 1.f, r=radii[j];
                @CONSUME@
            }
        }
        barrier();
    }
    if (valid) {
        @STORE@
    }
"""


_BINDING = """
void polynomial_forward_compact(torch::Tensor x,torch::Tensor h,torch::Tensor w,torch::Tensor table,
                        torch::Tensor r,torch::Tensor j,torch::Tensor s,torch::Tensor t,
                        torch::Tensor mask,torch::Tensor ptr,torch::Tensor arcs,torch::Tensor hint,
                        torch::Tensor out,int64_t offset,bool unit) {
    TORCH_CHECK(x.is_cuda() && x.dim()==2 && x.size(1)==XD,"Shared forward features");
    const c10::cuda::CUDAGuard guard(x.device());
    for (const auto& a:{x,h,w,table,r,mask,out})
        TORCH_CHECK(a.device()==x.device() && a.scalar_type()==at::kFloat && a.is_contiguous(),
                    "Shared forward FP32 operand");
    for (const auto& a:{s,t,ptr,arcs,hint})
        TORCH_CHECK(a.device()==x.device() && a.scalar_type()==at::kLong && a.is_contiguous(),
                    "Shared forward topology");
    TORCH_CHECK(j.device()==x.device() && j.scalar_type()==at::kInt && j.is_contiguous(),
                "Shared forward interval indices");
    TORCH_CHECK(unit && offset==0 && mask.numel()==0 && hint.numel()==0,
                "Shared forward requires an unmasked unit-weight complete graph");
    TORCH_CHECK(out.dim()==2 && out.size(1)==OD && out.size(0)<=x.size(0),"Invalid receiver prefix");
    const int64_t inputs=x.size(0), n=out.size(0), e=s.numel();
    TORCH_CHECK(inputs<(1LL<<31) && (inputs || !e) && ptr.dim()==1 && ptr.numel()==inputs+1
                && arcs.dim()==1 && arcs.numel()%2==0 && arcs.numel()/2==e
                && t.numel()==e && j.numel()==e && r.numel()==e,
                "Shared forward requires a complete incidence graph");
    TORCH_CHECK(h.dim()==2
                && h.size(0)==e && h.size(1)==HD && w.dim()==2 && w.size(0)==PATHS
                && w.size(1)==C && table.dim()==3 && table.size(0)>0
                && table.size(1)==DEG+1 && table.size(2)==WIDTH,
                "Shared forward output and radial table");
    if (!n) return;
    const dim3 grid(n,TILES<65535 ? TILES : 65535,GROUPS);
    shared_forward<<<grid,TILE,0,at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),h.data_ptr<float>(),table.data_ptr<float>(),r.data_ptr<float>(),
        j.data_ptr<int32_t>(),s.data_ptr<int64_t>(),t.data_ptr<int64_t>(),
        ptr.data_ptr<int64_t>(),arcs.data_ptr<int64_t>(),out.data_ptr<float>(),n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void polynomial_forward(torch::Tensor x,torch::Tensor h,torch::Tensor w,torch::Tensor table,
                        torch::Tensor r,torch::Tensor j,torch::Tensor s,torch::Tensor t,
                        torch::Tensor mask,torch::Tensor ptr,torch::Tensor arcs,torch::Tensor hint,
                        torch::Tensor out,int64_t offset,bool unit) {
    TORCH_CHECK(x.dim()==2 && out.dim()==2 && out.size(0)==x.size(0),"Expected full receiver rows");
    polynomial_forward_compact(x,h,w,table,r,j,s,t,mask,ptr,arcs,hint,out,offset,unit);
}

// Diagnostics only, on the caller's current device. No frame allocations.
std::vector<int64_t> shared_attributes() {
    cudaFuncAttributes a{};
    C10_CUDA_CHECK(cudaFuncGetAttributes(&a, shared_forward));
    int blocks=0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, shared_forward, TILE, 0));
    return {a.numRegs, int64_t(a.sharedSizeBytes), int64_t(a.localSizeBytes),
            a.maxThreadsPerBlock, blocks};
}
"""


@lru_cache(maxsize=None)
def _extension(specs, c, xdim, odim, offsets, counts, rows, bdim, degree, tile, fields, window):
    from torch.utils.cpp_extension import load_inline

    cuda, groups, shared_bytes = _source(specs, c, xdim, odim, offsets, counts, rows, bdim,
                                         degree, tile, fields, window)
    # Distinguish equal shapes with different sparse CG columns when workers
    # share a build directory and wait for another extension to finish.
    layout_key = blake2s(cuda.encode(), digest_size=12).hexdigest()
    name = (f"ictc_shared_forward_c{c}_x{xdim}_o{odim}_p{len(specs)}_h{len(rows)}"
            f"_d{degree}_t{tile}_f{fields}_w{window}_{layout_key}")
    methods = ["polynomial_forward", "polynomial_forward_compact"]
    args = ",".join(["torch::Tensor"]*13) + ",int64_t,bool"
    decl = ("#include <torch/extension.h>\n#include <vector>\n"
            + "".join(f"void {method}({args});\n" for method in methods)
            + "std::vector<int64_t> shared_attributes();\n")
    ext = load_inline(name=name, cpp_sources=decl, cuda_sources=cuda,
                      functions=[*methods, "shared_attributes"],
                      extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "--ptxas-options=-v"])
    ext._ictc_receiver_compact = False
    ext._ictc_shared_groups = groups
    ext._ictc_shared_bytes = shared_bytes
    ext._ictc_shared_tile = tile
    ext._ictc_shared_window = window
    ext._ictc_shared_fields = fields
    return ext
