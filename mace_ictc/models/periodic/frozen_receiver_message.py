# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Generated receiver precontraction for frozen periodic message adjoints.

The radial table and forward extension remain those of the incoming spec.
Each (receiver, channel tile, path group) block precontracts its degree-major
cotangent with the actual angular columns. The additive three-output ABI also
works for consecutive interactions and for subsets of output degrees. A
compact receiver prefix still uses all source rows and the original CSR.
"""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2s
from math import isqrt
from types import ModuleType

import torch

from ..generated_cartesian_message import _literal, _sum
from .adjoint import _columns
from .csr import _substitute
from .polynomial import _polynomial_helpers


@dataclass(frozen=True)
class _Path:
    gate: int
    start: int
    pitch: int
    slot: int
    m: int
    odd: bool
    # Per active input: X column, then (harmonic, ((output k, coefficient), ...)).
    inputs: tuple

    @property
    def size(self):
        return sum(len(row) for _, row in self.inputs)


def _compact_mode(spec, options):
    """A prefix must be declared by both the plan and its polynomial binding."""
    compact = spec.get("receiver_compact", False)
    if type(compact) is not bool or compact is not options.get("receiver_compact", False):
        return None
    return compact


@lru_cache(maxsize=None)
def _compact_view(module, method):
    """Expose the prefix binding without rebinding the full-graph method."""
    view = ModuleType(module.__name__ + "_compact")
    for key, value in vars(module).items():
        if key.startswith("_ictc_") or key == "shared_attributes":
            setattr(view, key, value)
    setattr(view, method, getattr(module, method + "_compact"))
    view._ictc_receiver_compact = True
    return view


def _layout(p, projection):
    """Check the plane strides for any receiver count before individual slots."""
    specs, counts, offsets = p.get("path_specs"), p.get("counts"), p.get("ooffset")
    c, width = p.get("c"), p.get("odim")
    if (not specs or not isinstance(counts, dict) or not isinstance(offsets, dict)
            or type(c) is not int or c <= 0 or type(width) is not int or width <= 0
            or any(len(row) != 7 or row[-1] not in (1, 3, 5, 7) for row in specs)):
        return None
    actual = Counter((row[-1]-1)//2 for row in specs)
    if (any(ell not in counts or ell not in offsets for ell in actual)
            or any(type(n) is not int or n != actual[ell] for ell, n in counts.items())
            or any(type(start) is not int or not 0 <= start <= width or start % c
                   for start in offsets.values())):
        return None
    # A one-receiver slot check alone misses an overstated pitch. The
    # receiver stride of one plane could alias the next plane for N > 1.
    cursor = 0
    for ell in sorted(actual, key=offsets.__getitem__):
        if offsets[ell] != cursor:
            return None
        cursor += (2*ell+1)*actual[ell]*c
    if cursor != width:
        return None
    hd, bd, rows = projection["hdim"], projection["bdim"], projection["static_rows"]
    if (p["xdim"] < c or p["bdim"] != bd
            or len(rows) != hd or hd not in (1, 4, 9, 16)
            or tuple(projection.get("keys", ())) != tuple(range(isqrt(hd)))
            or not p.get("inference_degree_layout") or p.get("generated_layout", "packed") != "packed"
            or sorted(s[0] for s in specs) != list(range(p["p"]))
            or any(not 0 <= col < bd for row in rows for col, _ in row)):
        return None
    columns = _columns(rows, bd)
    paths, occupied = [], set()
    for gate, ni, xb, bb, stride, ob, m in specs:
        ell = (m-1)//2
        if (ni not in (1, 3, 5, 7) or m not in (1, 3, 5, 7)
                or xb < 0 or xb % c or xb + ni*c > p["xdim"]
                or bb < 0 or stride < m or bb + (ni-1)*stride + m > bd
                or ell not in p["ooffset"] or ell not in p["counts"]):
            return None
        start, pitch = p["ooffset"][ell], p["counts"][ell]*c
        slot, rem = divmod(ob-start, m)
        if (rem or slot % c or not 0 <= slot < pitch or start < 0 or start % c
                or start + m*pitch > p["odim"]):
            return None
        occupied.update(start + k*pitch + slot for k in range(m))
        inputs = []
        for i in range(ni):
            terms = {}
            for k in range(m):
                for h, a in columns[bb + i*stride + k]:
                    terms.setdefault(h, []).append((k, a))
            if terms:
                inputs.append((xb + i*c, tuple((h, tuple(factors)) for h, factors in terms.items())))
        if inputs:
            # The original paired forward uses the natural O(3) parity.
            # Require one actual edge degree and verify its sign agrees.
            degrees = {isqrt(h) for _, row in inputs for h, _ in row}
            if len(degrees) != 1:
                return None
            edge, = degrees
            incoming = (ni-1)//2
            if (edge + incoming + ell)%2 or not abs(incoming-ell) <= edge <= incoming+ell:
                return None
            paths.append(_Path(gate, start, pitch, slot, m, bool(edge%2), tuple(inputs)))
    if len(occupied)*c != p["odim"] or sum(row[-1] for row in specs)*c != p["odim"]:
        return None
    return tuple(paths)


def _features(group):
    return frozenset(x for path in group for x, _ in path.inputs)


def _live(group):
    return sum(path.size for path in group)


def _fits(group):
    return (len(group) <= 10 and len(_features(group)) <= 10
            and sum(path.m for path in group) <= 48 and _live(group) <= 96)


def _sequential(paths):
    """Original greedy split. A validated path has at most 7 x 7 terms."""
    group = ()
    for path in paths:
        if group and not _fits(group + (path,)):
            yield group
            group = ()
        group += (path,)
    if group:
        yield group


def _pack_inputs(paths, reverse):
    # Workspace parts order gates by output degree. Collect whole input
    # clusters before packing so X and the DX atomic are shared across them.
    clusters = {}
    for path in paths:
        clusters.setdefault(_features((path,)), []).append(path)
    chunks = [chunk for cluster in clusters.values()
              for chunk in _sequential(reversed(cluster) if reverse else cluster)]
    groups = []
    for chunk in sorted(chunks, key=_live, reverse=True):
        features = _features(chunk)
        choices = [(len(features - _features(group)), -_live(group), i)
                   for i, group in enumerate(groups) if _fits(group + chunk)]
        if choices:
            groups[min(choices)[2]] += chunk
        else:
            groups.append(chunk)
    # Restore the original arithmetic order within each block, including
    # clusters split from their end. No gate or radial plane is renumbered.
    order = {path.gate: i for i, path in enumerate(paths)}
    return tuple(tuple(sorted(group, key=lambda path: order[path.gate])) for group in groups)


def _groups(paths, grouping="original"):
    original = tuple(_sequential(paths))
    if grouping == "original" or len(original) < 2:
        return original
    # Never increase the number of traversals or input loads. When neither
    # falls, keep the exact original groups and reuse their compiled module.
    def traffic(groups):
        return sum(len(_features(group)) for group in groups), len(groups)

    old_reads, old_blocks = traffic(original)
    best, score = original, (old_reads, old_blocks, 0)
    for reverse in (False, True):
        candidate = _pack_inputs(paths, reverse)
        reads, blocks = traffic(candidate)
        cost = reads, blocks, max(map(_live, candidate))
        if reads <= old_reads and blocks <= old_blocks and cost < score:
            best, score = candidate, cost
    return best


def _tile(c):
    # With an odd number of channel warps, avoid an entirely idle last warp.
    return 32 if ((c + 31)//32)%2 else 64


def prepare(spec, degree, *, grouping="original"):
    """Return a private full or prefix spec, or None for the ordinary fallback.

    The caller controls graph ownership, recording, and capacity policy.
    A DegreeWorkspace supplies the individual part specs, with their own
    local path numbering and the original sparse projector columns.
    """
    if grouping not in ("original", "input"):
        raise ValueError("Expected receiver grouping 'original' or 'input'")
    options = getattr(spec.get("polynomial_extension"), "_ictc_polynomial_options", {})
    p, projection, table = spec.get("plan"), spec.get("projection"), spec.get("radial_table")
    compact = _compact_mode(spec, options)
    if (degree not in (3, 5, 7) or options.get("degree") != degree or not p or not projection
            or compact is None or spec.get("receiver_extension") is not None
            or any(options.get(k) for k in ("native_launch", "directed"))
            or not isinstance(table, torch.Tensor) or not table.is_cuda or table.requires_grad
            or not table.is_contiguous() or table.dtype != torch.float32 or table.ndim != 3
            or not table.size(0) or table.shape[1:] != (degree+1, p["p"]*p["c"])
            or torch.version.hip or torch.is_autocast_enabled("cuda")):
        return None
    paths = _layout(p, projection)
    if not paths:
        return None
    ext = _extension(_groups(paths, grouping), p["c"], p["xdim"], p["odim"], p["p"],
                     projection["hdim"], degree)
    if compact:
        ext = _compact_view(ext, "receiver_adjoint")
    return dict(spec, receiver_extension=ext)


def _emit(group, c, degree):
    """Generate exact sparse P values, staging at most 48 FP32 words per lane."""
    from ...interfaces.omat_joint_message import _reduce_angular

    size = sum(path.size for path in group)
    stash = min(48, max(0, (size-24)//4*4))
    features = sorted({x for path in group for x, _ in path.inputs})
    gather, compute, staged = [], [], []
    used_angles, used_packs = set(), set()
    active = 0
    for x in features:
        compute.append(f"const float x{x}=valid ? X[src*XD+{x}+channel] : 0.f; float dx{x}=0.f;")
    # Bound the number of simultaneous coefficient loads for long polynomials.
    window = 4 if degree == 3 else 2
    for pos, path in enumerate(group):
        p = path.gate
        for k in range(path.m):
            address = f"{path.start}LL*N+dst*{path.m*path.pitch}LL+{path.slot+k*path.pitch}LL+channel"
            gather.append(f"const float v{p}_{k}=valid ? V[{address}] : 0.f;")
        if pos % window == 0:
            for ahead in group[pos:pos+window]:
                q = ahead.gate
                compute.append(f"const float2 gate{q}=valid ? gate_and_slope(G+row+{q*c}LL+channel,r)"
                               " : make_float2(0.f,0.f);")
        parity = "sign*" if path.odd else ""
        compute.append(f"const float g{p}={parity}gate{p}.x; float dg{p}=0.f;")
        for x, inputs in path.inputs:
            dot, terms = [], []
            for h, factors in inputs:
                active |= 1 << h
                expr = _sum(f"{_literal(a)}*v{p}_{k}" for k, a in factors)
                if len(staged) < stash:
                    pack, field = divmod(len(staged), 4)
                    staged.append(expr)
                    if pack not in used_packs:
                        compute.append(f"const float4 ps{pack}=shared_pack(&P[{pack}][tid]);")
                        used_packs.add(pack)
                    name = f"ps{pack}.{'xyzw'[field]}"
                else:
                    name = f"p{p}_{x}_{h}"
                    gather.append(f"const float {name}={expr};")
                pack, field = divmod(h, 4)
                if pack not in used_angles:
                    compute.append(f"const float4 a{pack}=shared_pack(&angles[k][{pack}]);")
                    used_angles.add(pack)
                dot.append(f"{name}*a{pack}.{'xyzw'[field]}")
                terms.append(f"dh{h}=fmaf(gx,{name},dh{h});")
            compute.extend(["{", f"const float z={_sum(dot)};", f"dx{x}=fmaf(g{p},z,dx{x});",
                            f"dg{p}=fmaf(x{x},z,dg{p});", f"const float gx=g{p}*x{x};", *terms, "}"])
        compute.append(f"dr=fmaf(dg{p},{parity}gate{p}.y,dr);")
    for j in range(0, stash, 4):
        gather.append(f"P[{j//4}][tid]=make_float4({','.join(staged[j:j+4])});")
    compute.extend(f"if(valid) atomicAdd(DX+src*XD+{x}+channel,dx{x});" for x in features)
    # Use a zero-padded 16-component butterfly. Only actual active harmonics
    # scatter. The inactive channel lanes participate with zero inputs.
    reduction = _substitute(_reduce_angular(1),
        "if (!(lane&1)) atomicAdd(DH+e*16+lane/2,dh0);",
        f"if (!(lane&1) && (({active}u>>(lane/2))&1u)) atomicAdd(DH+e*HD+lane/2,dh0);")
    compute.append(reduction)
    return "\n".join(gather), "\n".join(compute), (len(group), size, stash)


def _source(paths, c, xdim, odim, count, hd, degree, *, grouping="original"):
    return _grouped_source(_groups(paths, grouping), c, xdim, odim, count, hd, degree)


def _grouped_source(path_groups, c, xdim, odim, count, hd, degree):
    tile = _tile(c)
    groups = [_emit(group, c, degree) for group in path_groups]
    resources = tuple(info for _, _, info in groups)
    packs = max(info[2] for info in resources)//4
    constants = f"""
constexpr int64_t XD={xdim}LL, OD={odim}LL, C={c}LL, HD={hd}LL, WIDTH={c*count}LL;
constexpr int DEG={degree}, TILE={tile}, PACKS=(HD+3)/4, GROUPS={len(groups)};
constexpr int64_t TILES=(C+TILE-1)/TILE;
"""
    storage = f"__shared__ float4 P[{packs}][TILE];" if packs else ""
    zeros = "\n".join(f"float dh{h}=0.f;" for h in range(16))
    # One branch per CTA. All channel lanes, including the padded tail,
    # encounter the same barriers and warp collectives.
    blocks = []
    for index, (gather, compute, _) in enumerate(groups):
        loop = _substitute(_WINDOW, "@COMPUTE@", zeros+"\n"+compute)
        blocks.append(f"if (blockIdx.z=={index}) {{\n{gather}\n{loop}\n}}")
    kernel = _substitute(_KERNEL, "@STORAGE@", storage)
    kernel = _substitute(kernel, "@GROUPS@", "\n".join(blocks))
    cuda = _HEADER + constants + _polynomial_helpers(degree, count*c) + kernel + _BINDING
    return cuda, resources


_HEADER = """
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float4 shared_pack(const float4* p) {
    const unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(p));
    float4 v;
    asm volatile ("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                  : "=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w) : "r"(addr) : "memory");
    return v;
}
"""


_KERNEL = """
__global__ void frozen_receiver_adjoint_kernel(
        const float* __restrict__ X, const float* __restrict__ H, const float* __restrict__ G,
        const float* __restrict__ R, const int32_t* __restrict__ J,
        const int64_t* __restrict__ S, const int64_t* __restrict__ T,
        const int64_t* __restrict__ ptr, const int64_t* __restrict__ arcs,
        const float* __restrict__ V, float* __restrict__ DX, float* __restrict__ DH,
        float* __restrict__ DR, int64_t N) {
    const int64_t dst=blockIdx.x, first=ptr[dst], end=ptr[dst+1];
    const int tid=threadIdx.x, lane=tid&31;
    __shared__ int64_t edges[32], senders[32];
    __shared__ int32_t banks[32];
    __shared__ float radii[32];
    __shared__ float4 angles[32][PACKS];
    @STORAGE@
    for (int64_t tile=blockIdx.y; tile<TILES && first<end; tile+=gridDim.y) {
        const int64_t channel=tile*TILE+tid;
        const bool valid=channel<C;
        @GROUPS@
    }
}
"""


_WINDOW = """
    for (int64_t begin=first; begin<end; begin+=32) {
        const int count=end-begin<32 ? int(end-begin) : 32;
        if (tid<count) {
            const int64_t arc=arcs[begin+tid], e=arc>>1;
            const int32_t bank=J[e];
            edges[tid]=bank<0 ? -1 : arc;
            if (bank>=0) {
                senders[tid]=(arc&1) ? T[e] : S[e];
                banks[tid]=bank;
                radii[tid]=R[e];
            }
        }
        __syncthreads();
        for (int q=tid; q<count*PACKS; q+=TILE) {
            const int slot=q/PACKS, pack=q%PACKS, component=4*pack;
            const int64_t arc=edges[slot];
            if (arc>=0) {
                const float* a=H+(arc>>1)*HD+component;
                // Odd harmonic strides (e.g. nine) need both an alignment
                // check and a masked final pack on the very last edge.
                if (component+3<HD && !(reinterpret_cast<uintptr_t>(a)&15))
                    angles[slot][pack]=__ldg(reinterpret_cast<const float4*>(a));
                else
                    angles[slot][pack]=make_float4(a[0],component+1<HD ? a[1] : 0.f,
                        component+2<HD ? a[2] : 0.f,component+3<HD ? a[3] : 0.f);
            }
        }
        __syncthreads();
        #pragma unroll 1
        for (int k=0; k<count; ++k) {
            const int64_t arc=edges[k];
            if (arc<0) continue;
            const int64_t e=arc>>1, src=senders[k], row=int64_t(banks[k])*(DEG+1)*WIDTH;
            const float sign=(arc&1) ? -1.f : 1.f;
            const float r=radii[k];
            float dr=0.f;
            @COMPUTE@
        }
        __syncthreads();
    }
"""


_BINDING = """
void receiver_adjoint_compact(torch::Tensor x,torch::Tensor h,torch::Tensor table,torch::Tensor r,
                      torch::Tensor j,torch::Tensor s,torch::Tensor t,torch::Tensor ptr,
                      torch::Tensor arcs,torch::Tensor v,torch::Tensor dx,torch::Tensor dh,torch::Tensor dr) {
    TORCH_CHECK(x.is_cuda() && x.dim()==2 && x.size(1)==XD,"Receiver features");
    const c10::cuda::CUDAGuard guard(x.device());
    for (const auto& a:{x,h,table,r,v,dx,dh,dr})
        TORCH_CHECK(a.device()==x.device() && a.scalar_type()==at::kFloat && a.is_contiguous(),
                    "Frozen receiver FP32 operand");
    for (const auto& a:{s,t,ptr,arcs})
        TORCH_CHECK(a.device()==x.device() && a.scalar_type()==at::kLong && a.is_contiguous(),
                    "Frozen receiver topology");
    TORCH_CHECK(v.dim()==2 && v.size(1)==OD && v.size(0)<=x.size(0),"Invalid receiver prefix");
    const int64_t inputs=x.size(0), n=v.size(0), e=s.numel();
    TORCH_CHECK(j.device()==x.device() && j.scalar_type()==at::kInt && j.is_contiguous(),
                "Frozen receiver interval indices");
    TORCH_CHECK(inputs<(1LL<<31) && (inputs || !e) && ptr.dim()==1 && ptr.numel()==inputs+1
                && arcs.dim()==1 && arcs.numel()%2==0 && arcs.numel()/2==e
                && t.numel()==e && j.numel()==e && r.numel()==e && dr.numel()==e,
                "Expected a complete incidence graph");
    TORCH_CHECK(h.dim()==2 && h.size(0)==e
                && h.size(1)==HD && dx.sizes()==x.sizes() && dh.sizes()==h.sizes()
                && table.dim()==3 && table.size(0)>0 && table.size(1)==DEG+1 && table.size(2)==WIDTH,
                "Frozen receiver cotangents and radial table");
    if (!n || !e) return;
    const dim3 grid(n,TILES<65535 ? TILES : 65535,GROUPS);
    auto stream=at::cuda::getCurrentCUDAStream();
    frozen_receiver_adjoint_kernel<<<grid,TILE,0,stream>>>(
        x.data_ptr<float>(),h.data_ptr<float>(),table.data_ptr<float>(),r.data_ptr<float>(),
        j.data_ptr<int32_t>(),s.data_ptr<int64_t>(),t.data_ptr<int64_t>(),
        ptr.data_ptr<int64_t>(),arcs.data_ptr<int64_t>(),v.data_ptr<float>(),
        dx.data_ptr<float>(),dh.data_ptr<float>(),dr.data_ptr<float>(),n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void receiver_adjoint(torch::Tensor x,torch::Tensor h,torch::Tensor table,torch::Tensor r,
                      torch::Tensor j,torch::Tensor s,torch::Tensor t,torch::Tensor ptr,
                      torch::Tensor arcs,torch::Tensor v,torch::Tensor dx,torch::Tensor dh,torch::Tensor dr) {
    TORCH_CHECK(x.dim()==2 && v.dim()==2 && v.size(0)==x.size(0),"Expected full receiver rows");
    receiver_adjoint_compact(x,h,table,r,j,s,t,ptr,arcs,v,dx,dh,dr);
}
"""


@lru_cache(maxsize=None)
def _extension(path_groups, c, xdim, odim, count, hd, degree):
    from torch.utils.cpp_extension import load_inline

    cuda, groups = _grouped_source(path_groups, c, xdim, odim, count, hd, degree)
    # Concurrent workers can share shapes while using different sparse CG
    # columns. cpp_extension waiters must not import another worker's binary.
    layout_key = blake2s(cuda.encode(), digest_size=12).hexdigest()
    name = f"ictc_frozen_receiver_c{c}_x{xdim}_o{odim}_p{count}_h{hd}_d{degree}_{layout_key}"
    methods = ["receiver_adjoint", "receiver_adjoint_compact"]
    args = ",".join(["torch::Tensor"]*13)
    decl = "#include <torch/extension.h>\n" + "".join(f"void {method}({args});\n" for method in methods)
    module = load_inline(name=name, cpp_sources=decl, cuda_sources=cuda, functions=methods,
                         extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "--ptxas-options=-v"])
    module._ictc_receiver_compact = False
    module._ictc_receiver_groups = groups
    module._ictc_receiver_tile = _tile(c)
    module._ictc_receiver_inputs = tuple(len(_features(group)) for group in path_groups)
    module._ictc_receiver_gates = tuple(tuple(path.gate for path in group) for group in path_groups)
    return module
