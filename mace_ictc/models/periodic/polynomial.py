# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Receiver and bond adjoints with a polynomial radial gate in registers."""

from functools import lru_cache
import re

import torch
import triton
import triton.language as tl

from mace_ictc.models.generated_csr_forward import _source
from ..indexing import wide_offsets

from .adjoint import kernel_source as adjoint_source
from .csr import _substitute, paired_source
from .message_projection import project, transpose


@triton.jit
def value_and_slope(table, x, index, channels, WIDTH: tl.constexpr, DEG: tl.constexpr, NEED_SLOPE: tl.constexpr):
    base = table + index[:, None].to(tl.int64) * (DEG+1)*WIDTH + channels[None, :]
    valid = index[:, None] >= 0
    value = tl.load(base + DEG*WIDTH, valid, 0.)
    slope = tl.full(value.shape, 0., tl.float32)
    for k in tl.static_range(DEG-1, -1, -1):
        if NEED_SLOPE:
            slope = slope*x[:, None] + value
        value = value*x[:, None] + tl.load(base + k*WIDTH, valid, 0.)
    return value, slope


@triton.jit
def _values(T, X, IDX, DH, OUT, E, WIDTH: tl.constexpr, DEG: tl.constexpr,
            BACKWARD: tl.constexpr, B: tl.constexpr, WIDE: tl.constexpr=False):
    block = tl.program_id(0)
    if WIDE:
        block = block.to(tl.int64)
    edge = block * B + tl.arange(0, B)
    c = tl.arange(0, WIDTH)
    index = tl.load(IDX + edge, edge < E, -1)
    x = tl.load(X + edge, edge < E, 0.)
    value, slope = value_and_slope(T, x, index, c, WIDTH, DEG, BACKWARD)
    if BACKWARD:
        v = tl.load(DH + edge[:, None]*WIDTH + c[None, :], edge[:, None] < E, 0.)
        tl.store(OUT + edge, tl.sum(v*slope, axis=1), edge < E)
    else:
        tl.store(OUT + edge[:, None]*WIDTH + c[None, :], value, edge[:, None] < E)


def coordinates(distance, table):
    u = (distance - table.lower) * table.scale
    active = distance.detach() < table.cutoff
    u = torch.where(active, u, 0.)
    segment = u.detach().to(torch.int32).clamp_(0, table.intervals - 1)
    index = torch.where(active, segment, -1)
    return ((u - segment) * 2. - 1.).contiguous(), index.contiguous()


@triton.jit
def _inference_coordinates(R, X, INDEX, SHORT, E, LOWER: tl.constexpr, CUTOFF: tl.constexpr,
                           SCALE: tl.constexpr, INTERVALS: tl.constexpr, B: tl.constexpr):
    edge = tl.program_id(0) * B + tl.arange(0, B)
    valid = edge < E
    distance = tl.load(R + edge, valid, 0.)
    lower = tl.full((), LOWER, tl.float64)
    cutoff = tl.full((), CUTOFF, tl.float64)
    scale = tl.full((), SCALE, tl.float64)
    inside = (distance >= lower) & (distance < cutoff)
    outside_fit = valid & ~((distance >= lower) & (distance < float("inf")))
    if tl.sum(outside_fit.to(tl.int32), axis=0) != 0:
        tl.atomic_or(SHORT, 1, sem="relaxed")
    u = tl.where(inside, (distance - lower) * scale, 0.)
    segment = tl.minimum(u.to(tl.int32), INTERVALS - 1)
    tl.store(INDEX + edge, tl.where(inside, segment, -1), valid)
    tl.store(X + edge, (u - segment) * 2. - 1., valid)


@triton.jit
def _inference_radius_adjoint(DX, INDEX, DR, E, SCALE: tl.constexpr, B: tl.constexpr):
    edge = tl.program_id(0) * B + tl.arange(0, B)
    active = tl.load(INDEX + edge, edge < E, -1) >= 0
    gradient = tl.load(DX + edge, active, 0.).to(tl.float64)
    tl.store(DR + edge, (gradient * 2.) * tl.full((), SCALE, tl.float64), edge < E)


class _InferenceCoordinates(torch.autograd.Function):
    @staticmethod
    def forward(ctx, distance, table):
        coordinate = distance.new_empty(distance.shape, dtype=torch.float32)
        index = distance.new_empty(distance.shape, dtype=torch.int32)
        short = distance.new_zeros((), dtype=torch.int32)
        if distance.numel():
            _inference_coordinates[(triton.cdiv(distance.numel(), 256),)](
                distance, coordinate, index, short, distance.numel(), table.lower, table.cutoff,
                table.scale, table.intervals, 256, enable_fp_fusion=False)
        ctx.save_for_backward(index)
        ctx.mark_non_differentiable(index, short)
        ctx.scale = table.scale
        return coordinate, index, short

    @staticmethod
    def backward(ctx, gradient, _index_grad, _short_grad):
        if torch.is_grad_enabled():
            raise RuntimeError("Fused radial coordinates support first derivatives")
        index, = ctx.saved_tensors
        radius_grad = gradient.new_empty(gradient.shape, dtype=torch.float64)
        if index.numel():
            _inference_radius_adjoint[(triton.cdiv(index.numel(), 256),)](
                gradient.contiguous(), index, radius_grad, index.numel(), ctx.scale, 256)
        return radius_grad, None


def inference_coordinates(distance, table):
    """Compute FP64 interval coordinates and test the direct-evaluation fallback in one pass."""
    if not distance.numel():
        return (distance.float(), distance.new_empty(distance.shape, dtype=torch.int32)), False
    coordinate, index, short = _InferenceCoordinates.apply(distance, table)
    return (coordinate, index), bool(short.item())


def _polynomial_helpers(degree, width):
    return f"""
__device__ __forceinline__ float gate_value(const float* row,float x) {{
    float value=row[{degree * width}];
    #pragma unroll
    for(int k={degree-1};k>=0;--k) value=fmaf(value,x,row[k*{width}]);
    return value;
}}
__device__ __forceinline__ float2 gate_and_slope(const float* row,float x) {{
    float value=row[{degree * width}],slope=0.0f;
    #pragma unroll
    for(int k={degree-1};k>=0;--k) {{
        slope=fmaf(slope,x,value); value=fmaf(value,x,row[k*{width}]);
    }}
    return make_float2(value,slope);
}}
"""


def _adjacent(source, width):
    """Select three shared rows and three local rows for live MH-1 quintics."""
    def replace_index(match):
        name = match.group(1)
        return (f"const int64_t row=static_cast<int64_t>({name}>>1)*{3*width};"
                f"const int gap=({name}&1)*{3*width};")
    source, count = re.subn(rf"const int64_t row=(?:int64_t|static_cast<int64_t>)\((\w+)\)\*{6*width};",
                            replace_index, source)
    if not count or count != source.count("=J[e];"):
        raise RuntimeError("Unexpected adjacent quintic row layout")
    for name in ("gate_and_slope", "gate_value"):
        source = source.replace(name+"(", name+"(gap,")
        source = _substitute(source, name+"(gap,const float* row", name+"(int gap,const float* row")
    source = _substitute(source, f"row[{5*width}]", f"row[gap+{5*width}]", 2)
    source = _substitute(source, f"row[k*{width}]", f"row[(k<3?0:gap)+k*{width}]", 2)
    if "accumulate_coefficients" in source:
        source = source.replace("accumulate_coefficients(", "accumulate_coefficients(gap,")
        source = _substitute(source, "accumulate_coefficients(gap,\n    float* output",
                             "accumulate_coefficients(int gap,\n    float* output")
        source = _substitute(source, f"output+base+k*{width}", f"output+base+(k<3?0:gap)+k*{width}")
    return source


def _channel_major(source, tasks):
    """Keep one channel slab hot while processing adjacent receiver rows.

    Each row still traverses its original CSR interval in the same order.
    Only the warp-to-task permutation changes. Mask the rounded-up grid before
    taking a remainder so padded warps cannot wrap onto a valid receiver.
    """
    return _substitute(
        source, "const int64_t task=(static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x)/32;",
        f"""const int64_t work=(static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x)/32;
if (work>=N*{tasks}) return;
const int64_t task=work%N*{tasks}+work/N;""")


def _sources(specs, xdim, odim, channels, paths, offsets, counts, rows, hdim, bdim, limit, warps, tile, degree,
               interleave_bonds, native_launch=False, accumulate_angular=False, pack_channel_tail=False,
               directed=False, receiver_compact=False, channel_major=False, fused_receiver=False):
    width = paths * channels
    p = dict(path_specs=specs, xdim=xdim, odim=odim, c=channels, p=paths, bdim=bdim,
             fused_receiver=fused_receiver,
             ooffset=dict(offsets), counts=dict(counts), inference_degree_layout=True,
             csr_accumulator_limit=limit, csr_neighbor_warps=warps, csr_slice_search=True)
    projection = dict(static_rows=rows, hdim=hdim, bdim=bdim)
    source = _source(p, projection)
    if not directed:
        source = paired_source(source, specs, paths)
    source = _substitute(source, "template<bool Unit>\n__global__ void csr_kernel",
                         _polynomial_helpers(degree, width) + "\ntemplate<bool Unit>\n__global__ void csr_kernel")
    source = _substitute(source, "const float* G,const int64_t* S", "const float* G,const float* R,const int32_t* J,const int64_t* S")
    source, projected = re.subn(rf"G\[e\*{width}\+(\d+)\+channel\]", r"gate_value(G+row+\1+channel,r)", source)
    if projected != paths:
        raise RuntimeError("Unexpected receiver radial gate template")
    visits = source.count("const float mask=masked?MASK[e]:1.0f;")
    if channel_major:
        if warps != 1 or channels != 128 or directed or native_launch or receiver_compact:
            raise ValueError("Channel-major schedule requires an untiled, paired 128-channel training graph")
        source = _channel_major(source, visits*(channels//32))
    source = _substitute(source, "const float mask=masked?MASK[e]:1.0f;",
        f"const int32_t bank=J[e];if(bank<0)continue;const int64_t row=int64_t(bank)*{(degree+1)*width};const float r=R[e];const float mask=1.0f;", visits)
    source = _substitute(source, "void csr_forward(torch::Tensor x,torch::Tensor sh,torch::Tensor w,torch::Tensor g,",
                         "void polynomial_forward(torch::Tensor x,torch::Tensor sh,torch::Tensor w,torch::Tensor g,torch::Tensor r,torch::Tensor j,")
    source = _substitute(source, "for(const auto& t:{x,sh,w,g,mask,out})", "for(const auto& t:{x,sh,w,g,r,mask,out})")
    source = _substitute(source, "&&g.dim()==3&&g.size(0)==s.numel()", "&&r.numel()==s.numel()&&j.numel()==s.numel()&&j.scalar_type()==at::kInt&&j.is_contiguous()&&j.device()==x.device()&&g.dim()==3")
    source = _substitute(source, f"&&g.size(1)=={paths}&&g.size(2)=={channels}", f"&&g.size(1)=={degree+1}&&g.size(2)=={width}")
    source = _substitute(source, "g.data_ptr<float>(),s.data_ptr<int64_t>()", "g.data_ptr<float>(),r.data_ptr<float>(),j.data_ptr<int32_t>(),s.data_ptr<int64_t>()")
    if receiver_compact:
        # X retains all feature/ghost rows. The existing N argument controls
        # only receiver traversal and the degree-plane output stride.
        source = _substitute(source, "out.size(0)==x.size(0)", "out.size(0)<=x.size(0)")
        source = _substitute(source, "if(!s.numel()||!x.size(0))return;",
                             "if(!s.numel()||!out.size(0))return;")
        source, changed = re.subn(r"const int64_t blocks=([^;]+);",
            lambda match: "const int64_t blocks="+match.group(1).replace("x.size(0)", "out.size(0)")+";", source)
        if changed != 1:
            raise RuntimeError("Unexpected compact receiver launch grid")
        source = _substitute(source, "out.data_ptr<float>(),x.size(0),s.numel()",
                             "out.data_ptr<float>(),out.size(0),s.numel()")

    backward = adjoint_source(specs, xdim, odim, channels, paths, offsets, counts, rows, hdim, bdim, tile,
                              interleave_bonds=interleave_bonds, accumulate_angular=accumulate_angular,
                              pack_channel_tail=pack_channel_tail, directed=directed)
    # Keep the original angular and feature adjoints. Each channel also
    # contracts its gate cotangent with the analytic polynomial derivative.
    backward = _substitute(backward, "void paired(", "void polynomial_adjoint_kernel(")
    backward = _substitute(backward, "const float* G, const int64_t* S,", "const float* G, const float* R, const int32_t* J, const int64_t* S,")
    backward = _substitute(backward, "int64_t N, int64_t E, bool need_g)", "int64_t N, int64_t E)")
    if receiver_compact:
        def receiver_cotangent(match):
            index = match.group(1)
            atom = "t" if "+t*" in index else "s" if "+s*" in index else None
            if atom is None:
                raise RuntimeError("Unexpected receiver cotangent address")
            # Ghost receivers have no local energy contribution. Retain full
            # feature adjoints DX, including the gradients sent to ghost owners.
            return f"({atom}<N?V[{index}]:0.0f)"
        backward, changed = re.subn(r"V\[([^\]]+)\]", receiver_cotangent, backward)
        expected = sum(row[-1] for row in specs)*(tile//32)*(1 if directed else 2)
        if changed != expected:
            raise RuntimeError("Unexpected compact receiver cotangent count")
    backward = _substitute(backward, "const int64_t s=S[e],t=T[e];",
        f"const int bank=J[e];if(bank<0)return;const int64_t row=int64_t(bank)*{(degree+1)*width}; const float r=R[e];float dr=0.0f;\nconst int64_t s=S[e],t=T[e];")
    def radial_load(match):
        half, guard, offset = match.groups()
        slope = f"gate_and_slope(G+row+{offset}+base,r)"
        if guard:
            slope = f"{guard}?{slope}:make_float2(0.0f,0.0f)"
        return f"const float2 gs{half}={slope};const float g{half}=gs{half}.x;float dg{half}=0.0f;"

    gate = rf"const float g(\d+)=(?:(valid\d+)\?\()?G\[e\*{width}\+(\d+)\+base\](?:\):0.0f)?; float dg\1=0.0f;"
    backward, loads = re.subn(gate, radial_load, backward)
    backward, stores = re.subn(r"if\(need_g\) DG\[.*?\]=dg(\d+);", r"dr=fmaf(dg\1,gs\1.y,dr);", backward)
    if loads != paths*(tile//32) or stores != loads:
        raise RuntimeError("Unexpected paired radial gate template")
    radial_reduction = "for(int shift=16;shift>0;shift/=2)dr+=__shfl_down_sync(0xffffffff,dr,shift);"
    radial_writer = "lane==0"
    if pack_channel_tail:
        radial_reduction = f"if(!packed_tail) {{ {radial_reduction} }}"
        radial_writer = "packed_tail||lane==0"
    backward = _substitute(backward, "if constexpr(NeedY) {\n",
                           f"{radial_reduction}\nif({radial_writer}) atomicAdd(DG+e,dr);\nif constexpr(NeedY) {{\n")
    tiles = (channels + tile - 1) // tile
    if pack_channel_tail:
        blocks = f"(e*{channels//32}+(e+31)/32+3)/4"
    else:
        blocks = f"((e+3)/4)*{tiles}" if interleave_bonds else f"(e*{tiles}+3)/4"
    binding = f"""
void polynomial_adjoint(torch::Tensor x,torch::Tensor h,torch::Tensor table,torch::Tensor r,torch::Tensor j,
                        torch::Tensor s,torch::Tensor t,torch::Tensor v,torch::Tensor dx,torch::Tensor dh,torch::Tensor dr) {{
    const c10::cuda::CUDAGuard guard(x.device());
    const int64_t n=x.size(0), e=s.numel();
    for(const auto& a:{{x,h,table,r,v,dx,dh,dr}}) {{
        TORCH_CHECK(a.device()==x.device()&&a.scalar_type()==at::kFloat&&a.is_contiguous(),"Polynomial FP32 operand");
    }}
    for(const auto& a:{{s,t}}) {{
        TORCH_CHECK(a.device()==x.device()&&a.scalar_type()==at::kLong&&a.is_contiguous(),"Polynomial endpoints");
    }}
    TORCH_CHECK(j.device()==x.device()&&j.scalar_type()==at::kInt&&j.is_contiguous(),"Polynomial interval IDs");
    TORCH_CHECK(x.numel()==n*{xdim}&&v.numel()==n*{odim}&&h.numel()==e*{hdim}&&r.numel()==e&&j.numel()==e
        &&t.numel()==e&&dr.numel()==e&&dx.sizes()==x.sizes()&&dh.sizes()==h.sizes(),"Polynomial adjoint dimensions");
    if(!e)return;
    auto stream=at::cuda::getCurrentCUDAStream();
    polynomial_adjoint_kernel<true,true><<<{blocks},128,0,stream>>>(x.data_ptr<float>(),h.data_ptr<float>(),
        table.data_ptr<float>(),r.data_ptr<float>(),j.data_ptr<int32_t>(),s.data_ptr<int64_t>(),t.data_ptr<int64_t>(),
        v.data_ptr<float>(),dx.data_ptr<float>(),dh.data_ptr<float>(),dr.data_ptr<float>(),n,e);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}}
"""
    if receiver_compact:
        binding = _substitute(binding, f"v.numel()==n*{odim}",
            f"v.dim()==2&&v.size(0)<=n&&v.size(1)=={odim}")
        binding = _substitute(binding, "dr.data_ptr<float>(),n,e);",
                             "dr.data_ptr<float>(),v.size(0),e);")
    decl = ("#include <torch/extension.h>\nvoid polynomial_forward(" + ",".join(["torch::Tensor"]*(12 if directed else 13)) + ",int64_t,bool);\n"
            "void polynomial_adjoint(" + ",".join(["torch::Tensor"]*11) + ");\n")
    functions = ["polynomial_forward", "polynomial_adjoint"]
    if native_launch:
        decl += "uintptr_t forward_kernel();\nuintptr_t adjoint_kernel();\nint forward_grid_stride();\n"
        block_match = re.search(r"const int64_t blocks=\(x.size\(0\)\*(\d+)\+3\)/4;", source)
        if block_match is None or warps != 1:
            raise ValueError("Native execution requires a single warp per receiver slice")
        binding += f"\nint forward_grid_stride() {{ return {int(block_match.group(1))}; }}\n"
        binding += """
static uintptr_t kernel_handle(const void* kernel) {
    cudaFunction_t function;
    C10_CUDA_CHECK(cudaGetFuncBySymbol(&function, kernel));
    return reinterpret_cast<uintptr_t>(function);
}
uintptr_t forward_kernel() { return kernel_handle(reinterpret_cast<const void*>(csr_kernel<true>)); }
uintptr_t adjoint_kernel() { return kernel_handle(reinterpret_cast<const void*>(polynomial_adjoint_kernel<true,true>)); }
"""
        functions += ["forward_kernel", "adjoint_kernel", "forward_grid_stride"]
    layout = "tile_" if channel_major else ""
    name = f"ictc_paired_polynomial_{layout}{xdim}_{odim}_{paths}_{limit}_{warps}_{tile}_d{degree}"
    if directed:
        name += "_directed"
    if interleave_bonds:
        name += "_interleave_bonds"
    if native_launch:
        name += "_launch"
    if accumulate_angular:
        name += "_accumulate"
    if pack_channel_tail:
        name += "_pack_adjoint_tail"
    if receiver_compact:
        name += "_receivers_v1"
    return name, decl, source, backward, binding, functions


@lru_cache(maxsize=None)
def _extension(specs, xdim, odim, channels, paths, offsets, counts, rows, hdim, bdim, limit, warps, tile, degree,
               interleave_bonds, native_launch=False, accumulate_angular=False, pack_channel_tail=False,
               directed=False, receiver_compact=False, channel_major=False, adjacent=False, fused_receiver=False):
    from torch.utils.cpp_extension import load_inline

    name, decl, source, backward, binding, functions = _sources(
        specs, xdim, odim, channels, paths, offsets, counts, rows, hdim, bdim, limit, warps, tile, degree,
        interleave_bonds, native_launch, accumulate_angular, pack_channel_tail, directed, receiver_compact,
        channel_major, fused_receiver=fused_receiver)
    if fused_receiver:
        source = _substitute(source, "__global__ void csr_kernel", "__global__ void __launch_bounds__(128,5) csr_kernel")
        name += "_fma"
    if adjacent:
        source, backward = _adjacent(source + backward, channels * paths), ""
        name += "_adjv1"
    return load_inline(name=name, cpp_sources=decl, cuda_sources=source + backward + binding,
                       functions=functions,
                       extra_cflags=["-O3"], extra_cuda_cflags=["-O3"])


def prepare(spec, warps, tile, degree, *, interleave_bonds=False, native_launch=False, accumulate_angular=False,
            pack_channel_tail=False, directed=False, receiver_compact=False):
    p, projection = spec["plan"], spec["projection"]
    if pack_channel_tail and native_launch:
        raise ValueError("Packed channel tails use the direct CUDA launch path")
    if receiver_compact and native_launch:
        raise ValueError("Compact receivers use dynamic CUDA launches")
    channel_major = (spec.get("accelerated_training", False) and p["c"] == 128 and warps == 1
                     and not (directed or native_launch or receiver_compact))
    extension = _extension(p["path_specs"], p["xdim"], p["odim"], p["c"], p["p"],
                      tuple(p["ooffset"].items()), tuple(p["counts"].items()), projection["static_rows"],
                      projection["hdim"], projection["bdim"], p["csr_accumulator_limit"], warps, tile, degree,
                      interleave_bonds, native_launch, accumulate_angular, pack_channel_tail, directed,
                      receiver_compact, channel_major, adjacent=spec.get("adjacent", False),
                      fused_receiver=(spec.get("fast_frame", False) and p["c"] == 64 and degree in (3,5) and
                      p["xdim"] == 256 and p["odim"] == 2560 and p["p"] == 10 and warps == 1 and
                      not (directed or native_launch or receiver_compact)))
    extension._ictc_polynomial_options = dict(warps=warps, tile=tile, degree=degree,
        interleave_bonds=interleave_bonds, native_launch=native_launch,
        accumulate_angular=accumulate_angular, pack_channel_tail=pack_channel_tail,
        directed=directed, receiver_compact=receiver_compact)
    return extension


def compact_receivers(spec):
    """Share immutable tables while compiling independent receiver strides."""
    options = dict(spec["polynomial_extension"]._ictc_polynomial_options)
    options.update(native_launch=False, receiver_compact=True)
    result = dict(spec, receiver_compact=True)
    result["polynomial_extension"] = prepare(result, **options)
    return result


class Message(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, coordinate, interval, src, dst, ptr, incidences, spec):
        p = spec["plan"]
        table = spec["radial_table"]
        out = x.new_zeros(x.size(0), p["odim"])
        empty, hint = x.new_empty(0), src.new_empty(0)
        spec["polynomial_extension"].polynomial_forward(x, y, spec["unit"], table, coordinate, interval,
            src, dst, empty, ptr, incidences, hint, out, 0, True)
        ctx.save_for_backward(x, y, coordinate, interval, src, dst)
        ctx.spec = spec
        return project(out, spec["message_weights"], p)

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            raise RuntimeError("Polynomial deployment supports first derivatives")
        x, y, coordinate, interval, src, dst = ctx.saved_tensors
        spec = ctx.spec
        v = transpose(grad, spec["message_weights"], spec["plan"])
        dx, dy, dr = torch.zeros_like(x), torch.zeros_like(y), torch.zeros_like(coordinate)
        spec["polynomial_extension"].polynomial_adjoint(x, y, spec["radial_table"], coordinate, interval,
                                                        src, dst, v, dx, dy, dr)
        return dx, dy, dr, None, None, None, None, None, None
