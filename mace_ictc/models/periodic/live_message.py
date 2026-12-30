# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Paired tensor products with differentiable projected polynomial coefficients."""

from functools import lru_cache
import re

import torch
import triton
import triton.language as tl

from mace_ictc.models.adjoint_requirements import required_gradients
from .adjoint import kernel_source as adjoint_source
from .csr import _substitute
from .mixed import kernel_source as mixed_source
from .polynomial import _polynomial_helpers, prepare as prepare_forward


def coefficient_adjoint_source(width, degree=5):
    return f"""
__device__ __forceinline__ void accumulate_coefficients(
    float* output,const int64_t base,float r,float value,float slope) {{
    if(value==0.0f&&slope==0.0f)return;
    float power=1.0f, previous=0.0f;
    #pragma unroll
    for(int k=0;k<={degree};++k) {{
        atomicAdd(output+base+k*{width},fmaf(value,power,slope*(k*previous)));
        previous=power;
        power*=r;
    }}
}}
"""


def first_adjoint_kernel(specs, xdim, odim, c, paths, offsets, counts, rows, hdim, bdim, tile, degree=5,
                         *, directed=False):
    width = c * paths
    source = adjoint_source(specs, xdim, odim, c, paths, offsets, counts, rows, hdim, bdim, tile,
                            directed=directed)
    source = _substitute(source, "template<bool NeedX, bool NeedY>", "template<bool NeedY, bool NeedR>")
    source = source.replace("if constexpr(NeedX) ", "")
    source = _substitute(source, "void paired(", "void first(")
    source = _substitute(source, "const float* G, const int64_t* S,",
                         "const float* G, const float* R, const int32_t* J, const int64_t* S,")
    source = _substitute(source, "int64_t N, int64_t E, bool need_g)",
                         "int64_t N, int64_t E,float* DR,float* DT,int intervals,int shards,bool need_table)")
    source = _substitute(source, "const int64_t s=S[e],t=T[e];",
        f"""const int index=J[e];if(index<0)return;
const int64_t row=static_cast<int64_t>(index)*{(degree+1)*width};
const int64_t partial=row+static_cast<int64_t>(blockIdx.x%shards)*intervals*{(degree+1)*width};
const float r=R[e];float dr=0.0f;
const int64_t s=S[e],t=T[e];""")

    def load_gate(match):
        half, offset = match.groups()
        pointer = f"G+row+{offset}+base"
        value = f"NeedR?gate_and_slope({pointer},r):make_float2(gate_value({pointer},r),0.0f)"
        if c % tile:
            value = f"valid{half}?({value}):make_float2(0.0f,0.0f)"
        return f"const float2 gs{half}={value};const float g{half}=gs{half}.x;float dg{half}=0.0f;"

    source, loads = re.subn(
        rf"const float g(\d+)=(?:valid\1\?\()?G\[e\*{width}\+(\d+)\+base\](?:\):0\.0f)?; float dg\1=0.0f;",
        load_gate, source)
    source, stores = re.subn(rf"if\(need_g\) DG\[e\*{width}\+(\d+)\+base\]=dg(\d+);",
        r"if constexpr(NeedR) dr=fmaf(dg\2,gs\2.y,dr);"
        r"if(need_table)accumulate_coefficients(DT,partial+\1+base,r,dg\2,0.0f);", source)
    if loads != paths * (tile // 32) or stores != loads:
        raise ValueError("Unexpected paired first-adjoint template")
    source = _substitute(source, "if constexpr(NeedY) {\nfor(int shift=16",
        "if constexpr(NeedR) {\n"
        "for(int shift=16;shift>0;shift/=2)dr+=__shfl_down_sync(0xffffffff,dr,shift);\n"
        "if(lane==0)atomicAdd(DR+e,dr);\n}\nif constexpr(NeedY) {\nfor(int shift=16")
    return source


def mixed_adjoint_kernel(specs, xdim, odim, c, paths, offsets, counts, rows, hdim, bdim, degree_layout,
                         *, direct=False, tiled=False, cotangent_tile=False, degree=5, directed=False):
    width = c * paths
    source = mixed_source(specs, xdim, odim, c, paths, rows, hdim, bdim,
                          offsets=dict(offsets) if degree_layout else None, counts=dict(counts),
                          direct=direct, tiled=tiled, cotangent_tile=cotangent_tile, directed=directed)
    channel_arg = "int channel_start," if cotangent_tile else ""
    source = _substitute(source, f"float* G,float* TG,float* DX,float* DV,{channel_arg}int64_t E)",
        "const float* G,const float* TG,const float* R,const int32_t* J,const float* TR,"
        f"float* DX,float* DV,float* DT,{channel_arg}int64_t N,int64_t E,int intervals,int shards,bool has_tr,bool has_tg)")
    source = _substitute(source, "const int64_t s=S[e],d=D[e];",
        f"""const int index=J[e];if(index<0)return;
const int64_t row=static_cast<int64_t>(index)*{(degree+1)*width};
const int64_t partial=row+static_cast<int64_t>(blockIdx.x%shards)*intervals*{(degree+1)*width};
const float r=R[e],tr=has_tr?TR[e]:0.0f;
const int64_t s=S[e],d=D[e];""")
    source, loads = re.subn(rf"const float g=G\[e\*{width}\+(\d+)\+channel\],tg=TG\[.*?\];",
        r"const float2 gs=gate_and_slope(G+row+\1+channel,r);const float g=gs.x;"
        r"const float tg=fmaf(gs.y,tr,has_tg?gate_value(TG+row+\1+channel,r):0.0f);", source)
    source, stores = re.subn(rf"G\[e\*{width}\+(\d+)\+channel\]=dg; TG\[.*?\]=base;",
        r"accumulate_coefficients(DT,partial+\1+channel,r,dg,base*tr);", source)
    if loads != paths or stores != loads:
        raise ValueError("Unexpected paired mixed-adjoint template")
    return source


@lru_cache(maxsize=None)
def _extension(specs, xdim, odim, c, paths, offsets, counts, rows, hdim, bdim, tile, degree_layout, degree, directed,
               accelerated=False, adjacent=False):
    from torch.utils.cpp_extension import load_inline

    args = specs, xdim, odim, c, paths, offsets, counts, rows, hdim, bdim
    first_tiles = triton.cdiv(c, tile)
    mixed_tiles = triton.cdiv(c, 32)
    source = """#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
"""
    source += _polynomial_helpers(degree, c*paths) + coefficient_adjoint_source(c*paths, degree)
    source += first_adjoint_kernel(*args, tile, degree, directed=directed)
    fast_first = accelerated and not directed and degree_layout and tile == 64 and c in (64,128)
    if fast_first:
        source = source.replace("template<bool NeedY, bool NeedR>",
                                "template<bool NeedY, bool NeedR,bool GeometryOnly=false>")
        source = source.replace("if(need_table)accumulate_coefficients",
                                "if(!GeometryOnly&&need_table)accumulate_coefficients")
        source = re.sub(r'const (float|int64_t|int32_t)\* ([A-Z]+)',r'const \1* __restrict__ \2',source)
    source += mixed_adjoint_kernel(*args, degree_layout, degree=degree, directed=directed)
    source += f"""
void live_first(torch::Tensor x,torch::Tensor h,torch::Tensor r,torch::Tensor j,torch::Tensor table,
                torch::Tensor s,torch::Tensor d,torch::Tensor v,torch::Tensor dx,torch::Tensor dy,
                torch::Tensor dr,torch::Tensor dt,int64_t shards,bool need_y,bool need_r,bool need_table) {{
    const c10::cuda::CUDAGuard guard(x.device());
    const int64_t e=s.numel();
    if(!e)return;
    auto stream=at::cuda::getCurrentCUDAStream();
    #define LAUNCH(Y,R) first<Y,R><<<(e*{first_tiles}+3)/4,128,0,stream>>>(x.data_ptr<float>(),h.data_ptr<float>(),\\
        table.data_ptr<float>(),r.data_ptr<float>(),j.data_ptr<int32_t>(),s.data_ptr<int64_t>(),\\
        d.data_ptr<int64_t>(),v.data_ptr<float>(),dx.data_ptr<float>(),dy.data_ptr<float>(),nullptr,\\
        x.size(0),e,dr.data_ptr<float>(),dt.data_ptr<float>(),table.size(0),shards,need_table)
    if(need_y&&need_r) {{ LAUNCH(true,true); }}
    else if(need_y) {{ LAUNCH(true,false); }}
    else if(need_r) {{ LAUNCH(false,true); }}
    else {{ LAUNCH(false,false); }}
    #undef LAUNCH
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}}
void live_mixed(torch::Tensor x,torch::Tensor h,torch::Tensor tx,torch::Tensor th,torch::Tensor r,torch::Tensor j,
                torch::Tensor tr,torch::Tensor table,torch::Tensor tt,torch::Tensor s,torch::Tensor d,
                torch::Tensor v,torch::Tensor dx,torch::Tensor dv,torch::Tensor dt,int64_t shards) {{
    const c10::cuda::CUDAGuard guard(x.device());
    const int64_t e=s.numel();
    if(!e)return;
    auto stream=at::cuda::getCurrentCUDAStream();
    mixed<<<(e*{mixed_tiles}+3)/4,128,0,stream>>>(x.data_ptr<float>(),h.data_ptr<float>(),tx.data_ptr<float>(),
        th.data_ptr<float>(),v.data_ptr<float>(),s.data_ptr<int64_t>(),d.data_ptr<int64_t>(),table.data_ptr<float>(),
        tt.numel()?tt.data_ptr<float>():nullptr,r.data_ptr<float>(),j.data_ptr<int32_t>(),
        tr.numel()?tr.data_ptr<float>():nullptr,dx.data_ptr<float>(),dv.data_ptr<float>(),dt.data_ptr<float>(),
        x.size(0),e,table.size(0),shards,tr.numel()!=0,tt.numel()!=0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}}
"""
    if fast_first:
        source = source.replace("if(need_y&&need_r) { LAUNCH(true,true); }", """
    if(need_y&&need_r&&!need_table){
        first<true,true,true><<<e,GEOMETRY_THREADS,0,stream>>>(x.data_ptr<float>(),h.data_ptr<float>(),
            table.data_ptr<float>(),r.data_ptr<float>(),j.data_ptr<int32_t>(),s.data_ptr<int64_t>(),
            d.data_ptr<int64_t>(),v.data_ptr<float>(),dx.data_ptr<float>(),dy.data_ptr<float>(),nullptr,
            x.size(0),e,dr.data_ptr<float>(),nullptr,table.size(0),shards,false);
    }else if(need_y&&need_r) { LAUNCH(true,true); }""".replace("GEOMETRY_THREADS", str(32*first_tiles)))
    declaration = ("#include <torch/extension.h>\nvoid live_first(" + ",".join(["torch::Tensor"]*12)
        + ",int64_t,bool,bool,bool);\nvoid live_mixed(" + ",".join(["torch::Tensor"]*15) + ",int64_t);\n")
    layout = "degree" if degree_layout else "path"
    degree_name = "" if degree == 5 else f"_d{degree}"
    if directed:
        degree_name += "_directed"
    if adjacent:
        from .polynomial import _adjacent
        source = _adjacent(source, c * paths)
        degree_name += "_adjv1"
    if fast_first:
        degree_name += "_omgeom" if c == 128 else "_geom"
    return load_inline(name=f"ictc_periodic_live_{layout}_{xdim}_{odim}_{paths}_{tile}{degree_name}", cpp_sources=declaration,
        cuda_sources=source, functions=["live_first", "live_mixed"], extra_cflags=["-O3"], extra_cuda_cflags=["-O3"])


def prepare(spec, warps, tile):
    plan, projection = spec["plan"], spec["projection"]
    degree = spec.get("live_gate_degree", 5)
    directed = spec.get("directed_edges", False)
    extension = _extension(plan["path_specs"], plan["xdim"], plan["odim"], plan["c"], plan["p"],
        tuple(plan["ooffset"].items()), tuple(plan["counts"].items()), projection["static_rows"],
        projection["hdim"], projection["bdim"], tile, spec["live_gate_degree_layout"], degree, directed,
        spec.get("accelerated_training", False), adjacent=spec.get("adjacent", False))
    return prepare_forward(spec, warps, tile, degree, directed=directed), extension


def _first(x, y, r, interval, table, src, dst, v, spec, needed):
    need_y, need_r, need_table = needed
    dx = torch.zeros_like(x)
    empty = x.new_empty(0)
    dy = torch.zeros_like(y) if need_y else empty
    dr = torch.zeros_like(r) if need_r else empty
    shards = spec["live_gate_shards"]
    partial = table.new_zeros(shards, *table.shape) if need_table else table.new_empty(0)
    spec["live_gate_extensions"][1].live_first(x, y, r, interval, table, src, dst,
        v, dx, dy, dr, partial, shards, need_y, need_r, need_table)
    dt = (partial[0] if shards == 1 else partial.sum(0)) if need_table else None
    return dx, dy if need_y else None, dr if need_r else None, dt


@triton.jit
def _reorder(V, OUT, nodes, NCOMP: tl.constexpr, START: tl.constexpr, PATHS: tl.constexpr,
             CHANNELS: tl.constexpr, MAGNETIC: tl.constexpr, TO_DEGREE: tl.constexpr, BLOCK: tl.constexpr,
             DEGREE_LOCAL: tl.constexpr = False):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    width = PATHS * MAGNETIC * CHANNELS
    active = index < nodes * width
    node, inner = index // width, index % width
    magnetic = inner // (PATHS * CHANNELS)
    path, channel = (inner // CHANNELS) % PATHS, inner % CHANNELS
    degree_index = index if DEGREE_LOCAL else nodes * START + index
    path_index = node * NCOMP + START + (path * MAGNETIC + magnetic) * CHANNELS + channel
    if TO_DEGREE:
        tl.store(OUT + degree_index, tl.load(V + path_index, active, 0.), active)
    else:
        tl.store(OUT + path_index, tl.load(V + degree_index, active, 0.), active)


def _convert_layout(values, plan, *, to_degree):
    nodes, channels = values.shape[0], plan["c"]
    out = torch.empty_like(values)
    for degree, paths in plan["counts"].items():
        magnetic = 2 * degree + 1
        size = nodes * paths * magnetic * channels
        if size:
            _reorder[(triton.cdiv(size, 512),)](values, out, nodes, plan["odim"], plan["ooffset"][degree],
                                               paths, channels, magnetic, to_degree, 512, num_warps=4)
    return out


class _Adjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, r, interval, table, src, dst, v, spec, needed):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, y, r, interval, table, src, dst, v)
        ctx.spec = spec
        return _first(x, y, r, interval, table, src, dst, v, spec, needed)

    @staticmethod
    def backward(ctx, tx, ty, tr, tt):
        x, y, r, interval, table, src, dst, v = ctx.saved_tensors
        if torch.is_grad_enabled():
            raise RuntimeError("Live gate interpolation supports second derivatives")
        if any(required_gradients((y, r), (ctx.needs_input_grad[1], ctx.needs_input_grad[2]))):
            raise RuntimeError("The force-loss adjoint returns parameter and message cotangents")
        spec = ctx.spec
        degree_layout = spec["live_gate_degree_layout"]
        mixed_v = v if degree_layout else _convert_layout(v, spec["plan"], to_degree=False)
        dx, dv = torch.zeros_like(x), torch.zeros_like(mixed_v)
        shards = spec["live_gate_shards"]
        partial = table.new_zeros(shards, *table.shape)
        empty = table.new_empty(0)
        spec["live_gate_extensions"][1].live_mixed(x, y,
            torch.zeros_like(x) if tx is None else tx.contiguous(),
            torch.zeros_like(y) if ty is None else ty.contiguous(), r, interval,
            empty if tr is None else tr.contiguous(), table, empty if tt is None else tt.contiguous(),
            src, dst, mixed_v, dx, dv, partial, shards)
        if not degree_layout:
            dv = _convert_layout(dv, spec["plan"], to_degree=True)
        return dx, None, None, None, partial.sum(0), None, None, dv, None, None


def _forward(x, y, r, interval, table, unit, src, dst, ptr, incidences, spec):
    p = spec["plan"]
    if spec.get("omat_primary") is not None and (x.size(1) == 128 or table.nbytes <= 64 << 20):
        out = x.new_empty(x.size(0), p["odim"])
        spec["omat_primary"].primal(x,y,r,interval,table,src,dst,ptr,incidences,out)
        return out
    out = x.new_zeros(x.size(0), p["odim"])
    empty, hint = x.new_empty(0), src.new_empty(0)
    endpoints = (src,) if spec.get("directed_edges", False) else (src, dst)
    spec["live_gate_extensions"][0].polynomial_forward(x, y, unit, table, r, interval,
        *endpoints, empty, ptr, incidences, hint, out, 0, True)
    return out


class Message(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, r, interval, table, unit, src, dst, ptr, incidences, spec):
        out = _forward(x, y, r, interval, table, unit, src, dst, ptr, incidences, spec)
        ctx.save_for_backward(x, y, r, interval, table, src, dst)
        ctx.spec = spec
        return out

    @staticmethod
    def backward(ctx, v):
        x, y, r, interval, table, src, dst = ctx.saved_tensors
        needed = required_gradients((y, r, table), tuple(ctx.needs_input_grad[i] for i in (1, 2, 4)))
        args = x, y, r, interval, table, src, dst, v.contiguous(), ctx.spec, needed
        if torch.is_grad_enabled():
            dx, dy, dr, dt = _Adjoint.apply(*args)
        else:
            dx, dy, dr, dt = _first(*args)
        return dx, dy, dr, None, dt, *(None,) * 6
