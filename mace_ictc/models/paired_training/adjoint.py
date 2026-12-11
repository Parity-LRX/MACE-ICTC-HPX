"""Generated first adjoint that processes both incidences inside one warp."""
from functools import lru_cache

from mace_ictc.models.generated_cartesian_message import _literal, _sum


def _columns(rows, bdim):
    columns = [[] for _ in range(bdim)]
    for angular, row in enumerate(rows):
        for column, coefficient in row:
            columns[column].append((angular, coefficient))
    return columns


def _source(specs, xdim, odim, channels, paths, offsets, counts, rows, hdim, bdim, tile):
    columns = _columns(rows, bdim)
    offsets, counts = dict(offsets), dict(counts)
    input_groups = {}
    for spec in specs:
        input_groups.setdefault((spec[2], spec[1]), []).append(spec)
    if channels % tile or tile % 32:
        raise ValueError("Paired pilot needs full warp tiles")
    tiles = channels // tile
    signature = """
        const float* X, const float* H, const float* G, const int64_t* S,
        const int64_t* T, const float* V, float* DX, float* DH, float* DG,
        int64_t N, int64_t E, bool need_g"""
    code = [
        "#include <torch/extension.h>", "#include <ATen/cuda/CUDAContext.h>",
        "#include <c10/cuda/CUDAGuard.h>", "#include <c10/cuda/CUDAException.h>",
        "#include <cuda_runtime.h>",
        "template<bool NeedX, bool NeedY>",
        f"__global__ void paired({signature}) {{",
        "const int lane=threadIdx.x%32;",
        "const int64_t task=(static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x)/32;",
        f"if(task>=E*{tiles}) return;",
        f"const int64_t e=task/{tiles}; const int base=(task%{tiles})*{tile}+lane;",
        "const int64_t s=S[e],t=T[e];",
    ]
    for h in range(hdim):
        code.append(f"const float h{h}=H[e*{hdim}+{h}]; float dh{h}=0.0f;")
    halves = tuple(range(tile//32))
    for (xb, ni), group in input_groups.items():
        code.append("{")
        for half in halves:
            for i in range(ni):
                col = xb + i*channels + half*32
                code.append(f"const float xs{half}_{i}=X[s*{xdim}+{col}+base],xt{half}_{i}=X[t*{xdim}+{col}+base];")
                code.append(f"float ds{half}_{i}=0.0f,dt{half}_{i}=0.0f;")
        for path, _, _, bb, stride, ob, m in group:
            code.append("{")
            degree = (m-1)//2
            sign = "-" if (degree + (ni-1)//2) % 2 else ""
            ostart, width = offsets[degree], counts[degree]*channels
            path_start = (ob-ostart)//m
            for half in halves:
                gate = f"e*{paths*channels}+{path*channels+half*32}+base"
                code.append(f"const float g{half}=G[{gate}]; float dg{half}=0.0f;")
                for mag in range(m):
                    offset = f"{ostart}*N+{{atom}}*{m*width}+{mag*width+path_start+half*32}+base"
                    code.append(f"const float v{half}_{mag}=V[{offset.format(atom='t')}],u{half}_{mag}={sign}V[{offset.format(atom='s')}];")
            for i in range(ni):
                code.append("{")
                terms = [(mag, columns[bb+i*stride+mag]) for mag in range(m) if columns[bb+i*stride+mag]]
                for mag, coeff in terms:
                    code.append(f"const float b{mag}="+_sum(f"{_literal(a)}*h{h}" for h, a in coeff)+";")
                for half in halves:
                    for axis, cot in (("s", "v"), ("t", "u")):
                        reduced = _sum(f"b{mag}*{cot}{half}_{mag}" for mag, _ in terms)
                        code.append(f"const float z{axis}{half}={reduced};")
                        code.append(f"if constexpr(NeedX) d{axis}{half}_{i}+=z{axis}{half}*g{half};")
                    code.append(f"dg{half}+=xs{half}_{i}*zs{half}+xt{half}_{i}*zt{half};")
                for mag, coeff in terms:
                    g = _sum(f"g{half}*(xs{half}_{i}*v{half}_{mag}+xt{half}_{i}*u{half}_{mag})"
                             for half in halves)
                    code.append(f"const float bgrad{mag}={g};")
                    for h, a in coeff:
                        code.append(f"if constexpr(NeedY) dh{h}+=({_literal(a)})*bgrad{mag};")
                code.append("}")
            for half in halves:
                code.append(f"if(need_g) DG[e*{paths*channels}+{path*channels+half*32}+base]=dg{half};")
            code.append("}")
        for half in halves:
            for i in range(ni):
                col = xb+i*channels+half*32
                code.append(f"if constexpr(NeedX) atomicAdd(DX+s*{xdim}+{col}+base,ds{half}_{i});")
                code.append(f"if constexpr(NeedX) atomicAdd(DX+t*{xdim}+{col}+base,dt{half}_{i});")
        code.append("}")
    code.append("if constexpr(NeedY) {")
    for h in range(hdim):
        code.append(f"for(int shift=16;shift>0;shift/=2) dh{h}+=__shfl_down_sync(0xffffffff,dh{h},shift);")
        update = f"DH[e*{hdim}+{h}]=dh{h};" if tiles == 1 else f"atomicAdd(DH+e*{hdim}+{h},dh{h});"
        code.append(f"if(lane==0) {{ {update} }}")
    code.append("}}")
    code.append(f"""
void paired_adjoint(torch::Tensor x,torch::Tensor y,torch::Tensor g,torch::Tensor s,torch::Tensor t,
                    torch::Tensor v,torch::Tensor dx,torch::Tensor dy,torch::Tensor dg) {{
    const c10::cuda::CUDAGuard guard(x.device());
    for (const auto& a:{{x,y,g,v,dx,dy,dg}}) {{
        TORCH_CHECK(a.device()==x.device()&&a.scalar_type()==at::kFloat&&a.is_contiguous(),"Paired FP32 operand");
    }}
    for (const auto& a:{{s,t}}) {{
        TORCH_CHECK(a.device()==x.device()&&a.scalar_type()==at::kLong&&a.is_contiguous(),"Paired indices");
    }}
    const int64_t n=x.size(0),e=s.numel();
    const bool need_x=dx.numel()!=0,need_y=dy.numel()!=0,need_g=dg.numel()!=0;
    TORCH_CHECK(x.numel()==n*{xdim}&&y.numel()==e*{hdim}&&t.numel()==e
      &&g.numel()==e*{paths*channels}&&v.numel()==n*{odim}&&(!need_x||dx.sizes()==x.sizes())
      &&(!need_y||dy.sizes()==y.sizes())&&(!need_g||dg.sizes()==g.sizes()),"Paired adjoint shapes");
    if(!e)return;
    const auto stream=at::cuda::getCurrentCUDAStream();
    if (need_y&&{tiles} > 1) dy.zero_();
    #define CALL(X,Y) paired<X,Y><<<(e*{tiles}+3)/4,128,0,stream>>>(x.data_ptr<float>(),y.data_ptr<float>(),g.data_ptr<float>(),s.data_ptr<int64_t>(),t.data_ptr<int64_t>(),v.data_ptr<float>(),dx.data_ptr<float>(),dy.data_ptr<float>(),dg.data_ptr<float>(),n,e,need_g)
    if(need_x&&need_y) {{ CALL(true,true); }}
    else if(need_x) {{ CALL(true,false); }}
    else if(need_y) {{ CALL(false,true); }}
    else if(need_g) {{ CALL(false,false); }}
    #undef CALL
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}}
""")
    return "\n".join(code)


@lru_cache(maxsize=None)
def _extension(specs, xdim, odim, channels, paths, offsets, counts, rows, hdim, bdim, tile):
    from torch.utils.cpp_extension import load_inline

    source = _source(specs, xdim, odim, channels, paths, offsets, counts, rows, hdim, bdim, tile)
    name = f"ictc_paired_adjoint_{xdim}_{odim}_{paths}_{tile}_roles"
    decl = "#include <torch/extension.h>\nvoid paired_adjoint(" + ",".join(["torch::Tensor"]*9) + ");\n"
    return load_inline(name=name, cpp_sources=decl, cuda_sources=source,
                       functions=["paired_adjoint"], extra_cflags=["-O3"], extra_cuda_cflags=["-O3"],
                       verbose=False)


def compile_adjoint(plan, projection, tile):
    return _extension(plan["path_specs"], plan["xdim"], plan["odim"], plan["c"], plan["p"],
        tuple(plan["ooffset"].items()), tuple(plan["counts"].items()), projection["static_rows"],
        projection["hdim"], projection["bdim"], tile)
