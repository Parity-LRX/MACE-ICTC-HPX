"""Generate the force-loss mixed TP adjoint for both bond orientations."""
from functools import lru_cache

from mace_ictc.models.generated_cartesian_message import _literal, _sum


def _emit_group(lines, group, columns, channels, paths, xdim, odim, offsets, counts):
    xb, ni = group[0][2], group[0][1]
    lines.append("{")
    for i in range(ni):
        col = xb + i * channels
        lines.extend([
            f"const float x_s{i}=X[s*{xdim}+{col}+channel],x_d{i}=X[d*{xdim}+{col}+channel];",
            f"const float t_s{i}=TX[s*{xdim}+{col}+channel],t_d{i}=TX[d*{xdim}+{col}+channel];",
            f"float dx_s{i}=0.0f,dx_d{i}=0.0f;",
        ])
    for path, _, _, bb, stride, ob, m in group:
        reverse = "-" if ((ni-1)//2 + (m-1)//2) % 2 else ""
        lines.append("{")
        gi = f"e*{paths * channels}+{path * channels}+channel"
        lines.append(f"const float g=G[{gi}],tg=TG[{gi}]; float dg=0.0f,base=0.0f;")
        for mag in range(m):
            v_s = _output_index(ob, m, mag, channels, odim, offsets, counts, "d")
            v_d = _output_index(ob, m, mag, channels, odim, offsets, counts, "s")
            lines.extend([
                f"const float v_s{mag}=V[{v_s}];",
                f"const float v_d{mag}={reverse}V[{v_d}];",
                f"float dv_s{mag}=0.0f,dv_d{mag}=0.0f;",
            ])
        for i in range(ni):
            lines.append("{")
            active = []
            for mag in range(m):
                coefficients = columns[bb + i*stride + mag]
                if not coefficients:
                    continue
                active.append(mag)
                for target, prefix in (("b", "h"), ("tb", "th")):
                    value = _sum(f"{_literal(coef)}*{prefix}{degree}" for degree, coef in coefficients)
                    lines.append(f"const float {target}{mag}={value};")
            for end in ("s", "d"):
                base = _sum(f"b{mag}*v_{end}{mag}" for mag in active)
                tangent = _sum(f"tb{mag}*v_{end}{mag}" for mag in active)
                lines.extend([
                    f"const float z_{end}={base},tz_{end}={tangent};",
                    f"dx_{end}{i}+=g*tz_{end}+tg*z_{end};",
                    f"dg+=t_{end}{i}*z_{end}+x_{end}{i}*tz_{end};",
                    f"base+=x_{end}{i}*z_{end};",
                ])
                for mag in active:
                    lines.append(f"dv_{end}{mag}+=g*(t_{end}{i}*b{mag}+x_{end}{i}*tb{mag})+tg*x_{end}{i}*b{mag};")
            lines.append("}")
        lines.append(f"DG[{gi}]=dg; TG[{gi}]=base;")
        for mag in range(m):
            v_s = _output_index(ob, m, mag, channels, odim, offsets, counts, "d")
            v_d = _output_index(ob, m, mag, channels, odim, offsets, counts, "s")
            lines.append(f"atomicAdd(DV+{v_s},dv_s{mag});")
            lines.append(f"atomicAdd(DV+{v_d},{reverse}dv_d{mag});")
        lines.append("}")
    for i in range(ni):
        col = xb + i*channels
        lines.append(f"atomicAdd(DX+s*{xdim}+{col}+channel,dx_s{i});")
        lines.append(f"atomicAdd(DX+d*{xdim}+{col}+channel,dx_d{i});")
    lines.append("}")


def _output_index(offset, magnetic, component, channels, odim, offsets, counts, atom):
    if offsets is None:
        return f"{atom}*{odim}+{offset+component*channels}+channel"
    degree = (magnetic-1)//2
    start, width = offsets[degree], counts[degree]*channels
    path = (offset-start)//magnetic
    return f"{start}*N+{atom}*{magnetic*width}+{component*width+path}+channel"


def kernel_source(specs, xdim, odim, channels, paths, rows, hdim, bdim, *, offsets=None, counts=None):
    columns = [[] for _ in range(bdim)]
    for h, coefficients in enumerate(rows):
        for column, coefficient in coefficients:
            columns[column].append((h, coefficient))
    groups = {}
    for spec in specs:
        groups.setdefault((spec[2], spec[1]), []).append(spec)
    tiles = (channels+31)//32
    lines = [
        "__global__ void mixed(const float* X,const float* H,const float* TX,const float* TH,"
        "const float* V,const int64_t* S,const int64_t* D,const float* G,float* DG,float* TG,float* DX,float* DV,int64_t E) {",
        "const int64_t task=(static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x)/32;",
        f"if(task>=E*{tiles}) return;",
        f"const int64_t e=task/{tiles}; const int channel=(task%{tiles})*32+threadIdx.x%32;",
        f"if(channel>={channels}) return;",
        "const int64_t s=S[e],d=D[e];",
    ]
    for h in range(hdim):
        lines.append(f"const float h{h}=H[e*{hdim}+{h}],th{h}=TH[e*{hdim}+{h}];")
    for group in groups.values():
        _emit_group(lines, group, columns, channels, paths, xdim, odim, offsets, counts)
    lines.append("}")
    return "\n".join(lines)


@lru_cache(maxsize=None)
def _compile(specs, xdim, odim, channels, paths, rows, hdim, bdim):
    from torch.utils.cpp_extension import load_inline

    tiles = (channels+31)//32
    lines = [
        "#include <torch/extension.h>", "#include <ATen/cuda/CUDAContext.h>",
        "#include <c10/cuda/CUDAGuard.h>", "#include <c10/cuda/CUDAException.h>", "#include <cuda_runtime.h>",
        kernel_source(specs, xdim, odim, channels, paths, rows, hdim, bdim),
    ]
    lines.append(f"""
void paired_mixed(torch::Tensor x,torch::Tensor h,torch::Tensor tx,torch::Tensor th,torch::Tensor v,
                  torch::Tensor s,torch::Tensor d,torch::Tensor g,torch::Tensor dg,torch::Tensor tg,torch::Tensor dx,torch::Tensor dv) {{
    const c10::cuda::CUDAGuard guard(x.device());
    for(const auto& a:{{x,h,tx,th,v,g,dg,tg,dx,dv}}) {{
        TORCH_CHECK(a.device()==x.device()&&a.scalar_type()==at::kFloat&&a.is_contiguous(),"Paired mixed FP32 operand");
    }}
    for(const auto& a:{{s,d}}) {{
        TORCH_CHECK(a.device()==x.device()&&a.scalar_type()==at::kLong&&a.is_contiguous(),"Paired mixed indices");
    }}
    const int64_t e=s.numel(), n=x.size(0);
    TORCH_CHECK(x.numel()==n*{xdim}&&v.numel()==n*{odim}&&h.numel()==e*{hdim}&&d.numel()==e
                &&g.numel()==e*{paths*channels}&&dg.sizes()==g.sizes()&&tg.sizes()==g.sizes()&&tx.sizes()==x.sizes()
                &&th.sizes()==h.sizes()&&dx.sizes()==x.sizes()&&dv.sizes()==v.sizes(),"Paired mixed shapes");
    if(!e)return;
    auto stream=at::cuda::getCurrentCUDAStream();
    mixed<<<(e*{tiles}+3)/4,128,0,stream>>>(x.data_ptr<float>(),h.data_ptr<float>(),tx.data_ptr<float>(),
        th.data_ptr<float>(),v.data_ptr<float>(),s.data_ptr<int64_t>(),d.data_ptr<int64_t>(),g.data_ptr<float>(),
        dg.data_ptr<float>(),tg.data_ptr<float>(),dx.data_ptr<float>(),dv.data_ptr<float>(),e);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}}
""")
    declaration = "#include <torch/extension.h>\nvoid paired_mixed(" + ",".join(["torch::Tensor"]*12) + ");\n"
    name = f"ictc_paired_mixed_{xdim}_{odim}_{paths}_split_out"
    return load_inline(name=name, cpp_sources=declaration, cuda_sources="\n".join(lines),
                       functions=["paired_mixed"], extra_cflags=["-O3"], extra_cuda_cflags=["-O3"])


def extension(p, projection):
    return _compile(p["path_specs"], p["xdim"], p["odim"], p["c"], p["p"], projection["static_rows"],
                    projection["hdim"], projection["bdim"])
