# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Read all OMat paths for one channel slab in one CSR traversal."""
from functools import lru_cache
import re

from ..models.periodic.joint_message import _receiver_source
from ..models.periodic.polynomial import _channel_major, _polynomial_helpers


@lru_cache(None)
def _extension(specs, xdim, odim, c, paths, offsets, counts, rows, hdim, bdim):
    from torch.utils.cpp_extension import load_inline
    body, tiles, groups = _receiver_source(specs,xdim,odim,c,c*paths,rows,hdim,bdim,
                                          dict(offsets),dict(counts),5,48,primal=True)
    body = _channel_major(body, tiles)
    body = re.sub(r'const (float|int64_t|int32_t)\* ([A-Z]+)',r'const \1* __restrict__ \2',body)
    source = """
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
""" + _polynomial_helpers(5,c*paths) + body
    source += f"""
void primal(torch::Tensor x,torch::Tensor h,torch::Tensor r,torch::Tensor j,torch::Tensor table,torch::Tensor s,
            torch::Tensor d,torch::Tensor ptr,torch::Tensor arcs,torch::Tensor output) {{
    TORCH_CHECK(x.is_cuda()&&x.dim()==2&&x.size(1)=={xdim}&&r.dim()==1);
    const int64_t e=r.size(0);
    for(const auto& t:{{x,h,r,j,table,s,d,ptr,arcs,output}})
        TORCH_CHECK(t.device()==x.device()&&t.is_contiguous());
    TORCH_CHECK(h.dim()==2&&h.size(0)==e&&h.size(1)=={hdim});
    TORCH_CHECK(s.sizes()==r.sizes()&&d.sizes()==r.sizes()&&j.sizes()==r.sizes());
    TORCH_CHECK(ptr.dim()==1&&ptr.numel()==x.size(0)+1&&arcs.dim()==1&&arcs.numel()==2*e);
    TORCH_CHECK(table.dim()==3&&table.size(1)==6&&table.size(2)=={c*paths});
    TORCH_CHECK(output.dim()==2&&output.size(0)==x.size(0)&&output.size(1)=={odim});
    const c10::cuda::CUDAGuard guard(x.device());
    const int64_t n=x.size(0);
    if(!n)return;
    const dim3 grid((n*{tiles}+3)/4,{groups});
    primal_message<<<grid,128,0,at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(),
        h.data_ptr<float>(),nullptr,nullptr,r.data_ptr<float>(),j.data_ptr<int32_t>(),nullptr,
        table.data_ptr<float>(),nullptr,s.data_ptr<int64_t>(),d.data_ptr<int64_t>(),ptr.data_ptr<int64_t>(),
        arcs.data_ptr<int64_t>(),output.data_ptr<float>(),n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}}
"""
    declaration = "void primal("+",".join(["torch::Tensor"]*10)+");"
    return load_inline(name=f"ictc_omat_primal_warp1_v2_{xdim}_{odim}_{paths}",
                       cpp_sources=declaration,cuda_sources=source,functions=["primal"],
                       extra_cflags=["-O3"],extra_cuda_cflags=["-O3"])


def prepare(spec):
    p, projection = spec["plan"], spec["projection"]
    if (not p["inference_degree_layout"] or p["c"]!=128 or projection["hdim"]!=16
            or (p["xdim"],p["odim"],p["p"]) not in ((128,2048,4),(512,5120,10))):
        return None
    return _extension(p["path_specs"], p["xdim"], p["odim"], p["c"], p["p"],
        tuple(p["ooffset"].items()), tuple(p["counts"].items()), projection["static_rows"],
        projection["hdim"], projection["bdim"])
