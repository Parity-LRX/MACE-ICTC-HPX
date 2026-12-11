"""Receiver reduction for a bidirectional periodic graph with one gate per bond."""
from functools import lru_cache

from mace_ictc.models.generated_csr_forward import _source


def _substitute(source, old, new, expected=1):
    if source.count(old) != expected:
        raise RuntimeError(f"Unexpected CSR source for {old!r}")
    return source.replace(old, new)


def paired_source(source, specs, paths):
    source = _substitute(source, "const int64_t* S,const float* MASK",
                         "const int64_t* S,const int64_t* T,const float* MASK")
    source = _substitute(source, """if((offset||E<total_edges)&&(!ORDER_HINT||ORDER_HINT[0])) {
const int64_t stop=edge_lower_bound(ORDER,begin,end,offset+E);
begin=edge_lower_bound(ORDER,begin,stop,offset);end=stop;
}""", """if(offset||E<total_edges) {
const int64_t stop=edge_lower_bound(ORDER,begin,end,2*(offset+E));
begin=edge_lower_bound(ORDER,begin,stop,2*offset);end=stop;
}""")
    groups = source.count("const int64_t original=ORDER[index];")
    if groups == 0:
        raise RuntimeError("Missing CSR traversal")
    source = _substitute(source, "const int64_t original=ORDER[index];",
                         "const int64_t incidence=ORDER[index];const int64_t original=incidence/2;", groups)
    source = _substitute(source, "src=S[e];", "src=(incidence%2)?T[e]:S[e];", groups)
    # O(3) parity forces (l_in + l_edge + l_out) to be even in this operator.
    degree_by_path = {path: ((ni-1)//2 + (m-1)//2) % 2 for path, ni, _, _, _, _, m in specs}
    import re
    def parity(match):
        path = int(match.group(1))
        end = "*(incidence%2?-1.0f:1.0f);" if degree_by_path[path] else ";"
        return match.group(0)[:-1] + end
    source, replaced = re.subn(r"const float g=.*?\*w(\d+)\*mask;", parity, source)
    if replaced != paths:
        raise RuntimeError("Unexpected number of radial paths")
    source = _substitute(source, "torch::Tensor s,torch::Tensor mask",
                         "torch::Tensor s,torch::Tensor t,torch::Tensor mask")
    source = _substitute(source, "for(const auto& t:{{s,ptr,order,order_hint}})",
                         "for(const auto& t:{{s,t,ptr,order,order_hint}})") if "{{s,ptr,order,order_hint}}" in source else _substitute(
                             source, "for(const auto& t:{s,ptr,order,order_hint})",
                             "for(const auto& t:{s,t,ptr,order,order_hint})")
    source = _substitute(source, "&&offset>=0&&offset+s.numel()<=order.numel()",
                         "&&s.numel()==t.numel()&&offset>=0&&2*(offset+s.numel())<=order.numel()")
    source = _substitute(source, "s.data_ptr<int64_t>(),mask.data_ptr<float>()",
                         "s.data_ptr<int64_t>(),t.data_ptr<int64_t>(),mask.data_ptr<float>()")
    source = _substitute(source, "offset,order.numel(),mask.numel()!=0",
                         "offset,order.numel()/2,mask.numel()!=0")
    return source


@lru_cache(maxsize=None)
def _extension(specs, xdim, odim, channels, paths, offsets, counts, rows, hdim, bdim, limit, warps):
    from torch.utils.cpp_extension import load_inline

    p = dict(path_specs=specs, xdim=xdim, odim=odim, c=channels, p=paths, bdim=bdim,
             ooffset=dict(offsets), counts=dict(counts), inference_degree_layout=True,
             csr_accumulator_limit=limit, csr_neighbor_warps=warps, csr_slice_search=True)
    projection = dict(static_rows=rows, hdim=hdim, bdim=bdim)
    source = paired_source(_source(p, projection), specs, paths)
    name = f"ictc_paired_csr_{xdim}_{odim}_{paths}_{limit}_{warps}"
    declaration = "#include <torch/extension.h>\nvoid csr_forward(" + ",".join(
        ["torch::Tensor"] * 11) + ",int64_t,bool);\n"
    return load_inline(name=name, cpp_sources=declaration, cuda_sources=source,
        functions=["csr_forward"], extra_cflags=["-O3"], extra_cuda_cflags=["-O3"], verbose=False)


def compile_csr(plan, projection, warps):
    return _extension(plan["path_specs"], plan["xdim"], plan["odim"], plan["c"], plan["p"],
        tuple(plan["ooffset"].items()), tuple(plan["counts"].items()), projection["static_rows"],
        projection["hdim"], projection["bdim"], plan["csr_accumulator_limit"], warps)
