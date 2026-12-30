"""Frozen Cartesian message generation with a spline inside each edge kernel."""

from __future__ import annotations

from collections import defaultdict

import torch

from mace_ictc.models import ictd_irreps
from mace_ictc.models.generated_cartesian_message import _literal, _sum
from mace_ictc.models.generated_direction_harmonics import _differentiate


def _harmonic_terms(lmax):
    rows = [[((0, 0, 0), 1.0)]]
    for degree in range(1, lmax + 1):
        projection = ictd_irreps._dir_proj_cpu_f64(degree).float().double()
        normalizers = ictd_irreps._dir_monomial_exps_coefs(degree)[1].float().double()
        scale = torch.tensor(ictd_irreps._direction_component_scale_cpu_f64(degree), dtype=torch.float32).item()
        powers = ictd_irreps._counts_list(degree)
        for component in range(2 * degree + 1):
            rows.append([
                (tuple(power), float(projection[i, component] * normalizers[i]) * scale)
                for i, power in enumerate(powers) if projection[i, component] != 0
            ])
    return rows


def _polynomial(terms):
    return _sum(["*".join([_literal(value), *(f"{axis}{power}" for axis, power in zip("xyz", exponents) if power)])
                 for exponents, value in terms])


def _geometry_kernel(projection, intervals, *, blocked=False):
    dimension = projection["hdim"]
    lmax = int(dimension**0.5) - 1
    terms = _harmonic_terms(lmax)
    # The compact lookup contracts the final fractional-coordinate
    # subtraction. Its interval is determined by the rounded product.
    fraction = ("__fma_rn(r - lower, inverse_step, -static_cast<double>(interval))"
                if blocked else "coordinate - interval")
    lines = [f"""
__global__ void prepare_geometry(const double* vectors, const double* radii, float* y,
    float* jacobian, float* directions, int* span, float* t, int64_t bonds,
    double lower, double inverse_step, double cutoff) {{
    const int64_t bond = static_cast<int64_t>(blockIdx.x)*blockDim.x + threadIdx.x;
    if (bond >= bonds) return;
    const double r = radii[bond];
    const double inverse_r = 1.0 / r;
    const double x = vectors[3*bond] * inverse_r;
    const double y_unit = vectors[3*bond+1] * inverse_r;
    const double z = vectors[3*bond+2] * inverse_r;
    const float x1 = static_cast<float>(x);
    const float y1 = static_cast<float>(y_unit);
    const float z1 = static_cast<float>(z);
    directions[3*bond] = x1;
    directions[3*bond+1] = y1;
    directions[3*bond+2] = z1;
    const double coordinate = (r - lower) * inverse_step;
    const int interval = max(0, min({intervals - 1}, static_cast<int>(floor(coordinate))));
    span[bond] = r < cutoff ? interval : -1;
    t[bond] = static_cast<float>({fraction});
"""]
    for axis in "xyz":
        for power in range(2, lmax + 1):
            lines.append(f"const float {axis}{power} = {axis}{power-1} * {axis}1;")
    for h, poly in enumerate(terms):
        lines.append(f"y[bond*{dimension}+{h}] = {_polynomial(poly)};")
        if h == 0:
            continue
        lines.append("{")
        for k in range(3):
            lines.append(f"const float j{k} = {_polynomial(_differentiate(poly, k))};")
        lines.append("const double parallel = j0*x + j1*y_unit + j2*z;")
        for k, unit in enumerate(("x", "y_unit", "z")):
            lines.append(f"jacobian[(3*bond+{k})*{dimension}+{h}] = (j{k} - parallel*{unit}) * inverse_r;")
        lines.append("}")
    lines.append("}")
    return "\n".join(lines)


def _output_index(plan, output, magnetic, component, node, nodes="nodes"):
    degree = (magnetic - 1) // 2
    start = plan["ooffset"][degree]
    width = plan["counts"][degree] * plan["c"]
    path_base = (output - start) // magnetic
    return f"{start}*{nodes}+({node}*{magnetic}+{component})*{width}+{path_base}+channel"


_BLOCK_PARAMS = (", const int64_t* rows, const int* slots, int64_t begin, "
                 "int64_t count, int64_t tasks")
_BLOCK_SELECT = (
    "const int64_t local = static_cast<int64_t>(slots[pair[edge]]) - begin;",
    "if (local < 0 || local >= count) continue;",
)


def _table_pointer(intervals, stride, blocked, cells):
    pair = "local" if blocked else "static_cast<int64_t>(pair[edge])"
    idx = f"{pair}*{intervals}+interval"
    if cells:
        idx = f"first < 0 ? {idx} : lookup[pair[edge]*{intervals}+interval] - first"
    return f"const float* coefficients = table + ({idx})*{stride};"


def _block_params(blocked, cells):
    if cells:
        return _BLOCK_PARAMS + ", const int* lookup, int64_t first"
    return _BLOCK_PARAMS if blocked else ""


def _forward_kernel(plan, projection, intervals, columns, limit, width, bank_stride, blocked=False,
                    cells=False):
    channels = plan["c"]
    tiles = (channels + 31) // 32
    density_channel = plan["p"] * channels
    dimension = projection["hdim"]
    groups = [[]]
    components = 0
    for path in plan["path_specs"]:
        if groups[-1] and components + path[-1] > limit:
            groups.append([])
            components = 0
        groups[-1].append(path)
        components += path[-1]
    dst = f"task / {tiles*len(groups)}"
    lines = [f"""
__global__ void spline_forward(const float* x, const float* harmonics, const float* table,
    const int64_t* source, const int64_t* half, const float* parity, const int* pair,
    const int* span, const float* parameter, const int64_t* offsets, const int64_t* order,
    float* message, {"double" if blocked else "float"}* density, int64_t nodes{_block_params(blocked, cells)}) {{
    const int lane = threadIdx.x % 32;
    const int64_t task = (static_cast<int64_t>(blockIdx.x)*blockDim.x + threadIdx.x)/32;
    if (task >= {"tasks" if blocked else "nodes"}*{tiles*len(groups)}) return;
    const int channel = (task % {tiles})*32 + lane;
    if (channel >= {channels}) return;
    const int group = (task / {tiles}) % {len(groups)};
    const int64_t dst = {f"rows[{dst}]" if blocked else dst};
"""]
    for group, paths in enumerate(groups):
        used = sorted({h for _, ni, _, bb, bs, _, m in paths for i in range(ni)
                       for k in range(m) for h, _ in columns[bb+i*bs+k]})
        lines.append(f"if (group == {group}) {{")
        if group == 0:
            lines.append("double rho = channel == 0 ? density[dst] : 0.0;" if blocked else "float rho = 0.0f;")
        for path, *_, output, magnetic in paths:
            for k in range(magnetic):
                initial = (f"message[{_output_index(plan, output, magnetic, k, 'dst')}]"
                           if blocked else "0.0f")
                lines.append(f"float w{path}_{k} = {initial};")
        lines.extend([
            "for (int64_t index = offsets[dst]; index < offsets[dst+1]; ++index) {",
            "const int64_t edge = order[index];",
            *(_BLOCK_SELECT if blocked else ()),
            "const int64_t bond = half[edge];",
            "const int interval = span[bond];",
            "if (interval < 0) continue;",
            "const float sign = parity[edge];",
            "const float t = parameter[bond];",
            _table_pointer(intervals, bank_stride, blocked, cells),
            f"const float* features = x + source[edge]*{plan['xdim']};",
        ])
        lines.extend(_angular_loads(used, dimension))
        if group == 0:
            lines.append(f"if (channel == 0) rho += value<{width}>(coefficients,{density_channel},t);")
        for path, ni, xb, bb, bs, _, magnetic in paths:
            lines.extend(["{", f"const float gate = value<{width}>(coefficients,{path*channels}+channel,t);"])
            for i in range(ni):
                lines.append(f"const float x{i} = features[{xb+i*channels}+channel];")
            for k in range(magnetic):
                terms = []
                for i in range(ni):
                    angular = _sum(f"{_literal(a)}*h{h}" for h, a in columns[bb+i*bs+k])
                    if columns[bb+i*bs+k]:
                        terms.append(f"x{i}*({angular})")
                lines.append(f"w{path}_{k} += gate*({_sum(terms)});")
            lines.append("}")
        lines.append("}")
        if group == 0:
            lines.append("if (channel == 0) density[dst] = rho;")
        for path, _, _, _, _, output, magnetic in paths:
            for k in range(magnetic):
                index = _output_index(plan, output, magnetic, k, "dst")
                lines.append(f"message[{index}] = w{path}_{k};")
        lines.append("}")
    lines.append("}")
    return "\n".join(lines), len(groups)


def _angular_loads(components, dimension):
    return [
        f"const float h{h} = harmonics[bond*{dimension}+{h}]" +
        (" * sign;" if (int(h**0.5) % 2) else ";")
        for h in components
    ]


def _reverse_kernel(plan, projection, intervals, columns, width, bank_stride, receiver_prefix=False,
                    blocked=False, cells=False):
    channels = plan["c"]
    tiles = (channels + 31) // 32
    density_channel = plan["p"] * channels
    dimension = projection["hdim"]
    by_input = defaultdict(list)
    for path in plan["path_specs"]:
        by_input[path[2], path[1]].append(path)
    used = sorted({h for row in columns for h, _ in row})
    receiver_argument = "int64_t receivers, " if receiver_prefix else ""
    src = f"task / {tiles}"
    lines = [f"""
template<bool FeatureGradient>
__global__ void spline_reverse(const float* x, const float* harmonics, const float* jacobian,
    const float* directions, const float* table, const int64_t* receiver, const int64_t* half,
    const float* parity, const int* pair, const int* span, const float* parameter,
    const int64_t* offsets, const int64_t* order, const float* message_adj,
    const float* density_adj, float* dx, double* dv, int64_t nodes, {receiver_argument}float scale{_block_params(blocked, cells)}) {{
    const int lane = threadIdx.x % 32;
    const int64_t task = (static_cast<int64_t>(blockIdx.x)*blockDim.x + threadIdx.x)/32;
    if (task >= {"tasks" if blocked else "nodes"}*{tiles}) return;
    const int tile = task % {tiles};
    const int channel = tile*32 + lane;
    const bool active = channel < {channels};
    const int64_t src = {f"rows[{src}]" if blocked else src};
"""]
    for xb, ni in by_input:
        for i in range(ni):
            lines.append(f"const float x{xb}_{i} = active ? x[src*{plan['xdim']}+{xb+i*channels}+channel] : 0.0f;")
            initial = (f"FeatureGradient && active ? dx[src*{plan['xdim']}+{xb+i*channels}+channel] : 0.0f"
                       if blocked else "0.0f")
            lines.append(f"float dx{xb}_{i} = {initial};")
    lines.extend([
        "for (int64_t index = offsets[src]; index < offsets[src+1]; ++index) {",
        "const int64_t edge = order[index];",
        *(_BLOCK_SELECT if blocked else ()),
        "const int64_t bond = half[edge];",
        "const int interval = span[bond];",
        "if (interval < 0) continue;",
        "const int64_t dst = receiver[edge];",
        *(["if (dst >= receivers) continue;"] if receiver_prefix else []),
        "const float sign = parity[edge];",
        "const float t = parameter[bond];",
        _table_pointer(intervals, bank_stride, blocked, cells),
        f"float dr = (tile == 0 && lane == 0) ? density_adj[dst] * derivative<{width}>(coefficients,{density_channel},t) : 0.0f;",
    ])
    lines.extend(_angular_loads(used, dimension))
    for h in used:
        if h:
            lines.append(f"float dh{h} = 0.0f;")
    for path, ni, xb, bb, bs, output, magnetic in plan["path_specs"]:
        lines.extend([
            "{",
            f"const int column = {path*channels}+channel;",
            f"const float g = active ? value<{width}>(coefficients,column,t) : 0.0f;",
            f"const float dg_dr = active ? derivative<{width}>(coefficients,column,t) : 0.0f;",
        ])
        for k in range(magnetic):
            index = _output_index(plan, output, magnetic, k, "dst", "receivers" if receiver_prefix else "nodes")
            lines.append(f"const float v{k} = active ? message_adj[{index}] : 0.0f;")
        for i in range(ni):
            angular_terms = []
            for k in range(magnetic):
                coeffs = columns[bb+i*bs+k]
                if coeffs:
                    angular_terms.append(f"v{k}*({_sum(f'{_literal(a)}*h{h}' for h, a in coeffs)})")
            lines.append(f"const float z{i} = {_sum(angular_terms)};")
            lines.append(f"if (FeatureGradient) dx{xb}_{i} += g*z{i};")
        lines.append(f"dr += dg_dr*({_sum(f'x{xb}_{i}*z{i}' for i in range(ni))});")
        for i in range(ni):
            for k in range(magnetic):
                angular = [(h, a) for h, a in columns[bb+i*bs+k] if h != 0]
                if angular:
                    lines.append(f"const float term{i}_{k} = x{xb}_{i}*(g*v{k});")
                for h, a in angular:
                    lines.append(f"dh{h} += {_literal(a)}*term{i}_{k};")
        lines.append("}")
    for axis in range(3):
        terms = []
        for h in used:
            if h:
                factor = "*sign" if int(h**0.5) % 2 else ""
                terms.append(f"dh{h}{factor}*jacobian[(3*bond+{axis})*{dimension}+{h}]")
        lines.append(f"float d{axis} = {_sum(terms)} + (dr*scale)*directions[3*bond+{axis}];")
    lines += [
        "for (int distance = 16; distance != 0; distance /= 2) {",
        *[f"d{axis} += __shfl_down_sync(0xffffffff, d{axis}, distance);" for axis in range(3)],
        "}",
        "if (lane == 0) {",
        *[f"atomicAdd(dv+3*bond+{axis}, static_cast<double>(d{axis}));" for axis in range(3)],
        "}",
        "}",
        "if (FeatureGradient && active) {",
    ]
    for xb, ni in by_input:
        for i in range(ni):
            lines.append(f"dx[src*{plan['xdim']}+{xb+i*channels}+channel] = dx{xb}_{i};")
    lines += ["}", "}"]
    return "\n".join(lines)


_CPP_ARGS = {
    "geometry": (7, "double,double,double"),
    "forward": (13, ""),
    "reverse": (17, "double"),
}


def _extension_source(plan, projection, intervals, limit, receiver_prefix=False, blocked=False, cells=False):
    if cells and (not blocked or receiver_prefix or intervals != 192):
        raise ValueError("Invalid occupied-cell schedule")
    columns = [[] for _ in range(plan["bdim"])]
    for h, rows in enumerate(projection["static_rows"]):
        for col, value in rows:
            columns[col].append((h, value))
    width = plan["p"] * plan["c"] + 1
    stride = 6 * width
    forward, groups = _forward_kernel(plan, projection, intervals, columns, limit, width, stride, blocked, cells)
    tiles = (plan["c"] + 31) // 32
    extra = ", torch::Tensor rows, torch::Tensor slots, int64_t begin" if blocked else ""
    launch = (", rows.data_ptr<int64_t>(), slots.data_ptr<int>(), begin, table.size(0), rows.numel()"
              if blocked else "")
    if cells:
        extra += ", torch::Tensor lookup, int64_t first, int64_t pair_count"
        launch = (", rows.data_ptr<int64_t>(), slots.data_ptr<int>(), begin, pair_count, rows.numel(), "
                  "lookup.data_ptr<int>(), first")
    tasks = "rows.numel()" if blocked else "nodes"
    # Match paged._lookup's Triton ABI. Its scalar parameters enter as
    # FP32 and are extended to FP64 for arithmetic with the FP64 radii.
    geometry_args = ("static_cast<float>(lower), static_cast<float>(inverse_step), static_cast<float>(cutoff)"
                     if blocked else "lower, inverse_step, cutoff")
    return "\n".join([
        """
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

template<int Width>
__device__ __forceinline__ float value(const float* coefficients, int column, float t) {
    const auto c = coefficients + column;
    return ((((c[5*Width]*t+c[4*Width])*t+c[3*Width])*t+c[2*Width])*t+c[Width])*t+c[0];
}
template<int Width>
__device__ __forceinline__ float derivative(const float* coefficients, int column, float t) {
    const auto c = coefficients + column;
    return (((5.0f*c[5*Width]*t+4.0f*c[4*Width])*t+3.0f*c[3*Width])*t+2.0f*c[2*Width])*t+c[Width];
}
""",
        _geometry_kernel(projection, intervals, blocked=blocked),
        forward,
        _reverse_kernel(plan, projection, intervals, columns, width, stride, receiver_prefix, blocked, cells),
        f"""
void geometry(torch::Tensor v, torch::Tensor r, torch::Tensor y, torch::Tensor jacobian,
    torch::Tensor directions, torch::Tensor span, torch::Tensor t,
    double lower, double inverse_step, double cutoff) {{
    const c10::cuda::CUDAGuard guard(v.device());
    if (r.numel() == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    prepare_geometry<<<(r.numel()+127)/128,128,0,stream>>>(v.data_ptr<double>(), r.data_ptr<double>(),
        y.data_ptr<float>(), jacobian.data_ptr<float>(), directions.data_ptr<float>(),
        span.data_ptr<int>(), t.data_ptr<float>(), r.numel(), {geometry_args});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}}

void forward(torch::Tensor x, torch::Tensor y, torch::Tensor table, torch::Tensor src,
    torch::Tensor half, torch::Tensor parity, torch::Tensor pair, torch::Tensor span,
    torch::Tensor t, torch::Tensor offsets, torch::Tensor order, torch::Tensor message, torch::Tensor density{extra}) {{
    const c10::cuda::CUDAGuard guard(x.device());
    const auto nodes = {"message.size(0)" if receiver_prefix else "x.size(0)"};
    if (!{tasks}) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    spline_forward<<<({tasks}*{tiles*groups}+3)/4,128,0,stream>>>(x.data_ptr<float>(), y.data_ptr<float>(),
        table.data_ptr<float>(), src.data_ptr<int64_t>(), half.data_ptr<int64_t>(),
        parity.data_ptr<float>(), pair.data_ptr<int>(), span.data_ptr<int>(), t.data_ptr<float>(),
        offsets.data_ptr<int64_t>(), order.data_ptr<int64_t>(), message.data_ptr<float>(), density.data_ptr<{"double" if blocked else "float"}>(), nodes{launch});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}}

void reverse(torch::Tensor x, torch::Tensor y, torch::Tensor jacobian, torch::Tensor directions,
    torch::Tensor table, torch::Tensor dst, torch::Tensor half, torch::Tensor parity, torch::Tensor pair,
    torch::Tensor span, torch::Tensor t, torch::Tensor offsets, torch::Tensor order, torch::Tensor message_grad,
    torch::Tensor density_grad, torch::Tensor dx, torch::Tensor dv, double scale{extra}) {{
    const c10::cuda::CUDAGuard guard(x.device());
    const auto nodes = x.size(0);
    if (!{tasks}) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    #define LAUNCH(N) spline_reverse<N><<<({tasks}*{tiles}+3)/4,128,0,stream>>>(x.data_ptr<float>(), y.data_ptr<float>(), \\
        jacobian.data_ptr<float>(), directions.data_ptr<float>(), table.data_ptr<float>(), dst.data_ptr<int64_t>(), \\
        half.data_ptr<int64_t>(), parity.data_ptr<float>(), pair.data_ptr<int>(), span.data_ptr<int>(), t.data_ptr<float>(), \\
        offsets.data_ptr<int64_t>(), order.data_ptr<int64_t>(), message_grad.data_ptr<float>(), density_grad.data_ptr<float>(), dx.data_ptr<float>(), \\
        dv.data_ptr<double>(), nodes, {"message_grad.size(0), " if receiver_prefix else ""}static_cast<float>(scale){launch})
    if (dx.numel()) {{ LAUNCH(true); }} else {{ LAUNCH(false); }}
    #undef LAUNCH
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}}
""",
    ])


def extension(layer, limit, *, receiver_prefix=False, blocked=False, cells=False,
              destination=False, receiver=False, contract=False):
    if ((destination or receiver) and (not blocked or receiver_prefix)
            or (destination and receiver) or (contract and not receiver)):
        raise ValueError("Invalid blocked receiver specialization")
    plan = layer.plan
    projection = layer.projection
    intervals = layer.radial.intervals
    cache = projection.setdefault("frozen_spline_message_extensions", {})
    key = (plan["path_specs"], plan["c"], plan["xdim"], plan["odim"], intervals, limit, receiver_prefix)
    if blocked:
        key += ("pair_blocks",)
    if cells:
        key += ("occupied_cells_v1",)
    if destination or receiver:
        key += ("receiver_v1", destination, receiver, contract)
    if key not in cache:
        from torch.utils.cpp_extension import load_inline
        if not plan["unit_weights"] or not plan["inference_degree_layout"]:
            raise ValueError("Expected frozen unit weights and degree-major message output")
        declarations = ["#include <torch/extension.h>"]
        for name, (count, extra) in _CPP_ARGS.items():
            arguments = ["torch::Tensor"] * count
            if extra:
                arguments.extend(extra.split(","))
            if blocked and name != "geometry":
                arguments.extend(("torch::Tensor", "torch::Tensor", "int64_t"))
                if cells:
                    arguments.extend(("torch::Tensor", "int64_t", "int64_t"))
            declarations.append(f"void {name}({','.join(arguments)});")
        name = f"hpx_spline_c{plan['c']}_x{plan['xdim']}_o{plan['odim']}_i{intervals}_a{limit}_mh1"
        if receiver_prefix:
            name += "_receivers"
        if blocked:
            name += "_pair_blocks_rho64"
        if cells:
            name += "_occupied_cells_v1"
        source = _extension_source(plan, projection, intervals, limit, receiver_prefix, blocked, cells)
        if destination or receiver:
            from .frozen_spline import _destination_reverse, _receiver_reverse

            if destination:
                name += "_dst_v1"
                source = _destination_reverse(source, plan, blocked=True)
            else:
                name += "_recv_contract_v1" if contract else "_recv_v1"
                source = _receiver_reverse(source, plan, projection, contract, blocked=True)
        cache[key] = load_inline(
            name=name, cpp_sources="\n".join(declarations),
            cuda_sources=source,
            functions=list(_CPP_ARGS), extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "--ptxas-options=-v"], verbose=False,
        )
    return cache[key]
