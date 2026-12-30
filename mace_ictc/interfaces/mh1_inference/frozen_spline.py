# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Aligned vector loads for the six frozen MH-1 quintic coefficients."""

from __future__ import annotations

import re

import torch

from ..frozen_policy import getenv
from .spline_message import _CPP_ARGS, _extension_source, _output_index


# Retain the canonical bank for the paged evaluator and with_graph reuse.
# Only the direct full-bank implementation allocates these extra packed tables.
_MAX_EXTRA_BYTES = 128 << 20


def eligible(layers, *, max_extra_bytes=_MAX_EXTRA_BYTES):
    total = 0
    for layer in layers:
        if not layer.full or layer.radial is None or layer.plan["c"] % 32:
            return False
        t = layer.radial.coefficients
        width = layer.plan["p"] * layer.plan["c"] + 1
        if (not t.is_cuda or t.dtype != torch.float32 or t.requires_grad
                or t.ndim != 4 or t.shape[2:] != (6, width)):
            return False
        total += t.size(0) * t.size(1) * 6 * (width + 7) * t.element_size()
    return total <= max_extra_bytes


def _pack(t):
    # The density is the last real column. A pitch divisible by eight keeps
    # both subarrays and the following interval on 32-byte boundaries.
    pairs, intervals, _, width = t.shape
    pitch = width + 7
    packed = t.new_empty((pairs, intervals, 6 * pitch))
    head = packed[..., :4*pitch].view(pairs, intervals, pitch, 4)
    tail = packed[..., 4*pitch:].view(pairs, intervals, pitch, 2)
    head[:, :, :width].copy_(t[:, :, :4].transpose(2, 3))
    tail[:, :, :width].copy_(t[:, :, 4:].transpose(2, 3))
    return packed


_LOADS = r"""
__device__ __forceinline__ float quintic(float4 a, float2 b, float t) {
    return ((((b.y*t+b.x)*t+a.w)*t+a.z)*t+a.y)*t+a.x;
}
__device__ __forceinline__ float slope(float4 a, float2 b, float t) {
    return (((5.0f*b.y*t+4.0f*b.x)*t+3.0f*a.w)*t+2.0f*a.z)*t+a.y;
}
template<int Width>
__device__ __forceinline__ float value(const float* coefficients, int column, float t) {
    const float4 a = __ldg(reinterpret_cast<const float4*>(coefficients) + column);
    const float2 b = __ldg(reinterpret_cast<const float2*>(coefficients + 4*(Width+7)) + column);
    return quintic(a, b, t);
}
template<int Width>
__device__ __forceinline__ float derivative(const float* coefficients, int column, float t) {
    const float4 a = __ldg(reinterpret_cast<const float4*>(coefficients) + column);
    const float2 b = __ldg(reinterpret_cast<const float2*>(coefficients + 4*(Width+7)) + column);
    return slope(a, b, t);
}
"""


def _hold_receiver(reverse, plan):
    """Hoist one receiver's cotangents into the warp's live registers."""
    loads = []
    for path, _, _, _, _, output, mag in plan["path_specs"]:
        for k in range(mag):
            index = _output_index(plan, output, mag, k, "dst")
            old = f"const float v{k} = active ? message_adj[{index}] : 0.0f;"
            if reverse.count(old) != 1:
                raise RuntimeError("Unexpected spline message adjoint address")
            target = f"dst_v{path}_{k}"
            loads.append(old.replace(f"v{k} =", f"{target} ="))
            reverse = reverse.replace(old, f"const float v{k} = {target};")
    return reverse, "\n".join(loads)


def _destination_reverse(source, plan, *, blocked=False):
    """Specialize the no-dX first-layer adjoint for receiver CSR traversal.

    Its input is one scalar per channel. The sixteen destination adjoints
    now stay in registers across all the receiver's incident directed edges.
    The feature-gradient specialization retains source order and its dX sum.
    """
    start = source.index("template<bool FeatureGradient>\n__global__ void spline_reverse(")
    end = source.index("void geometry(", start)
    reverse = source[start:end]
    loop = "for (int64_t index = offsets[src]; index < offsets[src+1]; ++index) {"
    x = f"const float x0_0 = active ? x[src*{plan['xdim']}+0+channel] : 0.0f;"
    anchor = "const int64_t src = rows[task /" if blocked else "const int64_t src = task /"
    neighbor = "const int64_t dst = receiver[edge];"
    marker = "if (FeatureGradient && active) {"
    launch = "#define LAUNCH(N) spline_reverse<N>"
    if (any(reverse.count(term) != 1 for term in (loop, x, anchor, neighbor, marker))
            or source.count(launch) != 1):
        raise RuntimeError("Unexpected first-layer spline adjoint source")
    # No feature gradient is written on this branch. Leave the FP64
    # half-bond atomic sum in the edge loop.
    reverse = reverse[:reverse.index(marker)] + "}\n"
    reverse = reverse.replace("void spline_reverse(", "void spline_reverse_destination(")
    reverse = reverse.replace(anchor, anchor.replace("src", "dst"))
    if blocked:
        # The original source kernel reads partial dX from earlier windows.
        # The no-gradient receiver specialization has no source until the loop.
        reverse, n = re.subn(r"float dx0_0 = FeatureGradient && active \? dx\[[^\]]+\] : 0.0f;",
                             "float dx0_0 = 0.0f;", reverse)
        if n != 1:
            raise RuntimeError("Unexpected blocked destination accumulator")
    reverse = reverse.replace(x, "").replace(neighbor, "const int64_t src = receiver[edge];\n" + x)
    reverse, loads = _hold_receiver(reverse, plan)
    reverse = reverse.replace(loop, loads + "\n" + loop.replace("src", "dst"))
    source = source[:end] + reverse + source[end:]
    return (source.replace(launch, "#define LAUNCH(KERNEL,N) KERNEL<N>")
            .replace("LAUNCH(true);", "LAUNCH(spline_reverse,true);")
            .replace("LAUNCH(false);", "LAUNCH(spline_reverse_destination,false);"))


def _precontract(reverse, plan, projection):
    """Move the receiver-only V times CG contraction outside the edge loop.

    The existing h and dV code already applies parity in each direction.
    Preserve the projection's complete sparse row set and FP32 coefficients.
    """
    from ...models.generated_cartesian_message import _literal, _sum

    columns = [[] for _ in range(plan["bdim"])]
    for h, entries in enumerate(projection["static_rows"]):
        for column, weight in entries:
            columns[column].append((h, _literal(weight)))
    outside = []
    for path, ni, xb, base, stride, _, magnetic in plan["path_specs"]:
        anchor = f"const float v0 = dst_v{path}_0;"
        if reverse.count(anchor) != 1:
            raise RuntimeError("Unexpected receiver contraction seed")
        begin = reverse.index(anchor)
        end = reverse.index("\n}", begin)
        if reverse[begin:end].count("dr += dg_dr*") != 1:
            raise RuntimeError("Unexpected angular path boundaries")
        terms, angular = [], []
        for i in range(ni):
            pieces = {}
            for k in range(magnetic):
                for h, weight in columns[base + i*stride + k]:
                    pieces.setdefault(h, []).append(f"{weight}*dst_v{path}_{k}")
            names = {h: f"p{path}_{i}_{h}" for h in pieces}
            for h, values in pieces.items():
                outside.append(f"const float {names[h]} = {_sum(values)};")
            dot = _sum([f"h{h}*{value}" for h, value in names.items()])
            terms.append(f"const float z{i} = {dot};")
            terms.append(f"if (FeatureGradient) dx{xb}_{i} += g*z{i};")
            if any(h != 0 for h in names):
                angular.append(f"const float wx{i} = x{xb}_{i}*g;")
                angular.extend(f"dh{h} += wx{i}*{value};" for h, value in names.items() if h)
        dot = _sum([f"x{xb}_{i}*z{i}" for i in range(ni)])
        terms.append(f"dr += dg_dr*({dot});")
        reverse = reverse[:begin] + "\n".join(terms + angular) + reverse[end:]
    return reverse, "\n".join(outside)


def _receiver_reverse(source, plan, projection, contract, *, blocked=False):
    """Second layer only. Keep the 40 V values per lane across incident edges.

    Each edge forms four feature-gradient contributions in path order before
    the FP32 atomic scatter. This changes the order of summation across
    neighbors. The geometric adjoint and its FP64 bond sum are unchanged.
    """
    start = source.index("template<bool FeatureGradient>\n__global__ void spline_reverse(")
    end = source.index("void geometry(", start)
    reverse, loads = _hold_receiver(source[start:end], plan)
    if contract:
        reverse, precomputed = _precontract(reverse, plan, projection)
        loads += "\n" + precomputed
    center = f"const int64_t src = task / {plan['c']//32};"
    if blocked:
        center = f"const int64_t src = rows[task / {plan['c']//32}];"
    loop = "for (int64_t index = offsets[src]; index < offsets[src+1]; ++index) {"
    neighbor = "const int64_t dst = receiver[edge];"
    marker = "if (FeatureGradient && active) {"
    launch = "if (dx.numel()) { LAUNCH(true); }"
    if (any(reverse.count(term) != 1 for term in (center, loop, neighbor, marker))
            or source.count(launch) != 1):
        raise RuntimeError("Unexpected second-layer spline adjoint source")
    row = reverse.index(center)
    setup = reverse[row+len(center):reverse.index(loop)]
    # Read each source inside the incident-edge loop. Its four local dX
    # accumulators must also start at zero for every edge.
    if setup.count(" = active ? x[") != 4 or setup.count("float dx") != 4:
        raise RuntimeError("Expected scalar and vector source features")
    if blocked:
        # A receiver atomic scatter contributes only this edge's four
        # cotangents. Never read dX from a previous projection window.
        setup, n = re.subn(r"FeatureGradient && active \? dx\[[^\]]+\] : 0.0f", "0.0f", setup)
        if n != 4:
            raise RuntimeError("Unexpected blocked receiver accumulators")
        reverse = reverse[:row+len(center)] + setup + reverse[reverse.index(loop):]
    reverse = reverse.replace(center + setup + loop,
        center.replace("src", "dst") + "\n" + loads + "\n" + loop.replace("src", "dst"))
    reverse = reverse.replace(neighbor, "const int64_t src = receiver[edge];" + setup)
    inside, writes = reverse.split(marker)
    if not inside.endswith("}\n"):
        raise RuntimeError("Unexpected edge loop termination")
    writes, count = re.subn(r"dx\[(src\*\d+\+\d+\+channel)\] = (dx\d+_\d+);",
                            r"atomicAdd(dx + \1, \2);", writes)
    if count != 4:
        raise RuntimeError("Expected four source cotangent writes")
    reverse = inside[:-2] + marker + writes.rstrip() + "\n}\n"
    source = source[:start] + reverse + source[end:]
    if blocked:
        return source  # BlockedSpline.reverse clears dX once for the whole sweep.
    return source.replace(launch, "if (dx.numel()) { dx.zero_(); LAUNCH(true); }")


def _source(plan, projection, intervals, limit, destination):
    # Reuse the existing geometry, paths and adjoint accumulation verbatim.
    # Only the interval pitch and the quintic coefficient loads differ.
    source = _extension_source(plan, projection, intervals, limit)
    width = plan["p"] * plan["c"] + 1
    begin = source.index("template<int Width>")
    end = source.index("__global__ void prepare_geometry", begin)
    source = source[:begin] + _LOADS + source[end:]
    old = f"pair[edge])*{intervals}+interval)*{6*width};"
    new = f"pair[edge])*{intervals}+interval)*{6*(width+7)};"
    single = (f"const float g = active ? value<{width}>(coefficients,column,t) : 0.0f;\n"
              f"const float dg_dr = active ? derivative<{width}>(coefficients,column,t) : 0.0f;")
    dual = f"""
float g = 0.0f, dg_dr = 0.0f;
if (active) {{
    const float4 a = __ldg(reinterpret_cast<const float4*>(coefficients) + column);
    const float2 b = __ldg(reinterpret_cast<const float2*>(coefficients + {4*(width+7)}) + column);
    g = quintic(a, b, t);
    dg_dr = slope(a, b, t);
}}
"""
    if source.count(old) < 2 or source.count(single) != len(plan["path_specs"]):
        raise RuntimeError("Unexpected frozen spline message generator layout")
    source = source.replace(old, new).replace(single, dual)
    return _destination_reverse(source, plan) if destination else source


def _by_species(source):
    """Permute whole receiver tasks without changing any CSR reduction."""
    anchor = "const int64_t task = (static_cast<int64_t>(blockIdx.x)*blockDim.x + threadIdx.x)/32;"
    changes = (
        ("const int64_t* offsets, const int64_t* order,",
         "const int64_t* offsets, const int64_t* order, const int64_t* nodes_by_species,"),
        ("torch::Tensor density) {", "torch::Tensor density, torch::Tensor nodes_by_species) {"),
        ("torch::Tensor dv, double scale) {",
         "torch::Tensor dv, double scale, torch::Tensor nodes_by_species) {"),
        ("offsets.data_ptr<int64_t>(), order.data_ptr<int64_t>(),",
         "offsets.data_ptr<int64_t>(), order.data_ptr<int64_t>(), nodes_by_species.data_ptr<int64_t>(),"),
    )
    for original, replacement in changes:
        if original not in source:
            raise RuntimeError("Unexpected spline permutation interface")
        source = source.replace(original, replacement)
    source, count = re.subn(r"(const int64_t (?:dst|src) = )(task / \d+);",
                            r"\1nodes_by_species[\2];", source)
    if count != source.count(anchor.split(" = ")[1]):
        raise RuntimeError("Unexpected spline node assignment")
    return source


class _BySpecies:
    def __init__(self, extension, species):
        self.extension = extension
        self.geometry = extension.geometry
        self.order = torch.argsort(species, stable=True)

    def forward(self, *args):
        self.extension.forward(*args, self.order)

    def reverse(self, *args):
        self.extension.reverse(*args, self.order)


def vector_extension(layer, limit):
    """Build the direct full-graph variant and return its matching bank."""
    from torch.utils.cpp_extension import load_inline
    from .frozen_arc import inline_eligible, settings, specialize, stage_forward, stage_receiver

    plan, projection = layer.plan, layer.projection
    intervals = layer.radial.intervals
    if layer.receiver_prefix or not plan["unit_weights"] or not plan["inference_degree_layout"]:
        raise ValueError("Vector spline requires the frozen full-graph degree layout")
    destination = (getenv("HPX_MH1_DESTINATION_REVERSE", "0") == "1"
                   and plan["xdim"] == plan["c"]
                   and all(path[1:3] == (1, 0) for path in plan["path_specs"]))
    layer.destination_reverse = destination
    receiver = (getenv("HPX_MH1_RECEIVER_DX", "0") == "1"
                and plan["c"] == 128 and plan["xdim"] == 4*plan["c"]
                and plan["odim"] == 40*plan["c"])
    layer.receiver_gradient = receiver
    layer.seed_receiver = seed = (
        receiver and getenv("HPX_MH1_JOINT_LAST", "0") == "seed")
    layer.receiver_contract = contract = (
        receiver and getenv("HPX_MH1_PRECONTRACT", "0") == "1")
    species = getenv("HPX_MH1_SPLINE_SPECIES", "0") == "1"
    layer.spline_sweep = ("node", "node", species)
    layer.spline_fields = fields = settings(layer)
    layer.inline_arcs = inline = (not fields[0] and fields[1] and inline_eligible(
        layer, destination=destination, receiver=receiver, limit=limit))
    stageable = all(fields) or inline
    layer.vector_stores = stores = (
        stageable and plan["xdim"] == 128
        and getenv("HPX_MH1_VECTOR_STORES", "0") == "1")
    layer.receiver_staged = staged = (
        receiver and stageable
        and getenv("HPX_MH1_RECEIVER_STAGE", "0") == "1")
    if (plan["c"] == 128 and plan["odim"] == 40*128 and stageable
            and getenv("HPX_MH1_SINGLE_SWEEP", "0") == "1"):
        limit = 40
    extra = getenv("HPX_MH1_STAGE_EXTRA", "0")
    first_stage = (destination and stageable and plan["c"] == 128
                   and extra in ("first", "both"))
    forward_stage = (stageable and plan["c"] == 128
                     and plan["odim"] <= 128*limit and extra in ("forward", "both"))
    layer.sweep_options = (limit, first_stage, forward_stage)
    cache = projection.setdefault("frozen_vector_spline_extensions", {})
    key = (plan["path_specs"], plan["c"], plan["xdim"], plan["odim"], intervals,
           limit, destination, receiver, species, fields, staged, contract,
           first_stage, forward_stage, stores, seed, inline)
    if key not in cache:
        declarations = ["#include <torch/extension.h>"]
        for name, (count, extra) in _CPP_ARGS.items():
            args = ["torch::Tensor"] * count
            if extra:
                args.extend(extra.split(","))
            if species and name != "geometry":
                args.append("torch::Tensor")
            declarations.append(f"void {name}({','.join(args)});")
        name = f"hpx_spline_c{plan['c']}_x{plan['xdim']}_o{plan['odim']}_i{intervals}_a{limit}_mh1_vec"
        if destination:
            name += "_dst"
        source = _source(plan, projection, intervals, limit, destination)
        if receiver:
            name += "_receiver"
            if contract:
                name += "_contract"
            source = _receiver_reverse(source, plan, projection, contract)
            if seed:
                from .frozen_last import seed_source

                name += "_seed"
                source = seed_source(source)
        if species:
            name += "_node_node_s1"
            source = _by_species(source)
        if any(fields):
            name += f"_arcs{int(fields[0])}_vec{int(fields[1])}"
            if inline:
                name += "_inline"
            source = specialize(source, plan, intervals, *fields, inline=inline)
        if stores:
            from .frozen_arc import vector_stores

            name += "_stores"
            source = vector_stores(source)
        if staged:
            name += "_stage"
            source = stage_receiver(source, inline=inline)
        if first_stage:
            name += "_stage0"
            source = stage_receiver(source, destination=True, inline=inline)
        if forward_stage:
            name += "_stagef"
            source = stage_forward(source, inline=inline)
        cache[key] = load_inline(
            name=name, cpp_sources="\n".join(declarations),
            cuda_sources=source,
            functions=list(_CPP_ARGS), extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "--ptxas-options=-v"], verbose=False)
    extension = cache[key]
    if species:
        extension = _BySpecies(extension, layer.graph.species)
    return extension, _pack(layer.radial.coefficients)
