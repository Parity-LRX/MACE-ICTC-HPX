# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Optional edge data layout for frozen MH-1 spline sweeps."""

from __future__ import annotations

import re
from ..frozen_policy import automatic, getenv


_PACKED_EDGES = (64 << 20) // 16


def settings(layer):
    graph = layer.graph
    # Bound arc temporaries independently of the canonical/vector bank size.
    # Wide indices retain the original path even when a larger packed bank
    # has passed the complete-graph memory allowance.
    arcs = (getenv("HPX_MH1_SPLINE_ARCS", "0") == "1"
            and 0 < graph.src.numel() <= _PACKED_EDGES
            and graph.species.numel() < (1 << 31)
            and graph.pairs.numel() * layer.radial.intervals
            * 6 * (layer.plan["p"] * layer.plan["c"] + 8) < (1 << 31))
    geometry = getenv("HPX_MH1_VECTOR_GEOMETRY", "0")
    scalar = geometry == "first" and layer.plan["xdim"] == layer.plan["c"]
    wide = (geometry == "1" or scalar) and layer.projection["hdim"] == 16
    return arcs, wide


def inline_eligible(layer, *, destination, receiver, limit):
    """Admit one CTA per node on complete vector banks too large for packed arcs."""
    plan, graph = layer.plan, layer.graph
    nodes = graph.species.numel()
    rows = graph.pairs.numel() * layer.radial.intervals
    if (not automatic() or not layer.full or layer.receiver_prefix
            or graph.layer_atoms is not None or graph.owned_nodes != nodes
            or getenv("HPX_MH1_SPLINE_ARCS", "0") != "1"
            or getenv("HPX_MH1_STAGE_EXTRA", "0") != "both"
            or not _PACKED_EDGES < graph.src.numel() < (1 << 31)
            or not 0 < nodes < (1 << 31)
            or not 0 < rows * 6 * (plan["p"] * plan["c"] + 8) < (1 << 31)
            or plan["c"] != 128 or layer.projection["hdim"] != 16
            or len(layer.projection["static_rows"]) != 16
            or not all(layer.projection["static_rows"])):
        return False
    layout = (plan["xdim"], plan["odim"], plan["p"])
    if destination:
        return layout == (128, 2048, 4) and limit >= 16
    return (receiver and layout == (512, 5120, 10)
            and getenv("HPX_MH1_RECEIVER_STAGE", "0") == "1"
            and getenv("HPX_MH1_SINGLE_SWEEP", "0") == "1")


def _vectors(source):
    # The Jacobian's zeroth column is analytically zero. Explicitly define
    # it for the aligned four-component loads that include this unused lane.
    anchor = "    const double r = radii[bond];"
    if source.count(anchor) != 1:
        raise RuntimeError("Unexpected MH-1 geometry kernel")
    init = "\n".join(f"    jacobian[(3*bond+{k})*16] = 0.f;" for k in range(3))
    source = source.replace(anchor, init + "\n" + anchor)
    split = source.index("__global__ void spline_forward(")
    body = source[split:]
    for name, row in (("harmonics", r"bond"), ("jacobian", r"\(3\*bond\+\d\)")):
        address = name + r"\[(" + row + r")\*16\+(\d+)\]"

        def vector(match):
            chunk, lane = divmod(int(match[2]), 4)
            return (f"__ldg(reinterpret_cast<const float4*>({name}) + {match[1]}*4 + {chunk})"
                    f".{'xyzw'[lane]}")

        body, count = re.subn(address, vector, body)
        if not count:
            raise RuntimeError("Unexpected MH-1 geometry address")
    return source[:split] + body


_PACK = r"""
// One int4 in the original order per directed edge. Preserve every t bit.
__global__ void pack_arcs(const int64_t* order, const int64_t* neighbor,
        const int64_t* half, const float* parity, const int* pair, const int* span,
        const float* parameter, int4* arcs, int64_t count) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int e = order[i];
    const int b = half[e];
    const int k = span[b];
    const int row = k < 0 ? -1 : (pair[e] * INTERVALS + k) * PITCH;
    arcs[i] = make_int4(neighbor[e], parity[e] < 0.f ? ~b : b, row,
                        __float_as_int(parameter[b]));
}
"""


_LAUNCH = r"""
    TORCH_CHECK(order.numel() > 0 && order.numel() <= (1LL << 22)
                && NEIGHBOR.numel() == order.numel() && nodes < (1LL << 31)
                && table.numel() < (1LL << 31), "Invalid compact spline arc dimensions");
    auto arcs = torch::empty({order.numel(), 4}, order.options().dtype(torch::kInt32));
    pack_arcs<<<(order.numel()+127)/128,128,0,stream>>>(order.data_ptr<int64_t>(),
        NEIGHBOR.data_ptr<int64_t>(), half.data_ptr<int64_t>(), parity.data_ptr<float>(),
        pair.data_ptr<int>(), span.data_ptr<int>(), t.data_ptr<float>(),
        reinterpret_cast<int4*>(arcs.data_ptr<int>()), order.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
"""


_INLINE = r"""
// Read the same CSR entry directly into this CTA's batch. Preserve every t bit.
__device__ __forceinline__ int4 read_arc(const int64_t i, const int64_t* order,
        const int64_t* neighbor, const int64_t* half, const float* parity,
        const int* pair, const int* span, const float* parameter) {
    const int64_t e = order[i];
    const int b = int(half[e]);
    const int k = __ldg(span+b);
    const int row = k < 0 ? -1 : (__ldg(pair+e) * INTERVALS + k) * PITCH;
    return make_int4(int(neighbor[e]), __ldg(parity+e) < 0.f ? ~b : b,
                     row, __float_as_int(__ldg(parameter+b)));
}
"""


_INLINE_GUARD = r"""
    TORCH_CHECK(order.numel() > (1LL << 22) && order.numel() < (1LL << 31)
                && NEIGHBOR.numel() == order.numel() && nodes < (1LL << 31)
                && span.numel() < (1LL << 31) && table.numel() < (1LL << 31),
                "Invalid staged MH-1 arc dimensions");
"""


def _load(index, inline):
    if inline:
        return f"read_arc({index}, order, neighbor, half, parity, pair, span, parameter)"
    return f"__ldg(arcs+{index})"


def _arcs(source, plan, intervals, inline):
    # Both layouts check that the packed spline row offset fits int32.
    pitch = 6 * (plan["p"] * plan["c"] + 8)
    pack = (_INLINE if inline else _PACK).replace("INTERVALS", str(intervals)).replace("PITCH", str(pitch))
    start = source.index("__global__ void spline_forward(")
    stop = source.index("void geometry(", start)
    body = source[start:stop]
    host = source[stop:]
    pointers = (("const int64_t* source,", "const int64_t* neighbor,"),
                ("const int64_t* receiver,", "const int64_t* neighbor,")) if inline else (
                    ("const int64_t* order,", "const int4* arcs,"),)
    for original, replacement in (
        *pointers,
        ("const int64_t edge = order[index];", f"const int4 arc = {_load('index', inline)};"),
        ("const int64_t bond = half[edge];", "const int64_t bond = arc.y < 0 ? ~arc.y : arc.y;"),
        ("const int interval = span[bond];", "const int interval = arc.z;"),
        ("parity[edge]", "(arc.y < 0 ? -1.f : 1.f)"),
        ("parameter[bond]", "__int_as_float(arc.w)"),
        (f"(static_cast<int64_t>(pair[edge])*{intervals}+interval)*{pitch}", "arc.z"),
        ("source[edge]", "static_cast<int64_t>(arc.x)"),
        ("receiver[edge]", "static_cast<int64_t>(arc.x)"),
    ):
        if original not in body:
            raise RuntimeError("Unexpected MH-1 spline edge layout")
        body = body.replace(original, replacement)
    if "[edge]" in body:
        raise RuntimeError("Unmapped spline edge field")
    if host.count("order.data_ptr<int64_t>()") != 2:
        raise RuntimeError("Unexpected spline order pointer")
    if not inline:
        host = host.replace("order.data_ptr<int64_t>()", "reinterpret_cast<const int4*>(arcs.data_ptr<int>())")
    launch = _INLINE_GUARD if inline else _LAUNCH
    for anchor, neighbor in (("    spline_forward<<<", "src"), ("    #define LAUNCH(", "dst")):
        if host.count(anchor) != 1:
            raise RuntimeError("Unexpected MH-1 spline dispatch")
        host = host.replace(anchor, launch.replace("NEIGHBOR", neighbor) + anchor)
    return source[:start] + pack + body + host


def vector_stores(source):
    """Emit one aligned store for every four angular values or derivatives.

    Every bond owns one 16-column row of Y and three 16-column rows of J.
    Keep the local float4 values private until all their lanes are ready.
    The polynomial and FP64 projection expressions stay unchanged.
    """
    start = source.index("__global__ void prepare_geometry")
    stop = source.index("__global__ void spline_forward(", start)
    body = source[start:stop]
    anchor = "    if (bond >= bonds) return;"
    if body.count(anchor) != 1:
        raise RuntimeError("Unexpected MH-1 geometry guard")
    body = body.replace(anchor, anchor + "\n    float4 yy, jx4, jy4, jz4;")
    pos = 0
    for h in range(16):
        group, lane = divmod(h, 4)
        names = ["yy", "jx4", "jy4", "jz4"]
        for i, name in enumerate(names):
            if i == 0:
                old = f"y[bond*16+{h}] = "
            else:
                suffix = f"+{h}" if h else ""
                old = f"jacobian[(3*bond+{i-1})*16{suffix}] = "
            if body.count(old) != 1:
                raise RuntimeError("Unexpected MH-1 angular field layout")
            body = body.replace(old, f"{name}.{'xyzw'[lane]} = ")
        if lane == 3:
            anchor = "jz4.w = (j2 - parallel*z) * inverse_r;"
            index = body.index(anchor, pos) + len(anchor)
            stores = [f"reinterpret_cast<float4*>(y)[bond*4+{group}] = yy;"]
            for k, name in enumerate(names[1:]):
                stores.append(f"reinterpret_cast<float4*>(jacobian)[(3*bond+{k})*4+{group}] = {name};")
            body = body[:index] + "\n" + "\n".join(stores) + body[index:]
            pos = index
    guard = "    if (r.numel() == 0) return;"
    rest = source[stop:]
    if rest.count(guard) != 1:
        raise RuntimeError("Unexpected MH-1 geometry launcher")
    check = """
    TORCH_CHECK(y.is_contiguous() && jacobian.is_contiguous()
                && !(reinterpret_cast<uintptr_t>(y.data_ptr<float>()) & 15)
                && !(reinterpret_cast<uintptr_t>(jacobian.data_ptr<float>()) & 15),
                "Expected aligned, contiguous MH-1 geometry outputs");"""
    return source[:start] + body + rest.replace(guard, guard + check)


def specialize(source, plan, intervals, arcs, wide, *, inline=False):
    if wide:
        source = _vectors(source)
    return _arcs(source, plan, intervals, inline) if arcs or inline else source


_BATCH = r"""
// The four warps of this CTA process one receiver, all 128 channels.
__shared__ int4 batch[32];
__shared__ float4 y_batch[32][4];
__shared__ float4 j_batch[32][3][4];
for (int64_t begin = offsets[dst]; begin < offsets[dst+1]; begin += 32) {
    const int count = offsets[dst+1] - begin < 32 ? int(offsets[dst+1] - begin) : 32;
    const int i = threadIdx.x;
    if (i < count) batch[i] = __ldg(arcs+begin+i);
    __syncthreads();
    const int k = i/4;
    const int lane4 = i%4;
    if (k < count && batch[k].z >= 0) {
        const int b = batch[k].y < 0 ? ~batch[k].y : batch[k].y;
        y_batch[k][lane4] = __ldg(reinterpret_cast<const float4*>(harmonics) + b*4 + lane4);
        #pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            j_batch[k][axis][lane4] = __ldg(reinterpret_cast<const float4*>(jacobian)
                                            + (3*b+axis)*4 + lane4);
        }
    }
    __syncthreads();
    #pragma unroll 1
    for (int slot = 0; slot < count; ++slot) {
        const int4 arc = batch[slot];
"""


def _stage_loop(inline):
    loop = ("for (int64_t index = offsets[dst]; index < offsets[dst+1]; ++index) {\n"
            f"const int4 arc = {_load('index', inline)};")
    batch = _BATCH
    if inline:
        # The half-bond index fits int32, its (3*b+axis)*4 Jacobian offset may not.
        batch = batch.replace("__ldg(arcs+begin+i)", _load("begin+i", True))
        batch = batch.replace("const int b = batch", "const int64_t b = batch")
    return loop, batch


def stage_receiver(source, destination=False, *, inline=False):
    """Stage geometry for a batch of incoming edges shared among four warps."""
    name = "spline_reverse_destination" if destination else "spline_reverse"
    start = source.index(f"template<bool FeatureGradient>\n__global__ void {name}(")
    end = source.index("void geometry(", start)
    reverse = source[start:end]
    loop, batch = _stage_loop(inline)
    if (reverse.count(loop) != 1 or reverse.count("if (task >= nodes*4) return;") != 1
            or "blockIdx.y" in reverse or not reverse.rstrip().endswith("}\n}")):
        raise RuntimeError("Expected four complete warps per receiver")
    reverse, count = re.subn(
        r"__ldg\(reinterpret_cast<const float4\*>\(harmonics\) \+ bond\*4 \+ (\d)\)",
        r"y_batch[slot][\1]", reverse)
    if count != 16:
        raise RuntimeError("Expected 16 aligned harmonic components")
    reverse, count = re.subn(
        r"__ldg\(reinterpret_cast<const float4\*>\(jacobian\) \+ \(3\*bond\+(\d)\)\*4 \+ (\d)\)",
        r"j_batch[slot][\1][\2]", reverse)
    if count != 45:
        raise RuntimeError("Expected 45 aligned angular derivatives")
    reverse = reverse.replace(loop, batch).rstrip()[:-1] + "    __syncthreads();\n}\n}\n"
    return source[:start] + reverse + source[end:]


def stage_forward(source, *, inline=False):
    """Share the incoming harmonics among the four complete channel warps."""
    start = source.index("__global__ void spline_forward(")
    end = source.index("template<bool FeatureGradient>", start)
    forward = source[start:end]
    loop, batch = _stage_loop(inline)
    after = "if (channel == 0) density[dst] = rho;"
    if (forward.count(loop) != 1 or forward.count(after) != 1
            or forward.count("if (task >= nodes*4) return;") != 1
            or forward.count("if (channel >= 128) return;") != 1 or "blockIdx.y" in forward):
        raise RuntimeError("Expected a single harmonic sweep over 128 channels")
    forward, count = re.subn(
        r"__ldg\(reinterpret_cast<const float4\*>\(harmonics\) \+ bond\*4 \+ (\d)\)",
        r"y_batch[slot][\1]", forward)
    if count != 16:
        raise RuntimeError("Expected 16 aligned harmonic components")
    batch = batch.replace("__shared__ float4 j_batch[32][3][4];", "")
    begin = batch.index("        #pragma unroll")
    finish = batch.index("    }\n    __syncthreads();", begin)
    batch = batch[:begin] + batch[finish:]
    forward = forward.replace(loop, batch).replace(after, "    __syncthreads();\n}\n" + after)
    return source[:start] + forward + source[end:]
