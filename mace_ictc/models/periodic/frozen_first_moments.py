# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Page-local first-message moments for frozen ordinary periodic inference.

The input is scalar. For each degree the same channel projection acts on
every magnetic component. Sum the radial hidden features by sender species
first, then project once per receiver species. The caller owns the magnetic
basis change (normally folded into the first contraction) and its transpose.
Later interactions, including their hidden degrees and depth, do not enter
this projection.
"""
from functools import lru_cache
from math import isfinite
import weakref

import torch
from torch.nn import functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .frozen_c64_first import _buffer, _full_receivers, _receiver_pages, _strict


# One warp processes up to 64 radial columns for one receiver and sender
# species. The degree-major output is already in the row order needed by
# the channel GEMMs. No padded edge features or extra directed graph.
_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

namespace {
constexpr int WARPS = 4;
constexpr unsigned FULL = 0xffffffffu;

__device__ __forceinline__ int degree(int m) {
    return m == 0 ? 0 : m < 4 ? 1 : m < 9 ? 2 : 3;
}

__device__ __forceinline__ int64_t address(
    int m, int64_t row, int64_t rows, int width, int col) {
    const int l = degree(m);
    const int64_t pos = l*l*rows + (2*l+1)*row + (m-l*l);
    return (pos*gridDim.y + blockIdx.y)*width + col;
}

// As in OMat grouped moments, transpose a warp reduction to give each
// lane one angular component. Pad the 9-component case in registers only.
template<int Bit, int P>
__device__ __forceinline__ void reduce(float (&v)[P], int lane) {
    #pragma unroll
    for (int m = 0; m < Bit; ++m) {
        const float keep = (lane & Bit) ? v[m+Bit] : v[m];
        const float send = (lane & Bit) ? v[m] : v[m+Bit];
        v[m] = keep + __shfl_xor_sync(FULL, send, Bit);
    }
    if constexpr (Bit > 1) reduce<Bit/2>(v, lane);
}

template<int M, bool Reverse, bool Dense64>
__global__ void first_grouped(
    const float* __restrict__ table, const float* __restrict__ y,
    const int64_t* __restrict__ ptr, const int64_t* __restrict__ arcs,
    const int32_t* __restrict__ types, const int64_t* __restrict__ order,
    const float* __restrict__ r, const int32_t* __restrict__ index,
    float* __restrict__ values, int64_t start, int64_t rows, int order_radial,
    int radial, float* __restrict__ dr, float* __restrict__ dy, int64_t sender_start) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t row = int64_t(blockIdx.x)*WARPS + warp;
    if (row >= rows) return;
    const int width = Dense64 ? 64 : radial;
    const int col = Dense64 ? lane : 64*blockIdx.z + lane;
    const bool lo_valid = Dense64 || col < width;
    const bool hi_valid = Dense64 || col+32 < width;
    const int64_t node = start + order[row];
    const int64_t end = ptr[node+1];
    __shared__ float signed_y[WARPS][M][32];
    float a[M] = {}, b[M] = {};
    if constexpr (Reverse) {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int64_t pos = address(m, row, rows, width, col);
            if (lo_valid) a[m] = values[pos];
            if (hi_valid) b[m] = values[pos+32];
        }
    }
    for (int64_t first = ptr[node]; first < end; first += 32) {
        const int64_t j = first + lane;
        int64_t code = 0;
        int cell = -1;
        float x = 0.f;
        if (j < end && types[j] == sender_start+blockIdx.y) {
            code = arcs[j];
            const int64_t e = code >> 1;
            cell = index[e];
            if (cell >= 0) {
                x = r[e];
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float t = y[e*M + m];
                    signed_y[warp][m][lane] = ((code & 1) && (degree(m) & 1)) ? -t : t;
                }
            }
        }
        unsigned active = __ballot_sync(FULL, cell >= 0);
        __syncwarp();
        while (active) {
            const int slot = __ffs(active) - 1;
            active &= active - 1;
            const int i = __shfl_sync(FULL, cell, slot);
            const float u = __shfl_sync(FULL, x, slot);
            const int64_t base = int64_t(i)*(order_radial+1)*width + col;
            float lo = lo_valid ? table[base + order_radial*width] : 0.f;
            float hi = hi_valid ? table[base + order_radial*width + 32] : 0.f;
            float slo = 0.f, shi = 0.f;
            for (int d = order_radial-1; d >= 0; --d) {
                if constexpr (Reverse) {
                    slo = __fmaf_rn(slo, u, lo);
                    shi = __fmaf_rn(shi, u, hi);
                }
                lo = __fmaf_rn(lo, u, lo_valid ? table[base+d*width] : 0.f);
                hi = __fmaf_rn(hi, u, hi_valid ? table[base+d*width+32] : 0.f);
            }
            if constexpr (Reverse) {
                constexpr int P = M == 4 ? 4 : 16;
                float angular[P] = {}, dlo = 0.f, dhi = 0.f;
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float t = signed_y[warp][m][slot];
                    dlo = __fmaf_rn(t, a[m], dlo);
                    dhi = __fmaf_rn(t, b[m], dhi);
                    angular[m] = __fmaf_rn(a[m], lo, b[m]*hi);
                }
                reduce<P/2>(angular, lane);
                float grad = angular[0];
                #pragma unroll
                for (int step = P; step < 32; step *= 2)
                    grad += __shfl_xor_sync(FULL, grad, step);
                float radial_grad = __fmaf_rn(dlo, slo, dhi*shi);
                #pragma unroll
                for (int step = 16; step; step >>= 1)
                    radial_grad += __shfl_down_sync(FULL, radial_grad, step);
                // Each endpoint can be in a different page. Radial tiles
                // and the two endpoints contribute once each.
                const int64_t arc = __shfl_sync(FULL, code, slot);
                const int64_t edge = arc >> 1;
                if (lane < M) {
                    const bool negate = (arc & 1) && (degree(lane) & 1);
                    atomicAdd(dy+edge*M+lane, negate ? -grad : grad);
                }
                if (!lane) atomicAdd(dr+edge, radial_grad);
            } else {
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float t = signed_y[warp][m][slot];
                    a[m] = __fmaf_rn(t, lo, a[m]);
                    b[m] = __fmaf_rn(t, hi, b[m]);
                }
            }
        }
        __syncwarp();
    }
    if constexpr (!Reverse) {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int64_t pos = address(m, row, rows, width, col);
            if (lo_valid) values[pos] = a[m];
            if (hi_valid) values[pos+32] = b[m];
        }
    }
}
}  // namespace

void grouped(torch::Tensor table, torch::Tensor y, torch::Tensor ptr, torch::Tensor arcs,
             torch::Tensor types, torch::Tensor order, torch::Tensor r, torch::Tensor index,
             torch::Tensor values, int64_t start, torch::Tensor dr, torch::Tensor dy, bool reverse,
             int64_t sender_start) {
    const c10::cuda::CUDAGuard guard(y.device());
    const int64_t rows = order.numel();
    const int radial = table.size(2);
    const dim3 grid((rows+WARPS-1)/WARPS, values.size(2), (radial+63)/64);
    auto run = [&](auto components, auto vjp, auto dense) {
        first_grouped<decltype(components)::value,decltype(vjp)::value,decltype(dense)::value>
            <<<grid,32*WARPS,0,at::cuda::getCurrentCUDAStream()>>>(
                table.data_ptr<float>(), y.data_ptr<float>(), ptr.data_ptr<int64_t>(),
                arcs.data_ptr<int64_t>(), types.data_ptr<int32_t>(), order.data_ptr<int64_t>(),
                r.data_ptr<float>(), index.data_ptr<int32_t>(), values.data_ptr<float>(),
                start, rows, table.size(1)-1, radial,
                reverse ? dr.data_ptr<float>() : nullptr, reverse ? dy.data_ptr<float>() : nullptr,
                sender_start);
    };
    auto dispatch = [&](auto m, auto dense) {
        if (reverse) run(m, std::true_type{}, dense);
        else run(m, std::false_type{}, dense);
    };
    if (y.size(1) == 4) {
        if (radial == 64) dispatch(std::integral_constant<int,4>{}, std::true_type{});
        else dispatch(std::integral_constant<int,4>{}, std::false_type{});
    } else if (y.size(1) == 9) {
        if (radial == 64) dispatch(std::integral_constant<int,9>{}, std::true_type{});
        else dispatch(std::integral_constant<int,9>{}, std::false_type{});
    } else {
        TORCH_CHECK(y.size(1) == 16, "Expected harmonics through degree 1, 2 or 3");
        dispatch(std::integral_constant<int,16>{}, std::false_type{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


@lru_cache(maxsize=1)
def _extension():
    from torch.utils.cpp_extension import load_inline

    args = ["torch::Tensor"]*9 + ["int64_t", "torch::Tensor", "torch::Tensor", "bool", "int64_t"]
    return load_inline(name="ictc_frozen_first_moments_window",
                       cpp_sources="#include <torch/extension.h>\nvoid grouped(" + ", ".join(args) + ");",
                       cuda_sources=_CUDA, functions=["grouped"],
                       extra_cflags=["-O3"], extra_cuda_cflags=["-O3"])


@triton.jit
def _permute(PACKED, ORDER, FLAT, ELL: tl.constexpr, C: tl.constexpr, HD: tl.constexpr,
             REVERSE: tl.constexpr, B: tl.constexpr, ADD: tl.constexpr = False):
    row = tl.program_id(0).to(tl.int64)
    node = tl.load(ORDER + row)
    m: tl.constexpr = 2*ELL+1
    i = tl.program_id(1)*B + tl.arange(0, B)
    a = PACKED + row*m*C + (i % m)*C + i//m
    b = FLAT + node*HD*C + ELL*ELL*C + i
    if REVERSE:
        tl.store(a, tl.load(b, i < m*C, 0.), i < m*C)
    else:
        value = tl.load(a, i < m*C, 0.)
        if ADD:
            value += tl.load(b, i < m*C, 0.)
        tl.store(b, value, i < m*C)


def _weights(layer, embedding, elements, rows, specs, width):
    """Match the frozen first radial table through the final channel map.

    Each degree block is [C, active senders * radial width]. The receiver
    selector and neighbor normalization are constants of the frozen model.
    Cast only once, after all projections have been composed in FP64.
    """
    c = layer.channels
    up = layer.linear_up.adapters["0"]
    bank = embedding.weight.T.index_select(0, elements).double()
    bank = F.linear(bank, up.weight.double(), None if up.bias is None else up.bias.double())
    gates = layer.fc[-1].weight.double().reshape(layer.tp.num_paths, c, width)
    paths = layer.tp.weight.double()
    weights = []
    for path, ell, _ in specs:
        scale = (bank * paths[path]).T
        gate = (gates[path, :, None, :] * scale[:, :, None]).flatten(1)
        w = layer.message_linear.weights[str(ell)].double() @ gate
        selector = layer.message_selector.weights[str(ell)]
        weights.append(tuple(((selector[z].double() @ w) / max(1.e-8, layer.avg_num_neighbors))
                             .float().contiguous() for z, _ in rows))
    return tuple(weights)


def full_workspace_bytes(model, table, graph, page=32768, *, window_bytes=512 << 20):
    """Conservative incremental payload for a separately admitted whole tile.

    Includes the tiled scratch, the retained per-page row orders plus a
    temporary concatenation, species cut indices, folded constants, their
    FP64 construction, small allocation rounding, and a BLAS allowance.
    The original model, radial table and topology are already resident.
    """
    if type(page) is not int or not 1 <= page <= 32768:
        raise ValueError("First-moment page must be an integer in [1, 32768]")
    c, k = model.channels, table.first.size(2)
    d, s, n = model.ictd_fix_edge_lmax + 1, len(graph._species), graph.num_atoms
    if s > 3:
        from .frozen_first_windows import window_size

        sizes = window_size(c, model.node_embedding.weight.size(0), k, d-1, s, n, page, window_bytes)
        return None if sizes is None else sizes.peak
    step = 4*(d*d*s*k + (2*d-1)*c)
    cap = min(page, n, max(1, (512 << 20)//step))
    blocks = (n+cap-1)//cap if cap else 0
    # Retain N permutation words and allow one temporary cat of cap rows.
    # The cuts, S search results and their stack have blocks+1 columns.
    # Allow contiguous copies of all species rows and one more cut vector.
    order = 8*(2*n + cap + (2*s+2)*(blocks+1))
    weights = 4*d*s*s*c*k
    # The embedding output I is independent of the post-up channel count.
    # Bound a full contiguous embedding, the S x I indexed features, a
    # contiguous conversion, their FP64 cast and two copies of the actual
    # up matrix. This covers both first_weights and _weights.
    embedding = model.node_embedding.weight
    up = model.interactions[0].linear_up.adapters["0"]
    inputs = 8*(embedding.numel() + 3*s*embedding.size(0) + 2*up.weight.numel()
                + (0 if up.bias is None else up.bias.numel()))
    # Channel maps, output bank, paths, gates, stage products, the C64 base
    # matrices, selector conversion and normalization. Sum disjoint lifetimes.
    setup = 8*(4*c*c + 8*s*c + d*c*(k+1) + (d+6)*c*s*k + c + s)
    rounding = 512*(blocks + 2*s + d*s + 64)
    return cap*step + order + weights + inputs + setup + rounding + (32 << 20)


@torch.no_grad()
def prepare(model, table, first_specs, odd, graph, page=8192, *, capacity_complete=False,
            window_bytes=512 << 20):
    """Prepare a weakly bound page schedule, or None for the original message.

    The caller validates the ordinary backbone, restricts this to complete
    local inference without stress, recording or nonidentity exchange, and
    supplies the same magnetic basis for both forward and adjoint. A capacity
    caller must separately admit a complete single tile.
    """
    if type(page) is not int or not 1 <= page <= 32768:
        raise ValueError("First-moment page must be an integer in [1, 32768]")
    if (graph is None or graph.device.type != "cuda" or not _strict()
            or not graph.num_atoms or not graph.num_bonds or not graph._species
            or not _full_receivers(graph, capacity_complete)
            or not _buffer(graph._pointer, graph.device, torch.int64, (graph.num_atoms+1,))
            or not _buffer(graph._incidences, graph.device, torch.int64, (2*graph.num_bonds,))
            or not _buffer(graph._sender_type, graph.device, torch.int32, (2*graph.num_bonds,))):
        return None
    c, degree = model.channels, model.ictd_fix_edge_lmax
    if (degree not in (1, 2, 3) or c < 1 or len(model.interactions) < 2 or model.training
            or model.node_embedding.bias is not None or any(p.requires_grad for p in model.parameters())
            or model.node_embedding.weight.device != graph.device
            or model.node_embedding.weight.dtype != torch.float32
            or table.degree not in (3, 5, 7) or table.intervals < 1
            or not isinstance(table.first, torch.Tensor) or table.first.ndim != 3):
        return None
    k = table.first.size(2)
    parity = sum(((1 << (2*l+1))-1) << (l*l) for l in range(1, degree+1, 2))
    if (not 1 <= k <= 64*65535 or odd != parity
            or not _buffer(table.first, graph.device, torch.float32, (table.intervals, table.degree+1, k))
            or len(first_specs) != degree+1
            or sorted(path for path, _, _ in first_specs) != list(range(degree+1))
            or any(ell != l or not isinstance(q, torch.Tensor) or q.shape != (2*l+1, 2*l+1)
                   for l, (_, ell, q) in enumerate(first_specs))):
        return None
    layer = model.interactions[0]
    selector = getattr(layer, "message_selector", None)
    if (layer.use_self_connection or selector is None or selector.bias is not None
            or layer.channels != c or layer.input_lmax != 0 or layer.target_lmax != degree
            or layer.avg_num_neighbors is None or not isfinite(layer.avg_num_neighbors)
            or layer.tp.num_paths != degree+1 or layer.fc[-1].weight.shape != ((degree+1)*c, k)
            or layer.fc[-1].bias is not None or layer.training
            or not isinstance(layer.message_norm, torch.nn.Identity)
            or not isinstance(layer.message_output_scale, torch.nn.Identity)):
        return None
    if len(graph._species) > 3:
        from .frozen_first_windows import prepare_window

        return prepare_window(model, table, first_specs, odd, graph, graph.num_atoms,
                              page=page, budget=window_bytes)
    if (c == 64 and model.lmax == 1 and degree == 3 and len(model.interactions) == 2
            and k == 64 and table.degree == 3):
        from .frozen_c64_first import prepare as prepare_c64

        return prepare_c64(model, table, first_specs, odd, graph, page, capacity_complete=capacity_complete)
    elements, rows = graph._model_species(model.atomic_numbers)
    weights = _weights(layer, model.node_embedding, elements, rows, first_specs, k)
    return _Pages(graph, table, weights, rows, page, odd)


class _Pages:
    def __init__(self, graph, table, weights, rows, page, odd):
        self._graph = weakref.ref(graph)
        self.stream = torch.cuda.current_stream(graph.device)
        self.page = page
        self.species = len(rows)
        self.degree = len(weights)-1
        self.hd = (self.degree+1)**2
        self.channels = weights[0][0].size(0)
        self.table = table.first
        self.radial_width = self.table.size(2)
        self.weights = weights
        per_row = 4*(self.hd*self.species*self.radial_width + (2*self.degree+1)*self.channels)
        self.cap = min(page, graph.num_atoms, max(1, (512 << 20)//per_row))
        self.scratch_bytes = self.cap*per_row
        self.pages = tuple(_receiver_pages(rows, graph.num_atoms, self.cap))
        # The existing vector kernel uses 64 radial features, independent of
        # the output channel count. Keep its exact forward/VJP choices.
        if self.hd == 16 and self.radial_width == 64:
            from ...interfaces.omat_grouped_moments import _extension as grouped

            self.backend = "omat_grouped"
            self.extension = grouped(table.degree, odd)
        else:
            self.backend = "grouped"
            self.extension = _extension()

    @property
    def graph(self):
        return self._graph()

    def matches(self, graph, stream):
        return graph is not None and self.graph is graph and self.stream == stream

    def forward(self, coordinate, interval, y, flat):
        self._apply(coordinate, interval, y, flat, None, None)

    def adjoint(self, coordinate, interval, y, flat, dy, dr):
        """Write angular cotangents into fresh scratch and add to the live radial seed."""
        if dy is None or dr is None:
            raise ValueError("The first adjoint requires both cotangent buffers")
        self._apply(coordinate, interval, y, flat, dy, dr)

    @torch.no_grad()
    def _apply(self, coordinate, interval, y, flat, dy, dr):
        graph = self.graph
        if graph is None or self.stream != torch.cuda.current_stream(graph.device) or not _strict():
            raise RuntimeError("Rebind frozen first moments on the current graph and FP32 CUDA stream")
        reverse = dy is not None
        device, edges, c = graph.device, graph.num_bonds, self.channels
        if (not _buffer(coordinate, device, torch.float32, (edges,))
                or not _buffer(interval, device, torch.int32, (edges,))
                or not _buffer(y, device, torch.float32, (edges, self.hd))
                or (self.backend == "omat_grouped" and y.data_ptr() % 16)
                or not _buffer(flat, device, torch.float32, (graph.num_atoms, c*self.hd))
                or (reverse and (not _buffer(dy, device, torch.float32, y.shape)
                                 or not _buffer(dr, device, torch.float32, coordinate.shape)))):
            raise ValueError("Invalid first-moment buffers")
        arrays = (coordinate, interval, y, flat, dy, dr) if reverse else (coordinate, interval, y, flat)
        spans = sorted((x.data_ptr(), x.data_ptr()+x.numel()*4) for x in arrays)
        if any(stop > start for (_, stop), (start, _) in zip(spans, spans[1:])):
            raise ValueError("First-moment buffers must not overlap")
        if reverse:
            dy.zero_()
        work = y.new_empty(self.cap, self.hd, self.species, self.radial_width)
        projected = y.new_empty(self.cap*(2*self.degree+1), c)
        for sl, order, counts in self.pages:
            n = order.numel()
            values = work[:n]
            inputs = (self.table, y, graph._pointer, graph._incidences, graph._sender_type,
                      order, coordinate, interval, values, sl.start)
            if not reverse:
                if self.backend == "omat_grouped":
                    self.extension.grouped_forward(*inputs, True)
                else:
                    self.extension.grouped(*inputs, coordinate, y, False, 0)
            for ell, weights in enumerate(self.weights):
                m = 2*ell+1
                source = values.view(-1, self.species*self.radial_width).narrow(0, n*ell*ell, n*m)
                target = projected[:n*m]
                block = min(1024, triton.next_power_of_2(m*c))
                grid = n, triton.cdiv(m*c, block)
                if reverse:
                    _permute[grid](target, order, flat[sl], ell, c, self.hd, True, block, num_warps=4)
                begin = 0
                for count, w in zip(counts, weights, strict=True):
                    if count:
                        part = slice(begin, begin+m*count)
                        if reverse:
                            torch.mm(target[part], w, out=source[part])
                        else:
                            torch.mm(source[part], w.T, out=target[part])
                        begin += m*count
                if not reverse:
                    _permute[grid](target, order, flat[sl], ell, c, self.hd, False, block, num_warps=4)
            if reverse:
                if self.backend == "omat_grouped":
                    self.extension.grouped_reverse(*inputs, dr, dy, False)
                else:
                    self.extension.grouped(*inputs, dr, dy, True, 0)


# Prefix pages are independently replayable. They borrow the old projected
# harmonic payload, including construction of the frozen constants. No BLAS
# handle, vendor workspace or extra permutation is needed for this route.
@triton.jit
def _prefix_product(A, B, OUT, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                    TRANSPOSE: tl.constexpr, NORMALIZER: tl.constexpr, BIAS=None):
    """Small FP64 matrix products for constant preparation only."""
    i = tl.program_id(0)*16 + tl.arange(0, 16)
    j = tl.program_id(1)*32 + tl.arange(0, 32)
    acc = tl.full((16, 32), 0., tl.float64)
    for k in range(K):
        x = tl.load(A+i*K+k, i < M, 0.).to(tl.float64)
        y = tl.load(B+(j*K+k if TRANSPOSE else k*N+j), j < N, 0.).to(tl.float64)
        acc += x[:, None]*y[None, :]
    if BIAS is not None:
        acc += tl.load(BIAS+j, j < N, 0.).to(tl.float64)[None, :]
    if NORMALIZER is not None:
        acc = libdevice.div_rn(acc, tl.full((16, 32), NORMALIZER, tl.float64))
    tl.store(OUT+i[:, None]*N+j[None, :], acc, (i[:, None] < M) & (j[None, :] < N))


@triton.jit
def _prefix_gate(BANK, PATH, FC, GATE, C: tl.constexpr, S: tl.constexpr, K: tl.constexpr = 64):
    i = tl.program_id(0)*256 + tl.arange(0, 256)
    channel, sender = i//(S*K), i//K % S
    valid = channel < C
    scale = tl.load(BANK+sender*C+channel, valid, 0.)
    scale *= tl.load(PATH+channel, valid, 0.).to(tl.float64)
    value = tl.load(FC+channel*K+i%K, valid, 0.).to(tl.float64)
    tl.store(GATE+i, value*scale, valid)


@triton.jit
def _prefix_project(X, W, OUT, rows, INNER: tl.constexpr, OUTER: tl.constexpr,
                    REVERSE: tl.constexpr, ADD: tl.constexpr = False):
    i = tl.program_id(0)*32 + tl.arange(0, 32)
    j = tl.program_id(1)*64 + tl.arange(0, 64)
    acc = tl.full((32, 64), 0., tl.float32)
    for block in range(tl.cdiv(INNER, 16)):
        k = block*16 + tl.arange(0, 16)
        x = tl.load(X+i[:, None]*INNER+k[None, :], (i[:, None] < rows) & (k[None, :] < INNER), 0.)
        if REVERSE:
            offset = k[:, None]*OUTER + j[None, :]
        else:
            offset = k[:, None] + j[None, :]*INNER
        w = tl.load(W+offset, (k[:, None] < INNER) & (j[None, :] < OUTER), 0.)
        acc = tl.dot(x, w, acc, input_precision="ieee")
    dest = OUT+i[:, None]*OUTER+j[None, :]
    valid = (i[:, None] < rows) & (j[None, :] < OUTER)
    if ADD:
        acc += tl.load(dest, valid, 0.)
    tl.store(dest, acc, valid)


def _prefix_weights(model, elements, paths, weights, scratch):
    # FP64 input features, projected scalar bank and two reusable matrices.
    # Output weights occupy their own FP32 slice of the single allocation.
    layer = model.interactions[0]
    c, s = model.channels, len(elements)
    features, bank, gate, mapped = scratch.view(torch.float64).split(
        (s*c, s*c, c*s*64, c*s*64))
    for i, z in enumerate(elements):
        features.view(s, c)[i].copy_(model.node_embedding.weight[:, z])
    up = layer.linear_up.adapters["0"]
    _prefix_product[(1, triton.cdiv(c, 32))](features, up.weight, bank, s, c, c, True, None)
    normalizer = max(1.e-8, float(layer.avg_num_neighbors))
    grid = triton.cdiv(c, 16), s*2
    for ell, path in enumerate(paths):
        _prefix_gate[(triton.cdiv(c*s*64, 256),)](
            bank, layer.tp.weight[path], layer.fc[-1].weight[path*c:(path+1)*c], gate, c, s)
        _prefix_product[grid](layer.message_linear.weights[str(ell)], gate, mapped, c, s*64, c, False, None)
        for i, z in enumerate(elements):
            _prefix_product[grid](layer.message_selector.weights[str(ell)][z], mapped,
                                  weights[ell, i], c, s*64, c, False, normalizer)


def _prefix_size(c, species, receivers, page, budget):
    """One FP32 weight bank plus the larger of setup and runtime scratch."""
    weights = 4*4*species*species*c*64
    prepare = 8*(2*species*c + 2*c*species*64)
    per_row = 4*(16*species*64 + 7*c)
    available = min(budget, 512 << 20)//512*512
    cap = min(page, receivers, (available-weights)//per_row)
    if cap < 1 or weights+prepare > available:
        return None
    peak = (weights+max(prepare, cap*per_row)+511)//512*512
    return cap, weights, prepare, cap*per_row, peak


def _prefix_counts(graph, receivers, elements, rows):
    # The page owner has usually already filtered the sorted species rows.
    # Retain only Python lengths and reuse views of the original full rows.
    full = graph._species_rows
    if len(full) != len(elements) or any(
            not _buffer(r, graph.device, torch.int64, (r.numel(),)) for r in full):
        return None
    cached = getattr(graph, "_receiver_species_cache", None)
    if (rows is not None and cached is not None and cached[0] == receivers and cached[2] is rows
            and tuple(z for z, _ in rows) == elements):
        counts = tuple(r.numel() for _, r in rows)
    elif receivers == graph.num_atoms:
        counts = tuple(r.numel() for r in full)
    elif len(full) == 1:
        counts = (receivers,)
    else:
        # Standalone callers have no owner-row cache. These scalar searches
        # finish and release their results before the arena is allocated.
        counts = tuple(int(torch.searchsorted(r, receivers)) for r in full)
    if sum(counts) != receivers or any(n > r.numel() for n, r in zip(counts, full, strict=True)):
        return None
    return counts


@torch.no_grad()
def prepare_prefix(model, table, first_specs, odd, graph, receivers, *,
                   page=32768, scratch_bytes=None, rows=None):
    """Plan a bounded, folded first message and its transpose on [0, receivers).

    The caller selects eligible schedules and the same folded first circuit
    in forward, recomputation and reverse. None means use the original basis
    and original message together. By default the only available payload is
    one discarded FP32 projected harmonic tensor, also in reverse. A caller
    with a different lifetime analysis may pass its own scratch byte limit.
    """
    if type(page) is not int or not 1 <= page <= 32768:
        raise ValueError("First-moment page must be an integer in [1, 32768]")
    if scratch_bytes is not None and (type(scratch_bytes) is not int or scratch_bytes < 0):
        raise ValueError("Expected a nonnegative prefix scratch budget in bytes")
    if (graph is None or graph.device.type != "cuda" or not _strict()
            or torch.cuda.get_device_capability(graph.device) != (8, 0)
            or type(receivers) is not int or not 0 < receivers <= graph.num_atoms
            or graph.num_bonds < 16384 or not graph._species
            or not _buffer(graph._pointer, graph.device, torch.int64, (graph.num_atoms+1,))
            or not _buffer(graph._incidences, graph.device, torch.int64, (2*graph.num_bonds,))
            or not _buffer(graph._sender_type, graph.device, torch.int32, (2*graph.num_bonds,))):
        return None
    if len(graph._species) > 3:
        from .frozen_first_windows import prepare_window

        budget = (4*(model.ictd_fix_edge_lmax+1)**2*graph.num_bonds
                  if scratch_bytes is None else scratch_bytes)
        return prepare_window(model, table, first_specs, odd, graph, receivers,
                              page=page, budget=budget, rows=rows)
    c = model.channels
    if (not 1 <= c <= 4096 or model.ictd_fix_edge_lmax != 3 or odd != 0xfe0e
            or table.degree != 3 or table.intervals < 1 or len(first_specs) != 4
            or sorted(p for p, _, _ in first_specs) != list(range(4))
            or any(ell != i or q.shape != (2*i+1, 2*i+1) for i, (_, ell, q) in enumerate(first_specs))
            or model.training or any(p.requires_grad for p in model.parameters())
            or model.node_embedding.bias is not None):
        return None
    layer = model.interactions[0]
    up = layer.linear_up.adapters["0"]
    selector = getattr(layer, "message_selector", None)
    if (layer.training or layer.channels != c or layer.input_lmax != 0 or layer.target_lmax != 3
            or layer.tp.num_paths != 4 or layer.use_self_connection or up.bias is not None
            or layer.fc[-1].bias is not None or selector is None or selector.bias is not None
            or not isinstance(layer.message_norm, torch.nn.Identity)
            or not isinstance(layer.message_output_scale, torch.nn.Identity)
            or layer.avg_num_neighbors is None or not isfinite(layer.avg_num_neighbors)):
        return None
    size = len(model.atomic_numbers)
    def fp32(t, shape):
        return _buffer(t, graph.device, torch.float32, shape)
    if (not fp32(table.first, (table.intervals, 4, 64)) or table.first.data_ptr() % 8
            or not fp32(model.node_embedding.weight, (c, size)) or not fp32(up.weight, (c, c))
            or not fp32(layer.tp.weight, (4, c)) or not fp32(layer.fc[-1].weight, (4*c, 64))
            or any(not fp32(layer.message_linear.weights[str(l)], (c, c))
                   or not fp32(selector.weights[str(l)], (size, c, c)) for l in range(4))):
        return None
    lookup = {z: i for i, z in enumerate(model.atomic_numbers)}
    if not all(z in lookup for z in graph._species):
        return None
    elements = tuple(lookup[z] for z in graph._species)
    budget = 4*16*graph.num_bonds if scratch_bytes is None else scratch_bytes
    sizes = _prefix_size(c, len(elements), receivers, page, budget)
    if sizes is None:
        return None
    counts = _prefix_counts(graph, receivers, elements, rows)
    if counts is None:
        return None
    return _Prefix(model, table.first, tuple(p for p, _, _ in first_specs), graph, receivers,
                   elements, counts, page, budget, sizes)


class _Prefix:
    """No page tensors or mutable execution buffers survive either call."""

    folded = True
    blas_bytes = 0
    order_bytes = 0
    backend = "omat_grouped"

    def __init__(self, model, table, paths, graph, receivers, elements, counts, page, budget, sizes):
        self._graph = weakref.ref(graph)
        self._model = weakref.ref(model)
        self._table = weakref.ref(table)
        self.stream = torch.cuda.current_stream(graph.device)
        self.receivers = receivers
        self.elements, self.counts = elements, counts
        self.channels, self.species = model.channels, len(elements)
        self.paths = paths
        self.page, self.budget_bytes = page, budget
        self.cap, self.weight_bytes, self.prepare_bytes, self.scratch_bytes, self.planned_bytes = sizes

    def forward(self, coordinate, interval, y, flat):
        self._apply(coordinate, interval, y, flat, None, None)

    def adjoint(self, coordinate, interval, y, flat, dy, dr):
        """Clear all edge angular scratch, then accumulate into existing dr."""
        if dy is None or dr is None:
            raise ValueError("The prefix adjoint requires both cotangent buffers")
        self._apply(coordinate, interval, y, flat, dy, dr)

    @torch.no_grad()
    def _apply(self, coordinate, interval, y, flat, dy, dr):
        from ...interfaces.omat_grouped_moments import _extension as grouped

        graph, model, table = self._graph(), self._model(), self._table()
        if (graph is None or model is None or table is None or not _strict()
                or model.training or self.stream != torch.cuda.current_stream(graph.device)):
            raise RuntimeError("Rebind the first prefix to a live frozen model, graph and current CUDA stream")
        reverse = dy is not None
        device, edges = graph.device, graph.num_bonds
        c, s = self.channels, self.species
        if (not _buffer(coordinate, device, torch.float32, (edges,))
                or not _buffer(interval, device, torch.int32, (edges,))
                or not _buffer(y, device, torch.float32, (edges, 16)) or y.data_ptr() % 16
                or not _buffer(flat, device, torch.float32, (self.receivers, c*16))
                or (reverse and (not _buffer(dy, device, torch.float32, y.shape)
                                 or not _buffer(dr, device, torch.float32, coordinate.shape)))):
            raise ValueError("Invalid first-prefix buffers")
        arrays = (coordinate, interval, y, flat, dy, dr) if reverse else (coordinate, interval, y, flat)
        spans = sorted((x.data_ptr(), x.data_ptr()+x.numel()*4) for x in arrays)
        if any(stop > start for (_, stop), (start, _) in zip(spans, spans[1:])):
            raise ValueError("First-prefix buffers must not overlap")

        extension = grouped(3, 0xfe0e)
        arena = y.new_empty(self.planned_bytes//4)
        weights = arena[:self.weight_bytes//4].view(4, s, c, s*64)
        scratch = arena[self.weight_bytes//4:]
        _prefix_weights(model, self.elements, self.paths, weights, scratch[:self.prepare_bytes//4])
        work = scratch[:self.cap*16*s*64].view(self.cap, 16, s, 64)
        projected = scratch[self.cap*16*s*64:self.scratch_bytes//4].view(self.cap*7, c)
        if reverse:
            dy.zero_()
        for z, count in enumerate(self.counts):
            for start in range(0, count, self.cap):
                # Order contains absolute receiver indices. Sender species
                # and half-edge numbers always refer to the full page graph.
                order = graph._species_rows[z][start:min(start+self.cap, count)]
                n = order.numel()
                values = work[:n]
                args = (table, y, graph._pointer, graph._incidences, graph._sender_type,
                        order, coordinate, interval, values, 0)
                if not reverse:
                    extension.grouped_forward(*args, True)
                for ell in range(4):
                    m = 2*ell+1
                    source = values.view(-1, s*64).narrow(0, n*ell*ell, n*m)
                    target = projected[:n*m]
                    block = min(1024, triton.next_power_of_2(m*c))
                    grid = n, triton.cdiv(m*c, block)
                    if reverse:
                        _permute[grid](target, order, flat, ell, c, 16, True, block, num_warps=4)
                    x, out = (target, source) if reverse else (source, target)
                    _prefix_project[(triton.cdiv(n*m, 32), triton.cdiv(out.size(1), 64))](
                        x, weights[ell, z], out, n*m, x.size(1), out.size(1), reverse, num_warps=4)
                    if not reverse:
                        _permute[grid](target, order, flat, ell, c, 16, False, block, num_warps=4)
                if reverse:
                    extension.grouped_reverse(*args, dr, dy, False)
