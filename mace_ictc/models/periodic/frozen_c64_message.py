# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Optional second message of a complete, local, frozen C64 Lh1/Le3 bilayer.

Only the caller knows about ownership, paging, recording and stress. It
must select this private spec only for a complete dynamic invocation.
"""

from functools import lru_cache

import torch

from . import polynomial
from .csr import _substitute


_COUNTS = (2, 3, 3, 2)
_WIDTH = 10 * 64
_MODES = ("off", "single", "forward", "prefetch64", "prefetch32", "butterfly64", "butterfly32",
          "reduce64", "receiver0", "receiver48")


def _supported(spec, degree):
    p = spec.get("plan", {})
    projection = spec.get("projection", {})
    table = spec.get("radial_table")
    options = getattr(spec.get("polynomial_extension"), "_ictc_polynomial_options", {})
    if (degree not in (3, 5, 7) or p.get("c") != 64 or p.get("xdim") != 256
            or p.get("odim") != 40*64 or p.get("p") != 10 or not p.get("inference_degree_layout")
            or p.get("counts") != dict(enumerate(_COUNTS)) or projection.get("hdim") != 16
            or p.get("bdim") != projection.get("bdim") or spec.get("receiver_compact")
            or spec.get("channel_tile") != 64 or not options.get("interleave_bonds")
            or options.get("warps") != 1 or options.get("tile") != 64 or options.get("degree") != degree
            or any(options.get(flag) for flag in ("native_launch", "directed", "receiver_compact",
                                                  "accumulate_angular", "pack_channel_tail"))
            or not isinstance(table, torch.Tensor) or not table.is_cuda or table.requires_grad
            or table.dtype != torch.float32 or not table.is_contiguous() or table.ndim != 3
            or table.shape[1:] != (degree+1, _WIDTH) or not table.size(0)
            or torch.version.hip or torch.is_autocast_enabled("cuda")):
        return False
    paths = p.get("path_specs", ())
    return (tuple(row[0] for row in paths) == tuple(range(10))
            and tuple((row[1], row[2]) for row in paths) == ((1, 0),)*4 + ((3, 64),)*6
            and sorted(row[-1] for row in paths) == [1, 1, 3, 3, 3, 5, 5, 5, 7, 7])


@torch.no_grad()
def prepare(spec, degree, *, mode="off"):
    """Return a private diagnostic spec, or None to keep the ordinary message."""
    if mode not in _MODES:
        raise ValueError(f"HPX_ORDINARY_C64_MESSAGE must be one of {', '.join(_MODES)}")
    if mode == "off" or not _supported(spec, degree):
        return None
    p, projection = spec["plan"], spec["projection"]
    local = dict(spec, plan=dict(p, csr_accumulator_limit=48))
    if mode.startswith("receiver"):
        from .frozen_c64_receiver import prepare as prepare_receiver

        receiver = prepare_receiver(spec, degree, stash=int(mode.removeprefix("receiver")))
        if receiver is None:
            return None
        local["polynomial_extension"] = polynomial.prepare(local, 1, 64, degree, interleave_bonds=True)
        local["receiver_extension"] = receiver
    elif mode == "reduce64":
        local = prepare(spec, degree, mode="butterfly64")
        ordinary_forward = polynomial.prepare(dict(spec, plan=dict(p, csr_accumulator_limit=48)),
                                              1, 64, degree, interleave_bonds=True)
        local["polynomial_extension"].polynomial_forward = ordinary_forward.polynomial_forward
        local["polynomial_extension"].__name__ += "_reverse_only"
    elif mode == "single":
        if p.get("csr_accumulator_limit") != 48:
            local["polynomial_extension"] = polynomial.prepare(local, 1, 64, degree, interleave_bonds=True)
    else:
        tile = 32 if mode.endswith("32") else 64
        extension = _extension(p["path_specs"], tuple(p["ooffset"].items()), tuple(p["counts"].items()),
                               projection["static_rows"], projection["bdim"], degree, tile,
                               mode.startswith("butterfly"))
        local["channel_tile"] = tile
        local["polynomial_extension"] = _PackedMessage(extension, spec, forward_only=mode == "forward")
    return local


def _pack(table):
    """Permute the frozen FP32 words once, with a float4 head and optional float2/4 tail."""
    rows, orders, width = table.shape
    packed = torch.empty_like(table)
    for begin in range(0, orders, 4):
        end = min(begin+4, orders)
        packed[:, begin:end].view(rows, width, end-begin).copy_(table[:, begin:end].transpose(1, 2))
    return packed


class _PackedMessage:
    """Keep the public table in the spec, and its private read-only layout here."""

    def __init__(self, extension, spec, *, forward_only):
        self._table = spec["radial_table"]
        self._packed = _pack(self._table)
        self._extension = extension
        self.__name__ = extension.__name__ + ("_forward_only" if forward_only else "")
        if forward_only:
            self.polynomial_adjoint = spec["polynomial_extension"].polynomial_adjoint

    def polynomial_forward(self, x, h, w, table, *args):
        if table is not self._table:
            raise ValueError("Frozen message called with a different coefficient table")
        self._extension.polynomial_forward(x, h, w, self._packed, *args)

    def polynomial_adjoint(self, x, h, table, *args):
        if table is not self._table:
            raise ValueError("Frozen adjoint called with a different coefficient table")
        self._extension.polynomial_adjoint(x, h, self._packed, *args)


def _helpers(degree):
    terms = ["low."+field for field in "xyzw"] + ["high."+field for field in "xyzw"[:degree-3]]
    tail = "" if degree == 3 else f",float{degree-3} high"
    code = ["template<bool Derivative>",
            f"__device__ __forceinline__ float2 horner(float r,float4 low{tail}) {{",
            f"float value={terms[-1]},slope=0.0f;"]
    for term in reversed(terms[:-1]):
        code.append("if constexpr(Derivative) slope=fmaf(slope,r,value);")
        code.append(f"value=fmaf(value,r,{term});")
    code.extend(["return make_float2(value,slope);", "}", """
__device__ __forceinline__ float4 harmonic_pack(const float* p) {
    if (reinterpret_cast<uintptr_t>(p)&15) return make_float4(p[0],p[1],p[2],p[3]);
    return __ldg(reinterpret_cast<const float4*>(p));
}
"""])
    return "\n".join(code)


def _harmonics(source, *, reverse):
    array = "H" if reverse else "SH"
    original, packed = [], []
    for block in range(4):
        packed.append(f"const float4 ypack{block}=harmonic_pack({array}+e*16+{4*block});")
    for h in range(16):
        suffix = f" float dh{h}=0.0f;" if reverse else ""
        original.append(f"const float h{h}={array}[e*16+{h}];{suffix}")
        packed.append(f"const float h{h}=ypack{h//4}.{'xyzw'[h%4]};{suffix}")
    return _substitute(source, "\n".join(original), "\n".join(packed))


def _prefetch(source, degree, *, adjoint_tile=None):
    """Issue all vector loads in a small path window before evaluating Horner.

    The original generator has one scope per input degree, then one per
    path. Insert each window in the former, before its first path scope.
    A reverse lane with tile=64 owns both lane and lane+32. Keep those
    partners and the original cotangent contraction order intact.
    """
    reverse = adjoint_tile is not None
    channel = "base" if reverse else "channel"
    halves = adjoint_tile//32 if reverse else 1
    window = 4//halves
    for first, last in ((0, 4), (4, 10)):
        for start in range(first, last, window):
            loads, evaluate = [], []
            for path in range(start, min(last, start+window)):
                for half in range(halves):
                    key = f"{path}_{half}"
                    column = f"{64*path+32*half}+{channel}"
                    loads.append(f"const float4 lo{key}=__ldg(reinterpret_cast<const float4*>(G+row)+{column});")
                    args = f"r,lo{key}"
                    if degree > 3:
                        dtype = f"float{degree-3}"
                        loads.append(f"const {dtype} hi{key}=__ldg(reinterpret_cast<const {dtype}*>"
                                     f"(G+row+{4*_WIDTH})+{column});")
                        args += f",hi{key}"
                    evaluate.append(f"const float2 reg{key}=horner<{'true' if reverse else 'false'}>({args});")
                    if reverse:
                        source = _substitute(source, f"gate_and_slope(G+row+{column},r)", f"reg{key}")
                    else:
                        source = _substitute(source, f"gate_value(G+row+{column},r)", f"reg{key}.x")
            anchor = ("{\nconst float2 gs0=" if reverse else "{\nconst float g=(") + f"reg{start}_0"
            source = _substitute(source, anchor, "\n".join([*loads, *evaluate, anchor]))
    return source


def _angular_reduction(backward, tile):
    """Reuse only the ordinary-compatible 16-component butterfly arithmetic."""
    from ...interfaces.omat_joint_message import _reduce_angular

    # Keep the periodic radial reduction and writer. A full-channel
    # warp owns DH, while two 32-channel warps need atomic adds.
    arithmetic, separator, _ = _reduce_angular(0).partition("#pragma unroll")
    if not separator or arithmetic.count("__shfl_xor_sync") != 16:
        raise RuntimeError("Unexpected 16-component angular reduction")
    writer = "DH[e*16+lane/2]=dh0;" if tile == 64 else "atomicAdd(DH+e*16+lane/2,dh0);"
    original = []
    for h in range(16):
        original.append(f"for(int shift=16;shift>0;shift/=2) dh{h}+=__shfl_down_sync(0xffffffff,dh{h},shift);")
        update = f"DH[e*16+{h}]=dh{h};" if tile == 64 else f"atomicAdd(DH+e*16+{h},dh{h});"
        original.append(f"if(lane==0) {{ {update} }}")
    return _substitute(backward, "\n".join(original), arithmetic + "if(!(lane&1)) " + writer)


def _sources(specs, offsets, counts, rows, bdim, degree, tile, butterfly):
    name, decl, source, backward, binding, functions = polynomial._sources(
        specs, 256, 2560, 64, 10, offsets, counts, rows, 16, bdim, 48, 1, tile, degree, tile == 64)
    source = _substitute(source, polynomial._polynomial_helpers(degree, _WIDTH), _helpers(degree))
    source = _prefetch(_harmonics(source, reverse=False), degree)
    backward = _prefetch(_harmonics(backward, reverse=True), degree, adjoint_tile=tile)
    if tile == 64:
        # Warp-private radius. Preserve the additive contract for seeded dr.
        backward = _substitute(backward, "if(lane==0) atomicAdd(DG+e,dr);", "if(lane==0) DG[e]+=dr;")
    if butterfly:
        backward = _angular_reduction(backward, tile)
    source = _substitute(source, "if(!s.numel()||!x.size(0))return;", """
    TORCH_CHECK(!(reinterpret_cast<uintptr_t>(g.data_ptr<float>())&15),"Unaligned polynomial coefficients");
    if(!s.numel()||!x.size(0))return;""")
    binding = _substitute(binding, "if(!e)return;", f"""
    TORCH_CHECK(table.dim()==3 && table.size(1)=={degree+1} && table.size(2)=={_WIDTH}
        && !(reinterpret_cast<uintptr_t>(table.data_ptr<float>())&15),"Invalid packed polynomial coefficients");
    TORCH_CHECK(e <= ((1LL<<31)-1)*{4//(64//tile)},"C64 adjoint grid exceeds supported size");
    if(!e)return;""")
    label = f"{name}_c64_prefetch_v1" + ("_butterfly" if butterfly else "")
    return label, decl, source + backward + binding, functions


@lru_cache(maxsize=None)
def _extension(*args):
    from torch.utils.cpp_extension import load_inline

    name, decl, cuda, functions = _sources(*args)
    return load_inline(name=name, cpp_sources=decl, cuda_sources=cuda, functions=functions,
                       extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "--ptxas-options=-v"])
