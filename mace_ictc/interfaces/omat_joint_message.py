# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""One receiver traversal and one feature accumulation for all OMat-0 paths.

The largest ordinary degree needs 15*128 path values per receiver. Forward
tiles the receiver dimension to fit all 40 components inside that bound.
Reverse tiles the independent input channels. One 32-channel tile costs
40*32 values per active receiver, leaves full source rows available and
needs no edge/channel tape. Both the half-bond and the receiver-driven
transpose sum cotangents over all active endpoint incidences.
"""
from copy import copy
from functools import lru_cache
from .frozen_policy import compatible, getenv

import torch
import triton
import triton.language as tl

from ..models.generated_cartesian_message import _literal, _sum
from ..models.periodic.adjoint import _columns
from ..models.periodic.message_projection import _components, _store_projected


_COUNTS = (2, 3, 3, 2)
_CHANNELS = 128
_TILE = 32
_COMPONENTS = sum((2*l+1)*p for l, p in enumerate(_COUNTS))
_MAX_DEGREE = max((2*l+1)*p for l, p in enumerate(_COUNTS))


@triton.jit
def _pack4(TABLE, PATHS, OUT, SIZE, WIDTH: tl.constexpr, DEG: tl.constexpr, B: tl.constexpr):
    # Each interval contains a float4 plane followed by a float4, float2
    # or no tail. Reorder the paths and pack the lanes in one pass.
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    row = i // ((DEG+1)*WIDTH)
    local = i % ((DEG+1)*WIDTH)
    column = local // 4 % WIDTH
    order = (local // (4*WIDTH))*4 + local % 4
    if DEG == 5:
        tail = local >= 4*WIDTH
        column = tl.where(tail, (local - 4*WIDTH) // 2, column)
        order = tl.where(tail, 4 + local % 2, order)
    path = tl.load(PATHS + column // 128)
    k = row * (DEG+1) + order
    value = tl.load(TABLE + k * 1280 + path * 128 + column % 128, i < SIZE, 0.)
    tl.store(OUT + i, value, i < SIZE)


def supported(spec, bank):
    plan = spec["plan"]
    return (plan["c"] == _CHANNELS and plan["xdim"] == 4*_CHANNELS
            and plan["p"] == sum(_COUNTS) and plan["odim"] == _COMPONENTS*_CHANNELS
            and spec["projection"]["hdim"] == 16 and bank.degree in (3, 5, 7)
            and len(spec["message_weights"]) == len(_COUNTS)
            and all(w.shape == (_CHANNELS, n*_CHANNELS) and not w.requires_grad
                    for w, n in zip(spec["message_weights"], _COUNTS)))


def _layout(plan):
    result, start = [], 0
    for l, count in enumerate(_COUNTS):
        m = 2*l+1
        paths = [path for path in plan["path_specs"] if path[-1] == m]
        if len(paths) != count or plan["ooffset"][l] != start*_CHANNELS:
            raise ValueError("Unexpected OMat degree layout")
        # The coefficient tables follow path enumeration. The GEMM channels
        # follow the path offsets, which need not be in enumeration order.
        slots = []
        for local, (_, ni, xb, bb, stride, ob, _) in enumerate(paths):
            slot, rem = divmod(ob - start*_CHANNELS, m*_CHANNELS)
            if rem or (xb, ni) not in ((0, 1), (_CHANNELS, 3)):
                raise ValueError("Unexpected OMat angular layout")
            slots.append(slot)
            result.append((l, local, ni, xb, bb, stride, slot, start))
        if sorted(slots) != list(range(count)):
            raise ValueError("Invalid OMat projection channel permutation")
        start += m * count
    return tuple(result)


def _merged_horner(gates, begin, end, derivative, mode):
    """Read the common low four coefficients outside the degree branches.

    The two cubic halves each have a four-word row. Quartics and exact
    seventh-degree cells use the same low layout, with a one- or four-word
    tail. The last three steps are identical, including the order of the
    simultaneous derivative recurrence.
    """
    rs = range(begin,end)
    lines = [f"{'float2' if derivative else 'float'} rg{p};" for p in rs]
    lines.append("{")
    lines.append("const int shift=(address>=0x40000000LL && r>=0.f) ? 1 : 0;")
    head, middle, tail, finish = [], [], [], []
    for p in rs:
        width, row, col = gates[p]
        lines.append(f"const float* row{p}={row};")
        lines.append(f"const int col{p}={col};")
        head.append(f"const float4 base{p}=coefficient(reinterpret_cast<const float4*>(row{p})"
                    f"+shift*{width}+col{p});")
        middle.append(f"const float q{p}=coefficient(row{p}+{4*width}+col{p});")
        tail.append(f"const float4 a{p}=coefficient(reinterpret_cast<const float4*>(row{p})"
                    f"+{width}+col{p});")
    # Store v and d for the high polynomial a4+u*(a5+u*(a6+u*a7)).
    for p in rs:
        lines.append(f"float top{p}=0.f, slope{p}=0.f;")
        middle.append(f"top{p}=q{p};")
        tail.extend([f"const float t{p}=fmaf(a{p}.w,r,a{p}.z);",
                     f"const float s{p}=fmaf(t{p},r,a{p}.y);",
                     f"top{p}=fmaf(s{p},r,a{p}.x);"])
        if derivative:
            tail.append(f"slope{p}=fmaf(fmaf(a{p}.w,r,t{p}),r,s{p});")
        finish.append("{")
        finish.append(f"float v=fmaf(top{p},r,base{p}.w);")
        if derivative:
            finish.append(f"float d=fmaf(slope{p},r,top{p});")
        for field in "zyx":
            if derivative:
                finish.append("d=fmaf(d,r,v);")
            finish.append(f"v=fmaf(v,r,base{p}.{field});")
        finish.extend([f"rg{p}=" + ("make_float2(v,d);" if derivative else "v;"), "}"])
    top = ["if (reduced) {", *middle, "} else if (address<0x40000000LL) {", *tail, "}"]
    lines.extend(head+top if mode==1 else top+head)
    return [*lines,*finish,"}"]


def _emit(layout, columns, receivers, vector_v, policy="inline", reduced="reduced", contract=False,
          defer=0, window=10, group=128, shared=None, unified=False, pipeline=0, late=False, stash=-1, stf=None,
          seeded=False, merged=0, scalar_tail=False):
    """Emit the same sparse angular forms in the two endpoint directions."""
    forward, adjoint, initialize, store, gather = [], [], [], [], []
    directed = receivers in (1, 4, 5, 6)
    if seeded:
        gather.append("const float alpha=SEED ? float(SEED[row*seed_stride]) : 1.f;")
    if receivers == 3:
        gather.append("__shared__ volatile float seeds[4][40][32];")
    all_gates, reverse_at, gate_rows = [], [], []
    loaded = set()
    stashed, loaded_p, loaded_h = {}, set(), set()
    constants = {}
    for p, (l, local, ni, xb, bb, stride, slot, start) in enumerate(layout):
        m = 2*l+1
        odd = (l + (ni-1)//2) % 2
        paths = _COUNTS[l]
        width = paths * _CHANNELS
        gate_width = (sum(_COUNTS) if unified else paths) * group
        bank = "plane" if group == 128 else f"(plane + (c/{group})*planes)"
        gate = (f"table{0 if unified else l} + {bank}*{gate_width}, "
                f"{(p if unified else local)*group} + (c&{group-1}), r")
        all_gates.append((gate_width, gate))
        gate_rows.append((gate_width,f"table{0 if unified else l} + {bank}*{gate_width}",
                          f"{(p if unified else local)*group} + (c&{group-1})"))
        g = f"rg{p}" if policy == "prefetch" else f"gate<{gate_width}>({gate}, {reduced})"
        w = f"rg{p}" if policy == "prefetch" else f"gate_slope<{gate_width}>({gate}, {reduced})"
        forward.extend(["{", f"const float g = {g}" + (" * sign;" if odd else ";")])
        reverse_at.append(len(adjoint))
        adjoint.extend(["{", f"const float2 w = {w};",
                        "float dg = 0.f;"])
        bid = xb // _CHANNELS
        store.append(f"if (only < 0 || only == {l}) {{")
        # A receiver may first accumulate uncontracted X_i Y_h moments
        # and only then apply the fixed angular map. Choose which path
        # families benefit by balancing subexpression reuse and live state.
        pairs = [sorted({h for k in range(m) for h, _ in columns[bb+i*stride+k]}) for i in range(ni)]
        deferred = ((defer==1 and ni==1) or (defer==2 and sum(map(len,pairs)) <= 3*m) or defer==3)
        scaled = defer==5 or (defer==4 and ni==1)
        if scaled:
            for i in range(ni):
                forward.append(f"const float gx{i}=x{bid+i}*g;")
        if deferred:
            for i, harmonics in enumerate(pairs):
                forward.append(f"const float gx{i}=x{bid+i}*g;")
                for h in harmonics:
                    acc = f"moment{p}_{i}_{h}"
                    initialize.append(f"float {acc}=0.f;")
                    forward.append(f"{acc} += gx{i}*h{h};")
        for k in range(m):
            value = f"a{p}_{k}"
            if deferred:
                factors=[f"{_literal(a)}*moment{p}_{i}_{h}" for i in range(ni)
                         for h,a in columns[bb+i*stride+k]]
                store.append(f"const float {value}={_sum(factors)};")
            else:
                initialize.append(f"float {value} = 0.f;")
                factors = []
                for i in range(ni):
                    coeff = columns[bb+i*stride+k]
                    if coeff:
                        basis = _sum([f"{_literal(a)}*h{h}" for h, a in coeff])
                        if shared is not None:
                            # A path's fixed angular factors depend only on
                            # the edge and are identical across all channels.
                            index = shared.setdefault(basis,len(shared))
                            tail = scalar_tail and index == 64
                            basis = "broadcast16" if tail else f"broadcast{index//4}.{'xyzw'[index%4]}"
                            group_id = index//4
                            if late and group_id not in loaded:
                                forward.append("broadcast16=tail_angle[warp][slot];" if tail else
                                               f"broadcast{group_id}=angle_read(angles[warp][{group_id}]+slot);")
                                loaded.add(group_id)
                        if scaled:
                            forward.append(f"{value}=fmaf(gx{i},{basis},{value});")
                        else:
                            factors.append(f"x{bid+i}*({basis})")
                if factors:
                    forward.append(f"{value} += ({_sum(factors)}) * g;")
            offset = (k*paths+slot)
            store.append(f"out[(only < 0 ? {start*_CHANNELS}*rows : 0) + "
                         f"row*{m*width} + {offset*_CHANNELS} + c] = {value};")
            if receivers:
                addr = f"{start*_TILE}*rows + row*{m*paths*_TILE} + {offset*_TILE} + lane"
                if receivers >= 4:
                    addr = f"({start}*rows + row*{m*paths} + {offset})*pitch + channel"
                if receivers == 3:
                    seed = f"seeds[threadIdx.x/32][{start+offset}][lane]"
                    gather.append(f"{seed} = V[{addr}];")
                else:
                    seed = f"seed{p}_{k}"
                    scale = "alpha*" if seeded else ""
                    gather.append(f"const float {seed} = {scale}V[{addr}];")
                parity = "sign*" if odd else ""
                adjoint.append(f"const float v{k} = {parity}{seed};")
                if receivers in (2, 3):
                    opposite = "-sign*" if odd else ""
                    addr = f"{start*_TILE}*rows + s*{m*paths*_TILE} + {offset*_TILE} + lane"
                    adjoint.append(f"const float u{k} = s<rows ? {opposite}V[{addr}] : 0.f;")
            else:
                for atom, name, sign in (("t", "v", ""), ("s", "u", "-" if odd else "")):
                    base = f"{start*_TILE}*rows + {atom}*{m*paths*_TILE}"
                    if vector_v and slot<2:
                        addr = f"V + {base} + {k*paths*_TILE}"
                        value = f"reinterpret_cast<const float2*>({addr})[lane].{'xy'[slot]}"
                    else:
                        value = f"V[{base} + {offset*_TILE} + lane]"
                    adjoint.append(f"const float {name}{k} = {atom} < rows ? {sign}{value} : 0.f;")
        store.append("}")
        forward.append("}")
        if contract:
            # P[i,h]=sum_k V[k] C[i,h,k] is constant over all incidences
            # of this receiver. Reuse it in all three adjoints. Only the
            # odd-harmonic sign depends on which endpoint is the receiver.
            sign = "sign*" if odd else ""
            adjoint.append(f"const float g={sign}w.x;")
            for i in range(ni):
                terms = {}
                for k in range(m):
                    rows = columns if stf is None else stf.columns
                    for h, coefficient in rows[bb+i*stride+k]:
                        terms.setdefault(h, []).append((coefficient,k))
                if not terms:
                    continue
                names = {h: f"p{p}_{i}_{h}" for h in terms}
                for h, coefficients in terms.items():
                    expr = _sum([f"{_literal(a)}*seed{p}_{k}" for a,k in coefficients])
                    if stash >= 0 and h//4 not in loaded_h:
                        adjoint.append(f"vh{h//4}=angle_read(&hpack[k][{h//4}]);")
                        loaded_h.add(h//4)
                    if stf is not None:
                        negative = _sum([f"{_literal(-a)}*seed{p}_{k}" for a,k in coefficients])
                        if expr in constants:
                            names[h] = constants[expr]
                            continue
                        if negative in constants:
                            names[h] = f"(-{constants[negative]})"
                            continue
                    if len(stashed) < stash or expr in stashed:
                        pos = stashed.setdefault(expr, len(stashed))
                        names[h] = f"vp{pos//4}.{'xyzw'[pos%4]}"
                        if pos//4 not in loaded_p:
                            adjoint.append(f"vp{pos//4}=angle_read(pbank[{pos//4}]+threadIdx.x);")
                            loaded_p.add(pos//4)
                    else:
                        gather.append(f"const float {names[h]}={expr};")
                    if stf is not None:
                        constants[expr] = names[h]
                dot = _sum([f"vh{h//4}.{'xyzw'[h%4]}*{name}" if stash>=0 else f"h{h}*{name}"
                            for h, name in names.items()])
                adjoint.extend(["{", f"const float z={dot};", f"ds{bid+i} += z*g;",
                                f"dg += z*xs{bid+i};", f"const float wx=g*xs{bid+i};"])
                for h, name in names.items():
                    adjoint.append(f"dh{h} += wx*{name};")
                adjoint.append("}")
            adjoint.extend([f"dr=fmaf(dg,{sign}w.y,dr);", "}"])
            continue
        for i in range(ni):
            terms = [(k, columns[bb+i*stride+k]) for k in range(m) if columns[bb+i*stride+k]]
            if not terms:
                continue
            adjoint.append("{")
            for k, coeff in terms:
                expr = _sum([f"{_literal(a)}*h{h}" for h, a in coeff])
                adjoint.append(f"const float b{k} = {expr};")
            terms_by_endpoint = (("s", "v"),) if directed else (("s", "v"), ("t", "u"))
            for atom, value in terms_by_endpoint:
                expr = _sum([f"b{k}*{value}{k}" for k, _ in terms])
                adjoint.append(f"const float z{atom} = {expr};")
                adjoint.append(f"d{atom}{bid+i} += z{atom} * w.x;")
            dg = _sum([f"x{a}{bid+i}*z{a}" for a, _ in terms_by_endpoint])
            adjoint.append(f"dg += {dg};")
            if receivers == 6:
                adjoint.append(f"const float wx = w.x * xs{bid+i};")
            for k, coeff in terms:
                db = _sum([f"x{a}{bid+i}*{v}{k}" for a, v in terms_by_endpoint])
                if receivers == 6:
                    adjoint.append(f"const float db{k} = wx * v{k};")
                else:
                    adjoint.append(f"const float db{k} = w.x * ({db});")
                for h, a in coeff:
                    adjoint.append(f"dh{h} += {_literal(a)}*db{k};")
            adjoint.append("}")
        adjoint.extend(["dr = fmaf(dg, w.y, dr);", "}"])
    def setup(derivatives, begin, end):
        if merged:
            return _merged_horner(gate_rows,begin,end,derivatives,merged)
        dtype, function = ("float2", "gate_slope") if derivatives else ("float", "gate")
        lines = [f"{dtype} rg{p};" for p in range(begin,end)]
        lines.append("if (CUBIC && address>=0x40000000LL) {")
        for p in range(begin,end):
            width, args=all_gates[p]
            value = f"cubic<{width},{'true' if derivatives else 'false'}>({args}, address)"
            lines.append(f"rg{p} = {value}" + (";" if derivatives else ".x;"))
        for use_short in ("true", "false"):
            lines.append("} else if (reduced) {" if use_short == "true" else "} else {")
            for p in range(begin,end):
                width, args=all_gates[p]
                if p<pipeline:
                    result = f"polynomial<{width},{'true' if derivatives else 'false'},true>"
                    tail = ";" if derivatives else ".x;"
                    lines.append(f"rg{p} = {result}({args}, {use_short}, prefetched+{128*p}){tail}")
                else:
                    lines.append(f"rg{p} = {function}<{width}>({args}, {use_short});")
        return [*lines, "}"]

    if stash > 0:
        # Each lane writes its own precontracted cotangent once and
        # fetches a local vector only as the corresponding path starts.
        # The remaining paths live in registers throughout the CSR row.
        gather.append(f"__shared__ float4 pbank[{stash//4}][REVERSE_TILE];")
        expressions = [*stashed, *(["0.f"] * ((-len(stashed))%4))]
        for j in range(0, len(expressions), 4):
            values = ",".join(expressions[j:j+4])
            gather.append(f"pbank[{j//4}][threadIdx.x]=make_float4({values});")
    if policy == "prefetch":
        forward = setup(False,0,len(all_gates)) + forward
        for start in reversed(range(0,len(all_gates),window)):
            index=reverse_at[start]
            adjoint[index:index]=setup(True,start,min(start+window,len(all_gates)))
    return tuple("\n".join(part) for part in (initialize, forward, store, gather, adjoint))


def _reduce_angular(receivers, merge=False):
    """Reduce 16 harmonics across 32 channels in parallel with one result per lane pair."""
    # At each butterfly step a lane keeps one half of its component rows
    # and sends the others to the partner that accumulates them. This uses
    # the same 16,8,4,2,1 channel reduction order as a lane-zero sum.
    lines = []
    for half in (8, 4, 2, 1):
        for i in range(half):
            lines.extend(["{", f"const bool upper = lane & {2*half};",
                          f"const float keep = upper ? dh{i+half} : dh{i};",
                          f"const float send = upper ? dh{i} : dh{i+half};",
                          f"dh{i} = keep + __shfl_xor_sync(0xffffffff,send,{2*half});", "}"])
    lines.extend(["dh0 += __shfl_xor_sync(0xffffffff,dh0,1);",
                  "#pragma unroll",
                  "for (int shift=16; shift>0; shift>>=1) {",
                  "    dr += __shfl_down_sync(0xffffffff,dr,shift);", "}"])
    if receivers in (1, 4, 5, 6):
        # The even lanes hold h=lane/2. Undo the half-bond parity only
        # after channel reduction, once per contributed harmonic.
        if receivers == 4:
            lines.append("if (ORIENTED && (arc&1) && ((lane>=2 && lane<8) || lane>=18)) dh0=-dh0;")
        if merge:
            lines.extend(["if (blockDim.x>32) {",
                          "    if (!(lane&1)) batch_h[threadIdx.x/32][16*k+lane/2]=dh0;",
                          "    if (!lane) batch_r[threadIdx.x/32][k]=dr;",
                          "} else {"])
        lines.extend(["if (!(lane&1)) atomicAdd(DH+e*16+lane/2,dh0);",
                      "if (!lane) atomicAdd(DR+e,dr);"])
        if merge:
            lines.append("}")
    else:
        lines.extend(["if (!(lane&1)) DH[e*16+lane/2] += dh0;",
                      "if (!lane) DR[e]+=dr;"])
    return "\n".join(lines)


def _share_angles(shared, late=False, scalar_tail=False):
    """Load one harmonic row per lane and lay out shared packs for broadcasts."""
    if shared is None:
        # A/B control: same CSR and shared-memory scheduling, no CG map.
        values = [f"h{i}" for i in range(16)]
        names = [f"const float h{i}=broadcast{i//4}.{'xyzw'[i%4]};" for i in range(16)]
    else:
        values = list(shared)
        names = []
    values += ["0.f"] * (-len(values) % 4)
    packs = len(values)//4
    lines = ["const float* a=H+id*16;"]
    for i in range(4):
        scalar = ",".join(f"a[{i*4+j}]" for j in range(4))
        lines.append(f"const float4 y{i}=(reinterpret_cast<uintptr_t>(a)&15) ? make_float4({scalar}) "
                     f": geometry(reinterpret_cast<const float4*>(a)+{i});")
    for i in range(16):
        value = f"y{i//4}.{'xyzw'[i%4]}"
        if 1 <= i <= 3 or 9 <= i <= 15:
            value = f"(ORIENTED && (edge&1) ? -{value} : {value})"
        lines.append(f"const float h{i}={value};")
    loads = []
    for i in range(packs):
        if scalar_tail and i == 16:
            lines.append(f"tail_angle[warp][lane]={values[64]};")
            loads.append("float broadcast16;")
            continue
        args = ",".join(values[4*i:4*i+4])
        lines.append(f"angles[warp][{i}][lane]=make_float4({args});")
        loads.append(f"float4 broadcast{i};" if late else f"const float4 broadcast{i}=angles[warp][{i}][slot];")
    return max(1,packs), "\n".join(lines), "\n".join(loads+names)


def _block_forward(shared, inputs, forward, late=False):
    """One receiver per CTA. Its four warps share each sparse angular map."""
    packs, stage, angular = _share_angles(shared, late=late)
    return f"""
    constexpr int warp=0;
    const int lane=threadIdx.x%32;
    __shared__ float4 angles[1][{packs}][32];
    __shared__ int64_t sender[32], location[32];
    __shared__ float sample[32], parity[32];
    for (int64_t first=ptr[dst]; first<end; first+=32) {{
        const int count=end-first<32 ? int(end-first) : 32;
        if (threadIdx.x<32) {{
            int64_t edge, bank;
            load_window<ORDER&1>(arcs+first,J,count,lane,edge,bank);
            const int64_t id=edge>>1;
            if (bank<0) {{
                sender[lane]=-1;
            }} else {{
                sender[lane]=geometry(((edge&1) ? T : S)+id);
                location[lane]=REDUCED ? int64_t(offsets[bank]) : bank*(DEG+1);
                sample[lane]=geometry(R+id);
                parity[lane]=!ORIENTED && (edge&1) ? -1.f : 1.f;
                {stage}
            }}
        }}
        __syncthreads();
        #pragma unroll 1
        for (int slot=0; slot<count; ++slot) {{
            const int64_t src=sender[slot];
            if (src<0) continue;
            const int64_t address=location[slot];
            const bool reduced=REDUCED && address<0;
            const int64_t plane=plane_offset(address);
            const float r=sample[slot], sign=parity[slot];
            {angular}
            {inputs}
            {forward}
        }}
        __syncthreads();
    }}"""


_PIPELINE = r"""
// Each thread fills only its own slot. The two buffers hold the four
// leading polynomial coefficients of consecutive incidences. A negative
// PIPE instead asks for an L1 hint without staging any coefficients.
constexpr int STRIDE = PIPE>0 ? PIPE*128 : 128;
__device__ __forceinline__ void pipe_load(const float* table, int64_t address, int c,
                                          float4* target, bool valid) {
    if (valid && (!CUBIC || address<0x40000000LL)) {
        const float4* row=reinterpret_cast<const float4*>(table+1280*plane_offset(address));
        if constexpr (PIPE<0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__>=800
            const int lane=threadIdx.x&31;
            const int group=c&~31;
            const float4* p=row+group+128*(lane/4)+8*(lane%4);
            asm volatile ("prefetch.global.L1 [%0];" :: "l"(p));
            if (lane<8) asm volatile ("prefetch.global.L1 [%0];" :: "l"(p+8*128));
#endif
        } else {
            #pragma unroll
            for (int p=0;p<PIPE;++p) {
                const float4* source=row+p*128+c;
                float4* out=target+p*128;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__>=800
                const unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(out));
                asm volatile ("cp.async.cg.shared.global [%0], [%1], 16;"
                              :: "r"(dst), "l"(source) : "memory");
#else
                *out=*source;
#endif
            }
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__>=800
    if constexpr (PIPE>0) asm volatile ("cp.async.commit_group;" ::: "memory");
#endif
}
__device__ __forceinline__ void pipe_wait(bool more) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__>=800
    if constexpr (PIPE>0) {
        if (more) asm volatile ("cp.async.wait_group 1;" ::: "memory");
        else asm volatile ("cp.async.wait_group 0;" ::: "memory");
    }
#endif
}
struct Code {int64_t arc,address;};
__device__ __forceinline__ Code schedule_edge(int64_t j, int64_t end, const int64_t* arcs,
                                              const int32_t* J, const int32_t* offsets) {
    if (j>=end) return {-1,0};
    const int64_t arc=geometry(arcs+j), id=geometry(J+(arc>>1));
    return id<0 ? Code{-1,0} : Code{arc,int64_t(offsets[id])};
}
"""


def _queued_forward(angular, inputs, forward):
    return f"""
    __shared__ float4 queued[2*STRIDE];
    float4* pending=queued+threadIdx.x;
    const int64_t first=ptr[dst];
    Code code=schedule_edge(first,end,arcs,J,offsets);
    pipe_load(table0,code.address,c,pending,code.arc>=0);
    #pragma unroll 1
    for (int64_t j=first; j<end; ++j) {{
        const int64_t arc=code.arc, address=code.address;
        const float4* prefetched=pending;
        pending=queued+threadIdx.x+((j-first+1)&1)*STRIDE;
        code=schedule_edge(j+1,end,arcs,J,offsets);
        pipe_load(table0,code.address,c,pending,code.arc>=0);
        pipe_wait(code.arc>=0 && (!CUBIC || code.address<0x40000000LL));
        if (arc<0) continue;
        const int64_t e=arc>>1;
        const bool reduced=REDUCED && address<0;
        const int64_t plane=plane_offset(address);
        const int64_t src=geometry(((arc&1) ? T : S)+e);
        const float sign=(arc&1) ? -1.f : 1.f;
        const float r=geometry(R+e);
        {angular}
        {inputs}
        {forward}
    }}
    pipe_wait(false);
"""


def _receiver_loop(angular, inputs, forward, staging, shared, pipeline):
    if pipeline:
        return _queued_forward(angular, inputs, forward)
    if staging in (3, 5, 7):
        return _block_forward(shared, inputs, forward,late=staging==7)
    if not staging:
        return f"""
    for (int64_t j=ptr[dst]; j<end; ++j) {{
        const int64_t arc=geometry(arcs+j), e=arc>>1;
        const int64_t bank=geometry(J+e);
        if (bank<0) continue;
        const int64_t address=REDUCED ? int64_t(offsets[bank]) : bank*(DEG+1);
        const bool reduced=REDUCED && address<0;
        const int64_t plane=plane_offset(address);
        const int64_t src=geometry(((arc&1) ? T : S)+e);
        const float sign=(arc&1) ? -1.f : 1.f;
        const float r=geometry(R+e);
        {angular}
        {inputs}
        {forward}
    }}"""
    # Each warp loads one contiguous run of CSR arcs. Lane shuffles
    # broadcast metadata in the original or locally sorted order.
    # Optional harmonic staging uses
    # 4 warps * 16 harmonics * 32 slots, independent of graph size.
    reserve = stage = sync = ""
    if staging == 2:
        reserve = "__shared__ float staged[4][16][32]; const int warp=threadIdx.x/32;"
        stage = "\n".join(f"staged[warp][{i}][lane]=geometry(H+id*16+{i});" for i in range(16))
        angular = "\n".join(f"const float h{i}=staged[warp][{i}][slot];" for i in range(16))
        sync = "__syncwarp();"
    if staging in (4, 6):
        packs, stage, angular = _share_angles(shared,late=staging in (6,7))
        reserve = f"__shared__ float4 angles[4][{packs}][32]; const int warp=threadIdx.x/32;"
        sync = "__syncwarp();"
    return f"""
    {reserve}
    const int lane=threadIdx.x%32;
    for (int64_t first=ptr[dst]; first<end; first+=32) {{
        int64_t code=-1, location=0, sender=0;
        float xlocal=0.f;
        const int count=end-first < 32 ? int(end-first) : 32;
        int64_t edge, bank;
        load_window<ORDER&1>(arcs+first,J,count,lane,edge,bank);
        if (bank>=0) {{
            const int64_t id=edge>>1;
            code=edge;
            location=REDUCED ? int64_t(offsets[bank]) : bank*(DEG+1);
            sender=geometry(((edge&1) ? T : S)+id);
            xlocal=geometry(R+id);
            {stage}
        }}
        {sync}
        #pragma unroll 1
        for (int slot=0; slot<count; ++slot) {{
            const int64_t arc=__shfl_sync(0xffffffff,code,slot);
            if (arc<0) continue;
            const int64_t e=arc>>1;
            const int64_t address=__shfl_sync(0xffffffff,location,slot);
            const bool reduced=REDUCED && address<0;
            const int64_t plane=plane_offset(address);
            const int64_t src=__shfl_sync(0xffffffff,sender,slot);
            const float sign=!ORIENTED && (arc&1) ? -1.f : 1.f;
            const float r=__shfl_sync(0xffffffff,xlocal,slot);
            {angular}
            {inputs}
            {forward}
        }}
        {sync}
    }}"""


def _staged_reverse(gather, endpoints, zeros, adjoint, scatter, receivers, pipeline, stash, stf, merge=False):
    """One block owns one receiver. All lanes reuse a common batch of angles."""
    angular = "\n".join(f"const float h{i}=angles[k][{i}];" for i in range(16))
    hstorage = "__shared__ float angles[32][17];"
    hwrite = """angles[slot][m]=a.x; angles[slot][m+1]=a.y;
                angles[slot][m+2]=a.z; angles[slot][m+3]=a.w;"""
    if stash >= 0:
        angular = "float4 vh0, vh1, vh2, vh3;\n" + "\n".join(f"float4 vp{i};" for i in range(stash//4))
        hstorage = "__shared__ float4 hpack[32][4];"
        hwrite = """
                float4 b=a;
                if (ORIENTED && (arc&1)) {
                    // Odd degrees occupy indices [1,4) and [9,16).
                    if (m==12) b.x=-b.x;
                    if (m!=4) { b.y=-b.y; b.z=-b.z; b.w=-b.w; }
                }
                hpack[slot][m/4]=b;"""
    transform = ""
    if stf is not None:
        from .omat_cartesian_stf import expressions
        def addr(j):
            return f"hpack[lane][{j//4}].{'xyzw'[j%4]}" if stash>=0 else f"angles[lane][{j}]"
        begin = 16-len(stf.transform)
        fetch = "\n".join(f"const float h{j}={addr(j)};" for j in range(begin,16))
        result = expressions(stf.transform, "h")
        write = "\n".join(f"{addr(begin+j)}={expr};" for j,expr in enumerate(result))
        transform = f"""
        if (threadIdx.x < count && edge[lane]>=0) {{
            {fetch}
            {write}
        }}
        __syncthreads();"""
    combine = partial = ""
    if merge:
        # Each warp contributes one FP32 cotangent per harmonic and bond.
        # A batch has at most 32 incidences and never spills to an edge tape.
        partial = """
    __shared__ float batch_h[REVERSE_TILE/32][32*16], batch_r[REVERSE_TILE/32][32];
"""
        combine = """
        if (blockDim.x>32) {
            for (int j=threadIdx.x; j<count*16; j+=blockDim.x) {
                const int64_t arc=edge[j/16];
                if (arc<0) continue;
                float v=batch_h[0][j]+batch_h[1][j];
                if constexpr (REVERSE_TILE==128) v+=batch_h[2][j]+batch_h[3][j];
                atomicAdd(DH+(arc>>1)*16+(j%16),v);
            }
            const int j=threadIdx.x;
            if (j<count && edge[j]>=0) {
                float v=batch_r[0][j]+batch_r[1][j];
                if constexpr (REVERSE_TILE==128) v+=batch_r[2][j]+batch_r[3][j];
                atomicAdd(DR+(edge[j]>>1),v);
            }
            __syncthreads();
        }
"""
    storage = prime = step = ""
    if pipeline:
        storage = "__shared__ float4 queued[2*STRIDE];"
        prime = ("pipe_load(table0,edge[0]>=0 ? location[0] : 0,c,queued+threadIdx.x,edge[0]>=0);")
        step = """
            const float4* prefetched=queued+threadIdx.x+(k&1)*STRIDE;
            const bool valid=k+1<count && edge[k+1]>=0;
            const int64_t future=valid ? location[k+1] : 0;
            pipe_load(table0,future,c,queued+threadIdx.x+((k+1)&1)*STRIDE,valid);
            pipe_wait(valid && (!CUBIC || future<0x40000000LL));
"""
    return f"""
    const int64_t row=blockIdx.x;
    const int lane=threadIdx.x%32;
    // A full path page has all 128 channels even when the launch visits
    // one channel slab at a time. Tiny owner prefixes retain 32-channel
    // pages, with gridDim.y=1 and the original global input offset.
    const int channel=threadIdx.x+(REVERSE_TILE==128 ? 0 : blockIdx.y*blockDim.x);
    const int pitch=blockDim.x*(REVERSE_TILE==128 ? 1 : gridDim.y);
    const int c=tile*32+channel;
    const int64_t dst=start+row;
    const int64_t end=ptr[dst+1];
    __shared__ int64_t edge[32], location[32], sender[32];
    __shared__ float local[32];
    {hstorage}
    {partial}
    {storage}
    {gather}
    for (int64_t begin=ptr[dst]; begin<end; begin+=32) {{
        const int count=end-begin < 32 ? int(end-begin) : 32;
        if (threadIdx.x < 32) {{
            int64_t arc, bank;
            load_window<ORDER&2>(arcs+begin,J,count,lane,arc,bank);
            const int64_t e=arc>>1;
            edge[lane]=bank<0 ? -1 : arc;
            if (bank>=0) {{
                location[lane]=REDUCED ? int64_t(offsets[bank]) : bank*(DEG+1);
                sender[lane]=geometry(((arc&1) ? T : S)+e);
                local[lane]=geometry(R+e);
            }}
        }}
        __syncthreads();
        {prime}
        // Coalesced float4 loads. Four threads cooperate on each SH row.
        for (int i=threadIdx.x; i<count*4; i+=blockDim.x) {{
            const int slot=i/4, m=(i%4)*4;
            const int64_t arc=edge[slot];
            if (arc>=0) {{
                const float* h=H+(arc>>1)*16+m;
                const float4 a=(reinterpret_cast<uintptr_t>(h)&15)
                    ? make_float4(h[0],h[1],h[2],h[3])
                    : geometry(reinterpret_cast<const float4*>(h));
                {hwrite}
            }}
        }}
        __syncthreads();
        {transform}
        #pragma unroll 1
        for (int k=0; k<count; ++k) {{
            {step}
            const int64_t arc=edge[k];
            if (arc<0) continue;
            const int64_t e=arc>>1, address=location[k], s=sender[k];
            const bool reduced=REDUCED && address<0;
            const int64_t plane=plane_offset(address);
            const float sign=!ORIENTED && (arc&1) ? -1.f : 1.f;
            const float r=local[k];
            {angular}
            {endpoints}
            {zeros}
            float dr=0.f;
            {adjoint}
            {scatter}
            {_reduce_angular(receivers,merge)}
        }}
        __syncthreads();
        {combine}
    }}
"""


def _source(layout, columns, degree, vector, receivers, streaming, l2_gates, adaptive, schedule,
            staging, vector_v, contract, defer, window, blocks, cubic_planes, group, paired, unified, pipeline, thirds,
            stash=-1, stf=None, seeded=False, reverse_tile=128, oriented=False, merged=0, order=0, merge=False,
            forward_residency=False):
    if forward_residency:
        from .omat_forward_schedule import angular_layout

        # Also protect direct code generation. A padded 32-lane sort or
        # an extra angular field cannot use the 30-slot shared arrays.
        forward_residency = (staging == 6 and schedule == "prefetch" and adaptive == 4
                             and not order and not pipeline and not defer and angular_layout(layout, columns))
    if merge and (receivers!=4 or reverse_tile not in (64,128) or pipeline):
        raise ValueError("Combined edge adjoints require 64 or 128 active channels")
    if order and (order not in (1,2,3) or staging not in (6,7) or receivers!=4 or pipeline):
        raise ValueError("Local bank order requires a staged receiver traversal")
    if merged and (merged not in (1,2) or degree!=7 or not vector or adaptive!=4 or
                   cubic_planes!=8 or paired or pipeline or thirds or schedule!="prefetch"):
        raise ValueError("Merged Horner requires vector quartic, split cubic and original cells")
    if oriented:
        if receivers!=4 or staging not in (6,7) or stash<0 or not contract or pipeline:
            raise ValueError("Incidence orientation requires staged harmonics and adjoint")
        # A single sign can move from every gate of a path to its angular
        # coordinates iff the entire map has the required harmonic parity.
        for ell, _, ni, _, bb, stride, _, _ in layout:
            expected = bool((ell+(ni-1)//2)%2)
            for matrix in ((columns,) if stf is None else (columns,stf.columns)):
                for i in range(ni):
                    for k in range(2*ell+1):
                        for h, _ in matrix[bb+i*stride+k]:
                            if not 0<=h<16 or (1<=h<4 or h>=9)!=expected:
                                raise ValueError("Unexpected harmonic parity in OMat projection")
    shared = {} if staging in (3, 4, 6, 7) else None
    if schedule == "edge":
        initialize, short_f, store, gather, short_b = _emit(
            layout, columns, receivers, vector_v, reduced="true", contract=contract, defer=defer, group=group,
            shared=shared, unified=unified, late=staging in (6,7))
        _, full_f, _, _, full_b = _emit(layout, columns, receivers, vector_v, reduced="false",
                                         contract=contract, defer=defer, group=group,shared=shared, unified=unified,
                                         late=staging in (6,7))
        forward = f"if (reduced) {{\n{short_f}\n}} else {{\n{full_f}\n}}"
        adjoint = f"if (reduced) {{\n{short_b}\n}} else {{\n{full_b}\n}}"
    else:
        initialize, forward, store, gather, adjoint = _emit(
            layout, columns, receivers, vector_v, policy=schedule, contract=contract, defer=defer,
            window=window, group=group,shared=shared, unified=unified,pipeline=pipeline,late=staging in (6,7),
            stash=stash,stf=stf,seeded=seeded,merged=merged,scalar_tail=forward_residency)
    angular = "\n".join(f"const float h{i}=H[e*16+{i}];" for i in range(16))
    if streaming:
        # Read coordinate and harmonic rows as evict-first streams. Retain
        # the ordinary caching policy on repeatedly visited node X and V.
        chunks = [f"const float4 y{i}=geometry(reinterpret_cast<const float4*>(H)+e*4+{i});"
                  for i in range(4)]
        angular = "\n".join(chunks + [f"const float h{i}=y{i//4}.{'xyzw'[i%4]};" for i in range(16)])
    inputs = "\n".join(f"const float x{i}=X[src*512+{i*128}+c];" for i in range(4))
    atoms = ("s",) if receivers else ("s", "t")
    endpoints = "\n".join(f"const float x{a}{i}=X[{a}*512+{i*128}+c]; float d{a}{i}=0.f;"
                          for a in atoms for i in range(4))
    scatter = "\n".join(f"atomicAdd(DX+{a}*512+{i*128}+c,d{a}{i});"
                        for a in atoms for i in range(4))
    center = center_scatter = ""
    if receivers in (2, 3):
        center = "\n".join(f"const float xt{i}=X[row*512+{i*128}+c]; float dt{i}=0.f;"
                           for i in range(4))
        center_scatter = "\n".join(f"atomicAdd(DX+row*512+{i*128}+c,dt{i});" for i in range(4))
    zeros = "\n".join(f"float dh{i}=0.f;" for i in range(16))
    reverse = f"""
    const int64_t row=int64_t(blockIdx.x)*4 + threadIdx.x/32;
    if (row>=(RECEIVERS ? rows : edges)) return;
    const int lane=threadIdx.x%32, c=tile*32+lane;
    {gather}
    {center}
    // A receiver warp holds one cotangent row for all of its neighbors.
    // The half-bond traversal instead uses both endpoint cotangents once.
    const int64_t begin=RECEIVERS ? ptr[row] : row, end=RECEIVERS ? ptr[row+1] : row+1;
    for (int64_t j=begin; j<end; ++j) {{
        const int64_t arc=RECEIVERS ? geometry(arcs+j) : 2*j, e=arc>>1;
        const int64_t bank=geometry(J+e);
        if (bank<0) continue;
        const int64_t s=geometry(((arc&1) ? T : S)+e);
        // Both physical incidences use the same edge id and opposite
        // parity. The sole active endpoint always owns a boundary edge.
        if (OWNER && s<rows && ((arc^e)&1)) continue;
        const int64_t address=REDUCED ? int64_t(offsets[bank]) : bank*(DEG+1);
        const bool reduced=REDUCED && address<0;
        const int64_t plane=plane_offset(address);
        const int64_t t=RECEIVERS ? row : geometry(T+e);
        const float sign=(arc&1) ? -1.f : 1.f;
        const float r=geometry(R+e);
        {angular}
        {endpoints}
        {zeros}
        float dr=0.f;
        {adjoint}
        {scatter}
        {_reduce_angular(receivers)}
    }}
    {center_scatter}
"""
    if receivers >= 4:
        reverse = _staged_reverse(gather, endpoints, zeros, adjoint, scatter, receivers, pipeline, stash, stf,merge)
    receiver_launch = receiver_check = ""
    if forward_residency:
        from .omat_forward_schedule import CHECK, LAUNCH, receiver_loop

        receiver_launch, receiver_check = LAUNCH, CHECK
        _, stage, broadcasts = _share_angles(shared, late=True, scalar_tail=True)
        loop = receiver_loop(stage, broadcasts, inputs, forward)
    else:
        loop = _receiver_loop(angular, inputs, forward, staging, shared, pipeline)
    launch = f"__launch_bounds__(128,{blocks})" if blocks else ""
    return f"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>

constexpr int DEG = {degree};
constexpr bool ORIENTED = {int(oriented)};
constexpr int ORDER = {order};
constexpr int REDUCED = {adaptive};
constexpr int CUBIC = {cubic_planes};
constexpr bool THIRDS = {int(thirds)};
constexpr int GROUP = {group};
constexpr bool PAIRED = {int(paired)};
constexpr bool UNIFIED = {int(unified)};
constexpr int PIPE = {pipeline};
__device__ __forceinline__ int64_t plane_offset(int64_t address) {{
    const int64_t plane=REDUCED && address<0 ? ~address : address;
    return THIRDS ? plane & 0x1fffffffLL : CUBIC ? plane & 0x3fffffffLL : plane;
}}
constexpr bool RECEIVERS = {int(bool(receivers))};
constexpr bool OWNER = {int(receivers in (2, 3))};
constexpr bool STAGED = {int(receivers >= 4)};
constexpr int REVERSE_TILE = {reverse_tile};
constexpr bool BLOCK_FORWARD = {int(staging in (3,5,7))};
// Compile per-load hints only. Model execution leaves the process-wide L2
// reservation and stream access-policy window untouched.
template<typename T> __device__ __forceinline__ T geometry(const T* p) {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr ({int(streaming)}) return __ldcs(p);
#endif
    return *p;
}}
template<typename T> __device__ __forceinline__ T coefficient(const T* p) {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr ({int(l2_gates)}) return __ldcg(p);
#endif
    return *p;
}}
// Optional warp-local bank ordering. The lane index makes equal keys
// stable. Invalid and padded lanes sort last. The key uses the complete
// 32-bit index and never narrows a graph or CSR address.
template<int Sort> __device__ __forceinline__ void load_window(
    const int64_t* arcs,const int32_t* ids,int count,int lane,int64_t& arc,int64_t& bank) {{
    arc = lane<count ? geometry(arcs+lane) : -1;
    int index = lane<count ? geometry(ids+(arc>>1)) : -1;
    if constexpr (Sort != 0) {{
        uint64_t key=(uint64_t(uint32_t(index))<<5) | lane;
        #pragma unroll
        for (int group=2;group<=32;group*=2) {{
            #pragma unroll
            for (int delta=group/2;delta;delta/=2) {{
                const uint64_t other=__shfl_xor_sync(0xffffffff,key,delta);
                const bool take_max=bool(lane&group)!=bool(lane&delta);
                key=take_max ? (key<other ? other : key) : (key<other ? key : other);
            }}
        }}
        arc=__shfl_sync(0xffffffff,arc,int(key&31));
        index=int(key>>5);
    }}
    bank=index;
}}
template<int D, bool Derivative>
__device__ __forceinline__ float2 horner(const float* a, float r) {{
    float v = a[D], slope=0.f;
    #pragma unroll
    for (int i=D-1; i>=0; --i) {{
        if constexpr (Derivative) slope=fmaf(slope,r,v);
        v=fmaf(v,r,a[i]);
    }}
    return make_float2(v,slope);
}}
template<int W, bool Derivative>
__device__ __forceinline__ float2 cubic(const float* row, int col, float r, int64_t address) {{
    float a[4];
    if (THIRDS && address>=0x60000000LL) {{
        const int piece=r < -1.f/3.f ? 0 : r < 1.f/3.f ? 1 : 2;
        const float4* p=reinterpret_cast<const float4*>(row)+col;
        const float4 q=coefficient(p+piece*W);
        a[0]=q.x; a[1]=q.y; a[2]=q.z; a[3]=q.w;
        return horner<3,Derivative>(a,r);
    }}
    if constexpr (CUBIC == 6) {{
        const float2* pair=reinterpret_cast<const float2*>(row)+col;
        const float2 common=coefficient(pair);
        const float2 high=coefficient(pair+(r<0.f ? W : 2*W));
        a[0]=common.x; a[1]=common.y; a[2]=high.x; a[3]=high.y;
    }} else {{
        const float4* p=reinterpret_cast<const float4*>(row)+col;
        const float4 full=coefficient(p+(r<0.f ? 0 : W));
        a[0]=full.x; a[1]=full.y; a[2]=full.z; a[3]=full.w;
    }}
    return horner<3,Derivative>(a,r);
}}
template<int W, bool Derivative, bool Cached=false>
__device__ __forceinline__ float2 polynomial(const float* row, int col, float r, bool reduced,
                                             const float4* cached=nullptr) {{
    float a[8];
    if constexpr ({int(vector)}) {{
        const float4* p = reinterpret_cast<const float4*>(row) + col;
        const float4 lo = Cached ? *cached : coefficient(p);
        a[0]=lo.x; a[1]=lo.y; a[2]=lo.z; a[3]=lo.w;
        if constexpr (REDUCED) {{
            if (reduced) {{
                if constexpr (REDUCED==4) {{
                    if constexpr (UNIFIED && PAIRED) {{
                        const int lane=col&(GROUP-1);
                        const float* tail=row+4*W;
                        if (col<8*GROUP) {{
                            const int first=(col/(4*GROUP))*GROUP;
                            const float4 high=coefficient(reinterpret_cast<const float4*>(tail)+first+lane);
                            const int index=(col/GROUP)&3;
                            a[4]=index==0 ? high.x : index==1 ? high.y : index==2 ? high.z : high.w;
                        }} else {{
                            const float2 high=coefficient(reinterpret_cast<const float2*>(tail+8*GROUP)+lane);
                            a[4]=col<9*GROUP ? high.x : high.y;
                        }}
                    }} else if (PAIRED && col<2*GROUP) {{
                        const float2 pair=coefficient(reinterpret_cast<const float2*>(row+4*W)+(col&(GROUP-1)));
                        a[4]=col<GROUP ? pair.x : pair.y;
                    }} else {{
                        a[4]=coefficient(row+4*W+col);
                    }}
                }} else {{
                    const float2 hi=coefficient(reinterpret_cast<const float2*>(row+4*W)+col);
                    a[4]=hi.x; a[5]=hi.y;
                }}
                return horner<REDUCED,Derivative>(a,r);
            }}
        }}
        if constexpr (DEG == 7) {{
            const float4 hi = coefficient(p+W);
            a[4]=hi.x; a[5]=hi.y; a[6]=hi.z; a[7]=hi.w;
        }} else if constexpr (DEG == 5) {{
            const float2 hi = coefficient(reinterpret_cast<const float2*>(row+4*W)+col);
            a[4]=hi.x; a[5]=hi.y;
        }}
    }} else {{
        #pragma unroll
        for (int i=0; i<=DEG; ++i) a[i]=coefficient(row+i*W+col);
    }}
    return horner<DEG,Derivative>(a,r);
}}
template<int W> __device__ __forceinline__ float gate(const float* row, int col, float r, bool reduced) {{
    return polynomial<W,false>(row,col,r,reduced).x;
}}
template<int W> __device__ __forceinline__ float2 gate_slope(const float* row, int col, float r, bool reduced) {{
    return polynomial<W,true>(row,col,r,reduced);
}}
#define TABLES const float* __restrict__ table0, const float* __restrict__ table1, \
               const float* __restrict__ table2, const float* __restrict__ table3
#define INPUTS const float* __restrict__ X, const float* __restrict__ H, \
               const float* __restrict__ R, const int32_t* __restrict__ J, \
               const int64_t* __restrict__ S, const int64_t* __restrict__ T, \
               const int32_t* __restrict__ offsets, TABLES, int64_t planes

{_PIPELINE if pipeline else ""}
__device__ __forceinline__ float4 angle_read(const float4* a) {{
    // Delay each broadcast until its first consumer. Earlier groups can
    // then retire before the full angular map occupies lane registers.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__>=800
    float4 out;
    const unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(a));
    asm volatile ("ld.shared.v4.f32 {{%0,%1,%2,%3}}, [%4];"
                  : "=f"(out.x),"=f"(out.y),"=f"(out.z),"=f"(out.w) : "r"(addr) : "memory");
    return out;
#else
    return *a;
#endif
}}
__global__ void {receiver_launch}omat_receivers(INPUTS, const int64_t* __restrict__ ptr, const int64_t* __restrict__ arcs,
                              float* __restrict__ out, int64_t start, int64_t rows, int only) {{
    // Keep a whole channel group together in the launch order so that
    // nearby receivers fetch the same subset of the radial bank.
    const int channels=gridDim.y==4 ? 32 : gridDim.y==2 ? 64 : 128;
    const int64_t row=int64_t(blockIdx.x)*gridDim.y+threadIdx.x/channels;
    if (row>=rows) return;
    const int64_t dst=start+row;
    const int c=blockIdx.y*channels+threadIdx.x%channels;
    const int64_t end=ptr[dst+1];
    {initialize}
    {loop}
    {store}
}}

__global__ void {launch} omat_bonds(
                         INPUTS, const float* __restrict__ V, float* __restrict__ DX,
                         float* __restrict__ DH, float* __restrict__ DR,
                         const int64_t* __restrict__ ptr, const int64_t* __restrict__ arcs,
                         int64_t rows, int64_t edges, int tile, int64_t start,
                         const double* __restrict__ SEED, int64_t seed_stride) {{
    {reverse}
}}
""" + _FORWARD_HEADER + receiver_check + _BINDINGS


_FORWARD_HEADER = r"""
using Tensor = torch::Tensor;
#define ARGS Tensor x, Tensor h, Tensor r, Tensor j, Tensor s, Tensor t, Tensor offsets, \
             Tensor a0, Tensor a1, Tensor a2, Tensor a3
#define DATA x.data_ptr<float>(), h.data_ptr<float>(), r.data_ptr<float>(), j.data_ptr<int32_t>(), \
             s.data_ptr<int64_t>(), t.data_ptr<int64_t>(), offsets.data_ptr<int32_t>(), \
             a0.data_ptr<float>(), a1.data_ptr<float>(), \
             a2.data_ptr<float>(), a3.data_ptr<float>(), a0.size(0)
static void check_tensor(const Tensor& a, const Tensor& x, at::ScalarType dtype) {
    TORCH_CHECK(a.device()==x.device() && a.scalar_type()==dtype && a.is_contiguous(),
                "Expected contiguous OMat tensor with matching device and dtype");
}
static void check(ARGS) {
    TORCH_CHECK(x.is_cuda() && x.dim()==2 && x.size(1)==512, "OMat packed input shape");
    for (const auto& a : {x,h,r,a0,a1,a2,a3}) check_tensor(a,x,at::kFloat);
    for (const auto& a : {s,t}) check_tensor(a,x,at::kLong);
    check_tensor(j,x,at::kInt);
    check_tensor(offsets,x,at::kInt);
    const int64_t e=s.numel();
    TORCH_CHECK(h.numel()==e*16 && t.numel()==e && j.numel()==e && r.numel()==e, "OMat bond shapes");
    const int64_t n=a0.size(0)*(REDUCED ? 1 : DEG+1);
    TORCH_CHECK(!REDUCED || (n>=offsets.numel()*(REDUCED+1) && n<=offsets.numel()*8),
                "OMat adaptive plane count");
    TORCH_CHECK(a0.numel()==n*256 && a1.numel()==n*384 &&
                a2.numel()==a1.numel() && a3.numel()==a0.numel(), "OMat table shapes");
    if constexpr (UNIFIED) {
        TORCH_CHECK(a0.is_alias_of(a1) && a0.is_alias_of(a2) && a0.is_alias_of(a3) &&
                    a0.data_ptr<float>()+a0.numel()==a1.data_ptr<float>() &&
                    a1.data_ptr<float>()+a1.numel()==a2.data_ptr<float>() &&
                    a2.data_ptr<float>()+a2.numel()==a3.data_ptr<float>(),
                    "OMat coefficient views must span one contiguous storage");
    }
}
void joint_forward(ARGS, Tensor ptr, Tensor arcs, Tensor out, int64_t start, int64_t rows, int64_t only,
                   int64_t channels) {
    const c10::cuda::CUDAGuard guard(x.device());
    check(x,h,r,j,s,t,offsets,a0,a1,a2,a3);
    check_tensor(ptr,x,at::kLong);
    check_tensor(arcs,x,at::kLong);
    check_tensor(out,x,at::kFloat);
    TORCH_CHECK(ptr.numel()==x.size(0)+1 && arcs.numel()==2*s.numel(), "OMat CSR dimensions");
    TORCH_CHECK(start>=0 && rows>0 && rows<(1LL<<31) && rows+start<=x.size(0), "OMat receiver range");
    TORCH_CHECK(only>=-1 && only<4, "OMat degree");
    const int widths[]={2,9,15,14};
    TORCH_CHECK(out.numel()>=rows*128*(only<0?40:widths[only]), "OMat receiver scratch");
    TORCH_CHECK(channels==32 || channels==64 || channels==128, "OMat receiver channel group");
    TORCH_CHECK(!BLOCK_FORWARD || channels==128, "Every block must own one full receiver");
"""
_BINDINGS = r"""    const int groups=128/channels;
    const dim3 grid((rows+groups-1)/groups,groups);
    omat_receivers<<<grid,128,0,at::cuda::getCurrentCUDAStream()>>>(
        DATA, ptr.data_ptr<int64_t>(), arcs.data_ptr<int64_t>(), out.data_ptr<float>(), start, rows, only);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
static void joint_backward_impl(ARGS, Tensor v, Tensor dx, Tensor dh, Tensor dr, Tensor ptr, Tensor arcs,
                      int64_t rows, int64_t tile, int64_t start, int64_t channels, Tensor seed) {
    const c10::cuda::CUDAGuard guard(x.device());
    check(x,h,r,j,s,t,offsets,a0,a1,a2,a3);
    for (const auto& a : {v,dx,dh,dr}) check_tensor(a,x,at::kFloat);
    TORCH_CHECK(dx.sizes()==x.sizes() && dh.sizes()==h.sizes() && dr.sizes()==r.sizes(),
                "OMat adjoint output shapes");
    TORCH_CHECK(start>=0 && start<=x.size(0) && (STAGED || !start), "OMat adjoint row offset");
    TORCH_CHECK(channels==32 || (STAGED && channels==128 && !tile), "OMat adjoint channel tile");
    TORCH_CHECK(rows>=0 && rows<=x.size(0)-start && v.numel()==rows*40*channels && tile>=0 && tile<4,
                "OMat cotangent scratch");
    check_tensor(ptr,x,at::kLong);
    check_tensor(arcs,x,at::kLong);
    TORCH_CHECK(ptr.numel()==x.size(0)+1 && arcs.numel()==2*s.numel(), "OMat adjoint CSR dimensions");
    const int64_t blocks=STAGED ? rows : ((RECEIVERS ? rows : s.numel())+3)/4;
    TORCH_CHECK(blocks<(1LL<<31), "OMat bond grid overflow");
    if (!blocks) return;
    const int threads=STAGED ? (channels<REVERSE_TILE ? channels : REVERSE_TILE) : 128;
    const dim3 grid(blocks,STAGED ? channels/threads : 1);
    if (seed.defined()) {
        TORCH_CHECK(STAGED && seed.device()==x.device() && seed.scalar_type()==at::kDouble &&
                    seed.dim()==1 && seed.numel()==rows && seed.stride(0)>=0, "OMat receiver energy seeds");
    }
    omat_bonds<<<grid,threads,0,at::cuda::getCurrentCUDAStream()>>>(
        DATA, v.data_ptr<float>(), dx.data_ptr<float>(), dh.data_ptr<float>(), dr.data_ptr<float>(),
        ptr.data_ptr<int64_t>(), arcs.data_ptr<int64_t>(), rows, s.numel(), tile, start,
        seed.defined() ? seed.data_ptr<double>() : nullptr, seed.defined() ? seed.stride(0) : 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void joint_backward(ARGS, Tensor v, Tensor dx, Tensor dh, Tensor dr, Tensor ptr, Tensor arcs,
                    int64_t rows, int64_t tile, int64_t start, int64_t channels) {
    joint_backward_impl(x,h,r,j,s,t,offsets,a0,a1,a2,a3,v,dx,dh,dr,ptr,arcs,rows,tile,start,channels,Tensor());
}
void joint_seeded(ARGS, Tensor v, Tensor dx, Tensor dh, Tensor dr, Tensor ptr, Tensor arcs, Tensor seed,
                  int64_t rows, int64_t tile, int64_t start, int64_t channels) {
    joint_backward_impl(x,h,r,j,s,t,offsets,a0,a1,a2,a3,v,dx,dh,dr,ptr,arcs,rows,tile,start,channels,seed);
}
"""


@lru_cache(maxsize=None)
def _extension(layout, rows, bdim, degree, vector, receivers, streaming, l2_gates, adaptive, schedule,
               staging, vector_v=False, contract=False, defer=0, window=10, blocks=0, cubic_planes=0,
               group=128, paired=False, unified=False, pipeline=0, thirds=False, stash=-1, stf=None,seeded=False,
               reverse_tile=128, oriented=False, merged=0, order=0, merge=False, forward_residency=False,
               *, ordered=False):
    from torch.utils.cpp_extension import load_inline

    tensor = "torch::Tensor"
    declarations = ("#include <torch/extension.h>\n"
                    "void joint_forward(" + ",".join([tensor]*(14+ordered) + ["int64_t"]*4) + ");\n"
                    "void joint_backward(" + ",".join([tensor]*(17+ordered) + ["int64_t"]*4) + ");\n")
    name = (f"ictc_omat_joint_d{degree}_v{int(vector)}_r{int(receivers)}"
            f"_s{int(streaming)}_l{int(l2_gates)}_a{adaptive}_{schedule}_t{staging}_vjp{int(vector_v)}"
            f"_contract{int(contract)}_defer{defer}_w{window}_b{blocks}_c{cubic_planes}"
            f"_g{group}_p{int(paired)}_u{int(unified)}_q{pipeline if pipeline>=0 else 'l1'}_m{int(thirds)}_z{stash+1}")
    functions = ["joint_forward", "joint_backward"]
    name += f"_rt{reverse_tile}"
    if oriented:
        name += "_oriented"
    if merged:
        name += f"_mh{merged}"
    if order:
        name += f"_order{order}"
    if merge:
        name += "_batch"
    if forward_residency:
        name += "_fr30"
    suffix = ""
    if seeded:
        name += "_seeded"
        declarations += "void joint_seeded(" + ",".join([tensor]*(18+ordered) + ["int64_t"]*4) + ");\n"
        functions.append("joint_seeded")
    if stf is not None:
        from .omat_cartesian_stf import transpose_source
        name += f"_stf{len(stf.transform)}"
        declarations += "void joint_restore(torch::Tensor);\n"
        functions.append("joint_restore")
        suffix = transpose_source(stf)
    source = _source(layout, _columns(rows, bdim), degree, vector, receivers,
                     streaming, l2_gates, adaptive, schedule, staging, vector_v, contract, defer,
                     window, blocks, cubic_planes, group, paired, unified, pipeline,
                     thirds, stash, stf, seeded, reverse_tile, oriented, merged, order, merge,
                     forward_residency)+suffix
    if ordered:
        from .omat_receiver_order import ordered_source

        if not (forward_residency and seeded and receivers == 4):
            raise ValueError("Ordered OMat receivers require the staged and seeded traversal")
        name += "_receiver_order"
        source = ordered_source(source)
    return load_inline(name=name,
                       cpp_sources=declarations, cuda_sources=source,
                       functions=functions,
                       extra_cflags=["-O3"], extra_cuda_cflags=["-O3"])


def _weight_tiles(weight, n, vector_v):
    panel = weight.view(_CHANNELS, n, _CHANNELS//_TILE, _TILE).permute(2, 0, 1, 3)
    if vector_v:
        pair = panel[:, :, :2].transpose(2, 3).contiguous().flatten(2)
        return pair if n == 2 else torch.cat((pair, panel[:, :, 2]), 2)
    return panel.contiguous().flatten(2)


class JointMessage:
    """Only model constants and executable code survive the current message."""

    def __init__(self, spec, bank, receiver_compact):
        plan = spec["plan"]
        self.degree = degree = bank.degree
        self.vector = getenv("HPX_OMAT_VECTOR_GATES", "0") == "1"
        # 0: half-bond warp. 1: directed CSR. 2/3: single-owner half
        # bonds in CSR order with the center row in registers/shared memory.
        receivers = int(getenv("HPX_OMAT_RECEIVER_REVERSE", "0"))
        if receivers not in (0, 1, 2, 3, 4, 5, 6):
            raise ValueError("HPX_OMAT_RECEIVER_REVERSE must be in 0..6")
        self.wide_reverse = receivers in (4, 6)
        streaming = getenv("HPX_OMAT_STREAM_GEOMETRY", "0") == "1"
        l2_gates = getenv("HPX_OMAT_L2_GATES", "0") == "1"
        requested = int(getenv("HPX_OMAT_ADAPTIVE_DEGREE", "0"))
        if requested not in (0, 4, 5):
            raise ValueError("HPX_OMAT_ADAPTIVE_DEGREE must be 0, 4 or 5")
        self.adaptive = 0
        self.cubic_planes = 0
        self.thirds = False
        # Pick the bank layout before fitting. Inline/edge kernels cannot
        # consume paired cubic planes even if the quartic fit succeeds.
        preferred_schedule = getenv("HPX_OMAT_GATE_SCHEDULE", "inline")
        cubic = int(compatible("HPX_OMAT_HALF_CUBIC", "0",
                               requested == 4 and preferred_schedule == "prefetch"))
        if cubic not in (0, 6, 8) or (cubic and requested != 4):
            raise ValueError("Paired OMat cubics require a 6- or 8-plane layout and quartic fallback")
        self.offsets = bank.second.new_empty(0, dtype=torch.int32)
        if requested and self.vector and degree == 7:
            from .omat_gate_reduction import plan as gate_plan

            thirds = cubic==6 and getenv("HPX_OMAT_THIRDS","0")=="1"
            packed = gate_plan(bank, requested, cubic, thirds)
            if packed is not None:
                self.adaptive = requested
                self.cubic_planes = cubic
                self.thirds = thirds
                self.offsets, self.planes = packed
        schedule = preferred_schedule if self.adaptive else "inline"
        self.group = int(getenv("HPX_OMAT_GATE_GROUP", "128")) if self.adaptive else 128
        self.paired = self.adaptive == 4 and getenv("HPX_OMAT_GATE_TAIL", "0") == "1"
        self.unified = bool(self.adaptive) and getenv("HPX_OMAT_GATE_UNIFIED", "0") == "1"
        if self.group not in (32, 64, 128):
            raise ValueError("HPX_OMAT_GATE_GROUP must be 32, 64 or 128")
        if self.cubic_planes and schedule != "prefetch":
            raise ValueError("Paired OMat cubics require the prefetched radial layout")
        if schedule not in ("inline", "prefetch", "edge"):
            raise ValueError("HPX_OMAT_GATE_SCHEDULE must be inline, prefetch or edge")
        defer = int(getenv("HPX_OMAT_ANGULAR_MOMENTS", "0"))
        self.pipeline = int(getenv("HPX_OMAT_ASYNC_GATES", "0")) if self.unified else 0
        staging = int(compatible("HPX_OMAT_EDGE_STAGE", "0",
                                 not self.pipeline and defer not in (1, 2, 3)))
        self.channels = int(compatible("HPX_OMAT_RECEIVER_CHANNELS", "128",
                                       staging not in (3, 5, 7)))
        if self.channels not in (32, 64, 128):
            raise ValueError("HPX_OMAT_RECEIVER_CHANNELS must be 32, 64 or 128")
        if staging not in range(8) or (staging in (3, 5, 7) and self.channels!=128):
            raise ValueError("HPX_OMAT_EDGE_STAGE must be in 0..7, stages 3, 5 and 7 require 128 channels")
        vector_v = receivers == 0 and getenv("HPX_OMAT_VECTOR_V", "0") == "1"
        contract = receivers in (1, 4, 5) and getenv("HPX_OMAT_RECEIVER_CONTRACT", "0") == "1"
        if defer not in range(6) or (defer in (1,2,3) and staging in (3,4,6,7)):
            raise ValueError("Angular scheduling must be in 0..5, modes 1..3 require raw harmonics")
        window = int(getenv("HPX_OMAT_REVERSE_PREFETCH", "10"))
        blocks = int(getenv("HPX_OMAT_REVERSE_BLOCKS", "0"))
        if window not in (2, 4, 5, 10) or blocks not in (0, 4, 5):
            raise ValueError("Invalid OMat reverse scheduling options")
        if self.pipeline and (self.pipeline not in (-1,5,10) or staging or receivers<4
                              or self.group!=128 or schedule!="prefetch"):
            raise ValueError("Asynchronous OMat gates require a unified 128-channel bank and a staged VJP")
        self.stash = int(compatible("HPX_OMAT_REVERSE_STASH", "-1",
            not self.pipeline and contract and receivers in (4, 5) and schedule == "prefetch"))
        if self.stash != -1 and (self.stash not in (0, 16, 32, 48) or self.pipeline or not contract
                                 or receivers not in (4, 5) or schedule != "prefetch"):
            raise ValueError("OMat reverse stash requires staged precontracted receivers with prefetched gates")
        self.stf = None
        stf = int(getenv("HPX_OMAT_REVERSE_STF", "0"))
        if stf not in (0,1,2):
            raise ValueError("OMat reverse STF requires 0, 1 or 2")
        if (stf and contract and receivers in (4,5)
                and schedule=="prefetch" and not self.pipeline):
            from .omat_cartesian_stf import cached_plan
            self.stf = cached_plan(_layout(plan), spec["projection"]["static_rows"], plan["bdim"],stf==2)
        self.seeded = (getenv("HPX_OMAT_TERMINAL_SEED", "0")=="1" and contract and receivers==4
                       and schedule=="prefetch")
        self.reverse_tile = int(compatible("HPX_OMAT_REVERSE_TILE", "128",
            not self.pipeline and self.wide_reverse))
        if self.reverse_tile != 128 and (self.reverse_tile not in (32,64)
                                         or self.pipeline or not self.wide_reverse):
            raise ValueError("OMat reverse tiles require 32 or 64 channels on a staged receiver traversal")
        self.oriented = getenv("HPX_OMAT_ORIENT_INCIDENCE", "0")=="1"
        self.merged = int(getenv("HPX_OMAT_MERGE_HORNER", "0")) if self.adaptive else 0
        self.order = int(getenv("HPX_OMAT_LOCAL_ORDER", "0"))
        self.merge = getenv("HPX_OMAT_BATCH_ADJOINT","0")=="1"
        layout, rows = _layout(plan), spec["projection"]["static_rows"]
        self.forward_residency = False
        if (getenv("HPX_OMAT_FORWARD_RESIDENCY", "0") == "1" and not receiver_compact
                and degree == 7 and self.vector and self.channels == 32 and receivers == 4
                and not streaming and not l2_gates and self.adaptive == 4 and self.cubic_planes == 6
                and schedule == "prefetch" and staging == 6 and contract and defer == 0
                and window == 10 and blocks == 0 and self.group == 128 and not self.paired
                and not self.unified and not self.pipeline and not self.thirds and self.stash == 48
                and not stf and self.seeded and self.reverse_tile == 64 and not self.oriented
                and not self.merged and not self.order and not self.merge):
            from .omat_forward_schedule import supported as supports_residency

            self.forward_residency = supports_residency(bank.second.device, layout, _columns(rows, plan["bdim"]))
        args = (layout, rows, plan["bdim"], degree, self.vector, receivers, streaming, l2_gates,
                self.adaptive, schedule, staging, vector_v, contract, defer, window, blocks, self.cubic_planes,
                self.group, self.paired, self.unified, self.pipeline, self.thirds, self.stash,
                self.stf, self.seeded, self.reverse_tile, self.oriented, self.merged, self.order, self.merge,
                self.forward_residency)
        self.extension = _extension(*args)
        self.receiver_order_args = args if self.forward_residency and self.seeded else None
        if self.unified:
            from .omat_gate_reduction import pack

            # One coefficient pointer for every degree. Keep nonoverlapping
            # views for per-degree storage accounting in the page planner.
            paths = [p[0] for l in range(4) for p in plan["path_specs"] if p[-1]==2*l+1]
            indices = spec["unit"].new_tensor(paths, dtype=torch.long)
            table = bank.second.view(-1, degree+1, 10, _CHANNELS)
            values = pack(table, indices, self.offsets, self.planes, self.adaptive, self.cubic_planes,
                          self.group, self.paired, True, self.thirds)
            lengths = [self.planes*n*_CHANNELS for n in _COUNTS]
            self.views = tuple(data.view(self.planes, -1) for data in values.flatten().split(lengths))
        self._ictc_polynomial_options = dict(warps=1, tile=_TILE, degree=degree, interleave_bonds=False,
            native_launch=False, accumulate_angular=True, pack_channel_tail=False, directed=False,
            receiver_compact=receiver_compact)
        self.tiles = tuple(_weight_tiles(w, p, vector_v)
                           for w, p in zip(spec["message_weights"], _COUNTS, strict=True))

    def with_receivers(self, compact):
        # Reuse code, weight tiles and the original coefficient layout.
        result = copy(self)
        result._ictc_polynomial_options = dict(self._ictc_polynomial_options, receiver_compact=compact)
        return result

    def pack(self, table, indices, degree=None):
        if self.unified:
            if degree is None or indices.numel()!=_COUNTS[degree]:
                raise ValueError("Expected a matching OMat degree for the coefficient view")
            return self.views[degree]
        if self.adaptive:
            from .omat_gate_reduction import pack

            return pack(table, indices, self.offsets, self.planes, self.adaptive, self.cubic_planes,
                        self.group, self.paired, thirds=self.thirds)
        if not self.vector:
            return table.index_select(2, indices).flatten(2).contiguous()
        width = indices.numel() * _CHANNELS
        result = table.new_empty(table.size(0), self.degree+1, width)
        if result.numel():
            _pack4[(triton.cdiv(result.numel(), 256),)](
                table, indices, result, result.numel(), width, self.degree, 256)
        return result

    def forward_joint(self, x, y, coordinate, interval, source, receiver, pointer, arcs, parts, active):
        args = (x, y, coordinate, interval, source, receiver, self.offsets, *(part[2] for part in parts))
        output = x.new_empty(active, 16*_CHANNELS)
        if not active:
            return output
        # The one- and two-receiver tail still respects the ordinary degree
        # workspace by emitting one output plane at a time in the same kernel.
        tile = min(32768, active*_MAX_DEGREE//_COMPONENTS)
        size = tile*_COMPONENTS if tile else active*_MAX_DEGREE
        scratch = x.new_empty(size*_CHANNELS)
        for start in range(0, active, tile or active):
            stop = min(start + (tile or active), active)
            count = stop-start
            if tile:
                self.extension.joint_forward(*args, pointer, arcs, scratch, start, count, -1, self.channels)
            base = offset = 0
            for l, (_, _, _, weight, m) in enumerate(parts):
                if not tile:
                    self.extension.joint_forward(*args, pointer, arcs, scratch, start, count, l, self.channels)
                end = base + count*m*weight.size(1)
                values = scratch[base:end].view(count*m, weight.size(1)) @ weight.T
                size = m*_CHANNELS
                _store_projected[(triton.cdiv(count*size, 512),)](
                    values, output[start:stop], count, output.size(1), _CHANNELS, m, offset, 512, num_warps=4)
                del values
                offset += size
                if tile:
                    base = end
        return output

    def backward_joint(self, x, y, coordinate, interval, source, receiver, parts, gradient, pointer, arcs):
        active = gradient.size(0)
        dx, dy, dr = torch.zeros_like(x), torch.zeros_like(y), torch.zeros_like(coordinate)
        if not active:
            return dx, dy, dr
        args = (x, y, coordinate, interval, source, receiver, self.offsets, *(part[2] for part in parts))
        if self.wide_reverse and active>=3:
            # At most one third of the receivers and one component copy
            # are live, so this uses at most (40+7)/3 channel vectors per
            # receiver. Tiny owner prefixes use the 32-channel route below.
            cap = min(32768, active//3)
            scratch = x.new_empty(cap*_COMPONENTS*_CHANNELS)
            weights = tuple(part[3] for part in parts)
            for start in range(0, active, cap):
                count = min(cap, active-start)
                base = 0
                for component, weight in zip(_components(gradient[start:start+count], weights),
                                              weights, strict=True):
                    end = base + component.size(0)*weight.size(1)
                    torch.mm(component, weight, out=scratch[base:end].view(-1, weight.size(1)))
                    base = end
                    del component
                self.extension.joint_backward(*args, scratch[:base], dx, dy, dr, pointer, arcs,
                                              count, 0, start, _CHANNELS)
            self.finish_harmonics(dy)
            return dx, dy, dr
        # Component views/copies (1+3+5+7) plus a 40/4-channel cotangent
        # cost at most 26*C per row. Ordinary reverse can hold 15+7+5.
        components = tuple(_components(gradient, tuple(part[3] for part in parts)))
        scratch = x.new_empty(active*_COMPONENTS*_TILE)
        for tile in range(_CHANNELS//_TILE):
            start = 0
            for value, weights in zip(components, self.tiles, strict=True):
                width = weights.size(2)
                end = start + value.size(0)*width
                torch.mm(value, weights[tile], out=scratch[start:end].view(-1, width))
                start = end
            self.extension.joint_backward(*args, scratch, dx, dy, dr, pointer, arcs, active, tile, 0, _TILE)
        self.finish_harmonics(dy)
        return dx, dy, dr

    def finish_harmonics(self, dy):
        if self.stf is not None:
            self.extension.joint_restore(dy)
