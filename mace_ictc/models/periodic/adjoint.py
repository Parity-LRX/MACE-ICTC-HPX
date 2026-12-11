# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Generated first adjoint that processes both incidences inside one warp."""
from mace_ictc.models.generated_cartesian_message import _literal, _sum


def _columns(rows, bdim):
    columns = [[] for _ in range(bdim)]
    for angular, row in enumerate(rows):
        for column, coefficient in row:
            columns[column].append((angular, coefficient))
    return columns


def kernel_source(specs, xdim, odim, channels, paths, offsets, counts, rows, hdim, bdim, tile, *,
                  interleave_bonds=False, accumulate_angular=False, pack_channel_tail=False, directed=False):
    columns = _columns(rows, bdim)
    offsets, counts = dict(offsets), dict(counts)
    input_groups = {}
    for spec in specs:
        input_groups.setdefault((spec[2], spec[1]), []).append(spec)
    if channels < 1 or tile < 32 or tile % 32:
        raise ValueError("Periodic adjoints require positive channels and whole-warp tile sizes")
    if pack_channel_tail and (tile != 32 or channels <= 32 or channels % 32 != 1 or interleave_bonds):
        raise ValueError("Packed adjoint tails require one leftover channel and 32-channel tiles")
    tiles = (channels + tile - 1) // tile
    tail = channels % tile != 0 and not pack_channel_tail

    def read(value, half):
        return f"valid{half}?({value}):0.0f" if tail else value

    def write(statement, half):
        return f"if(valid{half}) {{ {statement} }}" if tail else statement

    signature = """
        const float* X, const float* H, const float* G, const int64_t* S,
        const int64_t* T, const float* V, float* DX, float* DH, float* DG,
        int64_t N, int64_t E, bool need_g"""
    if pack_channel_tail:
        full_tiles = channels // 32
        mapping = f"""const int64_t tail_task=task-E*{full_tiles};
const bool packed_tail=tail_task>=0;
const int64_t e=packed_tail ? tail_task*32+lane : task/{full_tiles};
if(e>=E)return;
const int base=packed_tail ? {channels-1} : (task%{full_tiles})*32+lane;"""
    elif interleave_bonds:
        # Keep the four warps in a block on adjacent bonds at the same channel tile.
        mapping = (f"const int64_t e=(task/{tiles * 4})*4+threadIdx.x/32; if(e>=E) return; "
                   f"const int base=(blockIdx.x%{tiles})*{tile}+lane;")
    else:
        mapping = f"const int64_t e=task/{tiles}; const int base=(task%{tiles})*{tile}+lane;"
    code = [
        "template<bool NeedX, bool NeedY>",
        f"__global__ void paired({signature}) {{",
        "const int lane=threadIdx.x%32;",
        "const int64_t task=(static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x)/32;",
        "" if interleave_bonds or pack_channel_tail else f"if(task>=E*{tiles}) return;",
        mapping,
        "const int64_t s=S[e],t=T[e];",
    ]
    for h in range(hdim):
        code.append(f"const float h{h}=H[e*{hdim}+{h}]; float dh{h}=0.0f;")
    halves = tuple(range(tile//32))
    if tail:
        # All lanes still participate in the angular-gradient warp reduction.
        for half in halves:
            code.append(f"const bool valid{half}=base+{half*32}<{channels};")
    for (xb, ni), group in input_groups.items():
        code.append("{")
        for half in halves:
            for i in range(ni):
                col = xb + i*channels + half*32
                xs = read(f"X[s*{xdim}+{col}+base]", half)
                xt = read(f"X[t*{xdim}+{col}+base]", half)
                code.append(f"const float xs{half}_{i}={xs};")
                code.append(f"float ds{half}_{i}=0.0f;")
                if not directed:
                    code.append(f"const float xt{half}_{i}={xt}; float dt{half}_{i}=0.0f;")
        for path, _, _, bb, stride, ob, m in group:
            code.append("{")
            degree = (m-1)//2
            sign = "-" if (degree + (ni-1)//2) % 2 else ""
            ostart, width = offsets[degree], counts[degree]*channels
            path_start = (ob-ostart)//m
            for half in halves:
                gate = f"e*{paths*channels}+{path*channels+half*32}+base"
                code.append(f"const float g{half}={read(f'G[{gate}]', half)}; float dg{half}=0.0f;")
                for mag in range(m):
                    offset = f"{ostart}*N+{{atom}}*{m*width}+{mag*width+path_start+half*32}+base"
                    v = read(f"V[{offset.format(atom='t')}]", half)
                    u = read(f"{sign}V[{offset.format(atom='s')}]", half)
                    code.append(f"const float v{half}_{mag}={v};")
                    if not directed:
                        code.append(f"const float u{half}_{mag}={u};")
            for i in range(ni):
                code.append("{")
                terms = [(mag, columns[bb+i*stride+mag]) for mag in range(m) if columns[bb+i*stride+mag]]
                for mag, coeff in terms:
                    code.append(f"const float b{mag}="+_sum(f"{_literal(a)}*h{h}" for h, a in coeff)+";")
                for half in halves:
                    directions = (("s", "v"),) if directed else (("s", "v"), ("t", "u"))
                    for axis, cot in directions:
                        reduced = _sum(f"b{mag}*{cot}{half}_{mag}" for mag, _ in terms)
                        code.append(f"const float z{axis}{half}={reduced};")
                        code.append(f"if constexpr(NeedX) d{axis}{half}_{i}+=z{axis}{half}*g{half};")
                    reverse = "" if directed else f"+xt{half}_{i}*zt{half}"
                    code.append(f"dg{half}+=xs{half}_{i}*zs{half}{reverse};")
                for mag, coeff in terms:
                    products = [f"xs{half}_{i}*v{half}_{mag}" if directed
                                else f"xs{half}_{i}*v{half}_{mag}+xt{half}_{i}*u{half}_{mag}" for half in halves]
                    g = _sum(f"g{half}*({term})" for half, term in zip(halves, products))
                    code.append(f"const float bgrad{mag}={g};")
                    for h, a in coeff:
                        code.append(f"if constexpr(NeedY) dh{h}+=({_literal(a)})*bgrad{mag};")
                code.append("}")
            for half in halves:
                code.append(write(f"if(need_g) DG[e*{paths*channels}+{path*channels+half*32}+base]=dg{half};", half))
            code.append("}")
        for half in halves:
            for i in range(ni):
                col = xb+i*channels+half*32
                code.append(write(f"if constexpr(NeedX) atomicAdd(DX+s*{xdim}+{col}+base,ds{half}_{i});", half))
                if not directed:
                    code.append(write(f"if constexpr(NeedX) atomicAdd(DX+t*{xdim}+{col}+base,dt{half}_{i});", half))
        code.append("}")
    code.append("if constexpr(NeedY) {")
    reductions = [
        f"for(int shift=16;shift>0;shift/=2) dh{h}+=__shfl_down_sync(0xffffffff,dh{h},shift);"
        for h in range(hdim)
    ]
    if pack_channel_tail:
        # Tail lanes work on unrelated bonds. Only full channel warps reduce.
        code.extend(["if(!packed_tail) {", *reductions, "}", "if(packed_tail||lane==0) {"])
        code.extend(f"atomicAdd(DH+e*{hdim}+{h},dh{h});" for h in range(hdim))
        code.append("}")
    else:
        for h, reduction in enumerate(reductions):
            code.append(reduction)
            update = (f"atomicAdd(DH+e*{hdim}+{h},dh{h});" if tiles > 1 or accumulate_angular
                      else f"DH[e*{hdim}+{h}]=dh{h};")
            code.append(f"if(lane==0) {{ {update} }}")
    code.append("}}")
    return "\n".join(code) + "\n"
