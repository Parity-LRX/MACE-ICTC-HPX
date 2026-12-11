# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Generate the force-loss mixed TP adjoint for both bond orientations."""
from mace_ictc.models.generated_cartesian_message import _literal, _sum


def _emit_group(lines, group, columns, channels, paths, xdim, odim, offsets, counts, *, direct=False,
                cotangent_tile=False, directed=False):
    xb, ni = group[0][2], group[0][1]
    lines.append("{")
    ends = ("s",) if directed else ("s", "d")
    for i in range(ni):
        col = xb + i * channels
        for end in ends:
            lines.extend((f"const float x_{end}{i}=X[{end}*{xdim}+{col}+channel];",
                          f"const float t_{end}{i}=TX[{end}*{xdim}+{col}+channel];",
                          f"float dx_{end}{i}=0.0f;"))
    for path, _, _, bb, stride, ob, m in group:
        reverse = "-" if ((ni-1)//2 + (m-1)//2) % 2 else ""
        lines.append("{")
        gi = f"e*{paths * channels}+{path * channels}+channel"
        lines.append(f"const float g=G[{gi}],tg=TG[{gi}]; float dg=0.0f,base=0.0f;")
        for mag in range(m):
            v_s = _output_index(ob, m, mag, channels, odim, offsets, counts, "d", cotangent_tile)
            v_d = _output_index(ob, m, mag, channels, odim, offsets, counts, "s", cotangent_tile)
            lines.append(f"const float v_s{mag}=V[{v_s}];")
            if not directed:
                lines.append(f"const float v_d{mag}={reverse}V[{v_d}];")
            if direct:
                lines.append(f"const float w_s{mag}=W?W[{v_s}]:0.0f;")
                if not directed:
                    lines.append(f"const float w_d{mag}=W?{reverse}W[{v_d}]:0.0f;")
            else:
                lines.append(f"float dv_s{mag}=0.0f;")
                if not directed:
                    lines.append(f"float dv_d{mag}=0.0f;")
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
            for end in ends:
                base = _sum(f"b{mag}*v_{end}{mag}" for mag in active)
                tangent = _sum(f"tb{mag}*v_{end}{mag}" for mag in active)
                if direct:
                    extra = _sum(f"b{mag}*w_{end}{mag}" for mag in active)
                    tangent = f"({tangent})+({extra})"
                lines.extend([
                    f"const float z_{end}={base},tz_{end}={tangent};",
                    f"dx_{end}{i}+=g*tz_{end}+tg*z_{end};",
                    f"dg+=t_{end}{i}*z_{end}+x_{end}{i}*tz_{end};",
                    f"base+=x_{end}{i}*z_{end};",
                ])
                if not direct:
                    for mag in active:
                        lines.append(f"dv_{end}{mag}+=g*(t_{end}{i}*b{mag}+x_{end}{i}*tb{mag})+tg*x_{end}{i}*b{mag};")
            lines.append("}")
        lines.append(f"G[{gi}]=dg; TG[{gi}]=base;")
        if not direct:
            for mag in range(m):
                v_s = _output_index(ob, m, mag, channels, odim, offsets, counts, "d")
                v_d = _output_index(ob, m, mag, channels, odim, offsets, counts, "s")
                lines.append(f"atomicAdd(DV+{v_s},dv_s{mag});")
                if not directed:
                    lines.append(f"atomicAdd(DV+{v_d},{reverse}dv_d{mag});")
        lines.append("}")
    for i in range(ni):
        col = xb + i*channels
        lines.append(f"atomicAdd(DX+s*{xdim}+{col}+channel,dx_s{i});")
        if not directed:
            lines.append(f"atomicAdd(DX+d*{xdim}+{col}+channel,dx_d{i});")
    lines.append("}")


def _output_index(offset, magnetic, component, channels, odim, offsets, counts, atom, cotangent_tile=False):
    if cotangent_tile:
        return f"{atom}*{odim//channels}*32+{(offset//channels+component)*32}+lane"
    if offsets is None:
        return f"{atom}*{odim}+{offset+component*channels}+channel"
    degree = (magnetic-1)//2
    start, width = offsets[degree], counts[degree]*channels
    path = (offset-start)//magnetic
    return f"{start}*N+{atom}*{magnetic*width}+{component*width+path}+channel"


def kernel_source(specs, xdim, odim, channels, paths, rows, hdim, bdim, *, offsets=None, counts=None,
                  direct=False, tiled=False, cotangent_tile=False, directed=False):
    columns = [[] for _ in range(bdim)]
    for h, coefficients in enumerate(rows):
        for column, coefficient in coefficients:
            columns[column].append((h, coefficient))
    groups = {}
    for spec in specs:
        groups.setdefault((spec[2], spec[1]), []).append(spec)
    tiles = (channels+31)//32
    group_count = len(groups) if tiled else 1
    cotangents = "const float* V,const float* W," if direct else "const float* V,"
    lines = [
        "__global__ void mixed(const float* X,const float* H,const float* TX,const float* TH,"
        + cotangents + "const int64_t* S,const int64_t* D,float* G,float* TG,float* DX,float* DV,int64_t E) {",
    ]
    if cotangent_tile:
        if tiled or not direct:
            raise ValueError("Channel cotangent tiles require the combined parameter adjoint")
        lines[0] = lines[0].replace("int64_t E)", "int channel_start,int64_t E)")
        lines.extend([
            "const int lane=threadIdx.x%32;",
            "const int64_t e=(static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x)/32;",
            "if(e>=E)return;",
            "const int channel=channel_start+lane;",
            f"if(channel>={channels}) return;" if channels % 32 else "",
        ])
    else:
        lines.extend([
            "const int64_t task=(static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x)/32;",
            f"if(task>=E*{tiles*group_count}) return;",
            f"const int64_t e=task/{tiles*group_count}; const int channel=(task%{tiles})*32+threadIdx.x%32;",
            f"if(channel>={channels}) return;",
        ])
    lines.append("const int64_t s=S[e],d=D[e];")
    for h in range(hdim):
        lines.append(f"const float h{h}=H[e*{hdim}+{h}],th{h}=TH[e*{hdim}+{h}];")
    if tiled:
        lines.append(f"const int group=(task/{tiles})%{group_count};")
    for i, group in enumerate(groups.values()):
        if tiled:
            lines.append(f"if(group=={i}) {{")
        _emit_group(lines, group, columns, channels, paths, xdim, odim, offsets, counts, direct=direct,
                    cotangent_tile=cotangent_tile, directed=directed)
        if tiled:
            lines.append("}")
    lines.append("}")
    return "\n".join(lines)
