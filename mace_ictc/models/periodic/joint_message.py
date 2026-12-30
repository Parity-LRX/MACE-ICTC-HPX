# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Combine the direct and force-loss second-message parameter pullbacks."""

from functools import lru_cache
import re

import torch

from ..adjoint_requirements import required_gradients
from ..generated_cartesian_message import _literal, _sum
from . import live_message
from .adjoint import _columns
from .mixed import _output_index
from .polynomial import _channel_major, _polynomial_helpers
from .csr import _substitute


def _path_groups(specs, limit):
    if sum(path[-1] for path in specs) <= limit:
        return (specs,)
    if limit > 32:
        by_input = {}
        for path in specs:
            by_input.setdefault((path[1], path[2]), []).append(path)
        groups = []
        for paths in by_input.values():
            current, width = [], 0
            for path in paths:
                if current and width + path[-1] > limit:
                    groups.append(current)
                    current, width = [], 0
                current.append(path)
                width += path[-1]
            if current:
                groups.append(current)
        return groups
    by_degree = {}
    for spec in specs:
        by_degree.setdefault(spec[-1], []).append(spec)
    return [paths[i:i + max(1, limit // magnetic)] for magnetic, paths in by_degree.items()
            for i in range(0, len(paths), max(1, limit // magnetic))]


def _receiver_source(specs, xdim, odim, channels, width, rows, hdim, bdim, offsets, counts, degree, limit,
                     *, channel_tile=False, primal=False, directed=False, fused_receiver=False):
    columns = _columns(rows, bdim)
    groups = _path_groups(specs, limit)
    tiles = 1 if channel_tile else (channels + 31) // 32
    tile_offsets = {degree: base // channels * 32 for degree, base in offsets.items()} if channel_tile else None
    channel = "channel_start+threadIdx.x%32" if channel_tile else f"(task%{tiles})*32+threadIdx.x%32"
    lines = [
        ("__global__ void primal_message" if primal else "__global__ void tangent_message")
        + "(const float* X,const float* H,const float* TX,const float* TH,"
        "const float* R,const int32_t* J,const float* TR,const float* G,const float* TG,"
        "const int64_t* S,const int64_t* D,const int64_t* PTR,const int64_t* ARCS,float* O,int64_t N"
        + (",int channel_start) {" if channel_tile else ") {"),
        "const int64_t task=(static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x)/32;",
        f"const int channel={channel};",
        "const int group=blockIdx.y;",
        f"const int64_t dst=task/{tiles};",
        "if(dst>=N)return;",
    ]
    if channels % 32:
        lines.append(f"if(channel>={channels})return;")
    for g, paths in enumerate(groups):
        lines.append(f"if(group=={g}) {{")
        for path, _, _, _, _, _, m in paths:
            lines.extend(f"float a{path}_{k}=0.0f;" for k in range(m))
        lines.extend([
            "for(int64_t i=PTR[dst];i<PTR[dst+1];++i) {",
            ("const int64_t e=ARCS[i]; const bool flip=false;" if directed
             else "const int64_t arc=ARCS[i],e=arc/2; const bool flip=arc%2;"),
            "const int interval=J[e]; if(interval<0) continue;",
            "const int64_t src=flip?D[e]:S[e];",
            f"const int64_t row=static_cast<int64_t>(interval)*{(degree+1)*width};",
            "const float r=R[e],tr=TR?TR[e]:0.0f;",
        ])
        for h in range(hdim):
            lines.append(f"const float h{h}=H[e*{hdim}+{h}];")
            if not primal:
                lines.append(f"const float th{h}=TH[e*{hdim}+{h}];")
        input_groups = {}
        for path in paths:
            input_groups.setdefault((path[1], path[2]), []).append(path)
        for (ni, xb), inputs in input_groups.items():
            lines.append("{")
            for i in range(ni):
                col = xb + i * channels
                lines.append(f"const float x{i}=X[src*{xdim}+{col}+channel];")
                if not primal:
                    lines.append(f"const float tx{i}=TX[src*{xdim}+{col}+channel];")
            for path, _, _, bb, stride, _, m in inputs:
                offset = path * channels
                odd = ((ni-1)//2 + (m-1)//2) % 2
                lines.append("{")
                lines.append(f"const float* p=G+row+{offset}+channel;")
                sign = "(flip?-1.0f:1.0f)" if odd else "1.0f"
                lines.append(f"const float sign={sign};")
                if primal:
                    lines.append("const float g=gate_value(p,r)*sign;")
                else:
                    lines.append("const float2 gate=gate_and_slope(p,r);")
                    lines.append(f"const float g=gate.x*sign,tg=fmaf(gate.y,tr,TG?gate_value(TG+row+{offset}+channel,r):0.0f)*sign;")
                if not primal:
                    for i in range(ni):
                        lines.append(f"const float p{i}=g*x{i},t{i}=fmaf(g,tx{i},tg*x{i});")
                for k in range(m):
                    if fused_receiver:
                        from ..generated_csr_forward import _accumulate
                        lines.append(_accumulate(columns,ni,bb,stride,m,k,f"a{path}_{k}",tangent=True))
                        continue
                    values, tangent = [], []
                    for i in range(ni):
                        terms = columns[bb + i*stride + k]
                        if terms:
                            basis = _sum(f"{_literal(a)}*h{h}" for h, a in terms)
                            basis_tangent = _sum(f"{_literal(a)}*th{h}" for h, a in terms)
                            if primal:
                                values.append(f"x{i}*({basis})")
                            else:
                                tangent.extend((f"t{i}*({basis})", f"p{i}*({basis_tangent})"))
                    value = f"g*({_sum(values)})" if primal else _sum(tangent)
                    lines.append(f"a{path}_{k}+={value};")
                lines.append("}")
            lines.append("}")
        lines.append("}")
        for path, _, _, _, _, offset, m in paths:
            for k in range(m):
                if channel_tile:
                    output = _output_index(offset // channels * 32, m, k, 32, odim // channels * 32,
                                           tile_offsets, counts, "dst")
                    output = output.replace("+channel", "+threadIdx.x%32")
                else:
                    output = _output_index(offset, m, k, channels, odim, offsets, counts, "dst")
                lines.append(f"O[{output}]=a{path}_{k};")
        lines.append("}")
    lines.append("}")
    return "\n".join(lines), tiles, len(groups)


@lru_cache(maxsize=None)
def _extension(specs, xdim, odim, c, paths, offsets, counts, rows, hdim, bdim, degree_layout, tiled,
               cotangent_tile, degree, tangent_limit, directed, accelerated=False, adjacent=False, fast_frame=False):
    from torch.utils.cpp_extension import load_inline

    width = c * paths
    source = live_message.mixed_adjoint_kernel(specs, xdim, odim, c, paths, offsets, counts, rows,
                                               hdim, bdim, degree_layout, direct=True, tiled=tiled,
                                               cotangent_tile=cotangent_tile, degree=degree, directed=directed)
    groups = len({(path[2], path[1]) for path in specs}) if tiled else 1
    parameter_tasks = 1 if cotangent_tile else ((c + 31) // 32) * groups
    fused = fast_frame and accelerated and degree_layout and not (tiled or cotangent_tile or directed) and (
        c == 64 and degree in (3,5) and xdim == 256 and odim == 2560 and paths == 10)
    receiver, tasks, grid_groups = _receiver_source(specs, xdim, odim, c, width, rows, hdim, bdim,
                                       dict(offsets), dict(counts), degree, tangent_limit,
                                       channel_tile=cotangent_tile, directed=directed, fused_receiver=fused)
    specialized = accelerated and degree_layout and not (tiled or cotangent_tile) and c in (64, 128)
    scalar_input = specialized and (directed or c == 64) and xdim == c and paths <= 4 and hdim <= 16
    if specialized and c == 128:
        receiver = _channel_major(receiver, tasks)
    if specialized and not scalar_input:
        # Keep the two edge warps of a CTA in one channel slab. Rewrite only
        # the mixed kernel, before appending the independent CSR traversal.
        source = _substitute(source, f"task>=E*{parameter_tasks}", "task>=E")
        source = _substitute(source, f"e=task/{parameter_tasks};", "e=task;")
        source = _substitute(source, f"channel=(task%{parameter_tasks})*32", "channel=blockIdx.y*32")
    header = """#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
"""
    source = (header + _polynomial_helpers(degree, width) + live_message.coefficient_adjoint_source(width, degree)
              + source + "\n" + receiver)
    if specialized:
        source = re.sub(r'const (float|int64_t|int32_t)\* ([A-Z]+)',r'const \1* __restrict__ \2',source)
        source = source.replace('if(value==0.0f&&slope==0.0f)return;', '')
        source = source.replace("__global__ void mixed(", "template<bool Full> __global__ void __launch_bounds__(128,3) mixed(")
        source = source.replace("__global__ void tangent_message(", "template<bool Full> __global__ void tangent_message(")
        source = (source.replace('TG?gate_value(', '(!Full&&TG)?gate_value(')
                  .replace('has_tg?gate_value(', '(!Full&&has_tg)?gate_value(')
                  .replace('has_tr?TR[','(Full||has_tr)?TR[').replace('TR?TR[','(Full||TR)?TR[')
                  .replace('W?W[','(Full||W)?W[').replace('W?-W[','(Full||W)?-W['))
        if scalar_input:
            source = source.replace("__launch_bounds__(128,3) mixed", "__launch_bounds__(128,8) mixed")
            source = source.replace("void tangent_message(", "void __launch_bounds__(128,8) tangent_message(")
            source = re.sub(r'\bTX\[[^\]]+\]',r'((Full||!TX)?0.0f:\g<0>)',source)
    functions = ["tangent", "parameters"]
    extra_declaration = ""
    if cotangent_tile:
        primal, primal_tasks, primal_groups = _receiver_source(specs, xdim, odim, c, width, rows, hdim, bdim, dict(offsets),
            dict(counts), degree, tangent_limit, channel_tile=True, primal=True, directed=directed)
        source += "\n" + primal
        source += f"""
void primal(torch::Tensor x,torch::Tensor h,torch::Tensor r,torch::Tensor j,torch::Tensor table,torch::Tensor s,
            torch::Tensor d,torch::Tensor ptr,torch::Tensor arcs,torch::Tensor output,int64_t channel) {{
    const c10::cuda::CUDAGuard guard(x.device());
    const int64_t n=x.size(0);
    if(!n)return;
    const dim3 grid((n*{primal_tasks}+3)/4,{primal_groups});
    primal_message<<<grid,128,0,at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(),
        h.data_ptr<float>(),nullptr,nullptr,r.data_ptr<float>(),j.data_ptr<int32_t>(),nullptr,
        table.data_ptr<float>(),nullptr,s.data_ptr<int64_t>(),d.data_ptr<int64_t>(),ptr.data_ptr<int64_t>(),
        arcs.data_ptr<int64_t>(),output.data_ptr<float>(),n,channel);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}}
"""
        functions.append("primal")
        extra_declaration = "\nvoid primal(" + ",".join(["torch::Tensor"]*10) + ",int64_t);"
    channel_decl = ",int64_t channel" if cotangent_tile else ""
    channel_arg = "channel," if cotangent_tile else ""
    tangent_channel = ",channel" if cotangent_tile else ""
    source += f"""
void tangent(torch::Tensor x,torch::Tensor h,torch::Tensor tx,torch::Tensor th,torch::Tensor r,
             torch::Tensor j,torch::Tensor tr,torch::Tensor table,torch::Tensor tt,torch::Tensor s,
             torch::Tensor d,torch::Tensor ptr,torch::Tensor arcs,torch::Tensor dv{channel_decl}) {{
    const c10::cuda::CUDAGuard guard(x.device());
    const int64_t n=x.size(0);
    if(!n)return;
    const dim3 grid((n*{tasks}+3)/4,{grid_groups});
    tangent_message<<<grid,128,0,at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(),h.data_ptr<float>(),
        tx.data_ptr<float>(),th.data_ptr<float>(),r.data_ptr<float>(),j.data_ptr<int32_t>(),
        tr.numel()?tr.data_ptr<float>():nullptr,table.data_ptr<float>(),tt.numel()?tt.data_ptr<float>():nullptr,
        s.data_ptr<int64_t>(),d.data_ptr<int64_t>(),ptr.data_ptr<int64_t>(),arcs.data_ptr<int64_t>(),dv.data_ptr<float>(),n{tangent_channel});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}}
void parameters(torch::Tensor x,torch::Tensor h,torch::Tensor tx,torch::Tensor th,torch::Tensor r,
                torch::Tensor j,torch::Tensor tr,torch::Tensor table,torch::Tensor tt,torch::Tensor s,
                torch::Tensor d,torch::Tensor v,torch::Tensor w,torch::Tensor dx,torch::Tensor dt,int64_t shards{channel_decl}) {{
    const c10::cuda::CUDAGuard guard(x.device());
    const int64_t e=s.numel();
    if(!e)return;
    mixed<<<(e*{parameter_tasks}+3)/4,128,0,at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(),h.data_ptr<float>(),
        tx.data_ptr<float>(),th.data_ptr<float>(),v.data_ptr<float>(),w.numel()?w.data_ptr<float>():nullptr,
        s.data_ptr<int64_t>(),d.data_ptr<int64_t>(),table.data_ptr<float>(),tt.numel()?tt.data_ptr<float>():nullptr,
        r.data_ptr<float>(),j.data_ptr<int32_t>(),tr.numel()?tr.data_ptr<float>():nullptr,dx.data_ptr<float>(),nullptr,
        dt.data_ptr<float>(),{channel_arg}x.size(0),e,table.size(0),shards,tr.numel()!=0,tt.numel()!=0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}}
"""
    if specialized:
        if scalar_input:
            source = source.replace("tx.data_ptr<float>()", "(tx.numel()?tx.data_ptr<float>():nullptr)")
        else:
            source = _substitute(source, f"mixed<<<(e*{parameter_tasks}+3)/4,128,",
                f"mixed<<<dim3((e+1)/2,{parameter_tasks}),64,")
        for name, check in (("tangent_message", "tr.numel()&&!tt.numel()"),
                            ("mixed", "tr.numel()&&!tt.numel()&&w.numel()")):
            begin = source.index(name+"<<<")
            if scalar_input:
                check += "&&!tx.numel()"
            end = source.index(";", begin)+1
            launch = source[begin:end]
            source = (source[:begin] + f"if ({check}) {{\n" + launch.replace("<<<","<true><<<")
                      + "\n} else {\n" + launch.replace("<<<","<false><<<") + "\n}" + source[end:])
    declaration = ('#include <torch/extension.h>\nvoid tangent(' + ','.join(['torch::Tensor']*14) + f'{channel_decl});\n'
                   'void parameters(' + ','.join(['torch::Tensor']*15) + f',int64_t{channel_decl});'
                   + extra_declaration)
    layout = "degree" if degree_layout else "path"
    tile_name = "_channel" if cotangent_tile else "_groups" if tiled else ""
    degree_name = "" if degree == 5 else f"_d{degree}"
    if directed:
        degree_name += "_directed_mh2" if accelerated else "_directed"
    if adjacent:
        from .polynomial import _adjacent
        source = _adjacent(source, c * paths)
        degree_name += "_adjv1"
    limit_name = "" if tangent_limit == 24 else f"_a{tangent_limit}"
    if specialized:
        limit_name += "_efslab1" if c == 128 else "_efscalar1" if scalar_input else "_efsplit1"
    if fused:
        limit_name += "_fma"
    extension = load_inline(name=f"ictc_joint_mixed_{layout}_{xdim}_{odim}_{paths}{tile_name}_w1{degree_name}{limit_name}_fg_bg",
                            cpp_sources=declaration,
                            cuda_sources=source, functions=functions,
                            extra_cflags=["-O3"], extra_cuda_cflags=["-O3"])
    extension._ictc_empty_tx = scalar_input
    return extension


def _take_mixed(state):
    """Consume at most one mixed pullback, keeping this task marked until it ends.

    A trainable *linear* readout can yield a differentiable first cotangent
    independent of the message. A direct loss may then visit the message
    before its sibling mixed pullbacks. _will_engine_execute_node alone
    cannot tell whether that visit has already happened.
    """
    task = torch._C._current_graph_task_id()
    if task not in state:
        if torch.is_grad_enabled():
            return None
        torch.autograd.Variable._execution_engine.queue_callback(lambda: state.pop(task, None))
    pending = state.get(task)
    state[task] = None
    return pending


class _GeometryAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, r, interval, table, src, dst, grad, ptr, arcs, spec, needed, carry, *weights):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, y, r, interval, table, src, dst, grad, ptr, arcs, *weights)
        ctx.spec, ctx.carry = spec, carry
        if weights:
            from .message_projection import transpose

            v = transpose(grad, weights, spec["plan"])
        else:
            v = grad
        order = spec.get("parameter_order")
        if order is not None:
            y, r, interval, src, dst = (z.index_select(0, order) for z in (y, r, interval, src, dst))
        dx, dy, dr, _ = live_message._first(x, y, r, interval, table, src, dst, v, spec, (*needed, False))
        if order is not None:
            if dy is not None:
                dy = torch.empty_like(dy).index_copy_(0, order, dy)
            if dr is not None:
                dr = torch.empty_like(dr).index_copy_(0, order, dr)
        return dx, dy, dr

    @staticmethod
    def backward(ctx, tx, ty, tr):
        x, y, r, interval, table, src, dst, grad, ptr, arcs, *weights = ctx.saved_tensors
        if torch.is_grad_enabled() or any(required_gradients((y, r), ctx.needs_input_grad[1:3])):
            raise RuntimeError("Joint message adjoints require parameter-only training backward")
        empty = table.new_empty(0)
        scalar_input = not weights and getattr(ctx.spec["joint_extension"], "_ictc_empty_tx", False)
        tx = (empty if scalar_input else torch.zeros_like(x)) if tx is None else tx.contiguous()
        ty = torch.zeros_like(y) if ty is None else ty.contiguous()
        tr = empty if tr is None else tr.contiguous()
        spec = ctx.spec
        extension = spec["joint_extension"]
        if weights:
            from .message_projection import _tiled_projection

            weight_needs = required_gradients(weights, ctx.needs_input_grad[13:])
            dv, dw = _tiled_projection(x, y, r, interval, table, src, dst, ptr, arcs, weights, spec,
                                        grad=grad, needed=weight_needs, tangents=(tx, ty, tr))
        else:
            tangent = x.new_empty(x.size(0), spec["plan"]["odim"])
            extension.tangent(x, y, tx, ty, r, interval, tr, table, empty, src, dst, ptr, arcs, tangent)
            dv, dw = tangent, ()
        if ctx.carry is not None:
            state, message_node = ctx.carry
            task = torch._C._current_graph_task_id()
            try:
                runs_message = torch._C._will_engine_execute_node(message_node)
            except (RuntimeError, AttributeError, AssertionError):
                runs_message = False
            if runs_message and task not in state:
                # One outstanding mixed VJP can be fused with the direct one.
                # Additional or late VJPs contribute through the ordinary
                # parameter pullback below instead of overwriting that slot.
                state[task] = (tx, ty, tr, grad)
                torch.autograd.Variable._execution_engine.queue_callback(lambda: state.pop(task, None))
                return None, None, None, None, None, None, None, dv, None, None, None, None, None, *dw
        if weights:
            from .message_projection import _tiled_parameters

            dx, dt = _tiled_parameters(x, y, r, interval, table, src, dst, None, grad,
                                        tx, ty, tr, weights, spec)
        else:
            dx, dt = _parameters(x, y, r, interval, table, src, dst, grad, empty, tx, ty, tr, spec)
        return dx, None, None, None, dt, None, None, dv, None, None, None, None, None, *dw


def _parameters(x, y, r, interval, table, src, dst, v, direct, tx, ty, tr, spec):
    order = spec.get("parameter_order")
    if (order is None and table.numel()*table.element_size() >= (96<<20)
            and spec['plan']['xdim']==512 and spec.get("omat_training")):
        order=(interval//3072).argsort(stable=True)
    if order is not None:
        y, r, interval, src, dst, ty, tr = (z.index_select(0, order) if z.numel() else z
                                          for z in (y, r, interval, src, dst, ty, tr))
    if not spec["live_gate_degree_layout"]:
        v = live_message._convert_layout(v, spec["plan"], to_degree=False)
        if direct.numel():
            direct = live_message._convert_layout(direct, spec["plan"], to_degree=False)
    dx = torch.zeros_like(x)
    shards = spec.get("joint_gate_shards", spec["live_gate_shards"])
    partial = table.new_zeros(shards, *table.shape)
    spec["joint_extension"].parameters(x, y, tx, ty, r, interval, tr, table, table.new_empty(0),
                                        src, dst, v, direct, dx, partial, shards)
    return dx, partial[0] if shards == 1 else partial.sum(0)


class Message(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, r, interval, table, unit, src, dst, ptr, incidences, spec):
        out = live_message._forward(x, y, r, interval, table, unit, src, dst, ptr, incidences, spec)
        ctx.save_for_backward(x, y, r, interval, table, src, dst, ptr, incidences)
        ctx.spec = spec
        ctx.joint_state = {}
        return out

    @staticmethod
    def backward(ctx, grad):
        x, y, r, interval, table, src, dst, ptr, arcs = ctx.saved_tensors
        needed = required_gradients((y, r, table), tuple(ctx.needs_input_grad[i] for i in (1, 2, 4)))
        grad = grad.contiguous()
        spec = ctx.spec
        if torch.is_grad_enabled() and not needed[2] and any(needed[:2]):
            carry = (ctx.joint_state, ctx) if grad.requires_grad else None
            dx, dy, dr = _GeometryAdjoint.apply(x, y, r, interval, table, src, dst, grad, ptr, arcs, spec,
                                                needed[:2], carry)
            dt = None
        elif (tangents := _take_mixed(ctx.joint_state)) is not None:
            if torch.is_grad_enabled():
                raise RuntimeError("Periodic message interpolation supports second derivatives")
            tx, ty, tr, v = tangents
            dx, dt = _parameters(x, y, r, interval, table, src, dst, v, grad, tx, ty, tr, spec)
            dy = dr = None
        else:
            args = x, y, r, interval, table, src, dst, grad, spec, needed
            dx, dy, dr, dt = live_message._Adjoint.apply(*args) if torch.is_grad_enabled() else live_message._first(*args)
        return dx, dy, dr, None, dt, *(None,) * 6


def prepare(spec, *, tiled=False, cotangent_tile=False):
    p, projection = spec["plan"], spec["projection"]
    return _extension(p["path_specs"], p["xdim"], p["odim"], p["c"], p["p"],
        tuple(p["ooffset"].items()), tuple(p["counts"].items()), projection["static_rows"],
        projection["hdim"], projection["bdim"], spec["live_gate_degree_layout"], tiled, cotangent_tile,
        spec.get("live_gate_degree", 5), spec.get("tangent_accumulator_limit", 48),
        spec.get("directed_edges", False),
        spec.get("mh1_training", False) if spec.get("directed_edges", False) else spec.get("accelerated_training", False),
        adjacent=spec.get("adjacent", False), fast_frame=spec.get("fast_frame", False))
