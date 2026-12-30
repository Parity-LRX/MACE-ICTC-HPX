# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Joint direct and force-loss pullbacks for MH-1's species-independent product.

For a term b times v(x) times x_j and output cotangents g, r, the bank
derivative is r v x_j + g (dv[h] x_j + v h_j). Differentiating the same
term with respect to its features produces the direct and Hessian terms.
Each CTA sums the single bank across 16 atoms before writing partials.
"""
import importlib.util
import os
from pathlib import Path
import sys

import torch

from .factorized_circuit import _literal, _sum
from .monomial_operator import triton
from .species_circuit import _BANK_GRAD_WORKSPACE_BYTES

_KERNELS={}


def _generate(pair, final, size):
    width=pair["sizes"][3] if pair is not None else 0
    p,m=final["sizes"][2:]
    prefixes={}
    if pair is not None:
        for a,b,_,out,value in pair["entries"]:
            prefixes.setdefault(out,[]).append((a,b,value))
    groups={}
    for left,right,path,out,value in final["entries"]:
        groups.setdefault(left,[]).append((right,path,out,value))
    lines=["import triton", "import triton.language as tl", "", "@triton.jit",
           "def joint(X,A,G,H,W,DX,DA,N,C:tl.constexpr,BLOCK:tl.constexpr,STEPS:tl.constexpr):",
           "    row=tl.program_id(0).to(tl.int64)*BLOCK+tl.arange(0,BLOCK)",
           "    group=row//C;c=row%C"]
    indent = "    "
    def emit(code):
        lines.append(indent+code)
    emit(f"wa=c*{p}")
    for path in range(p):
        emit(f"w{path}=tl.load(A+wa+{path})")
        emit(f"b{path}=tl.full((BLOCK,),0.,tl.float32)")
    emit("for step in tl.range(0,STEPS,num_stages=1):")
    indent = "        "
    emit("n=group*STEPS+step;valid=n<N")
    for i in range(size):
        emit(f"d{i}=tl.full((BLOCK,),0.,tl.float32)")
    locations=[f"(n*{size}+{i})*C+c" for i in range(size)]
    for key,var in [('X','x'),('H','h')]:
        for i,idx in enumerate(locations):emit(f"{var}{i}=tl.load({key}+{idx},valid,0.)")
    for key,var in [('G','g'),('W','r')]:
        for i in range(m):emit(f"{var}{i}=tl.load({key}+(n*{m}+{i})*C+c,valid,0.)")
    emit(f"x{size}=tl.full((BLOCK,),1.,tl.float32)")
    emit(f"h{size}=tl.full((BLOCK,),0.,tl.float32)")
    for left,entries in groups.items():
        identity=left>=width
        terms=prefixes.get(left,[])
        value=f"x{left-width}" if identity else _sum(f"{_literal(v)}*x{a}*x{b}" for a,b,v in terms)
        tangent=f"h{left-width}" if identity else _sum(f"{_literal(v)}*(h{a}*x{b}+x{a}*h{b})" for a,b,v in terms)
        emit(f"v={value}")
        emit(f"hv={tangent}")
        for j,(right,path,out,coeff) in enumerate(entries):
            a=_literal(coeff)
            emit(f"val{j}=x{right}*g{out}")
            emit(f"der{j}=h{right}*g{out}+x{right}*r{out}")
            emit(f"b{path}=b{path}+{a}*(hv*val{j}+v*der{j})")
            if right!=size:
                emit(f"d{right}=d{right}+{a}*w{path}*(hv*g{out}+v*r{out})")
        slope=_sum(f"{_literal(a)}*w{path}*der{j}" for j,(_,path,_,a) in enumerate(entries))
        if identity:
            if left-width!=size:
                emit(f"d{left-width}=d{left-width}+({slope})")
        else:
            emit("bv="+_sum(f"{_literal(a)}*w{path}*val{j}" for j,(_,path,_,a) in enumerate(entries)))
            emit("dbv="+slope)
            for a,b,coefficient in terms:
                for i,other in ((a,b),(b,a)):
                    if i!=size:
                        emit(f"d{i}=d{i}+{_literal(coefficient)}*(dbv*x{other}+bv*h{other})")
    for i,idx in enumerate(locations):
        emit(f"tl.store(DX+{idx},d{i},valid)")
    for path in range(p):lines.append(f"    tl.store(DA+({path}*tl.cdiv(N,STEPS)+group)*C+c,b{path})")
    return "\n".join(lines)+"\n"


def _joint(plan):
    pair,final=plan["pair"],plan["final"]
    key=(plan["input_size"],None if pair is None else (pair['sizes'],pair['entries']),final['sizes'],final['entries'])
    if key not in _KERNELS:
        root=Path(os.environ.get("TRITON_CACHE_DIR",str(Path.home()/".triton/cache")))/"independent_circuits"
        root.mkdir(parents=True,exist_ok=True)
        name=f"ictc_mh1_joint_{os.getpid()}_{len(_KERNELS)}_{id(plan)}"
        path=root/f"{name}.py"
        path.write_text(_generate(pair,final,plan["input_size"]))
        spec=importlib.util.spec_from_file_location(name,path)
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
        _KERNELS[key]=module.joint
    return _KERNELS[key]


def dispatch(x,bank,plan,g,tangent,direct):
    nodes,c=x.size(0),bank.size(1)
    bank=bank.contiguous()
    paths=bank.size(2)
    steps=16
    tile=steps*(_BANK_GRAD_WORKSPACE_BYTES//(paths*c*x.element_size()))
    x,tangent,direct,g=(v.transpose(1,2).contiguous() for v in (x,tangent,direct,g))
    dx=torch.empty_like(x)
    dw=torch.zeros_like(bank)
    kernel=_joint(plan)
    for i in range(0,nodes,tile):
        j=min(nodes,i+tile)
        groups=triton.cdiv(j-i,steps)
        scratch=x.new_empty(paths,groups,c)
        kernel[(groups*(c//128),)](x[i:j],bank,g[i:j],tangent[i:j],direct[i:j],
            dx[i:j],scratch,j-i,c,128,steps,num_warps=4,enable_fp_fusion=True)
        dw[0].add_(scratch.sum(1).T)
        del scratch
    return dx.transpose(1,2),dw
