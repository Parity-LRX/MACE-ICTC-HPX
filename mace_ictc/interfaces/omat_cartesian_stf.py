# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Sparse Cartesian representatives for the frozen second-message transpose."""
from functools import lru_cache
from itertools import combinations_with_replacement, permutations
from typing import NamedTuple

import torch

from ..models.generated_cartesian_message import _literal, _sum
from ..models.periodic.adjoint import _columns


class ReverseSTF(NamedTuple):
    transform: tuple
    columns: tuple
    condition: float
    errors: tuple


def _check(original, changed, transform):
    """Check all input axes and all output rows, including their transposes."""
    a = original.flatten(0, 1)
    delta = changed.flatten(0, 1) @ transform - a
    return tuple(float(torch.linalg.matrix_norm(delta, order) /
                       torch.linalg.matrix_norm(a, order).clamp_min(1.))
                 for order in (1, float("inf"), "fro"))


@torch.no_grad()
def plan(layout, columns, both=False):
    """Compress the seven-dimensional basis using the model's own Cartesian rows.

    E[a,j,k] below is the rank-two STF basis read from the vector ×
    quadrupole path. Recover Q[i,j,k,:] from E @ Q[i] = C7[i] on its
    five-dimensional image. Keep six entries with two equal indices
    and one xyz. The three missing diagonal entries follow from zero
    trace. This construction never samples physical bond directions.
    """
    rows = list(columns)
    tensors, positions = {}, {}
    for ell, _, ni, _, base, stride, _, _ in layout:
        m = 2*ell + 1
        slots = tuple(base + i*stride + k for i in range(ni) for k in range(m))
        active = {h for slot in slots for h, _ in columns[slot]}
        if active == set(range(4, 9)) and (ni,m) == (3,3):
            key = "basis"
        elif both and active == set(range(4, 9)) and (ni,m) in ((1,5),(3,7)):
            key = "trace" if ni==1 else "up"
        elif active == set(range(9, 16)) and (ni,m) in ((3,5), (1,7)):
            key = "vector" if ni == 3 else "scalar"
        elif any(h >= (4 if both else 9) for h in active):
            return None
        else:
            continue
        if key in tensors:
            return None
        start, size = (9,7) if key in ("vector","scalar") else (4,5)
        matrix = torch.zeros(len(slots), size, device="cpu", dtype=torch.float64)
        for j, slot in enumerate(slots):
            for h, value in columns[slot]:
                matrix[j, h-start] += float(value)
        positions[key] = slots
        tensors[key] = matrix.float().double().view(ni,m,size)
    expected = {"basis","vector","scalar"}
    if both:
        expected.update(("trace","up"))
    if set(tensors) != expected:
        return None
    if any(not torch.isfinite(v).all() for v in tensors.values()):
        return None
    E = tensors["basis"].permute(2,0,1)
    E = (E + E.transpose(1,2)) * .5
    diag = E.diagonal(dim1=1,dim2=2)
    diag.sub_(diag.mean(1,keepdim=True))
    basis = E.flatten(1)
    gram = basis @ basis.T
    if not float(torch.linalg.cond(gram)) < 8.:
        return None
    projection = torch.linalg.solve(gram,basis).T
    q = (projection @ tensors["vector"]).view(3,3,3,7)
    q = sum(q.permute(*axes,3) for axes in permutations(range(3))) / 6.
    triples = [abc for abc in combinations_with_replacement(range(3),3) if len(set(abc)) > 1]
    transform = torch.stack([q[t] for t in triples])
    cond = float(torch.linalg.cond(transform))
    if not cond < 8.:
        return None
    # A single normalization preserves repeated coefficients across axes.
    norm = transform.square().sum(1).mean().sqrt()
    transform = (transform/norm).float().double()
    vector = torch.zeros_like(tensors["vector"])
    for i in range(3):
        # Q_iii = -sum_{j!=i} Q_ijj. The coefficient is a difference
        # of two diagonal entries. Both orders of each j,k pair coincide.
        for j in range(3):
            if i != j:
                h = triples.index(tuple(sorted((i,j,j))))
                vector[i,:,h] = (E[:,j,j] - E[:,i,i])*norm
            for k in range(j+1,3):
                h = triples.index(tuple(sorted((i,j,k))))
                vector[i,:,h] = 2.*E[:,j,k]*norm
    scalar = tensors["scalar"] @ torch.linalg.inv(transform)
    errors = []
    projections = [("vector", vector), ("scalar", scalar)]
    if both:
        # Independently store xx, yy, xy, xz, yz. The third diagonal of
        # the symmetric matrix is -xx-yy. Thus C4 requires only the three
        # vector cotangent components plus their signs.
        frame = torch.stack((E[:,0,0],E[:,1,1],E[:,0,1],E[:,0,2],E[:,1,2])).float().double()
        if not float(torch.linalg.cond(frame)) < 8.:
            return None
        inverse = torch.linalg.inv(frame)
        restore = torch.zeros_like(tensors["basis"])
        restore[0,0,0] = restore[1,1,1] = 1.
        restore[2,2,:2] = -1.
        for t,(j,k) in enumerate(((0,1),(0,2),(1,2)),2):
            restore[j,k,t] = restore[k,j,t] = 1.
        # In the upward coupling, recover the seven independent entries
        # of the receiver STF from the off-diagonal input coefficients.
        # Each off-diagonal contributes twice. The xyz coefficient occurs
        # for all three input axes. Use their common symmetric average.
        source = tensors["up"] @ inverse
        entries = {}
        for i in range(3):
            for t,(j,k) in enumerate(((0,1),(0,2),(1,2)),2):
                key = tuple(sorted((i,j,k)))
                entries.setdefault(key,[]).append(.5*source[i,:,t])
        Q = {key:torch.stack(v).mean(0) for key,v in entries.items()}
        def get(i,j,k):
            return Q[tuple(sorted((i,j,k)))]
        for i in range(3):
            Q[i,i,i] = -sum(get(i,j,j) for j in range(3) if j!=i)
        upper = torch.zeros_like(source)
        for i in range(3):
            upper[i,:,0] = get(i,0,0) - get(i,2,2)
            upper[i,:,1] = get(i,1,1) - get(i,2,2)
            for t,(j,k) in enumerate(((0,1),(0,2),(1,2)),2):
                upper[i,:,t] = 2.*get(i,j,k)
        projections.extend((("basis",restore),("trace",tensors["trace"]@inverse),("up",upper)))
    for key, proposed in projections:
        value = proposed.float().double()
        start = 9 if key in ("vector","scalar") else 4
        error = _check(tensors[key], value, transform if start==9 else frame)
        if not all(v <= 32*torch.finfo(torch.float32).eps for v in error):
            return None
        errors.append(error)
        for slot, coeff in zip(positions[key], value.flatten(0,1).tolist(), strict=True):
            rows[slot] = tuple((start+j,a) for j,a in enumerate(coeff) if a != 0.)
    if both:
        transform = torch.block_diag(frame,transform)
        cond = float(torch.linalg.cond(transform))
        if not cond < 8.:
            return None
    return ReverseSTF(tuple(map(tuple,transform.tolist())), tuple(map(tuple,rows)), cond, tuple(errors))


@lru_cache(maxsize=8)
def cached_plan(layout, rows, bdim, both=False):
    return plan(layout, _columns(rows, bdim), both)


def expressions(transform, name):
    transform = tuple(transform)
    start = 16-len(transform)
    return [_sum([f"{_literal(a)}*{name}{start+j}" for j,a in enumerate(row) if a != 0.])
            for row in transform]


def transpose_source(stf):
    """A single in-place transpose per physical half bond, after every page."""
    out = expressions(zip(*stf.transform), "q")
    start = 16-len(stf.transform)
    load = "\n".join(f"const float q{j}=h[{j}];" for j in range(start,16))
    store = "\n".join(f"h[{start+j}]={v};" for j,v in enumerate(out))
    return f"""
__global__ void omat_restore(float* __restrict__ dh, int64_t edges) {{
    const int64_t row=int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (row>=edges) return;
    float* h=dh+16*row;
    {load}
    {store}
}}
void joint_restore(torch::Tensor dh) {{
    TORCH_CHECK(dh.is_cuda() && dh.scalar_type()==at::kFloat && dh.is_contiguous()
                && dh.numel()%16==0, "OMat harmonic cotangent storage");
    const int64_t n=dh.numel()/16;
    if (!n) return;
    TORCH_CHECK((n+127)/128 < (1LL<<31), "OMat transpose grid overflow");
    const c10::cuda::CUDAGuard guard(dh.device());
    omat_restore<<<(n+127)/128,128,0,at::cuda::getCurrentCUDAStream()>>>(dh.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}}
"""
