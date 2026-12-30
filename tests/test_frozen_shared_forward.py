# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Full-write shared forward against the two directed FP64 messages."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")
from mace_ictc.models.generated_cartesian_message import _literal
from mace_ictc.models.periodic import frozen_shared_forward as shared
from test_frozen_receiver_message import _metadata, _prefix_case, _prefix_extensions, _subset


def _source(p, projection, degree, tile, fields, window):
    return shared._source(p["path_specs"], p["c"], p["xdim"], p["odim"],
                          tuple(p["ooffset"].items()), tuple(p["counts"].items()),
                          projection["static_rows"], projection["bdim"], degree, tile, fields, window)


@pytest.mark.parametrize("c,hidden,edge,degree,tile,fields,window", [
    (1, 0, 1, 3, 32, 32, 8),
    (65, 1, 2, 5, 64, 48, 16),
    (96, 2, 3, 7, 32, 32, 16),
    (128, 3, 3, 3, 128, 56, 8),
    (219, 3, 3, 3, 128, 64, 16),
])
def test_shared_forward_resources(c, hidden, edge, degree, tile, fields, window):
    p, projection = _metadata(c, hidden, edge)
    assert shared._layout(p, projection)
    cuda, groups, size = _source(p, projection, degree, tile, fields, window)
    assert size <= 24*1024 and all(0 < m <= fields and cols <= 7*m for m, cols in groups)
    assert sum(m for m, _ in groups)*c == p["odim"]
    assert cuda.count("O[")*c == p["odim"] and "]+=" not in cuda
    assert cuda.count("gate_value(G+row+") == p["p"]
    assert cuda.count("barrier();") == 2*len(groups)
    assert "int64_t channel=tile*TILE" in cuda and "int64_t(bank)*(DEG+1)*WIDTH" in cuda
    assert "if (!valid)" not in cuda and "if (!n || !e)" not in cuda
    assert not any(tag in cuda for tag in ("@GATHER@", "@CONSUME@", "@BLOCKS@", "atomicAdd"))
    assert shared.prepare({}, degree) is None
    for invalid in (dict(tile=16), dict(fields=49), dict(window=32)):
        with pytest.raises(ValueError):
            shared.prepare({}, degree, **invalid)


def test_degree_workspaces_fit_one_block_each():
    p, projection = _metadata(128, 3, 3)
    for part, expected in (((0, 3), 46), ((1, 2), 53)):
        subset = _subset(p, part)
        _, groups, size = _source(subset, projection, 3, 128, 56, 16)
        assert len(groups) == 1 and groups[0][0] == expected and size <= 24*1024


def test_shared_forward_rejects_overlapping_receiver_planes():
    p, projection = _metadata(1, 0, 1)
    assert p["odim"] == 4 and p["ooffset"] == {0: 0, 1: 1}
    # For N=1 the slots are 0,1,2,3 even with the wrong scalar pitch.
    # For N=2 scalar receiver 1 and vector receiver 0 then both write 2.
    bad = dict(p, counts={0: 2, 1: 1})
    assert shared._layout(bad, projection) is None
    assert shared._layout(dict(p, counts={1: 1}), projection) is None
    assert shared._layout(dict(p, counts={0: 1, 1: 1, 2: 1}), projection) is None
    assert shared._layout(dict(p, ooffset={0: 0}), projection) is None
    assert shared._layout(dict(p, ooffset={0: 0, 1: 0}), projection) is None
    assert shared._layout(dict(p, ooffset={0: 0, 1: 2}, odim=5), projection) is None
    assert shared._layout(dict(p, odim=5), projection) is None
    assert shared._layout(dict(p, counts={0: 1, 1: 1, 2: 0}), projection)
    assert shared._layout(dict(p, ooffset={0: 0, 1: 1, 2: 4}), projection)


def test_split_by_unique_projected_columns():
    # Nine 7x7 paths fit the register cap. Distinct columns overflow a
    # 16-incidence window, but common subexpressions can share one slot.
    specs = tuple((i, 7, 0, i*49, 7, i*7, 7) for i in range(9))
    p = dict(path_specs=specs, c=1, p=9, bdim=441, xdim=7, odim=63,
             inference_degree_layout=True, counts={3: 9}, ooffset={3: 0})
    for repeated, window, expected in (
            (False, 16, ((49, 343), (14, 98))),
            (False, 8, ((63, 441),)),
            (True, 16, ((63, 1),))):
        row = tuple((i, 1. if repeated else float(i+1)) for i in range(441))
        projection = dict(static_rows=(row,), bdim=441, hdim=1, keys=[0])
        assert shared._layout(p, projection)
        _, groups, size = _source(p, projection, 3, 128, 64, window)
        assert groups == expected and size <= 24*1024
    assert shared._storage(380, 16)[1] == 24*1024
    assert shared._storage(381, 16)[1] > 24*1024


def test_shared_forward_preserves_columns():
    # The first output uses h3. The next two share a column with h1 before
    # h3, including a repeated term much smaller than FP32 epsilon.
    tiny = 2.**-70
    rows = ((), ((1, 1.), (1, tiny), (2, 1.), (2, tiny)), (),
            ((0, 3.), (1, 2.), (2, 2.)))
    projection = dict(static_rows=rows, bdim=3, hdim=4, keys=[0, 1])
    p = dict(path_specs=((0, 1, 0, 0, 3, 0, 3),), c=65, p=1, bdim=3, xdim=65, odim=195,
             inference_degree_layout=True, counts={1: 1}, ooffset={1: 0})
    assert shared._layout(p, projection)
    cuda, groups, _ = _source(p, projection, 3, 64, 48, 16)
    assert groups == ((3, 2),) and cuda.count("x0*b0.y") == 2
    assert f"(1.0f*h1) + ({_literal(tiny)}*h1) + (2.0f*h3)" in cuda
    assert "sign*gate_value" in cuda
    # Even an entirely empty projector has to overwrite each component.
    empty = dict(projection, static_rows=((),)*4)
    cuda, groups, _ = _source(p, empty, 3, 32, 32, 8)
    assert groups == ((3, 0),) and cuda.count("O[") == 3


def _reference(p, projection, x, y, table, r, index, s, t, receivers=None):
    n, c, edges = x.size(0), p["c"], s.numel()
    rows = n if receivers is None else receivers
    out = torch.zeros(rows, p["odim"], device=x.device, dtype=torch.float64)
    if not edges:
        return out
    matrix = torch.zeros(projection["hdim"], projection["bdim"], dtype=torch.float64)
    for h, row in enumerate(projection["static_rows"]):
        for col, coeff in row:
            matrix[h, col] += coeff
    # Reverse the raw harmonic basis, independently of the kernel's gate sign.
    signs = [(-1)**ell for ell in projection["keys"] for _ in range(2*ell+1)]
    y = y.double()
    projected = torch.cat((y, y*y.new_tensor(signs))) @ matrix.to(y.device)
    coeff = table.double()[index.long().clamp_min(0)]
    value = coeff[:, -1]
    for k in reversed(range(coeff.size(1)-1)):
        value = value*r.double()[:, None] + coeff[:, k]
    gates = torch.where(index[:, None] >= 0, value, 0.).view(edges, p["p"], c)
    src, dst = torch.cat((s, t)), torch.cat((t, s))
    inputs = x.double()[src]
    for gate, ni, xb, bb, stride, ob, m in p["path_specs"]:
        basis = torch.stack([projected[:, bb+i*stride:bb+i*stride+m] for i in range(ni)], dim=1)
        features = inputs[:, xb:xb+ni*c].view(2*edges, ni, c)
        product = torch.bmm(basis.transpose(1, 2), features)
        weighted = product*gates[:, gate, None, :].repeat(2, 1, 1)
        result = out.new_zeros(n, m, c).index_add_(0, dst, weighted)
        ell = (m-1)//2
        start, pitch = p["ooffset"][ell], p["counts"][ell]*c
        slot = (ob-start)//m
        plane = out.flatten().narrow(0, start*rows, rows*m*pitch).view(rows, m, pitch)
        plane[:, :, slot:slot+c].copy_(result[:rows])
    return out


@pytest.mark.parametrize("c,hidden,edge,degree,tile,fields,window,subset", [
    (1, 0, 1, 3, 32, 32, 8, None),
    (65, 2, 2, 5, 64, 48, 16, None),
    (128, 3, 3, 3, 64, 48, 16, None),
    (128, 3, 3, 3, 128, 56, 16, (1, 2)),
    (219, 3, 3, 3, 128, 64, 8, (1, 2)),
    (33, 2, 3, 7, 32, 32, 16, (0, 3)),
])
@torch.no_grad()
def test_shared_forward_cuda(c, hidden, edge, degree, tile, fields, window, subset):
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("NVIDIA CUDA SM80+ required")
    device = torch.device("cuda", torch.cuda.current_device())
    p, projection = _metadata(c, hidden, edge)
    if subset:
        p = _subset(p, subset)
    rng = torch.Generator(device=device).manual_seed(855035)

    def rand(*shape):
        return .15*torch.randn(*shape, device=device, dtype=torch.float32, generator=rng)

    table = rand(7, degree+1, p["p"]*c)
    unit = table.new_ones(p["p"], c)
    original = table.clone()
    old = SimpleNamespace(_ictc_polynomial_options=dict(degree=degree))
    spec = dict(plan=p, projection=projection, radial_table=table, unit=unit, polynomial_extension=old)
    assert shared.prepare(dict(spec, receiver_compact=True), degree) is None
    assert shared.prepare(dict(spec, plan=dict(p, odim=p["odim"]-1)), degree) is None
    bad_counts = p["counts"].copy()
    bad_counts[next(iter(bad_counts))] += 1
    assert shared.prepare(dict(spec, plan=dict(p, counts=bad_counts)), degree) is None
    local = shared.prepare(spec, degree, tile=tile, fields=fields, window=window)
    assert local and "forward_extension" not in spec and local["plan"] is p
    assert local["radial_table"] is table and local["polynomial_extension"] is old
    op = local["forward_extension"]
    regs, shared_bytes, local_bytes, threads, blocks = op.shared_attributes()
    assert regs > 0 and shared_bytes <= 24*1024 and local_bytes >= 0 and threads >= tile and blocks >= 1
    for n, edges, pad in ((17, 123, 0), (6, 9, 1), (3, 0, 0)):
        ix = torch.arange(edges, device=device)
        s, t = (7*ix+1) % (n-1), (11*ix+3) % (n-1)
        t[:51] = 0
        if edges:
            s[0] = t[0]
        destinations = torch.stack((t, s), dim=1).flatten()
        ptr = ix.new_zeros(n+1)
        ptr[1:] = torch.bincount(destinations, minlength=n).cumsum(0)
        arcs = destinations.argsort(stable=True)
        r = torch.linspace(-1., 1., edges, dtype=torch.float32, device=device)
        hd = projection["hdim"]
        y = rand(edges*hd+pad)[pad:].view(edges, hd)
        x = rand(n, p["xdim"])
        index = ((ix+1)%8-1).int()
        out = x.new_empty(n, p["odim"])
        for coord, cells in ((r, index), (-r, index), (r, torch.full_like(index, -1))):
            expected = _reference(p, projection, x, y, table, coord, cells, s, t)
            out.fill_(float("nan"))
            args = x, y, unit, table, coord, cells, s, t, x.new_empty(0), ptr, arcs, s.new_empty(0), out
            op.polynomial_forward(*args, 0, True)
            error = (out.double()-expected).abs().amax()
            limit = 32*torch.finfo(torch.float32).eps*expected.abs().amax().clamp_min(1.)
            assert error <= limit, (error, limit)
        assert not out.any()
        with pytest.raises(RuntimeError, match="unit-weight"):
            op.polynomial_forward(*args, 1, True)
        with pytest.raises(RuntimeError, match="unit-weight"):
            op.polynomial_forward(*args, 0, False)
    assert torch.equal(table, original)


@pytest.mark.parametrize("c,hidden,edge,degree,subset", [
    (65, 2, 2, 5, None), (128, 3, 3, 3, (0, 3)), (128, 3, 3, 3, (1, 2)),
])
@torch.no_grad()
def test_shared_forward_prefix(c, hidden, edge, degree, subset):
    spec, _, graph = _prefix_case(c, hidden, edge, degree, subset)
    x, y, r, index, s, t, ptr, arcs = graph
    p, table = spec["plan"], spec["radial_table"]
    full, op = _prefix_extensions(shared.prepare, spec, degree, "forward_extension",
                                  tile=128 if subset else 64, fields=56 if subset else 48)
    assert op.polynomial_forward is full.polynomial_forward_compact
    assert op.shared_attributes() == full.shared_attributes()
    assert op._ictc_shared_groups == full._ictc_shared_groups
    mask, hint = x.new_empty(0), s.new_empty(0)
    for rows, cells in ((4, index), (1, index), (0, index), (4, torch.full_like(index, -1)), (len(x), index)):
        pointer = ptr if rows != 1 else ptr.clamp_max(ptr[rows])
        backing = x.new_full((len(x)+2, p["odim"]), -23.)
        out = backing[1:rows+1].fill_(float("nan"))
        args = x, y, spec["unit"], table, r, cells, s, t, mask
        op.polynomial_forward(*args, pointer, arcs, hint, out, 0, True)
        assert (backing[0] == -23.).all() and (backing[rows+1:] == -23.).all()
        if not rows:
            continue
        expected = _reference(p, spec["projection"], x, y, table, r, cells, s, t, rows)
        error = (out.double()-expected).abs().amax()
        limit = 32*torch.finfo(torch.float32).eps*expected.abs().amax().clamp_min(1.)
        assert error <= limit, (error, limit)
        if cells is not index:
            assert not out.any()
    with pytest.raises(RuntimeError, match="full receiver rows"):
        full.polynomial_forward(*args, ptr, arcs, hint, out[:4], 0, True)
    with pytest.raises(RuntimeError, match="complete incidence"):
        op.polynomial_forward(*args, ptr[:5], arcs, hint, out[:4], 0, True)
    with pytest.raises(RuntimeError, match="receiver prefix"):
        op.polynomial_forward(*args, ptr, arcs, hint, backing[1:], 0, True)
