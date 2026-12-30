# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""General receiver code generation and additive VJPs against an FP64 primal."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")
from mace_ictc.models.generated_cartesian_message import _literal
from mace_ictc.models.periodic import frozen_receiver_message as receiver


def _metadata(c, hidden, edge):
    from mace_ictc.models.bond_projection import projection_plan
    from mace_ictc.models.fused_message import _plan
    from mace_ictc.models.ictd_irreps import EdgeWeightedPathPreservingTensorProduct

    allowed = [(i, j, k) for i in range(hidden+1) for j in range(edge+1) for k in range(edge+1)
               if abs(i-j) <= k <= i+j and not (i+j+k)%2]
    device = torch.device("cpu")
    with torch.random.fork_rng(devices=[]):
        tp = EdgeWeightedPathPreservingTensorProduct(channels=c, lmax=edge, allowed_paths=allowed,
                                                    internal_compute_dtype=torch.float32)
    projection = projection_plan(tp, tp._get_bond_projectors(device, torch.float32), device, torch.float32)
    p = dict(_plan(tp, range(hidden+1), device, True), inference_degree_layout=True,
             csr_accumulator_limit=24)
    return p, projection


def _subset(p, degrees):
    # Same local gate and output numbering as a degree workspace. The sparse
    # projector keeps the original columns, including paths outside the part.
    paths, offsets, counts, width = [], {}, {}, 0
    for ell in degrees:
        offsets[ell], counts[ell] = width, p["counts"][ell]
        for _, ni, xb, bb, stride, ob, m in p["path_specs"]:
            if m == 2*ell+1:
                paths.append((len(paths), ni, xb, bb, stride, width+ob-p["ooffset"][ell], m))
        width += (2*ell+1)*counts[ell]*p["c"]
    return dict(p, path_specs=tuple(paths), ooffset=offsets, counts=counts, odim=width, p=len(paths))


def _prefix_case(c, hidden, edge, degree, subset):
    """Four owner rows, five halo rows, and both orientations across the cut."""
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("NVIDIA CUDA SM80+ required")
    device = torch.device("cuda", torch.cuda.current_device())
    p, projection = _metadata(c, hidden, edge)
    if subset:
        p = _subset(p, subset)
    rng = torch.Generator(device=device).manual_seed(75624)

    def rand(*shape):
        return .15*torch.randn(*shape, device=device, dtype=torch.float32, generator=rng)

    # Row 0 spans multiple neighbor windows and a self image, row 2 is
    # isolated, and row 3 sees only negative intervals. Include halo-only edges.
    n = 9
    ix = torch.arange(51, device=device)
    s = torch.cat((4+ix%3, ix.new_tensor([0, 7, 1, 0, 5, 6, 3, 8])))
    t = torch.cat((ix*0, ix.new_tensor([7, 1, 0, 0, 6, 5, 8, 3])))
    destinations = torch.stack((t, s), dim=1).flatten()
    ptr = ix.new_zeros(n+1)
    ptr[1:] = torch.bincount(destinations, minlength=n).cumsum(0)
    arcs = destinations.argsort(stable=True)
    index = ((torch.arange(len(s), device=device)+1)%8-1).int()
    index[-2:] = -1
    r = torch.linspace(-1., 1., len(s), dtype=torch.float32, device=device)
    x, y = rand(n, p["xdim"]), rand(len(s), projection["hdim"])
    table = rand(7, degree+1, p["p"]*c)
    spec = dict(plan=p, projection=projection, radial_table=table, unit=table.new_ones(p["p"], c))
    return spec, rand, (x, y, r, index, s, t, ptr, arcs)


def _prefix_extensions(prepare, spec, degree, key, **options):
    def binding(**flags):
        return SimpleNamespace(_ictc_polynomial_options=dict(degree=degree, **flags))

    full_spec = dict(spec, polynomial_extension=binding())
    prefix_spec = dict(spec, polynomial_extension=binding(receiver_compact=True), receiver_compact=True)
    for bad in (dict(prefix_spec, receiver_compact=False), dict(prefix_spec, receiver_compact=1),
                dict(full_spec, receiver_compact=True)):
        assert prepare(bad, degree, **options) is None
    for flag in ("native_launch", "directed"):
        ext = binding(receiver_compact=True, **{flag: True})
        assert prepare(dict(prefix_spec, polynomial_extension=ext), degree, **options) is None
    full = prepare(full_spec, degree, **options)[key]
    local = prepare(prefix_spec, degree, **options)
    assert key not in prefix_spec and local["plan"] is spec["plan"]
    assert local["radial_table"] is spec["radial_table"]
    assert local[key]._ictc_receiver_compact and not full._ictc_receiver_compact
    assert prepare(full_spec, degree, **options)[key] is full
    return full, local[key]


@pytest.mark.parametrize("c,hidden,edge,degree", [
    (1, 0, 1, 3), (32, 1, 1, 3), (33, 1, 2, 5), (65, 2, 2, 7),
    (96, 1, 3, 3), (127, 2, 3, 5), (128, 3, 3, 3), (257, 3, 3, 7),
])
def test_general_codegen_and_resources(c, hidden, edge, degree):
    p, projection = _metadata(c, hidden, edge)
    rows = list(projection["static_rows"])
    rows[0] = ((rows[0][0][0], 2.**-70), *rows[0][1:])
    paths = receiver._layout(p, dict(projection, static_rows=tuple(rows)))
    assert len(paths) == p["p"]
    cuda, resources = receiver._source(paths, c, p["xdim"], p["odim"], p["p"], projection["hdim"], degree)
    assert _literal(2.**-70) in cuda and cuda.count("*v") == sum(map(len, rows))
    assert cuda.count("=valid ? gate_and_slope") == p["p"]
    assert cuda.count("atomicAdd(DH+") == cuda.count("atomicAdd(DR+") == len(resources)
    assert "int64_t channel=tile*TILE" in cuda and "int64_t(banks[k])" in cuda
    assert "if(valid) atomicAdd(DX+" in cuda
    assert "if(!valid)" not in cuda and "if (!valid)" not in cuda
    assert receiver._tile(c) in (32, 64)
    for group, (gates, size, stash) in zip(receiver._groups(paths), resources, strict=True):
        assert gates <= 10 and size <= 96 and stash <= 48 and not stash%4
        assert sum(path.m for path in group) <= 48
        assert len({x for path in group for x, _ in path.inputs}) <= 10
    if hidden == 3:
        assert len(resources) > 1
        assert receiver._layout(_subset(p, (1, 3)), projection)
    assert receiver._layout(dict(p, odim=p["odim"]-1), projection) is None
    assert receiver.prepare({}, degree) is None


def test_reject_mixed_or_wrong_harmonic_degree():
    p, projection = _metadata(32, 1, 3)
    assert receiver._layout(p, dict(projection, keys=(0, 2, 1, 3))) is None
    rows = list(projection["static_rows"])
    # A scalar-to-scalar path may use only the scalar harmonic. A tiny
    # added odd component or an even component of another degree must fail.
    col = p["path_specs"][0][3]
    for h in (1, 4):
        bad = rows.copy()
        bad[h] = (*bad[h], (col, 2.**-70))
        assert receiver._layout(p, dict(projection, static_rows=tuple(bad))) is None
        bad[0] = tuple(term for term in bad[0] if term[0] != col)
        assert receiver._layout(p, dict(projection, static_rows=tuple(bad))) is None


@pytest.mark.parametrize("c,hidden,edge,part", [
    (32, 1, 1, None), (65, 2, 2, None), (219, 1, 3, None), (128, 3, 3, None),
    (128, 3, 3, (0, 3)), (128, 3, 3, (1, 2)), (219, 3, 3, (1, 2)),
])
def test_receiver_input_groups(c, hidden, edge, part):
    p, projection = _metadata(c, hidden, edge)
    if part:
        p = _subset(p, part)
    paths = receiver._layout(p, projection)
    old, new = receiver._groups(paths), receiver._groups(paths, "input")
    assert old == receiver._groups(paths, "original")
    assert tuple(sorted((path for group in new for path in group), key=lambda a: a.gate)) == paths
    for group in new:
        assert [path.gate for path in group] == sorted(path.gate for path in group)
        assert len(group) <= 10 and sum(path.m for path in group) <= 48
        assert sum(path.size for path in group) <= 96
        assert len({x for path in group for x, _ in path.inputs}) <= 10

    def reads(groups):
        return sum(len({x for path in group for x, _ in path.inputs}) for group in groups)

    assert reads(new) <= reads(old) and len(new) <= len(old)
    args = paths, c, p["xdim"], p["odim"], p["p"], projection["hdim"], 3
    original, _ = receiver._source(*args)
    cuda, resources = receiver._source(*args, grouping="input")
    assert cuda.count("atomicAdd(DX+") == reads(new)
    assert cuda.count("atomicAdd(DR+") == cuda.count("atomicAdd(DH+") == len(new)
    assert cuda.count("=valid ? gate_and_slope") == p["p"]
    assert all(stash <= 48 and not stash % 4 for _, _, stash in resources)
    if part:
        assert len(new) < len(old) and reads(new) < reads(old)
        assert cuda != original
    if hidden == 1 or (reads(new), len(new)) == (reads(old), len(old)):
        assert new == old and cuda == original
    with pytest.raises(ValueError, match="grouping"):
        receiver.prepare({}, 3, grouping="invalid")


def _reference(p, projection, x, y, table, r, index, s, t, v):
    """Differentiate the two original incident messages, without precontraction."""
    matrix = torch.zeros(projection["hdim"], projection["bdim"], dtype=torch.float64)
    for h, row in enumerate(projection["static_rows"]):
        for col, a in row:
            matrix[h, col] += a
    x, y, r = (a.double().requires_grad_() for a in (x, y, r))
    n, c = len(x), p["c"]
    angles = y @ matrix.to(y.device)
    coeff = table.double()[index.long().clamp_min(0)]
    value = coeff[:, -1]
    for k in reversed(range(coeff.size(1)-1)):
        value = value*r[:, None] + coeff[:, k]
    gates = torch.where(index[:, None] >= 0, value, 0.).view(len(r), p["p"], c)
    total = x.new_zeros(())
    flat = v.double().flatten()
    for path, ni, xb, bb, stride, ob, m in p["path_specs"]:
        ell = (m-1)//2
        start, pitch = p["ooffset"][ell], p["counts"][ell]*c
        offset = (ob-start)//m
        rows = v.size(0)
        block = flat.narrow(0, rows*start, rows*m*pitch).view(rows, m, pitch)[:, :, offset:offset+c]
        if rows < n:
            # Pad each degree plane independently. Halo rows can still be senders.
            block = torch.cat((block, block.new_zeros(n-rows, m, c)))
        basis = torch.stack([angles[:, bb+i*stride:bb+i*stride+m] for i in range(ni)], dim=1)
        features = x[:, xb:xb+ni*c].view(n, ni, c)
        to_t = torch.bmm(basis.transpose(1, 2), features[s])
        to_s = torch.bmm(basis.transpose(1, 2), features[t])
        sign = (-1)**(ell + (ni-1)//2)
        total = total + ((to_t*block[t]+sign*to_s*block[s])*gates[:, path, None, :]).sum()
    return torch.autograd.grad(total, (x, y, r))


@pytest.mark.parametrize("c,hidden,edge,degree,subset,grouping", [
    (32, 1, 1, 3, None, "original"), (65, 2, 2, 5, None, "original"),
    (128, 3, 3, 3, None, "original"), (33, 1, 3, 7, (0, 3), "original"),
    (128, 3, 3, 3, (0, 3), "input"), (128, 3, 3, 3, (1, 2), "input"),
    (219, 3, 3, 3, (1, 2), "input"),
])
def test_cuda_general_receiver_vjp(c, hidden, edge, degree, subset, grouping):
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("NVIDIA CUDA SM80+ required")
    device = torch.device("cuda", torch.cuda.current_device())
    p, projection = _metadata(c, hidden, edge)
    if subset:
        p = _subset(p, subset)
    rng = torch.Generator(device=device).manual_seed(78530)

    def rand(*shape):
        return .15*torch.randn(*shape, device=device, dtype=torch.float32, generator=rng)

    table = rand(7, degree+1, p["p"]*c)
    # Only the existing forward's options are needed by the receiver compiler.
    # This isolates the VJP and avoids JIT-compiling a second oracle kernel.
    fwd = SimpleNamespace(_ictc_polynomial_options=dict(degree=degree, accumulate_angular=True))
    spec = dict(plan=p, projection=projection, radial_table=table, polynomial_extension=fwd)
    assert receiver.prepare(dict(spec, receiver_compact=True), degree) is None
    local = (receiver.prepare(spec, degree) if grouping == "original"
             else receiver.prepare(spec, degree, grouping=grouping))
    assert "receiver_extension" not in spec and local["plan"] is p
    assert local["polynomial_extension"] is fwd and local["radial_table"] is table
    op = local["receiver_extension"]
    groups = receiver._groups(receiver._layout(p, projection), grouping)
    assert op._ictc_receiver_gates == tuple(tuple(path.gate for path in group) for group in groups)
    assert op._ictc_receiver_inputs == tuple(len(receiver._features(group)) for group in groups)
    if hidden == 1:
        assert receiver.prepare(spec, degree, grouping="input")["receiver_extension"] is op
    for n, edges, pad in ((17, 87, 0), (5, 8, 1)):
        ix = torch.arange(edges, device=device)
        s, t = (7*ix+1) % (n-1), (11*ix+3) % (n-1)
        t[:35] = 0
        s[0] = t[0]  # both incidences of one self image
        destinations = torch.stack((t, s), dim=1).flatten()
        ptr = ix.new_zeros(n+1)
        ptr[1:] = torch.bincount(destinations, minlength=n).cumsum(0)
        arcs = destinations.argsort(stable=True)
        j = ((ix+1)%8-1).int()
        r = torch.linspace(-1., 1., edges, dtype=torch.float32, device=device)
        hd = projection["hdim"]
        y = rand(edges*hd+pad)[pad:].view(edges, hd)
        x = rand(n, p["xdim"])
        seeds = rand(*x.shape), rand(*y.shape), rand(edges)
        actual = tuple(a.clone() for a in seeds)
        expected = tuple(a.double() for a in seeds)
        # A second call with different coordinates and seed simulates the
        # accumulation into a previous layer's already-live DH and DR.
        for coordinate in (r, -r):
            v = rand(n, p["odim"])
            args = x, y, table, coordinate, j, s, t
            reference = _reference(p, projection, *args, v)
            op.receiver_adjoint(*args, ptr, arcs, v, *actual)
            for result, value, delta in zip(actual, expected, reference, strict=True):
                value.add_(delta)
                error = (result.double()-value).abs().amax()
                limit = 32*torch.finfo(torch.float32).eps*value.abs().amax().clamp_min(1.)
                assert error <= limit, (error, limit)
            assert torch.equal(actual[0][-1], seeds[0][-1])
            assert torch.equal(actual[1][j<0], seeds[1][j<0])
            assert torch.equal(actual[2][j<0], seeds[2][j<0])
        with pytest.raises(RuntimeError, match="complete incidence"):
            op.receiver_adjoint(*args, ptr[:-1], arcs, v, *actual)


@pytest.mark.parametrize("c,hidden,edge,degree,subset", [
    (65, 2, 2, 5, None), (128, 3, 3, 3, (0, 3)), (128, 3, 3, 3, (1, 2)),
])
def test_receiver_prefix_vjp(c, hidden, edge, degree, subset):
    spec, rand, graph = _prefix_case(c, hidden, edge, degree, subset)
    x, y, r, index, s, t, ptr, arcs = graph
    p, table = spec["plan"], spec["radial_table"]
    full, op = _prefix_extensions(receiver.prepare, spec, degree, "receiver_extension",
                                  grouping="input" if subset else "original")
    assert op.receiver_adjoint is full.receiver_adjoint_compact
    assert op._ictc_receiver_groups == full._ictc_receiver_groups
    seeds = rand(*x.shape), rand(*y.shape), rand(len(s))
    for rows, cells in ((4, index), (1, index), (0, index), (4, torch.full_like(index, -1)), (len(x), index)):
        # Both the original full CSR and a pointer with a clamped suffix are legal.
        pointer = ptr if rows != 1 else ptr.clamp_max(ptr[rows])
        v = rand(rows, p["odim"])
        actual = tuple(a.clone() for a in seeds)
        args = x, y, table, r, cells, s, t
        op.receiver_adjoint(*args, pointer, arcs, v, *actual)
        if not rows or cells is not index:
            assert all(torch.equal(a, b) for a, b in zip(actual, seeds, strict=True))
            continue
        reference = _reference(p, spec["projection"], *args, v)
        for result, seed, delta in zip(actual, seeds, reference, strict=True):
            expected = seed.double() + delta
            error = (result.double()-expected).abs().amax()
            limit = 32*torch.finfo(torch.float32).eps*expected.abs().amax().clamp_min(1.)
            assert error <= limit, (error, limit)
        skipped = (cells < 0) | ((s >= rows) & (t >= rows))
        assert torch.equal(actual[1][skipped], seeds[1][skipped])
        assert torch.equal(actual[2][skipped], seeds[2][skipped])
        if rows == 4:
            assert not torch.equal(actual[0][4:8], seeds[0][4:8])
    short = v[:4]
    with pytest.raises(RuntimeError, match="full receiver rows"):
        full.receiver_adjoint(*args, ptr, arcs, short, *actual)
    with pytest.raises(RuntimeError, match="complete incidence"):
        op.receiver_adjoint(*args, ptr[:5], arcs, short, *actual)
    with pytest.raises(RuntimeError, match="receiver prefix"):
        op.receiver_adjoint(*args, ptr, arcs, rand(len(x)+1, p["odim"]), *actual)
    with pytest.raises(RuntimeError, match="cotangents"):
        op.receiver_adjoint(*args, ptr, arcs, short, actual[0][:4], actual[1], actual[2])
