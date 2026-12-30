"""Ordinary checkpoint ZBL against the independent directed wrapper."""

import pytest
import torch

triton = pytest.importorskip("triton")
import triton.language as tl

from mace_ictc.hp.periodic_graph import PeriodicGraph
from mace_ictc.models.periodic.ordinary_zbl import OrdinaryZBL, radial_term, unwrap_zbl
from mace_ictc.models.zbl import ZBLConfig, ZBLRepulsionWrapper, compute_zbl_pair_energy


_NUMBERS = (14, 1, 8, 6)
_CUDA = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip,
                            reason="NVIDIA CUDA Triton required")


class _ZeroBackbone(torch.nn.Module):
    max_radius = 5.

    def forward(self, pos, *args, **kwargs):
        return pos.new_zeros(len(pos))


def _config():
    return ZBLConfig(True, .8, 1.2, .241, .713)


def _graph(device, count=10):
    # A star plus one periodic self image, with one unconnected node.
    numbers = torch.tensor([8, 14, 1], device=device)[torch.arange(count+2, device=device)%3]
    src = torch.zeros(count+1, dtype=torch.long, device=device)
    dst = torch.arange(1, count+2, device=device)
    src[-1] = dst[-1] = 2
    shift = torch.zeros(count+1, 3, dtype=torch.int32, device=device)
    shift[-1, 0] = 1
    return PeriodicGraph._from_single_cell_half_bonds(numbers, src, dst, shift)


def _directed(graph, vectors):
    """Use the real wrapper and its own pointwise formula and counting."""
    model = ZBLRepulsionWrapper(_ZeroBackbone(), _config())
    pos = vectors.new_zeros(graph.num_atoms, 3)
    return model(pos, graph._numbers, graph._batch, *graph._directed(), None,
                 precomputed_edge_vec=torch.cat((vectors, -vectors)))


def _types(graph):
    return graph._native_model_types(graph._model_species(_NUMBERS)[0])


def _same(a, b, dtype=torch.float64):
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    if dtype == torch.float32:
        bound = 32*torch.finfo(dtype).eps*max(1., float(b.abs().max()))
        assert float((a.double()-b.double()).abs().max()) <= bound
    else:
        torch.testing.assert_close(a, b, rtol=3e-12, atol=3e-11)


def test_zbl_extract_exact_wrapper_and_freeze_configuration():
    core = _ZeroBackbone()
    assert unwrap_zbl(core) == (core, None)
    wrapper = ZBLRepulsionWrapper(core, _config())
    assert unwrap_zbl(ZBLRepulsionWrapper(core, ZBLConfig())) == (core, None)
    actual, config = unwrap_zbl(wrapper)
    assert actual is core and config == _config()
    wrapper.zbl_exponent = .5
    assert config.exponent == _config().exponent
    pair = OrdinaryZBL(_NUMBERS, config, "cpu")
    config.energy_scale = 0.
    assert pair.pair_params.dtype == torch.float64
    assert not pair.pair_params.requires_grad
    graph = _graph("cpu")
    vectors = torch.full((graph.num_bonds, 3), .33, dtype=torch.float64)
    _same(pair.torch_atomic(graph, vectors), _directed(graph, vectors))

    class Subclass(ZBLRepulsionWrapper):
        pass

    with pytest.raises(ValueError, match="subclass"):
        unwrap_zbl(Subclass(core, _config()))
    with pytest.raises(ValueError, match="Nested"):
        unwrap_zbl(ZBLRepulsionWrapper(wrapper, _config()))
    for name, value in (("inner_cutoff", float("nan")), ("outer_cutoff", float("inf")),
                        ("exponent", float("inf")), ("energy_scale", float("nan")),
                        ("outer_cutoff", 5.01), ("inner_cutoff", 0.), ("outer_cutoff", .7),
                        ("exponent", -.1), ("energy_scale", -.1)):
        invalid = ZBLRepulsionWrapper(core, _config())
        setattr(invalid, "zbl_"+name, value)
        with pytest.raises(ValueError):
            unwrap_zbl(invalid)
    for name, value in (("exponent", 1.e4), ("energy_scale", 1.e308)):
        config = _config()
        setattr(config, name, value)
        with pytest.raises(ValueError, match="FP64"):
            OrdinaryZBL(_NUMBERS, config, "cpu")


def test_zbl_half_bonds_strides_nonuniform_seeds_and_second_derivatives():
    graph = _graph("cpu")
    pair = OrdinaryZBL(_NUMBERS, _config(), "cpu")
    r = torch.tensor([.02, .38, .79999, .8, .80001, .937, 1.19999, 1.2, 1.20001,
                      2.1, .91], dtype=torch.float64)
    vectors = r.new_zeros(len(r), 6)
    vectors[:, 0] = r
    vectors[5, 2] = .151
    vectors = vectors[:, ::2].requires_grad_()
    seed = torch.linspace(-.8, .75, 2*graph.num_atoms, dtype=torch.float64)[1::2]
    direction = torch.cos(torch.arange(vectors.numel(), dtype=torch.float64)).view_as(vectors)

    def derivatives(energy):
        grad, = torch.autograd.grad(energy, vectors, seed, create_graph=True)
        hvp, = torch.autograd.grad(grad, vectors, direction)
        return energy, grad, hvp

    for actual, ref in zip(derivatives(pair.torch_atomic(graph, vectors)),
                           derivatives(_directed(graph, vectors)), strict=True):
        _same(actual, ref)
    _same(pair.torch_atomic(graph, vectors, _types(graph)), _directed(graph, vectors))


def test_zbl_periodic_self_image_two_incidences_and_virial():
    index = torch.tensor([0])
    graph = PeriodicGraph._from_single_cell_half_bonds(
        torch.tensor([8]), index, index, torch.tensor([[1, 0, 0]], dtype=torch.int32))
    pair = OrdinaryZBL(_NUMBERS, _config(), "cpu")
    x = torch.zeros(1, 3, dtype=torch.float64, requires_grad=True)
    cell = (.93*torch.eye(3, dtype=torch.float64)[None]).requires_grad_()
    vector = graph._vectors(x, cell)
    config = _config()
    value = compute_zbl_pair_energy(vector, graph._numbers, index, index,
                                   inner_cutoff=config.inner_cutoff, outer_cutoff=config.outer_cutoff,
                                   exponent=config.exponent, energy_scale=config.energy_scale)
    actual = pair.torch_atomic(graph, vector)
    _same(actual, 2*value)
    force, virial = torch.autograd.grad(actual.sum(), (x, cell), retain_graph=True)
    expected, = torch.autograd.grad(_directed(graph, vector).sum(), cell)
    assert not force.any() and virial.abs().max()>0
    _same(virial, expected)


def test_zbl_empty_and_clamped_distances():
    empty = torch.empty(0, dtype=torch.long)
    graph = PeriodicGraph._from_single_cell_half_bonds(
        torch.tensor([1, 8]), empty, empty, torch.empty(0, 3, dtype=torch.int32))
    pair = OrdinaryZBL(_NUMBERS, _config(), "cpu")
    v = torch.empty((0, 3), dtype=torch.float64, requires_grad=True)
    atomic = pair.torch_atomic(graph, v)
    assert not atomic.any() and torch.autograd.grad(atomic.sum(), v)[0].shape == v.shape
    a = torch.ones_like(atomic)
    pair.atomic_add(graph, v.new_empty(0), _types(graph), a)
    assert torch.equal(a, torch.ones_like(a))

    graph = _graph("cpu", 2)
    v = torch.zeros(3, 3, dtype=torch.float64)
    v[:, 0] = torch.tensor([0., .99e-12, 1.e-12], dtype=v.dtype)
    v.requires_grad_()
    g, = torch.autograd.grad(pair.torch_atomic(graph, v).sum(), v, create_graph=True)
    assert not g[:2].any() and g[2, 0]<0
    assert torch.isfinite(torch.autograd.grad(g.sum(), v)[0]).all()
    ref, = torch.autograd.grad(_directed(graph, v).sum(), v)
    _same(g, ref)


@triton.jit
def _radial_check(R, TYPES, S, T, PAIR, SEED, OUT, N, RS, TS, SS,
                  Z: tl.constexpr, INNER: tl.constexpr, OUTER: tl.constexpr, B: tl.constexpr):
    e = tl.program_id(0).to(tl.int64)*B+tl.arange(0, B)
    valid = e<N
    s, t = tl.load(S+e, valid, 0), tl.load(T+e, valid, 0)
    a, b = tl.load(TYPES+s*TS, valid, -1), tl.load(TYPES+t*TS, valid, -1)
    radius = tl.load(R+e*RS, valid, 0.).to(tl.float64)
    weight = tl.load(SEED+s*SS, valid, 0).to(tl.float64)+tl.load(SEED+t*SS, valid, 0).to(tl.float64)
    tl.store(OUT+e, radial_term(radius, a, b, PAIR, Z, INNER, OUTER)*weight, valid)


@_CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_zbl_cuda_node_prefix_and_weighted_derivative(dtype):
    graph = _graph("cuda", 149)
    pair = OrdinaryZBL(_NUMBERS, _config(), "cuda")
    n, e = graph.num_atoms, graph.num_bonds
    types = torch.empty(2*n, device="cuda", dtype=torch.long)[::2]
    types.copy_(_types(graph))
    radius = torch.linspace(.59, 1.8, e*2, device="cuda", dtype=dtype)[::2]
    radius[:6] = radius.new_tensor([.799999, .8, .800001, 1.199999, 1.2, 1.200001])
    radius[-1] = .913
    radius.requires_grad_()
    ref = _directed(graph, torch.stack((radius, radius*0, radius*0), -1))

    class Recorder:
        calls = 0

        def add(self, kernel, grid, *args, **options):
            self.calls += 1
            kernel[grid](*args, **options)

    recorder = Recorder()
    for owned, compact in ((0, False), (13, True), (13, False), (n, False)):
        length = owned if compact else n
        buffer = torch.full((length*2+4,), .37, device="cuda", dtype=torch.float64)
        atom = buffer[2:2+length*2:2]
        before = buffer.clone()
        pair.atomic_add(graph, radius, types, atom, owned_nodes=owned, recorder=recorder)
        if owned:
            _same(atom[:owned]-.37, ref[:owned], dtype)
        assert torch.equal(buffer[1::2], before[1::2])
        assert torch.equal(buffer[2+2*owned:], before[2+2*owned:])
        assert torch.equal(buffer[:2], before[:2])
    assert recorder.calls == 3

    ids = torch.arange(n, device="cuda")
    for seed in (ids<13, (ids%2)==0, torch.tensor([True], device="cuda").expand(n),
                 torch.linspace(-.7, .4, 2*n, device="cuda", dtype=torch.float64)[::2]):
        out = torch.empty(e, device="cuda", dtype=torch.float64)
        _radial_check[(triton.cdiv(e, 128),)](
            radius, types, graph._source, graph._receiver, pair.pair_params, seed, out, e,
            radius.stride(0), types.stride(0), seed.stride(0), pair.species, pair.inner,
            pair.outer, 128, num_warps=4, enable_fp_fusion=False)
        grad, = torch.autograd.grad(ref, radius, seed.to(dtype), retain_graph=True)
        _same(out, grad, dtype)


@_CUDA
def test_zbl_cuda_clamp_endpoint_and_inactive_block():
    graph = _graph("cuda", 131)
    pair = OrdinaryZBL(_NUMBERS, _config(), "cuda")
    r = torch.full((graph.num_bonds,), pair.outer, dtype=torch.float64, device="cuda")
    r[:4] = r.new_tensor([0., .99e-12, 1.e-12, 1.01e-12])
    seed = r.new_ones(graph.num_atoms)
    out = torch.empty_like(r)
    _radial_check[(triton.cdiv(len(r), 128),)](
        r, _types(graph), graph._source, graph._receiver, pair.pair_params, seed, out, len(r),
        1, 1, 1, pair.species, pair.inner, pair.outer, 128, num_warps=4, enable_fp_fusion=False)
    assert not out[:2].any() and (out[2:4]<0.).all() and not out[4:].any()
    r.requires_grad_()
    ref = _directed(graph, torch.stack((r, r*0, r*0), -1))
    _same(out, torch.autograd.grad(ref.sum(), r)[0])
