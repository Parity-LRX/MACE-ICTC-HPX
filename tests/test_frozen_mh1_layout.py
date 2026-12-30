# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Regression checks for the optional frozen MH-1 page and spline layouts."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_autocast_rejected_before_mh1_plan_construction_and_use(dtype):
    from mace_ictc.interfaces.mh1_inference import _PreparedMH1, prepare_mh1_inference
    from mace_ictc.interfaces.mh1_inference._schedule import make_hpx_mh1

    prepared = _PreparedMH1(None, None)
    calls = (lambda: prepare_mh1_inference(None, None),
             lambda: make_hpx_mh1(None, None, None, min_bond_A=.05),
             prepared, prepared.energy_and_forces)
    with torch.autocast("cuda", dtype=dtype):
        for call in calls:
            with pytest.raises(ValueError, match="CUDA autocast disabled"):
                call()
            assert torch.is_autocast_enabled("cuda")


def test_owner_masks_and_bounded_pages_do_not_change_receiver_extent(monkeypatch):
    from mace_ictc.interfaces.lammps_periodic_hp import KokkosPeriodicHP
    from mace_ictc.interfaces.mh1_inference import _schedule

    monkeypatch.delenv("MFF_DEBUG_BUNDLE", raising=False)
    monkeypatch.setattr(_schedule, "make_hpx_mh1", lambda model, data, half, **opts: data)
    engine = KokkosPeriodicHP.__new__(KokkosPeriodicHP)
    engine.execution_profile, engine.kind, engine.depth = "speed", "mh1", 2
    engine.offsets, engine.lower, engine.radial_bank = {8: 0.}, .05, "auto"
    engine._release_domain_plan = lambda **opts: None
    engine._mh1_plan = None
    z = torch.tensor([8])
    engine.model = SimpleNamespace(native=SimpleNamespace(atomic_numbers=z))
    topology = (z.expand(3), torch.tensor([0, 1]), torch.tensor([1, 2]), torch.zeros(2, 3))

    # Exercise the actual rebind across a complete capacity tile, a real
    # no-halo page, masked owners with and without MPI, and a full graph.
    for bounded, owners, exchange, prefix, eligible, receivers in (
            (True, -1, False, None, True, 3),
            (True, 3, False, None, False, 3),
            (True, 2, False, (3, 2), False, 3),
            (False, 2, False, None, False, 3),
            (False, 2, True, None, False, 2),
            (False, 3, True, None, False, 3),
            (False, 3, False, None, True, 3)):
        engine.feature_exchange = object() if exchange else None
        engine._capacity_bounded = bounded
        engine.set_topology(*topology, owners, capacity_layer_atoms=prefix)
        assert engine._mh1_plan["_frozen_local"] is eligible
        assert engine._mh1_plan["owned_nodes"] == receivers


@pytest.mark.parametrize("domain", ["prefix", "ghost", "compact", "masked"])
def test_rebinding_partial_graph_excludes_frozen_nodes(monkeypatch, domain):
    from mace_ictc.interfaces.mh1_inference import _schedule

    for switch in ("HPX_FROZEN_NODE_FUSION", "HPX_FROZEN_NODE_READOUT_FUSION",
                   "HPX_FROZEN_NODE_GEMM", "HPX_MH1_DEGREE_NODES", "HPX_MH1_BRIDGE",
                   "HPX_MH1_VECTOR_SPLINE", "HPX_MH1_PACK_CARTESIAN", "HPX_MH1_RECEIVER_DX",
                   "HPX_MH1_RECOMPUTE_GATE", "HPX_MH1_CONSUME_CACHE", "HPX_MH1_SPECIES_RESIDUAL"):
        monkeypatch.setenv(switch, "1")
    monkeypatch.setenv("HPX_MH1_JOINT_LAST", "seed")
    monkeypatch.setenv("HPX_MH1_NODE_CACHE_BYTES", str(1792 << 20))
    monkeypatch.setenv("HPX_MH1_NODE_PAGE", "10752")
    n = 17
    old = SimpleNamespace(graph=SimpleNamespace(layer_atoms=None, owned_nodes=n),
                          species=torch.zeros(n, dtype=torch.int64), bridge_stages=object())
    graph = dict(positions=torch.zeros(n, 3), node_attrs=torch.ones(n, 1),
                 edge_index=torch.empty(2, 0, dtype=torch.int64),
                 owned_nodes=n-1 if domain == "ghost" else n)
    if domain == "prefix":
        graph["_capacity_layer_atoms"] = (13, 6)
    if domain == "masked":
        # Full receiver extent can also describe a partial owner output
        # mask, an exchange with no ghosts, or a disconnected page.
        graph["_frozen_local"] = False

    def make_plan(model, data, half, *, reuse, node_page, **options):
        assert reuse is old
        meta = SimpleNamespace(layer_atoms=data.get("_capacity_layer_atoms"),
                               owned_nodes=data["owned_nodes"])
        return SimpleNamespace(graph=meta, species=old.species, page=node_page, radial_storage={},
                               node_stages=[SimpleNamespace(), SimpleNamespace()])

    # Isolate the real scheduling decision from graph arithmetic and JIT.
    monkeypatch.setattr(_schedule, "FusedMH1", make_plan)
    monkeypatch.setattr(_schedule, "PagedMH1", make_plan)
    monkeypatch.setattr(_schedule, "freeze_products", lambda plan: None)
    monkeypatch.setattr(_schedule, "pack_stages", lambda plan: None)
    conv = SimpleNamespace(projection=[SimpleNamespace(out_features=512)])
    model = SimpleNamespace(convolutions=[conv, conv])
    bank = "auto" if domain == "compact" else "full"
    plan = _schedule.make_hpx_mh1(model, graph, None, min_bond_A=.05, radial_bank=bank, reuse=old)
    # No graph-driven bank selection for zero edges or a forced full bank.
    assert plan.radial_storage == {}
    assert plan.page == (1024 if domain == "compact" else 2048)
    assert not hasattr(plan, "bridge_stages")
    assert not any(hasattr(stage, "frozen_vjp") for stage in plan.node_stages)


def test_compact_arc_limits(monkeypatch):
    from mace_ictc.interfaces.mh1_inference.frozen_arc import settings

    monkeypatch.setenv("HPX_MH1_SPLINE_ARCS", "1")
    monkeypatch.setenv("HPX_MH1_VECTOR_GEOMETRY", "first")

    def fields(edges, nodes=21504, pairs=9, width=128):
        def size(count):
            return SimpleNamespace(numel=lambda: count)

        layer = SimpleNamespace(
            graph=SimpleNamespace(src=size(edges), species=size(nodes), pairs=size(pairs)),
            projection={"hdim": 16}, radial=SimpleNamespace(intervals=192),
            plan={"p": 10, "c": 128, "xdim": width})
        return settings(layer)

    assert fields(1 << 22) == (True, True)
    assert fields(1 << 22, width=512) == (True, False)
    assert not fields(0)[0]
    assert not fields((1 << 22) + 1)[0]
    assert not fields(1024, nodes=1 << 31)[0]
    assert not fields(1024, pairs=1 << 22)[0]


@pytest.mark.parametrize("first", [True, False])
def test_inline_arc_admission_and_fallback(first):
    from mace_ictc.interfaces import frozen_policy as policy
    from mace_ictc.interfaces.mh1_inference.frozen_arc import inline_eligible

    def admitted(edges=(1 << 22) + 1, nodes=94080, pairs=64, *, prefix=False,
                 owned=None, full=True, odim=None, limit=24, capacity=None, missing_row=False):
        def size(n):
            return SimpleNamespace(numel=lambda: n)

        graph = SimpleNamespace(src=size(edges), species=size(nodes), pairs=size(pairs),
                                layer_atoms=capacity, owned_nodes=nodes if owned is None else owned)
        rows = tuple(() if missing_row and h == 15 else ((h, 1.),) for h in range(16))
        layer = SimpleNamespace(
            graph=graph, receiver_prefix=prefix, full=full, radial=SimpleNamespace(intervals=192),
            projection={"hdim": 16, "static_rows": rows},
            plan={"c": 128, "xdim": 128 if first else 512, "p": 4 if first else 10,
                  "odim": odim or (2048 if first else 5120)})
        return inline_eligible(layer, destination=first, receiver=not first, limit=limit)

    def scoped(auto=True, **overrides):
        values = dict(policy._defaults("mh1"), **overrides)
        return policy.scope(policy.Settings(values, auto, frozenset(overrides)))

    with scoped():
        assert admitted() and admitted(nodes=1 << 18, pairs=9)
        assert not admitted(1 << 22)
        assert not admitted(1 << 31)
        assert not admitted(nodes=1 << 31)
        assert not admitted(pairs=1 << 22)
        assert not admitted(prefix=True) and not admitted(owned=1)
        assert not admitted(capacity=(1, 1)) and not admitted(full=False)
        assert not admitted(odim=128 * 25)
        assert not admitted(missing_row=True)
        if first:
            assert not admitted(limit=15)
    with scoped(auto=False):
        assert not admitted()
    with scoped(HPX_MH1_SPLINE_ARCS="0"):
        assert not admitted()
    with scoped(HPX_MH1_STAGE_EXTRA="first"):
        assert not admitted()
    if not first:
        with scoped(HPX_MH1_SINGLE_SWEEP="0"):
            assert not admitted()
        with scoped(HPX_MH1_RECEIVER_STAGE="0"):
            assert not admitted()


def test_inline_arc_extension_distinct_from_packed_and_unstaged(monkeypatch):
    from torch.utils import cpp_extension
    from mace_ictc.interfaces import frozen_policy as policy
    from mace_ictc.interfaces.mh1_inference import frozen_spline

    # Reuse a single projection cache across a graph rebuild and an explicit opt-out.
    # Capture the first-layer kernel including its optional source-order dX branch.
    plan = dict(c=128, p=4, xdim=128, odim=2048, bdim=16, counts=(1, 1, 1, 1),
                ooffset=(0, 128, 512, 1152), unit_weights=True, inference_degree_layout=True,
                path_specs=tuple((l, 1, 0, l*l, 1, 128*l*l, 2*l+1) for l in range(4)))
    projection = dict(hdim=16, static_rows=tuple(((h, 1.),) for h in range(16)))
    graph = SimpleNamespace(species=torch.tensor([0, 0]), pairs=torch.tensor([0]),
                            owned_nodes=2, layer_atoms=None)
    layer = SimpleNamespace(
        plan=plan, projection=projection, graph=graph, full=True, receiver_prefix=False,
        radial=SimpleNamespace(intervals=3, coefficients=torch.empty(1, 3, 6, 513)))
    captured = {}

    def capture(name, cuda_sources, **kwargs):
        captured[name] = cuda_sources
        return SimpleNamespace(name=name, geometry=None)

    monkeypatch.setattr(cpp_extension, "load_inline", capture)

    def build(edges, arcs="1"):
        graph.src = SimpleNamespace(numel=lambda: edges)
        values = dict(policy._defaults("mh1"), HPX_MH1_SPLINE_ARCS=arcs)
        with policy.scope(policy.Settings(values, True, frozenset())):
            kernel, _ = frozen_spline.vector_extension(layer, limit=24)
        return captured[kernel.extension.name]

    packed = build(1 << 22)
    inline = build((1 << 22) + 1)
    plain = build((1 << 22) + 1, arcs="0")
    assert len(captured) == 3 and build(1 << 22) == packed
    assert "pack_arcs<<<" in packed and "read_arc(" not in packed
    assert "pack_arcs" not in inline and "__ldg(arcs+" not in inline
    assert inline.count("read_arc(begin+i,") == 2 and "read_arc(index," in inline
    assert "read_arc(" not in plain and "pack_arcs" not in plain


@cuda
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("vector", [False, True])
def test_cartesian_pack_and_transpose_for_strided_pages(stride, vector):
    from mace_ictc.interfaces.mh1_inference.frozen_cartesian import CartesianPack

    torch.manual_seed(20261226)
    n, width = 17, 512 if vector else 128
    # A dense, asymmetric matrix exposes transposition and dropped-entry bugs.
    q0 = torch.tensor([[0.75]], device="cuda", dtype=torch.float32)
    q1 = torch.randn((3, 3), device="cuda", dtype=torch.float32)
    conv = SimpleNamespace(q_0=q0, q_1=q1, input_degrees={0: 128, 1: 128} if vector else {0: 128})
    layer = SimpleNamespace(convolution=conv, receiver_prefix=False, plan={"c": 128, "xdim": width})
    transform = CartesianPack.make(layer)
    x, seed = [torch.randn(n, width*stride+16, device="cuda", dtype=torch.float32)[:, :width*stride:stride]
               for _ in range(2)]
    source = x.double().requires_grad_()
    expected = source[:, :128] * q0.double()
    if vector:
        vectors = source[:, 128:].reshape(n, 128, 3) @ q1.double().T
        expected = torch.cat((expected, vectors.transpose(1, 2).flatten(1)), 1)
    grad, = torch.autograd.grad(expected, source, seed.double())
    for actual, reference in ((transform(x), expected), (transform(seed, transpose=True), grad)):
        limit = 32 * torch.finfo(torch.float32).eps * max(1.0, float(reference.abs().max()))
        torch.testing.assert_close(actual, reference.float(), atol=limit, rtol=0.)


@cuda
@pytest.mark.parametrize("vector,banked", [(False, False), (False, True), (True, False)])
def test_gate_recompute_matches_stored_quotient(vector, banked):
    from mace_ictc.interfaces.mh1_inference.frozen_degree import _degree_gate

    torch.manual_seed(20261226)
    n, c = 17, 512
    kwargs = dict(device="cuda", dtype=torch.float32)
    x = torch.randn(n, 19, c, **kwargs) * .1
    q = torch.randn(84, **kwargs) * .25
    residual = torch.randn(89 if banked else n, 7 if vector else 4, c, **kwargs) * .2
    types = torch.randint(89, (n,), device="cuda") if banked else None
    density = torch.rand(n, 1, **kwargs) + .1
    seed = torch.randn(n, 16, c, **kwargs)
    constants = (n, c, .6, .8, 1.6791767923989418, 1.8467055342157828, vector)

    def evaluate(recompute):
        a, r = x.clone(), residual.clone()
        out, ddensity = torch.empty_like(seed), torch.empty_like(density)
        _degree_gate[(n,)](a, r, q, density, out, density, *constants, False, types, recompute,
                           num_warps=8, enable_fp_fusion=False)
        if recompute:
            assert torch.equal(a, x)
        _degree_gate[(n,)](a, r, q, density, seed, ddensity, *constants, True, types, recompute,
                           num_warps=8, enable_fp_fusion=False)
        if banked:
            assert torch.equal(r, residual)
        return out, a, r, ddensity

    reference = evaluate(False)
    for actual, expected in zip(evaluate(True), reference, strict=True):
        assert torch.equal(actual, expected)


@cuda
def test_bridge_gradient_preserves_cartesian_order_and_seed_strides():
    from mace_ictc.interfaces.mh1_inference.frozen_cartesian import CartesianPack
    from mace_ictc.interfaces.mh1_inference.frozen_last import _bridge_gradient

    torch.manual_seed(20261229)
    kwargs = dict(device="cuda", dtype=torch.float32)
    n = 129
    q0, q1 = torch.randn(1, 1, **kwargs), torch.randn(3, 3, **kwargs)
    pack = CartesianPack(SimpleNamespace(q_0=q0, q_1=q1), True)
    dx = torch.randn(n, 512, **kwargs)
    residual = torch.randn(n, 528, **kwargs)
    for seed in (torch.randn(n, 2, **kwargs)[:, 1], torch.zeros(n, **kwargs),
                 torch.randn((), **kwargs).expand(n), torch.randn(n, **kwargs)):
        reference = residual * seed[:, None]
        reference[:, :512].add_(pack(dx, transpose=True))
        result = residual.clone()
        _bridge_gradient[(n,)](dx, result, q0, q1, seed, seed.stride(0),
                               num_warps=4, enable_fp_fusion=False)
        assert torch.equal(result, reference)


@cuda
def test_shifted_workspace_matches_independent_gemm_and_readout():
    from mace_ictc.interfaces.mh1_inference.frozen_degree import _DegreeVJP
    from mace_ictc.interfaces.mh1_inference.frozen_terminal import _kernel, _pages, _shift_linear

    torch.manual_seed(20261230)

    def sample(*dims):
        return torch.randn(*dims, device="cuda", dtype=torch.float32) * .05

    n, c = 17, 512
    weights = [sample(c, c) for _ in range(4)]
    op = SimpleNamespace(channels=c, groups=tuple((ell*ell*c, ell*ell, 2*ell+1) for ell in range(4)),
                         matrices=tuple((w, w.T.contiguous()) for w in weights))
    # Every input contributes to the scalar polynomial and to its derivatives.
    pair = dict(sizes=(16, 16, 1, 1), entries=tuple((i, i, 0, 0, (i+1)*.1) for i in range(16)))
    direct = tuple((i+1, i+1, i+1, 0, (i+1)*.05) for i in range(16))
    final = dict(sizes=(17, 17, 17, 1), entries=((0, 0, 0, 0, 1.), *direct))
    kernel = _kernel(dict(pair=pair, final=final))
    x = sample(n, 16, c)
    low, high = _pages(x, c)
    low.copy_(x)
    _shift_linear(op, low, high, transpose=False)
    independent = _DegreeVJP._linear(op, x)
    assert torch.equal(high, independent)
    assert low.untyped_storage().nbytes() == 23*n*c*x.element_size()
    args = sample(1, c, 17), sample(16, c), sample(16), sample(n, 528)
    energy = torch.empty(n, device="cuda", dtype=torch.float64)
    dh = torch.zeros_like(args[-1])
    dy = torch.empty_like(independent)
    kernel[(n,)](independent, *args, energy, dy, dh, n, 1.4, False, num_warps=4)
    actual, grad = torch.empty_like(energy), torch.zeros_like(dh)
    kernel[(n,)](high, *args, actual, high, grad, n, 1.4, True, num_warps=4)
    assert torch.equal(actual, energy) and torch.equal(grad, dh) and torch.equal(high, dy)
    _shift_linear(op, low, high, transpose=True)
    assert torch.equal(low, _DegreeVJP._linear(op, dy, transpose=True))


@pytest.mark.parametrize("banked", [False, True])
def test_partial_retention_replays_species_residual_on_tail_pages(monkeypatch, banked):
    """Exercise the real degree precomputation and page replay with a linear test gate."""
    from mace_ictc.interfaces.mh1_inference.frozen_degree import _DegreeVJP, _RetainedUpdate

    monkeypatch.setenv("HPX_MH1_CONSUME_CACHE", "1")
    types = torch.tensor([8, 1, 4, 8, 1, 4, 8])
    table = torch.arange(18, dtype=torch.float32).view(9, 2)
    projected = table[types]
    paths = torch.arange(14, dtype=torch.float32).view(7, 1, 2).requires_grad_()
    density = torch.arange(1, 8, dtype=torch.float32).view(7, 1).requires_grad_()

    class Operator(_DegreeVJP):
        def __init__(self):
            self.channels = 2
            self.product_linear = SimpleNamespace(output_width=2)
            self.species_residual = SimpleNamespace(lookup=lambda stage: (table, types)) if banked else None

        def _res(self, x):
            assert not banked, "No per-row residual projection on either sweep of a table-backed page"
            return x

        def _gate(self, message, residual, rho, out, *args):
            values = residual[0][residual[1]] if banked else residual
            out[:, 0].copy_(message[:, 0] * values * rho)

        def _linear(self, x):
            return x

        def evaluate(self, page, rho, previous, inputs, sl):
            native, _ = self._pre(page, rho, inputs)
            return native[:, 0], native[:, 0].sum(1).double()

        def vjp(self, page, rho, previous, inputs, sl, needed, df, de):
            _, residual = self._pre(page, rho, inputs)
            values = residual[0][residual[1]] if banked else residual
            g = (df + de.float()[:, None]) * values
            return None, ((g * rho)[:, None], (g * page[:, 0]).sum(1, keepdim=True), None, None)

    projection = SimpleNamespace(forward=lambda x, sl: x[sl].clone(),
                                 adjoint=lambda dst, value, sl: dst[sl].copy_(value))
    stage = SimpleNamespace(frozen_vjp=Operator(), path_projection=projection,
                            slices=lambda: (slice(0, 3), slice(3, 6), slice(6, 7)))
    actual = _RetainedUpdate.apply(paths, density, projected, projected, stage, 3)
    assert (actual[0].grad_fn.saved_tensors[2] is None) == banked
    expected = paths[:, 0] * projected * density
    reference = expected, expected.sum(1).double()
    seeds = (paths[:, 0].detach(), density[:, 0].detach().double())
    for a, b in zip(actual, reference, strict=True):
        torch.testing.assert_close(a, b)
    for a, b in zip(torch.autograd.grad(actual, (paths, density), seeds),
                    torch.autograd.grad(reference, (paths, density), seeds), strict=True):
        torch.testing.assert_close(a, b)
