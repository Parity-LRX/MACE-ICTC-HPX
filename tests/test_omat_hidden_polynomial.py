"""Hidden-only FP64 Horner and its two live FP32-consumer derivative orders."""
import json
import os
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

pytest.importorskip("triton")
from mace_ictc.interfaces import omat_hidden_polynomial as primitive
from mace_ictc.models.fp32_policy import strict_fp32

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
METRICS = []


@pytest.fixture(scope="module", autouse=True)
def _policy_and_receipt():
    strict_fp32()
    yield
    path = os.environ.get("HPX_PRIMITIVE_REPORT")
    if path:
        Path(path).write_text(json.dumps(dict(comparisons=METRICS,
            reference="FP64 coefficients/Horner, cast hidden once to FP32; differentiable Torch",
            full_network_validation=False), indent=2, allow_nan=False)+"\n")


def _close(actual, expected, name, *, consumer=False):
    # FP64 scatter can reorder additions. Mixed consumer chains also contain
    # the existing FP32 GEMMs/adjoints; their outputs are not FP64 networks.
    atol, rtol = ((2e-7, 2e-6) if consumer or expected.dtype == torch.float32 else (2e-12, 2e-12))
    delta = (actual.detach().double()-expected.detach().double())
    METRICS.append(dict(name=name, dtype=str(actual.dtype), max_abs=float(delta.abs().max()) if delta.numel() else 0.,
        relative_L2=float(delta.norm()/expected.detach().double().norm().clamp_min(1e-30)), atol=atol, rtol=rtol))
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def _inputs(width=17, *, cells=5, edges=91, index_dtype=torch.int32):
    torch.manual_seed(20261202+width)
    coefficients = torch.randn(cells, 6, width, dtype=torch.float64, device="cuda")*.07
    coordinate = torch.linspace(-1., 1., edges, device="cuda")
    index = (torch.arange(edges, device="cuda") % max(cells, 1)).to(index_dtype)
    index[::7] = -1
    index[::13] = -19
    if not cells:
        index.fill_(-1)
    return coefficients, coordinate, index


@pytest.mark.parametrize("width", [1, 7, 64, 129])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_random_forward_and_ordinary_vjp(width, index_dtype):
    c, x, index = _inputs(width, index_dtype=index_dtype)
    gradient = torch.randn(x.numel(), width, device="cuda")
    results = []
    for backend in ("torch", "triton"):
        a, r = c.clone().requires_grad_(), x.clone().requires_grad_()
        value = primitive.hidden_polynomial(a, r, index, backend=backend)
        dc, dx = torch.autograd.grad(value, (a, r), gradient)
        assert value.dtype == dx.dtype == torch.float32 and dc.dtype == torch.float64
        results.append((value, dc, dx))
    for label, actual, expected in zip(("h", "dC", "dx"), results[1], results[0], strict=True):
        _close(actual, expected, f"ordinary/H{width}/{index_dtype}/{label}")


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_geometry_adjoint_all_three_mixed_contributions(index_dtype):
    c, x, index = _inputs(17, index_dtype=index_dtype)
    gradient = torch.randn(x.numel(), c.size(2), device="cuda")
    tangent = torch.randn_like(x)
    results = []
    for custom in (False, True):
        a, r, g = c.clone().requires_grad_(), x.clone().requires_grad_(), gradient.clone().requires_grad_()
        if custom:
            dx = primitive._GeometryAdjoint.apply(a, r, index, g)
        else:
            value = primitive.hidden_polynomial(a, r, index, backend="torch")
            dx, = torch.autograd.grad(value, r, g, create_graph=True)
        mixed = torch.autograd.grad(dx, (a, r, g), tangent)
        assert mixed[0].dtype == torch.float64
        assert mixed[1].dtype == mixed[2].dtype == torch.float32
        results.append((dx, *mixed))
    for label, actual, expected in zip(("dx", "Cbar", "xbar", "gHbar"), results[1], results[0], strict=True):
        _close(actual, expected, f"geometry/{index_dtype}/{label}")


def test_ordinary_coefficient_and_geometry_vjps_together_support_second_order():
    c, x, index = _inputs(9, cells=3, edges=67)
    gradient = torch.randn(x.numel(), c.size(2), device="cuda")
    tc, tx = torch.randn_like(c), torch.randn_like(x)
    results = []
    for backend in ("torch", "triton"):
        a, r, g = c.clone().requires_grad_(), x.clone().requires_grad_(), gradient.clone().requires_grad_()
        value = primitive.hidden_polynomial(a, r, index, backend=backend)
        dc, dx = torch.autograd.grad(value, (a, r), g, create_graph=True)
        mixed = torch.autograd.grad((dc, dx), (a, r, g), (tc, tx))
        results.append((dc, dx, *mixed))
    for n, (actual, expected) in enumerate(zip(results[1], results[0], strict=True)):
        _close(actual, expected, f"ordinary_second/{n}")


def test_strong_coefficient_cancellation_is_preserved_before_hidden_cast():
    width, edges = 11, 257
    c = torch.zeros(2, 6, width, dtype=torch.float64, device="cuda")
    c[:, 0] = 2.**30 + 2.**-10
    c[:, 1] = -2.**31
    c[:, 2] = 2.**30
    x = torch.ones(edges, device="cuda")
    index = (torch.arange(edges, device="cuda") % 2).int()
    index[::17] = -1
    actual = primitive.hidden_polynomial(c, x, index)
    expected = primitive.hidden_polynomial(c, x, index, backend="torch")
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert bool((actual[index >= 0] == 2.**-10).all())
    # This is an explicit counterexample to casting hidden coefficients early.
    rounded = primitive.hidden_polynomial(c.float().double(), x, index, backend="torch")
    assert bool((rounded == 0.).all())
    g = torch.randn_like(actual).requires_grad_()
    a, r = c.requires_grad_(), x.requires_grad_()
    dx = primitive._GeometryAdjoint.apply(a, r, index, g)
    torch.testing.assert_close(dx, torch.zeros_like(dx), atol=0, rtol=0)
    tx = torch.randn_like(x)
    actual_mixed = torch.autograd.grad(dx, (a, r, g), tx)
    ref = primitive.hidden_polynomial(a, r, index, backend="torch")
    ref_dx, = torch.autograd.grad(ref, r, g, create_graph=True)
    expected_mixed = torch.autograd.grad(ref_dx, (a, r, g), tx)
    for name, left, right in zip(("Cbar", "xbar", "gHbar"), actual_mixed, expected_mixed, strict=True):
        _close(left, right, f"cancellation/{name}")


@pytest.mark.parametrize("cells,edges", [(0, 0), (0, 19), (3, 0), (3, 19)])
def test_empty_and_cutoff_mask_zero_values_and_both_derivative_orders(cells, edges):
    c, x, index = _inputs(7, cells=cells, edges=edges)
    index.fill_(-9)
    x.fill_(float("nan"))
    a, r = c.requires_grad_(), x.requires_grad_()
    value = primitive.hidden_polynomial(a, r, index)
    gradient = torch.randn_like(value).requires_grad_()
    dc, dx = torch.autograd.grad(value, (a, r), gradient, create_graph=True)
    assert bool((value == 0.).all() and (dc == 0.).all() and (dx == 0.).all())
    mixed = torch.autograd.grad(dx, (a, r, gradient), torch.ones_like(dx))
    assert all(bool((v == 0.).all()) for v in mixed)


def _linear_loss(c, x, index, weight, backend):
    hidden = primitive.hidden_polynomial(c, x, index, backend=backend)
    # A nonlinear FP32 consumer makes gH depend on both h and live W.
    projected = F.linear(hidden, weight)
    energy = projected.square().double().sum()*.125 + projected.sin().double().sum()*.03
    force, = torch.autograd.grad(energy, x, create_graph=True)
    gradients = torch.autograd.grad(energy+.2*force.square().sum(), (c, weight))
    return hidden, energy, force, *gradients


def test_live_weight_force_loss_keeps_paired_gradient_and_direct_coefficient_terms(monkeypatch):
    c, x, index = _inputs(13, cells=4, edges=41)
    weight = torch.randn(19, 13, device="cuda")*.13
    results, mixed_needs, coefficient_calls = [], [], []
    original_mixed = primitive._geometry_mixed
    original_coefficient = primitive._coefficient_gradient

    def mixed(*args):
        mixed_needs.append(args[-1])
        return original_mixed(*args)

    def coefficient(*args):
        coefficient_calls.append(True)
        return original_coefficient(*args)

    monkeypatch.setattr(primitive, "_geometry_mixed", mixed)
    monkeypatch.setattr(primitive, "_coefficient_gradient", coefficient)
    # First force call must not construct the unused ordinary dC64, despite
    # coefficients.requires_grad=True at forward construction.
    a, r, w = c.clone().requires_grad_(), x.clone().requires_grad_(), weight.clone().requires_grad_()
    h = primitive.hidden_polynomial(a, r, index)
    energy = F.linear(h, w).square().double().sum()
    torch.autograd.grad(energy, r, create_graph=True)
    assert not coefficient_calls
    for backend in ("torch", "triton"):
        a, r, w = c.clone().requires_grad_(), x.clone().requires_grad_(), weight.clone().requires_grad_()
        results.append(_linear_loss(a, r, index, w, backend))
    for n, (actual, expected) in enumerate(zip(results[1], results[0], strict=True)):
        _close(actual, expected, f"live_weight/{n}", consumer=True)
    assert any(nc and ng for nc, nx, ng in mixed_needs)
    assert all(not nx for nc, nx, ng in mixed_needs)
    assert coefficient_calls  # Full parameter backward does need dC.


@pytest.fixture(scope="module")
def _paired_spec():
    pytest.importorskip("e3nn")
    from mace_ictc.models.pure_cartesian_ictd_fix import ICTDResidualInteractionBlock
    from mace_ictc.models.operator_plans import set_mace_backbone_plan
    from mace_ictc.models.paired_training import prepare_layer

    layer = ICTDResidualInteractionBlock(channels=32, lmax=1, number_of_basis=3, num_elements=2,
        input_lmax=1, internal_compute_dtype=torch.float32, freeze_conv_tp_weight=True).cuda().float()
    set_mace_backbone_plan(layer, bond_first=True, edge_fusion="triton_remat", streamed_gates=True,
        generated_message=True, generated_second=True, generated_layout="fused_pack")
    layer.tp._generated_specialized_adjoint = True
    layer.tp._generated_second_channel_tile = 32
    return prepare_layer(layer, edge_chunk_size=65536, adjoint_tile=32, cache_gates=True, joint_mixed=True)


@pytest.mark.parametrize("joint", [False, True])
def test_existing_paired_message_with_live_weight_energy_force_loss(_paired_spec, joint):
    from mace_ictc.models.generated_csr_forward import topology
    from mace_ictc.models.paired_training import Message

    spec = dict(_paired_spec, joint_mixed=joint)
    c, x, index = _inputs(11, cells=4, edges=29)
    nodes, p = 9, spec["plan"]
    source = torch.arange(x.numel(), device="cuda") % nodes
    receiver = (source + 1 + torch.arange(x.numel(), device="cuda") % (nodes-1)) % nodes
    pointer, arcs = topology(torch.stack((receiver, source), 1).flatten(), nodes)
    features = torch.randn(nodes, p["xdim"], device="cuda")*.1
    harmonics = torch.randn(x.numel(), spec["projection"]["hdim"], device="cuda")*.1
    weight = torch.randn(p["p"]*p["c"], c.size(2), device="cuda")*.1
    unit = torch.ones(p["p"], p["c"], device="cuda")
    results = []
    for backend in ("torch", "triton"):
        a, r, w = c.clone().requires_grad_(), x.clone().requires_grad_(), weight.clone().requires_grad_()
        feature = features.clone().requires_grad_()
        hidden = primitive.hidden_polynomial(a, r, index, backend=backend)
        message = Message.apply(feature, harmonics, hidden, w, unit, source, receiver,
            pointer, arcs, spec["parity"], spec)
        energy = .5*message.square().double().sum() + .03*message.sin().double().sum()
        force, = torch.autograd.grad(energy, r, create_graph=True)
        gradients = torch.autograd.grad(energy + .2*force.square().sum(), (a, w, feature))
        results.append((message, energy, force, *gradients))
    for n, (actual, expected) in enumerate(zip(results[1], results[0], strict=True)):
        _close(actual, expected, f"paired/joint={joint}/{n}", consumer=True)
    if joint:
        assert spec.get("joint_mixed_calls", 0) > 0


@pytest.mark.parametrize("edges", [0, 13, 129])
def test_paired_mixed_preserves_readonly_gates_and_allows_uncached_alias(_paired_spec, edges):
    from mace_ictc.models.paired_training.mixed import extension

    p = _paired_spec["plan"]
    nodes = 9
    x = torch.randn(nodes, p["xdim"], device="cuda")*.1
    y = torch.randn(edges, _paired_spec["projection"]["hdim"], device="cuda")*.1
    tx, ty = torch.randn_like(x), torch.randn_like(y)
    v = torch.randn(nodes, p["odim"], device="cuda")*.1
    source = torch.arange(edges, device="cuda") % nodes
    receiver = (source + 1) % nodes
    original = torch.randn(edges, p["p"], p["c"], device="cuda")
    tangent = torch.randn_like(original)
    ext = extension(p, _paired_spec["projection"])
    outputs = []
    for separate in (False, True):
        gates = original.clone()
        gradient = torch.empty_like(gates) if separate else gates
        gate_tangent = tangent.clone()
        dx, dv = torch.zeros_like(x), torch.zeros_like(v)
        ext.paired_mixed(x, y, tx, ty, v, source, receiver, gates, gradient, gate_tangent, dx, dv)
        if separate:
            torch.testing.assert_close(gates, original, rtol=0., atol=0.)
        outputs.append((gradient, gate_tangent, dx, dv))
    for index, (actual, expected) in enumerate(zip(outputs[1], outputs[0], strict=True)):
        torch.testing.assert_close(actual, expected, rtol=0. if index < 2 else 2e-6,
                                   atol=0. if index < 2 else 2e-6)


def test_validation_and_differentiable_torch_fallback():
    c, x, index = _inputs(3, edges=11)
    for operands, options in (((c.float(), x, index), {}), ((c, x.double(), index), {}),
            ((c, x, index.float()), {}), ((c[:, :5], x, index), {}),
            ((c, x[:, None], index), {}), ((c, x, index), {"backend": "invalid"})):
        with pytest.raises(ValueError):
            primitive.hidden_polynomial(*operands, **options)
    a, r = c.cpu().requires_grad_(), x.cpu().requires_grad_()
    value = primitive.hidden_polynomial(a, r, index.cpu(), backend="torch")
    first, = torch.autograd.grad(value.square().sum(), r, create_graph=True)
    second, = torch.autograd.grad(first.square().sum(), r, create_graph=True)
    third = torch.autograd.grad(second.square().sum(), (a, r))
    assert all(bool(torch.isfinite(v).all()) for v in third)
