# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Ordinary frozen first-layer basis and explicit coordinate VJP regressions."""

from types import SimpleNamespace

import pytest
import torch

from mace_ictc.models.periodic.frozen_first_basis import (
    _composed_basis, prepare_first_basis, vector_harmonics_kernel,
)


@pytest.mark.parametrize("degree", (1, 2, 3))
def test_composition_keeps_tiny_constants_and_rejects_invalid_maps(degree):
    size = (degree+1)**2
    basis = torch.eye(size, dtype=torch.float32)
    blocks = [torch.eye(2*l+1, dtype=torch.float32) for l in range(degree+1)]
    blocks[-1][0, 1] = 2.**-70
    packed = torch.cat([b.flatten() for b in blocks])
    q = torch.empty(2*packed.numel(), dtype=packed.dtype)[::2]
    q.copy_(packed)
    result = _composed_basis(q, basis.tolist(), degree)
    assert torch.equal(torch.tensor(result, dtype=q.dtype), torch.block_diag(*blocks))
    assert _composed_basis(q[:-1], basis.tolist(), degree) is None
    assert _composed_basis(q.double(), basis.tolist(), degree) is None
    assert _composed_basis(q.clone().requires_grad_(), basis.tolist(), degree) is None
    basis[-2, -1] = torch.nan
    assert _composed_basis(q, basis.tolist(), degree) is None
    # Even when both factors are representable, a nonzero product can
    # underflow on storage. Do not silently change the support of the map.
    basis = torch.eye(size, dtype=q.dtype) * 2.**-90
    assert _composed_basis(q, basis.tolist(), degree) is None


def _cuda():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0) or torch.version.hip:
        pytest.skip("Requires CUDA SM80 or newer")
    pytest.importorskip("triton")
    from mace_ictc.models.fp32_policy import strict_fp32

    strict_fp32()
    return torch.device("cuda", torch.cuda.current_device())


def _check_fp32(actual, expected):
    delta = (actual.double()-expected.double()).abs()
    limit = 32*torch.finfo(torch.float32).eps * expected.double().abs().amax().clamp_min(1.)
    assert torch.isfinite(actual).all() and delta.amax() <= limit, (delta.amax(), limit)


def _execute(circuit, q, graph, table, harmonics, seed, reduce):
    """Differentiate both the degree-independent argument and the raw harmonics."""
    import triton
    from mace_ictc.models.periodic.frozen_inference import (
        _first_adjoint, _first_message, _project_first_harmonics,
    )

    _, species, intervals, order, width = table.shape
    channels = circuit.channels
    degree = width//channels - 1
    n, edges, hd = len(graph.types), len(harmonics), (degree+1)**2

    def rotate(value, adjoint):
        if q is None:
            return value
        result = torch.empty_like(value)
        _project_first_harmonics[(triton.cdiv(edges, 128),)](
            value, q.contiguous(), result, edges, degree, adjoint, 128, num_warps=4)
        return result

    y = rotate(harmonics, False)
    x = y.new_empty(n, hd*channels)
    _first_message[(n, triton.cdiv(channels, 32), degree+1)](
        table, graph.x, graph.interval, y, graph.ptr, graph.arcs, graph.src, graph.dst,
        graph.types, x, channels, hd, species, intervals, order-1, degree, 32, reduce, num_warps=4)
    value = circuit.apply(x, graph.types)
    dx = circuit.apply(x, graph.types, seed.contiguous(), out=x)
    assert dx.data_ptr() == x.data_ptr()
    dy, dr = torch.empty_like(y), graph.initial_dr.clone()
    _first_adjoint[(triton.cdiv(edges, 4),)](
        table, graph.x, graph.interval, y, graph.src, graph.dst, graph.types, dx, dy, dr,
        edges, n, channels, hd, species, intervals, order-1, degree,
        triton.next_power_of_2(channels), 4, reduce, False, num_warps=4)
    return value, rotate(dy, True), dr


@pytest.mark.parametrize("degree,channels,target,reduce", [
    (1, 37, 1, False), (2, 64, 2, True), (3, 64, 1, False), (3, 128, 3, True),
])
@torch.no_grad()
def test_first_basis_primal_and_coordinate_adjoint(degree, channels, target, reduce):
    device = _cuda()
    from mace_ictc.models.ictd_irreps import EdgeWeightedPathPreservingTensorProduct
    from mace_ictc.models.periodic.frozen_inference import _Circuit
    from mace_ictc.models.pure_cartesian_ictd_fix import ICTDBridgeUSymmetricContractionSO3

    with torch.random.fork_rng(devices=[device.index]):
        torch.manual_seed(7043)
        owner = ICTDBridgeUSymmetricContractionSO3(num_elements=3, channels=channels,
            lmax=degree, target_lmax=target, correlation=3).to(device, torch.float32)
        owner.eval().requires_grad_(False)
        owner._inference_sc_fusion = True
        tp = EdgeWeightedPathPreservingTensorProduct(channels=channels, lmax=degree,
            allowed_paths=[(0, l, l) for l in range(degree+1)], internal_compute_dtype=torch.float32)
    blocks = tp._get_bond_projectors(device, torch.float32)
    assert [tuple(q.shape) for q in blocks] == [(2*l+1, 2*l+1) for l in range(degree+1)]
    true_q = torch.cat([q.flatten() for q in blocks])
    generator = torch.Generator(device=device).manual_seed(5812)

    def random(*shape):
        return torch.randn(*shape, device=device, dtype=torch.float32, generator=generator)

    # Actual projectors are nearly diagonal. A second nonsymmetric map
    # detects a transpose mistake and makes same-shape cache reuse observable.
    mixed_q = random(true_q.numel(), 3)[:, 1]
    mixed_q.mul_(.15).add_(true_q)
    original = _Circuit(owner, true_q)
    cache, bank_cache = owner._factorized_u_cache, owner._frozen_projected_bank
    bank, kernel = original.bank.clone(), original.kernel
    basis = cache[1]["basis_input"]
    variants = [(q, prepare_first_basis(original, owner, q)) for q in (true_q, mixed_q)]
    assert variants[0][1].kernel is not variants[1][1].kernel
    assert prepare_first_basis(original, owner, true_q[:-1]) is None
    assert prepare_first_basis(original, owner, mixed_q.clone().requires_grad_()) is None

    n, edges, intervals = 19, 107, 7
    ix = torch.arange(edges, device=device)
    src, dst = ix % (n-1), (ix*7+1) % (n-1)
    dst[:21] = 0  # exercise a second incidence window and an empty final row
    receivers = torch.stack((dst, src), 1).flatten()
    ptr = torch.zeros(n+1, device=device, dtype=torch.long)
    ptr[1:] = torch.bincount(receivers, minlength=n).cumsum(0)
    graph = SimpleNamespace(src=src, dst=dst, ptr=ptr, arcs=receivers.argsort(stable=True),
        interval=((ix % (intervals+1))-1).int(), x=random(edges).clamp(-1, 1),
        types=torch.arange(n, device=device) % 3, initial_dr=random(edges))
    table = random(3, 3, intervals, 4, channels*(degree+1)) / 16
    harmonics = random(edges, (degree+1)**2)
    seed = random(n, original.output_size, 2)[:, :, 0]
    for q, candidate in [*variants, variants[0]]:
        assert candidate is not original and candidate.bank is original.bank
        reference = _execute(original, q, graph, table, harmonics, seed, reduce)
        current = _execute(candidate, None, graph, table, harmonics, seed, reduce)
        for actual, expected in zip(current, reference, strict=True):
            _check_fp32(actual, expected)
    assert owner._factorized_u_cache is cache and cache[1]["basis_input"] is basis
    assert owner._frozen_projected_bank is bank_cache and original.kernel is kernel
    assert torch.equal(original.bank, bank)
    owner.train()
    assert prepare_first_basis(original, owner, true_q) is None
    owner.eval()
    owner.basis_bridge.q_1.add_(.01)
    assert prepare_first_basis(original, owner, true_q) is None


@torch.no_grad()
def test_vector_harmonics_preserves_plan_and_angular_order():
    device = _cuda()
    import triton
    from mace_ictc.models.generated_direction_harmonics import _plan, _raw

    direction = torch.randn(257, 3, device=device, dtype=torch.float32)
    plan = _plan(direction, 3)
    original = plan["kernel"]
    assert vector_harmonics_kernel(_plan(direction, 2)) is None
    assert vector_harmonics_kernel(dict(plan, kernel=SimpleNamespace(src="unrecognized"))) is None
    kernel = vector_harmonics_kernel(plan)
    if not hasattr(triton.language, "join"):
        assert kernel is None
        return
    actual = direction.new_empty((len(direction), 16))
    kernel[(triton.cdiv(len(direction), 256),)](direction, actual, len(direction), 256,
                                                num_warps=4, enable_fp_fusion=True)
    assert plan["kernel"] is original
    assert torch.equal(actual, _raw(direction, plan))
