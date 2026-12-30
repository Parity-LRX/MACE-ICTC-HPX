# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Parameter VJPs of independent force seeds sharing one periodic message."""
import pytest
import torch

pytest.importorskip("triton")
from mace_ictc.models.periodic import joint_message, live_message, message_projection


pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip,
                                 reason="Periodic CUDA kernels required")


@pytest.fixture(scope="module")
def specs():
    c = 32
    plan = dict(path_specs=((0, 1, 0, 0, 1, 0, 1),), xdim=c, odim=c, c=c, p=1,
                ooffset={0: 0}, counts={0: 1}, csr_accumulator_limit=24)
    projection = dict(static_rows=(((0, 1.),),), hdim=1, bdim=1)
    spec = dict(plan=plan, projection=projection, live_gate_degree_layout=True, live_gate_shards=1)
    spec["live_gate_extensions"] = live_message.prepare(spec, 1, 32)
    spec["joint_extension"] = joint_message.prepare(spec)
    spec["tiled_cotangent_extension"] = joint_message.prepare(spec, cotangent_tile=True)
    return spec


@pytest.fixture(autouse=True)
def strict_fp32():
    precision = torch.get_float32_matmul_precision()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(710)
        torch.set_float32_matmul_precision("highest")
        try:
            yield
        finally:
            torch.set_float32_matmul_precision(precision)


def _pair(spec, tiled):
    n, e, c = 17, 37, 32

    def rand(*shape):
        return (.15 * torch.randn(*shape, device="cuda")).requires_grad_()

    src = torch.randint(n, (e,), device="cuda")
    dst = torch.randint(n, (e,), device="cuda")
    incidences = torch.stack((dst, src), 1).flatten()
    ptr = torch.cat((src.new_zeros(1), incidences.bincount(minlength=n).cumsum(0)))
    arcs = incidences.argsort(stable=True)
    interval = torch.randint(5, (e,), device="cuda", dtype=torch.int32)
    x, h, r, table = rand(n, c), rand(e, 1), rand(e), rand(5, 6, c)
    unit = x.new_ones(1, c)
    args = x, h, r, interval, table, unit, src, dst, ptr, arcs, spec
    bank = table[interval.long()]
    value = bank[:, 5]
    for i in reversed(range(5)):
        value = value * r[:, None] + bank[:, i]
    ref = x.new_zeros(n, c).index_add(0, dst, x[src] * h * value).index_add(0, src, x[dst] * h * value)
    params = x, table
    if tiled:
        weight = rand(c, c)
        out = message_projection.ProjectJointMessage.apply(*args, weight)
        ref = ref @ weight.T
        params = *params, weight
    else:
        out = joint_message.Message.apply(*args)
    return out, ref, (h, r), params


@pytest.mark.parametrize("tiled", [False, True])
@pytest.mark.parametrize("nonlinear,direct,direct_first", [
    (False, False, False), (True, False, False), (True, True, False),
    (False, True, False), (False, True, True),
])
def test_multiple_force_seeds_and_replayed_tasks(specs, tiled, nonlinear, direct, direct_first):
    out, ref, geometry, params = _pair(specs, tiled)
    torch.testing.assert_close(out, ref, rtol=1.e-5, atol=1.e-6)
    v, w = (torch.randn_like(out, requires_grad=True) for _ in range(2))
    th, tr = (torch.randn_like(x) for x in geometry)

    def losses(y):
        term = torch.sin(y) if nonlinear else y
        f, g = (v * term).sum(), (w * term).sum()
        h = torch.autograd.grad(f, geometry, create_graph=True, retain_graph=True)[0]
        r = torch.autograd.grad(g, geometry, create_graph=True, retain_graph=True)[1]
        return (h * th).sum(), (r * tr).sum(), .2 * f if direct else 0., h.grad_fn, r.grad_fn

    left, right = losses(out), losses(ref)
    order = []
    out.grad_fn.register_prehook(lambda _: order.append("direct"))
    for node in left[3:]:
        node.register_prehook(lambda _: order.append("mixed"))
    if direct and not nonlinear and hasattr(out.grad_fn, "_set_sequence_nr"):
        # These independent siblings can legitimately run in either order.
        # Exercise both orders even on a deterministic engine.
        if direct_first:
            out.grad_fn._set_sequence_nr(max(node._sequence_nr() for node in left[3:]) + 100)
            for node in left[3:]:
                node._set_sequence_nr(0)
        else:
            out.grad_fn._set_sequence_nr(0)
    for a, b in ((1., 1.), (1., 0.), (-.75, 2.), (1., 1.)):
        order.clear()
        def evaluate(t):
            return torch.autograd.grad(a * t[0] + b * t[1] + t[2], (*params, v, w), retain_graph=True)
        for actual, expected in zip(evaluate(left), evaluate(right), strict=True):
            torch.testing.assert_close(actual, expected, rtol=3.e-5, atol=2.e-6)
        assert not out.grad_fn.joint_state
        if direct and not nonlinear and hasattr(out.grad_fn, "_set_sequence_nr"):
            assert order[0] == ("direct" if direct_first else "mixed")
