"""Joined first-node adjoints preserve nonlinear density and local skip paths."""
from collections import Counter

import pytest
import torch

from mace_ictc.interfaces.mh1_inference.paged import _NodeUpdate
from mace_ictc.interfaces.omat_deferred_node import PageFirstNodeState, first_node_vjp


def _data(dtype):
    generator = torch.Generator().manual_seed(1208)
    def normal(*shape, dtype=dtype):
        return torch.randn(*shape, generator=generator, dtype=dtype)*.3
    return dict(x=normal(3, 3), m0=normal(3, 5), m1=normal(3, 5), rho=normal(3, 1),
                node=normal(5, 4), initial=normal(3, 3), initial_skip=normal(3, 4),
                first_readout=normal(4, dtype=torch.float64),
                projection=normal(4, 6), ids=torch.tensor([2, 0, 1, 2]), neighbors=normal(3, 4),
                last_message=normal(6, 5), geometry=normal(3, 5), second_rho=normal(3, 1),
                last_skip=normal(4, 5), last_readout=normal(5, dtype=torch.float64),
                owners=torch.tensor([1., .65, .4], dtype=torch.float64))


class _Stage:
    """Small CPU node stage executed by the unmodified production NodeUpdate."""
    owned_nodes = 3
    consume_energy_gradients = True

    def __init__(self, data, calls):
        self.data, self.calls, self.phase = data, calls, "unset"

    def slices(self):
        return iter((slice(0, 2), slice(2, 3)))

    def evaluate(self, message, density, previous, projected, sl):
        self.calls[(self.phase, "vjp" if torch.is_grad_enabled() else "forward")] += 1
        data = self.data
        normalized = (message @ data["node"])/(1+density)
        features = torch.tanh(normalized+previous @ data["initial_skip"])+.07*normalized.square()
        # Keep the source energy in FP64, including nonlinear readout terms.
        values = features.double()
        energy0 = values @ data["first_readout"]+.03*values.square().sum(dim=1)
        return features, energy0


def _node(x, data, stage, phase, *, vjp_only=False):
    stage.phase = phase
    message = torch.sin(x) @ data["m0"]+.2*x.square() @ data["m1"]
    density = torch.sigmoid(x @ data["rho"])+.1*x.square().sum(dim=1, keepdim=True)
    inputs = message, density, data["initial"], x.new_empty(3, 0), stage
    return first_node_vjp(*inputs, state_width=4) if vjp_only else _NodeUpdate.apply(*inputs)


def _last(x, features, energy0, imported, data):
    density = torch.nn.functional.softplus(x @ data["second_rho"])
    message = ((data["neighbors"] @ imported) @ data["last_message"]+torch.sin(x) @ data["geometry"])/(1+density)
    skip = features.square() @ data["last_skip"]+.1*features @ data["last_skip"]
    output = torch.tanh(message+skip)
    energy1 = (output.double() @ data["last_readout"]).square()
    return ((energy0+energy1)*data["owners"]).sum()


def _reference(data):
    calls = Counter()
    stage = _Stage(data, calls)
    x = data["x"].clone().requires_grad_()
    features, energy0 = _node(x, data, stage, "complete")
    imported = (features @ data["projection"]).index_select(0, data["ids"])
    energy = _last(x, features, energy0, imported, data)
    gradient, = torch.autograd.grad(energy, x)
    return energy.detach(), gradient


def _three_sweeps(data, deferred):
    calls = Counter()
    stage = _Stage(data, calls)
    x = data["x"].clone().requires_grad_()
    features, energy0 = _node(x, data, stage, "projection")
    controller = PageFirstNodeState().capture(features, energy0) if deferred else None
    if deferred:
        assert controller.state_width == 4
    bytes_before = 0 if controller is None else controller.nbytes
    addresses = None if controller is None else (controller._features.data_ptr(), controller._energy0.data_ptr())
    calls["F"] += 1
    imported = (features.detach() @ data["projection"]).index_select(0, data["ids"]).requires_grad_()

    x_last = data["x"].clone().requires_grad_()
    if deferred:
        last_features, last_energy0 = controller.replay(torch.sin(x_last))
    else:
        last_features, last_energy0 = _node(x_last, data, stage, "last")
    energy = _last(x_last, last_features, last_energy0, imported, data)
    last_gradient, imported_gradient = torch.autograd.grad(energy, (x_last, imported))
    if deferred:
        assert controller.phase == "seeded"
        assert addresses == (controller._features.data_ptr(), controller._energy0.data_ptr())
        assert controller.nbytes == bytes_before

    calls["R"] += 1
    returned = imported_gradient.new_zeros(3, 6).index_add_(0, data["ids"], imported_gradient)
    x_vjp = data["x"].clone().requires_grad_()
    first_features, first_energy0 = _node(x_vjp, data, stage, "first_vjp", vjp_only=deferred)
    if deferred:
        first_features, first_energy0 = controller.inject(first_features, first_energy0)
    projected = first_features @ data["projection"]
    # The boundary consumes only features. The unused energy output must
    # still carry the saved FP64 first-readout seed into NodeUpdate.backward.
    first_gradient, = torch.autograd.grad(projected, x_vjp, returned)
    if deferred:
        assert controller.phase == "consumed" and controller.nbytes == 0
    return energy.detach(), last_gradient+first_gradient, calls, bytes_before


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_joined_three_sweep_force_matches_original_and_complete_nonlinear_chain(dtype):
    data = _data(dtype)
    expected = _reference(data)
    original = _three_sweeps(data, deferred=False)
    joined = _three_sweeps(data, deferred=True)
    atol, rtol = (2e-7, 2e-6) if dtype == torch.float32 else (2e-12, 2e-12)
    for actual in (original, joined):
        torch.testing.assert_close(actual[0], expected[0], atol=0., rtol=0.)
        torch.testing.assert_close(actual[1], expected[1], atol=atol, rtol=rtol)
    torch.testing.assert_close(joined[1], original[1], atol=atol, rtol=rtol)
    assert joined[2]["F"] == joined[2]["R"] == original[2]["F"] == original[2]["R"] == 1
    assert original[2][("last", "vjp")] == original[2][("first_vjp", "vjp")] == 2
    assert joined[2][("last", "forward")] == joined[2][("last", "vjp")] == 0
    assert joined[2][("first_vjp", "forward")] == 0
    assert joined[2][("first_vjp", "vjp")] == 2
    assert joined[3] == 3*4*data["x"].element_size()+8*3


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("needs", [(True, True, False, False), (False, True, True, False),
                                   (True, False, False, True), (True, True, True, True)])
def test_vjp_only_forward_is_empty_and_original_backward_keeps_all_four_gradient_flags(dtype, needs):
    data = _data(dtype)
    message = torch.sin(data["x"]) @ data["m0"]+.2*data["x"].square() @ data["m1"]
    density = torch.sigmoid(data["x"] @ data["rho"])+.1*data["x"].square().sum(dim=1, keepdim=True)
    seeds = torch.ones(3, 4, dtype=dtype)*.3, torch.tensor([.4, .8, .1], dtype=torch.float64)
    gradients, ledgers = [], []
    for vjp_only in (False, True):
        calls = Counter()
        stage = _Stage(data, calls)
        stage.phase = "first_vjp"
        inputs = tuple(value.detach().clone().requires_grad_(flag) for value, flag in
                       zip((message, density, data["initial"], data["x"].new_empty(3, 0)), needs, strict=True))
        output = (first_node_vjp(*inputs, stage, 4) if vjp_only else _NodeUpdate.apply(*inputs, stage))
        if vjp_only:
            assert output[0].shape == (3, 4) and output[0].dtype == dtype
            assert output[1].shape == (3,) and output[1].dtype == torch.float64
            assert torch.equal(output[0], torch.zeros_like(output[0]))
            assert torch.equal(output[1], torch.zeros_like(output[1]))
            assert calls[("first_vjp", "forward")] == 0
        gradients.append(torch.autograd.grad(output, tuple(value for value, flag in zip(inputs, needs) if flag), seeds))
        ledgers.append(calls)
    for actual, expected in zip(gradients[1], gradients[0], strict=True):
        torch.testing.assert_close(actual, expected, atol=0., rtol=0.)
    assert ledgers[0][("first_vjp", "forward")] == 2
    assert ledgers[1][("first_vjp", "forward")] == 0
    assert ledgers[0][("first_vjp", "vjp")] == ledgers[1][("first_vjp", "vjp")] == 2


@pytest.mark.parametrize("invalid", ["width", "rows", "precision", "tape", "no_grad"])
def test_vjp_only_inputs_must_match_the_real_node_geometry_tape(invalid):
    data = _data(torch.float32)
    stage = _Stage(data, Counter())
    message = torch.ones(3, 5, requires_grad=True)
    density, previous, placeholder, width = torch.ones(3, 1), data["initial"], torch.empty(3, 0), 4
    if invalid == "width":
        width = 0
    elif invalid == "rows":
        density = density[:2]
    elif invalid == "precision":
        previous = previous.double()
    elif invalid == "tape":
        message = message.detach()
    if invalid == "no_grad":
        with torch.no_grad(), pytest.raises(ValueError, match="geometry tape"):
            first_node_vjp(message, density, previous, placeholder, stage, width)
    else:
        with pytest.raises(ValueError):
            first_node_vjp(message, density, previous, placeholder, stage, width)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_capture_detaches_and_last_replay_never_aliases_the_private_bank(dtype):
    features = torch.arange(12, dtype=dtype).reshape(3, 4).requires_grad_()
    energy0 = torch.tensor([1.00000000001, 1.00000000002, 1.00000000003], dtype=torch.float64, requires_grad=True)
    state = PageFirstNodeState().capture(features, energy0)
    assert state._features.grad_fn is state._energy0.grad_fn is None
    assert not state._features.requires_grad and not state._energy0.requires_grad
    assert state._features.data_ptr() != features.data_ptr() and state._energy0.data_ptr() != energy0.data_ptr()
    token = torch.ones((), dtype=dtype, requires_grad=True)
    replayed, energy = state.replay(token)
    assert replayed.data_ptr() != state._features.data_ptr() and energy.data_ptr() != state._energy0.data_ptr()
    torch.testing.assert_close(energy, energy0, atol=0., rtol=0.)
    with torch.no_grad():
        replayed.add_(7)
        energy.add_(9)
    torch.testing.assert_close(state._features, features, atol=0., rtol=0.)
    torch.testing.assert_close(state._energy0, energy0, atol=0., rtol=0.)
    gradient, = torch.autograd.grad(replayed.sum()+energy.sum()+token*0, token)
    assert gradient.item() == 0.
    torch.testing.assert_close(state._features, torch.ones_like(features), atol=0., rtol=0.)
    torch.testing.assert_close(state._energy0, torch.ones_like(energy0), atol=0., rtol=0.)


@pytest.mark.parametrize("feature_used,energy_used", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("inject_mode", ["feature", "energy", "both"])
def test_missing_last_cotangents_are_zero_and_injection_consumes_banks_in_place(feature_used, energy_used, inject_mode):
    source = torch.tensor([[.2, -.4], [.7, .1]], dtype=torch.float64, requires_grad=True)
    features, energy0 = torch.sin(source), source.square().sum(dim=1)
    state = PageFirstNodeState().capture(features, energy0)
    token = source.sin()
    replayed, energy = state.replay(token)
    feature_address, energy_address = state._features.data_ptr(), state._energy0.data_ptr()
    objective = token.sum()*0
    if feature_used:
        objective = objective+3*replayed.sum()
    if energy_used:
        objective = objective+5*energy.sum()
    torch.autograd.grad(objective, source)
    feature_seed = torch.full_like(features, 3. if feature_used else 0.)
    energy_seed = torch.full_like(energy0, 5. if energy_used else 0.)
    torch.testing.assert_close(state._features, feature_seed, atol=0., rtol=0.)
    torch.testing.assert_close(state._energy0, energy_seed, atol=0., rtol=0.)

    x = source.detach().clone().requires_grad_()
    fresh_features, fresh_energy = torch.sin(x), x.square().sum(dim=1)
    joined_features, joined_energy = state.inject(fresh_features, fresh_energy)
    assert joined_features.data_ptr() == fresh_features.data_ptr()
    assert joined_energy.data_ptr() == fresh_energy.data_ptr()
    # Observe that the inputs to the original node consume the same private
    # bank allocation, rather than a third full feature-sized sum tensor.
    received = {}
    fresh_features.register_hook(lambda value: received.update(feature=value.data_ptr()))
    fresh_energy.register_hook(lambda value: received.update(energy=value.data_ptr()))
    feature_scale = 0. if inject_mode == "energy" else 2.
    energy_scale = 0. if inject_mode == "feature" else 7.
    objective = (energy_scale*joined_energy.sum() if inject_mode == "energy" else
                 feature_scale*joined_features.sum())
    if inject_mode == "both":
        objective = objective+energy_scale*joined_energy.sum()
    gradient, = torch.autograd.grad(objective, x)
    expected = (feature_scale+feature_seed)*torch.cos(x)+(energy_scale+energy_seed)[:, None]*2*x
    torch.testing.assert_close(gradient, expected, atol=2e-15, rtol=2e-15)
    assert received == dict(feature=feature_address, energy=energy_address)
    assert state.phase == "consumed" and state.nbytes == 0


def _seeded():
    x = torch.ones(2, 3, requires_grad=True)
    state = PageFirstNodeState().capture(x.sin(), x.double().square().sum(dim=1))
    feature, energy = state.replay(x)
    torch.autograd.grad(feature.sum()+energy.sum()+x.sum()*0, x)
    return state, x


def test_one_shot_phases_prevent_cross_evaluation_or_repeated_backward_reuse():
    state = PageFirstNodeState()
    x = torch.ones(2, 3, requires_grad=True)
    e = x.double().square().sum(dim=1)
    with pytest.raises(RuntimeError, match="captured"):
        state.replay(x)
    state.capture(x, e)
    with pytest.raises(RuntimeError, match="empty"):
        state.capture(x, e)
    with pytest.raises(RuntimeError, match="seeded"):
        state.inject(x, e)
    replayed, energy = state.replay(x)
    with pytest.raises(RuntimeError, match="captured"):
        state.replay(x)
    objective = replayed.sum()+energy.sum()+x.sum()*0
    torch.autograd.grad(objective, x, retain_graph=True)
    with pytest.raises(RuntimeError, match="replayed"):
        torch.autograd.grad(objective, x)
    joined, unused_energy = state.inject(x.sin(), e)
    with pytest.raises(RuntimeError, match="seeded"):
        state.inject(x.sin(), e)
    torch.autograd.grad(joined.sum(), x)
    with pytest.raises(RuntimeError, match="captured"):
        state.replay(x)


@pytest.mark.parametrize("operation", ["replay", "inject"])
def test_higher_derivative_requests_are_explicitly_rejected(operation):
    state, x = _seeded()
    if operation == "replay":
        state = PageFirstNodeState().capture(x, x.double().sum(dim=1))
        feature, energy = state.replay(x)
    else:
        feature, energy = state.inject(x.sin(), x.double().square().sum(dim=1))
    with pytest.raises(RuntimeError, match="first derivatives"):
        torch.autograd.grad(feature.sum()+energy.sum()+x.sum()*0, x, create_graph=True)


@pytest.mark.parametrize("invalid", ["energy_precision", "rows", "features", "feature_precision"])
def test_invalid_capture_metadata_cannot_create_a_checkpoint(invalid):
    x = torch.ones(2, 3)
    energy = torch.zeros(2, dtype=torch.float64)
    if invalid == "energy_precision":
        energy = energy.float()
    elif invalid == "rows":
        energy = energy[:1]
    elif invalid == "features":
        x = x[0]
    elif invalid == "feature_precision":
        x = x.half()
    state = PageFirstNodeState()
    with pytest.raises(ValueError, match="FP32/FP64"):
        state.capture(x, energy)
    assert state.phase == "empty" and state.nbytes == 0


def test_replay_and_injection_require_the_current_differentiable_geometry_tape():
    state, x = _seeded()
    with pytest.raises(ValueError, match="recomputed"):
        state.inject(x.detach(), x.double().square().sum(dim=1))
    fresh = PageFirstNodeState().capture(x, x.double().square().sum(dim=1))
    with pytest.raises(ValueError, match="differentiable token"):
        fresh.replay(x.detach())
    with torch.no_grad(), pytest.raises(ValueError, match="autograd enabled"):
        fresh.replay(x)
    with torch.no_grad(), pytest.raises(ValueError, match="autograd enabled"):
        state.inject(x, x.double().sum(dim=1))
    with torch.inference_mode(), pytest.raises(ValueError, match="ordinary tensors"):
        PageFirstNodeState().capture(x, torch.ones(2, dtype=torch.float64))


def test_close_releases_an_unused_checkpoint_and_forbids_later_step_reuse():
    state = PageFirstNodeState().capture(torch.ones(2, 3), torch.ones(2, dtype=torch.float64))
    assert state.nbytes == 4*2*3+8*2
    state.close()
    assert state.nbytes == 0 and state.phase == "closed"
    with pytest.raises(RuntimeError, match="captured"):
        state.replay(torch.ones((), requires_grad=True))
