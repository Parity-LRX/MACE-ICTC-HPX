# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""End-to-end ordinary periodic regression with physically active ZBL.

The reference adds the existing directed FP64 wrapper to the same unwrapped
network schedule. This isolates counting, masks and physical derivatives from
radial interpolation error. No checkpoint or MD installation is required.
"""

import pytest
import torch

pytest.importorskip("triton")
import triton.language as tl

from mace_ictc.hp import PeriodicGraph, configure_model, prepare_periodic
from mace_ictc.models.periodic import frozen_inference, ordinary_readout
from mace_ictc.models.pure_cartesian_ictd_fix import PureCartesianICTDFix
from mace_ictc.models.zbl import ZBLConfig, ZBLRepulsionWrapper


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or bool(torch.version.hip)
    or torch.cuda.get_device_capability() < (8, 0),
    reason="NVIDIA CUDA SM80+ required",
)


def _flags(monkeypatch, enabled):
    for name in ("FIRST_BASIS_FUSION", "VECTOR_HARMONICS", "FP32_HIDDEN_READOUT"):
        monkeypatch.setenv("HPX_ORDINARY_"+name, "1" if enabled else "0")


def _config():
    return ZBLConfig(enabled=True, inner_cutoff=.75, outer_cutoff=1.25,
                     exponent=.243, energy_scale=.371)


def _model(depth, *, training):
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.random.fork_rng(devices=[device.index]):
        torch.manual_seed(5913+depth)
        model = PureCartesianICTDFix(
            max_embed_radius=3.5, main_max_radius=3.5, main_number_of_basis=8,
            hidden_dim_conv=64, hidden_dim_sh=16, hidden_dim=64, lmax=1,
            num_interaction=depth, atomic_numbers=(1, 6, 8), device=device,
            internal_compute_dtype=torch.float32, function_type_main="bessel",
            ictd_fix_edge_lmax=3, ictd_fix_product_backend="ictd-bridge-u",
            ictd_fix_first_layer_self_connection=False, ictd_fix_freeze_conv_tp_weight=True,
            avg_num_neighbors=8., polynomial_cutoff_p=5, save_contraction_order=3,
            energy_output_scale_enabled=True, energy_output_scale=1.31721,
            energy_output_shift_enabled=True, energy_output_shift=-.187321,
        ).to(device)
    if not training:
        model.requires_grad_(False)
    wrapped = ZBLRepulsionWrapper(model, _config()).train(training)
    info = configure_model(wrapped, policy="generated", training=training,
                           layout="fused_pack", species_schedule="indexed")
    assert info["selected"] == "generated"
    return wrapped


def _geometry():
    # Complete six-node list in one image, with atom 5 wrapped along x.
    # Carbon is intentionally absent so compact graph and model indices differ.
    pos = torch.tensor([[.25, .50, .375], [.875, .50, .375], [1.50, 1.25, .50],
                        [2., .375, 1.], [.25, 1.50, .625], [7.25, .75, .25]],
                       dtype=torch.float64, device="cuda")
    cell = pos.new_tensor([[[8., 0., 0.], [.125, 8., 0.], [0., .25, 9.]]])
    numbers = torch.tensor([1, 1, 8, 8, 1, 8], device=pos.device)
    src, dst = torch.triu_indices(len(pos), len(pos), 1, device=pos.device)
    shifts = torch.zeros(len(src), 3, device=pos.device, dtype=torch.int32)
    shifts[dst == 5, 0] = -1
    graph = PeriodicGraph.from_directed(
        numbers, torch.zeros_like(numbers), torch.cat((src, dst)), torch.cat((dst, src)),
        torch.cat((shifts, -shifts)), device=pos.device)
    lengths = graph._vectors(pos, cell).norm(dim=-1)
    assert lengths.min() > .05 and lengths.max() < 3.5
    assert (lengths < .75).any() and ((lengths > .75) & (lengths < 1.25)).any()
    assert (lengths > 1.25).any()
    mask = pos.new_tensor([1., 9., -.25, 9., 0., 9., .75, 9., 1.5, 9., 0., 9.])[::2]
    return graph, pos, cell, mask


class _ZeroEnergy(torch.nn.Module):
    def forward(self, pos, *args, **kwargs):
        return pos.new_zeros(len(pos))


def _directed_zbl(graph, pos, cell, mask, stress):
    # Both directions are present. Each contributes half of V to each
    # endpoint, giving V per endpoint of the undirected physical bond.
    wrapper = ZBLRepulsionWrapper(_ZeroEnergy(), _config())
    x = pos.detach().double().requires_grad_()
    strain = x.new_zeros(3, 3, requires_grad=True)
    deformation = torch.eye(3, device=x.device, dtype=x.dtype) + .5*(strain+strain.T)
    atomic = wrapper(x @ deformation, graph._numbers, graph._batch,
                     *graph._directed(), cell.double() @ deformation)
    energy = (atomic if mask is None else atomic*mask.double()).sum().view(1)
    gradient, virial = torch.autograd.grad(energy.sum(), (x, strain))
    assert atomic.sum() > 0 and energy.abs().max() > 0 and gradient.abs().max() > 0
    result = dict(atomic_energy=atomic.detach(), energy=energy.detach(), forces=-gradient)
    if stress:
        assert virial.abs().max() > 0
        result["stress"] = virial[None]/cell.double().det().abs()[:, None, None]
    return result


def _check(actual, expected, name):
    assert actual.shape == expected.shape
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    bound = 32*torch.finfo(torch.float32).eps*expected.double().abs().amax().clamp_min(1.)
    error = (actual.double()-expected.double()).abs().amax()
    assert error <= bound, (name, error.item(), bound.item())


def _compare(result, bare, physical, mask):
    assert result.keys() == bare.keys() == physical.keys()
    assert result["energy"].dtype == result["atomic_energy"].dtype == torch.float64
    expected = {key: bare[key].double()+physical[key] for key in result}
    for key in result:
        _check(result[key], expected[key], key)
    atomic = result["atomic_energy"]
    reduced = (atomic if mask is None else atomic*mask.double()).sum()
    torch.testing.assert_close(result["energy"].sum(), reduced, rtol=3e-13, atol=3e-12)
    assert (result["energy"]-expected["energy"]).abs().max()/len(atomic) < 1.e-6
    return expected


@pytest.mark.parametrize("depth", [2, 3])
def test_ordinary_zbl_native_and_short_fallback(depth, monkeypatch):
    _flags(monkeypatch, False)
    graph, pos, cell, mask = _geometry()
    wrapper = _model(depth, training=False)
    settings = dict(native_inference=True, lower=.05, intervals=128, degree=5)
    bare = prepare_periodic(wrapper.base_model, **settings)
    baseline = prepare_periodic(wrapper, **settings)
    _flags(monkeypatch, True)
    fast = prepare_periodic(wrapper, **settings)
    original = baseline._native_inference
    native = fast._native_inference
    assert bare._native_inference._ordinary_zbl is None
    assert original._ordinary_zbl is not None and native._ordinary_zbl is not None
    assert original._ordinary_readouts is original._vector_angular is original._first_basis is None
    assert native._first_basis is not None
    if hasattr(tl, "join"):
        assert native._vector_angular is not None

    # Observe actual dispatcher selection, including the fallback contracts.
    launches = []
    launch = frozen_inference.launch

    def observe(kernel, *args, **kwargs):
        launches.append(kernel)
        return launch(kernel, *args, **kwargs)

    monkeypatch.setattr(frozen_inference, "launch", observe)
    old = frozen_inference._energy_readouts if depth == 2 else frozen_inference._final_readout
    new = ordinary_readout.energy_readouts if depth == 2 else ordinary_readout.final_readout
    for owner, stress in ((None, False), (mask, False), (None, True), (mask, True)):
        args = dict(owned_mask=owner, stress=stress)
        reference = bare.energy_and_forces(graph, pos, cell, **args)
        extra = _directed_zbl(graph, pos, cell, owner, stress)
        assert reference["forces"].abs().max() > 0
        for plan in (baseline, fast):
            launches.clear()
            result = plan.energy_and_forces(graph, pos, cell, **args)
            assert plan._direct_plan is None
            active = plan is fast and owner is None and not stress
            assert (new if active else old) in launches
            assert (old if active else new) not in launches
            # Equal SC signatures may share a kernel. Folding always removes
            # both explicit Q projections, even for a diagonal projector.
            assert (frozen_inference._project_first_harmonics not in launches) == active
            if active:
                assert native._first_basis.kernel in launches
            if native._vector_angular is not None:
                assert (native._vector_angular in launches) == active
            _compare(result, reference, extra, owner)

    if depth == 2:
        # Exercise dynamic inputs on the reusable native sequence when
        # available. The second frame changes the weighted short-range force.
        types = graph._native_model_types(graph._model_species(wrapper.atomic_numbers)[0])
        shifted = pos.clone()
        shifted[1, 1] += .125
        for frame in (pos, shifted):
            reference = bare.energy_and_forces(graph, frame, cell, stress=True, owned_mask=mask)
            result = native.evaluate_device(graph, frame, cell, types, stress=True, owned_mask=mask)
            assert result is not None
            _compare(result, reference, _directed_zbl(graph, frame, cell, mask, True), mask)
            if frozen_inference.native_launch_supported() and not native.first_map.uses_gemm(len(pos)):
                assert native._host_schedule is not None

    short = pos.clone()
    short[1] = short[0]+pos.new_tensor([.03125, .015625, 0.])
    assert graph._vectors(short, cell).norm(dim=-1).min() < .05
    reference = bare.energy_and_forces(graph, short, cell, stress=True, owned_mask=mask)
    extra = _directed_zbl(graph, short, cell, mask, True)
    for plan in (baseline, fast):
        result = plan.energy_and_forces(graph, short, cell, stress=True, owned_mask=mask)
        assert plan._direct_plan is not None and plan._direct_plan._ordinary_zbl is not None
        _compare(result, reference, extra, mask)
        _check(plan.atomic_energy(graph, short, cell), result["atomic_energy"], "direct atomic")


@pytest.mark.skipif(not frozen_inference.native_launch_supported(),
                    reason="Requires the native Triton launch-sequence ABI")
def test_bilayer_unmasked_sequence_rebinds_zbl_and_owns_frame_outputs(monkeypatch):
    from mace_ictc.models.periodic import ordinary_zbl

    _flags(monkeypatch, False)
    wrapper = _model(2, training=False)
    graph, pos, cell, _ = _geometry()
    # Equal shapes and a new physical frame. Change the CSR, half-edge
    # orientation, species rows and cell to exercise every topology binding.
    next_graph = PeriodicGraph._from_single_cell_half_bonds(
        graph._numbers.roll(1), graph._receiver.flip(0), graph._source.flip(0),
        -graph._lattice.flip(0))
    shifted, expanded = pos.clone(), cell.clone()
    shifted[1, 1] += .125
    expanded[0, 0, 0] += .0625
    frames = ((graph, pos, cell), (next_graph, shifted, expanded))
    settings = dict(native_inference=True, lower=.05, intervals=128, degree=5,
                    channel_projection="triton")
    control = prepare_periodic(wrapper.base_model, **settings)
    references = [control.energy_and_forces(*frame) for frame in frames]
    extra = [_directed_zbl(*frame, None, False) for frame in frames]
    types = [g._native_model_types(g._model_species(wrapper.atomic_numbers)[0])
             for g, _, _ in frames]

    # Observe recording itself, including the ZBL CSR append from a separate
    # module. Keep only kernel identities and integer-valued argument metadata.
    kernels, edge_args, recorded_outputs = [], [], set()
    add = frozen_inference.Launches.add

    def observe(recorder, kernel, grid, *args, **options):
        kernels.append(kernel)
        recorded_outputs.add(recorder.bindings[2].untyped_storage().data_ptr())
        if kernel is frozen_inference._edge_adjoint:
            assert len(args) == kernel.arg_names.index("ZROWS")+1
            edge_args.append(tuple(v.data_ptr() if torch.is_tensor(v) else v for v in args[-6:]))
        return add(recorder, kernel, grid, *args, **options)

    monkeypatch.setattr(frozen_inference.Launches, "add", observe)
    for optimized in (False, True):
        _flags(monkeypatch, optimized)
        for physical in (False, True):
            plan = prepare_periodic(wrapper if physical else wrapper.base_model, **settings)
            native = plan._native_inference
            kernels.clear()
            edge_args.clear()
            recorded_outputs.clear()
            first = native.evaluate_device(*frames[0], types[0], stress=False)
            assert first is not None and native._host_schedule is not None
            _, sequence, retained, size = native._host_schedule
            assert size == 16+20*graph.num_atoms
            # An unused zero-length stress view can retain the whole first
            # output allocation even though the view's own data_ptr() is 0.
            assert len(recorded_outputs) == 1
            assert all(t.untyped_storage().data_ptr() not in recorded_outputs
                       for t in retained if torch.is_tensor(t))
            saved = {name: tensor.clone() for name, tensor in first.items()}
            assert (ordinary_readout.energy_readouts in kernels) == optimized
            assert (frozen_inference._energy_readouts in kernels) != optimized
            assert kernels.count(frozen_inference._project_first_harmonics) == (0 if optimized else 2)
            if optimized:
                assert native._first_basis.kernel in kernels
                if hasattr(tl, "join"):
                    assert native._vector_angular in kernels
            else:
                assert native._first_basis is native._vector_angular is None
            assert kernels.count(ordinary_zbl._append) == int(physical)
            if physical:
                assert edge_args == [(native._ordinary_zbl.pair_params.data_ptr(),
                                      types[0].data_ptr(), graph._source.data_ptr(),
                                      graph._receiver.data_ptr(), None, graph.num_atoms)]
            else:
                assert edge_args == [(None,)*6]

            kernels.clear()
            second = native.evaluate_device(*frames[1], types[1], stress=False)
            assert second is not None and native._host_schedule[1] is sequence
            assert not kernels
            for name in saved:
                assert first[name].data_ptr() != second[name].data_ptr()
                assert torch.equal(first[name], saved[name])
            assert not torch.equal(first["forces"], second["forces"])
            for i, result in enumerate((first, second)):
                delta = extra[i] if physical else {k: torch.zeros_like(v) for k, v in extra[i].items()}
                _compare(result, references[i], delta, None)


@pytest.mark.parametrize("depth", [2, 3])
def test_ordinary_zbl_force_loss_mixed_derivatives(depth, monkeypatch):
    _flags(monkeypatch, True)
    graph, pos, cell, mask = _geometry()
    pos, cell = pos.float(), cell.float()
    wrapper = _model(depth, training=True)
    core = wrapper.base_model
    settings = dict(training=True, lower=.05, intervals=128, degree=5)
    bare = prepare_periodic(core, **settings)
    combined = prepare_periodic(wrapper, **settings)
    assert bare._native_inference is combined._native_inference is None
    assert bare._ordinary_zbl is None and combined._ordinary_zbl is not None
    args = dict(owned_mask=mask, stress=True, create_graph=True)
    reference = bare.energy_and_forces(graph, pos, cell, **args)
    result = combined.energy_and_forces(graph, pos, cell, **args)
    expected = _compare(result, reference, _directed_zbl(graph, pos, cell, mask, True), mask)
    # The nonlinear loss couples the parameter-dependent neural force to
    # physical repulsion even though ZBL itself has no trainable parameters.
    params = (core.node_embedding.weight, core.interactions[0].fc[0].weight,
              core.last_layer_energy_readout.linear_2.weight)

    def mixed(outputs):
        f = outputs["forces"].to(pos)
        s = outputs["stress"].double()
        loss = .5*f.double().square().mean()+s.square().sum()
        return torch.autograd.grad(loss, params)

    for param, actual, ref in zip(params, mixed(result), mixed(expected), strict=True):
        assert actual.shape == param.shape and ref.abs().max() > 0
        _check(actual, ref, "force/stress loss parameter gradient")
