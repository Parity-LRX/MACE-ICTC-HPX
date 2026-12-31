# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Ordinary message dispatch and the independent one-frame training gate."""
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")
from mace_ictc.hp import PeriodicGraph, prepare_periodic
from mace_ictc.hp.training_frame import supports
from mace_ictc.models.periodic import frozen_inference


_SWITCHES = ("SHARED_FORWARD", "RECEIVER_MESSAGE", "FIRST_MOMENTS")


@pytest.fixture
def ordinary(monkeypatch):
    if (not torch.cuda.is_available() or torch.version.hip
            or torch.cuda.get_device_capability() < (8, 0)):
        pytest.skip("NVIDIA CUDA SM80+ required")
    from test_ordinary_zbl_integration import _model

    for key in (*_SWITCHES, "RECEIVER_GROUPS", "FIRST_MOMENTS_TILE", "C64_FIRST_TILE",
                "C64_FIRST_MOMENTS", "C64_MESSAGE", "FIRST_BASIS_FUSION",
                "SHARED_FORWARD_TILE", "SHARED_FORWARD_FIELDS", "SHARED_FORWARD_WINDOW"):
        monkeypatch.delenv("HPX_ORDINARY_" + key, raising=False)
    # Three interactions exercise the general receiver, outside the legacy C64 bilayer.
    model = _model(3, training=False).base_model
    return prepare_periodic(model, native_inference=True, lower=.05, degree=3, intervals=128)


def test_ordinary_schedule_uses_target_capability(ordinary, monkeypatch):
    graph = SimpleNamespace(num_atoms=4096, num_bonds=16384)
    for capability in ((7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)):
        # Simulate metadata during schedule selection only, never at kernel launch.
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
            native = frozen_inference.prepare(ordinary)
        enabled = capability >= (8, 0)
        assert native._shared_forward_allowed(graph, True) == enabled
        assert native._receiver_message_allowed(graph, True) == enabled
        assert native._receiver_grouping == ("input" if enabled else "original")
        assert native._general_first_moments == enabled
        assert native._c64_first_page == (32768 if enabled else 0)

    for allowed in (native._shared_forward_allowed, native._receiver_message_allowed):
        assert not allowed(graph, False)
        assert not allowed(graph, True, recorder=object())
        assert not allowed(SimpleNamespace(num_atoms=4095, num_bonds=16384), True)
        assert not allowed(SimpleNamespace(num_atoms=4096, num_bonds=16383), True)
    assert native._local_c64_first(graph, True, None, folded_first=False) is None


def test_ordinary_default_matches_opt_out(ordinary, monkeypatch):
    device = ordinary._device
    # Periodic chain at both admission thresholds, with transverse displacements.
    n = 4096
    row = torch.arange(n, device=device)
    pos = torch.stack((row * .75, row % 3 * .125, row % 5 * .0625), dim=1).double()
    cell = torch.diag(pos.new_tensor([n * .75, 8., 8.]))[None]
    src = row.repeat_interleave(4)
    dst = src + torch.arange(1, 5, device=device).repeat(n)
    shifts = torch.zeros(len(src), 3, device=device, dtype=torch.int32)
    shifts[:, 0] = dst // n
    numbers = row.new_tensor([1, 6, 8])[row % 3]
    graph = PeriodicGraph._from_single_cell_half_bonds(numbers, src, dst % n, shifts)

    actual = ordinary.energy_and_forces(graph, pos, cell)
    native = ordinary._native_inference
    assert ordinary._direct_plan is None and native._c64_first is not None
    for spec in ordinary._message_specs:
        assert native._ordinary_forward_specs[id(spec)][1] is not None
        assert native._ordinary_receiver_specs[id(spec)][2]["receiver_extension"] is not None

    for key in _SWITCHES:
        monkeypatch.setenv("HPX_ORDINARY_" + key, "0")
    baseline = prepare_periodic(ordinary.model, native_inference=True, lower=.05, degree=3, intervals=128)
    expected = baseline.energy_and_forces(graph, pos, cell)
    fallback = baseline._native_inference
    assert baseline._direct_plan is None and fallback._c64_first is None
    assert not fallback._ordinary_forward_specs and not fallback._ordinary_receiver_specs
    assert expected["forces"].abs().amax() > 0
    for key in ("forces", "atomic_energy", "energy"):
        scale = n if key == "energy" else 1
        torch.testing.assert_close(actual[key] / scale, expected[key] / scale, atol=2e-5, rtol=2e-4)

    # Reusing the optimized plan with partial ownership must retire graph-local state.
    mask = (row % 2).double()
    ordinary.energy_and_forces(graph, pos, cell, owned_mask=mask)
    assert native._c64_first is None
    assert not native._ordinary_forward_specs and not native._ordinary_receiver_specs


@pytest.mark.parametrize("capability", [(7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (12, 0)])
def test_training_frame_eligibility(monkeypatch, capability):
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    model = SimpleNamespace(channels=64, ictd_fix_edge_lmax=3, max_radius=6.,
                            interactions=(None, SimpleNamespace(input_lmax=1)))
    plan = SimpleNamespace(model=model, _device=torch.device("cuda:1"), _accelerated_training=True,
                           _species_linear_schedule="batched", _radial=SimpleNamespace(cutoff=6.),
                           _spec=dict(joint_adjoint=True, fp64_training=True))
    for degree, intervals in ((5, 128), (3, 768), (3, 1536)):
        plan._spec["live_gate_degree"] = degree
        plan._radial.intervals = intervals
        assert supports(plan) == (capability >= (8, 0))
    for field in ("joint_adjoint", "fp64_training"):
        plan._spec[field] = False
        assert not supports(plan)
        plan._spec[field] = True
    plan._device = torch.device("cpu")
    assert not supports(plan)


def test_moments_precision_defaults_and_override():
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("NVIDIA CUDA SM80+ required")
    from test_ordinary_zbl_integration import _model

    model = _model(2, training=True).base_model
    for kwargs, expected in (({}, True), ({"fp64_training": False}, False)):
        plan = prepare_periodic(model, training=True, first_message_schedule="moments", **kwargs)
        assert plan._spec["fp64_training"] is expected
        assert plan._spec["fp64_first_projection"] is expected


def test_frozen_selector_budget():
    from mace_ictc.hp.periodic import _can_fold_selector

    assert _can_fold_selector(128, 4, 16)
    assert not _can_fold_selector(128, 4, 17)
    assert not _can_fold_selector(128, 4, 89)


def test_non_native_interpolation_with_and_without_selector_cache(monkeypatch):
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("NVIDIA CUDA SM80+ required")
    from mace_ictc.hp import periodic
    from test_ordinary_zbl_integration import _geometry, _model

    model = _model(2, training=False).base_model
    graph, pos, cell, _ = _geometry()
    options = dict(native_inference=False, degree=3, intervals=128)
    cached = prepare_periodic(model, **options)
    assert cached._spec["fp64_inference"] and cached._spec["fused_interpolation"]
    expected = cached.energy_and_forces(graph, pos, cell)
    assert isinstance(cached._first_weight_cache[1][0], tuple)
    monkeypatch.setattr(periodic, "_FROZEN_SELECTOR_CACHE_BYTES", 0)
    plain = prepare_periodic(model, **options)
    actual = plain.energy_and_forces(graph, pos, cell)
    assert torch.is_tensor(plain._first_weight_cache[1][0])
    for key in ("energy", "forces"):
        torch.testing.assert_close(actual[key], expected[key], atol=2e-5, rtol=2e-4)


def test_bilayer_and_exact_radial_defaults():
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("NVIDIA CUDA SM80+ required")
    from test_ordinary_zbl_integration import _model

    model = _model(2, training=False).base_model
    direct = prepare_periodic(model)
    assert all(w.dtype == torch.float64 for layer in direct._spec["radial_hidden_weights"] for w in layer)
    native = prepare_periodic(model, native_inference="auto", degree=3, intervals=128)
    assert native._spec["plan"]["csr_accumulator_limit"] == 48
    assert native._spec["fused_interpolation"]
    assert direct._spec["plan"]["csr_accumulator_limit"] == 24
    assert not direct._spec["fused_interpolation"]


@pytest.mark.parametrize("capability", [(8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)])
def test_high_l_tiling_is_shape_based(monkeypatch, capability):
    from mace_ictc.models import operator_plans as plans, reference_u_residency
    from mace_ictc.models.pure_cartesian_ictd_fix import ICTDBridgeUSymmetricContractionSO3

    # Exercise schedule selection without constructing the large L5 U matrices.
    class Product(ICTDBridgeUSymmetricContractionSO3):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.symmetric_contractions = SimpleNamespace(contractions=[SimpleNamespace(correlation=3)])

    product = Product()
    layer = SimpleNamespace(tp=SimpleNamespace())
    core = SimpleNamespace(channels=64, lmax=5, ictd_fix_edge_lmax=5, interactions=[layer],
                           modules=lambda: iter([product]),
                           parameters=lambda: iter([SimpleNamespace(device=torch.device("cuda:1"))]))
    monkeypatch.setattr(plans, "mace_backbone_core", lambda model: core)
    monkeypatch.setattr(plans, "generated_plan_unavailable", lambda *args, **kwargs: [])
    monkeypatch.setattr(plans, "set_mace_backbone_plan", lambda *args, **kwargs: {"factorized_circuit": 1})
    monkeypatch.setattr(reference_u_residency, "host_reference_unavailable", lambda model: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    for training in (False, True):
        info = plans.configure_mace_runtime_plan(core, training=training)
        assert info["high_l_device_capability"] == capability
        assert layer.tp._generated_channel_tile == 32
        assert layer.tp._generated_geometry_streaming
