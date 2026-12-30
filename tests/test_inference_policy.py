"""Default routing is per plan and never benchmarks or mutates the environment."""
from types import SimpleNamespace

import pytest

from mace_ictc.hp.inference_policy import capacity_options, checkpoint_storage, execution_profile, multilayer_schedule


def test_explicit_profile_overrides_environment(monkeypatch):
    monkeypatch.delenv("HPX_EXECUTION_PROFILE", raising=False)
    assert execution_profile() == "auto"
    monkeypatch.setenv("HPX_EXECUTION_PROFILE", "capacity")
    assert execution_profile("speed") == "speed"
    assert execution_profile() == "capacity"
    with pytest.raises(ValueError, match="execution_profile"):
        execution_profile("invalid")


def test_eligible_multilayer_defaults_to_device_rolling(monkeypatch):
    from mace_ictc.hp import layer_checkpoint_capacity

    monkeypatch.setattr(layer_checkpoint_capacity, "_validate_layer_checkpoint_backend", lambda _: None)
    monkeypatch.delenv("HPX_CAPACITY_MULTILAYER_SCHEDULE", raising=False)
    monkeypatch.delenv("HPX_CAPACITY_STATE_STORAGE", raising=False)
    backend = SimpleNamespace(kind="ordinary", depth=8)
    assert multilayer_schedule(backend, "cuda") == ("layer_rolling", None)
    assert checkpoint_storage("layer_rolling") == "device"
    assert multilayer_schedule(backend, "cuda", "prefix") == ("prefix", None)
    assert checkpoint_storage("prefix") == "host"
    assert checkpoint_storage("layer_rolling", "host") == "host"
    assert checkpoint_storage("owner_pages") == "device"


def test_unsupported_schema_uses_prefix_and_explicit_rolling_rejects(monkeypatch):
    from mace_ictc.hp import layer_checkpoint_capacity

    def unsupported(_):
        raise ValueError("unsupported schema")

    monkeypatch.setattr(layer_checkpoint_capacity, "_validate_layer_checkpoint_backend", unsupported)
    backend = SimpleNamespace(kind="ordinary", depth=4)
    assert multilayer_schedule(backend, "cuda", "auto") == ("prefix", "unsupported schema")
    with pytest.raises(ValueError, match="unsupported schema"):
        multilayer_schedule(backend, "cuda", "layer_rolling")
    assert multilayer_schedule(backend, "cpu", "auto")[0] == "prefix"
    with pytest.raises(ValueError, match="TOPOLOGY=cuda"):
        multilayer_schedule(backend, "cpu", "layer_rolling")


@pytest.mark.parametrize("kind,depth", [("ordinary", 2), ("omat", 2), ("mh1", 2)])
def test_two_layer_and_foundation_keep_existing_scheduler(kind, depth):
    assert multilayer_schedule(SimpleNamespace(kind=kind, depth=depth), "cuda") == ("prefix", None)


def test_per_plan_settings_do_not_change_other_plans(monkeypatch):
    monkeypatch.setenv("HPX_CAPACITY_STATE_STORAGE", "host")
    assert checkpoint_storage("layer_rolling", "device") == "device"
    assert checkpoint_storage("layer_rolling") == "host"
    with pytest.raises(ValueError, match="state_storage"):
        checkpoint_storage("prefix", "invalid")


def test_cli_passes_explicit_speed_and_original_prefix():
    from mace_ictc.cli.inference import build_arg_parser, execution_options

    parser = build_arg_parser()
    assert execution_options(parser.parse_args(["model", "graph", "out"]))["execution_profile"] is None
    args = parser.parse_args(["model", "graph", "out", "--hpx-execution-profile", "capacity",
        "--hpx-capacity-schedule", "prefix", "--hpx-capacity-state-storage", "host",
        "--hpx-capacity-tile-atoms", "8192", "--hpx-capacity-max-tile-atoms", "32768"])
    assert execution_options(args) == dict(execution_profile="capacity", multilayer_schedule="prefix",
        state_storage="host", tile_atoms=8192, max_tile_atoms=32768)
    assert execution_options(parser.parse_args(["model", "graph", "out", "--hpx-execution-profile", "speed"]))["execution_profile"] == "speed"


def test_empty_and_nonempty_ranks_validate_settings_before_communication(monkeypatch):
    with pytest.raises(ValueError, match="TOPOLOGY=cuda"):
        capacity_options(distributed=True, topology="cpu", schedule="prefix", storage="host")
    with pytest.raises(ValueError, match="host checkpoint"):
        capacity_options(distributed=True, topology="cuda", schedule="layer_checkpoint", storage="device")
    monkeypatch.setenv("HPX_CAPACITY_ROLLING_RECOMPUTE_MESSAGES", "1")
    with pytest.raises(ValueError, match="RECOMPUTE_MESSAGES=0"):
        capacity_options(distributed=True, topology="cuda", schedule="layer_rolling", storage="device")
    monkeypatch.setenv("HPX_CAPACITY_ROLLING_RECOMPUTE_MESSAGES", "0")
    monkeypatch.setenv("HPX_CAPACITY_ROLLING_CACHE_GEOMETRY", "invalid")
    with pytest.raises(ValueError, match="CACHE_GEOMETRY"):
        capacity_options(distributed=True, topology="cuda", schedule="layer_rolling", storage="device")


def test_lazy_controller_options_are_a_per_plan_snapshot(monkeypatch):
    monkeypatch.setenv("HPX_CAPACITY_ROLLING_RECOMPUTE_MESSAGES", "0")
    monkeypatch.setenv("HPX_CAPACITY_ROLLING_CACHE_GEOMETRY", "1")
    monkeypatch.setenv("HPX_CAPACITY_CHECKPOINT_TRANSFER", "pageable")
    options = capacity_options(distributed=True, topology="cuda", schedule="layer_rolling", storage="device")
    monkeypatch.setenv("HPX_CAPACITY_CHECKPOINT_TRANSFER", "invalid")
    assert options == dict(checkpoint_transfer="pageable", recompute_messages=False, cache_geometry=True)


def test_full_graph_diagnostics_report_a_prepared_plan():
    from mace_ictc.hp.inference import PreparedInference

    plan = PreparedInference.__new__(PreparedInference)
    plan.backend = SimpleNamespace(kind="ordinary", depth=2, execution_profile="speed",
                                  requested_execution_profile="speed", graph=object())
    plan._last_explicit, plan._last_model_route = True, "native_explicit"
    info = plan.diagnostics()
    assert info["actual_plan_ready"] is True
    assert info["actual_explicit_adjoint"] is True
    assert info["schedule"] == "full_graph"


@pytest.mark.parametrize("wrapped", [False, True])
def test_graph_replacement_refreshes_species_budget_and_reference_energy(monkeypatch, wrapped):
    import torch
    from mace_ictc.hp.inference import PreparedInference
    from mace_ictc.hp.rolling_inference import RollingCapacityInference

    core = SimpleNamespace(_capacity_elements=3, offsets={1: 2., 8: -4., 79: 8.})
    plan = PreparedInference.__new__(PreparedInference)
    plan.device = torch.device("cpu")
    plan.backend = SimpleNamespace(_capacity_backend=core) if wrapped else core

    def install(self, graph, positions):
        self.graph = graph
        return self

    monkeypatch.setattr(RollingCapacityInference, "with_graph", install)
    for numbers, species, offset in (([1, 8, 79, 8], (1, 8, 79), 2.),
                                     ([79, 79], (79,), 16.),
                                     ([8, 1, 8], (1, 8), -6.)):
        graph = SimpleNamespace(_numbers=torch.tensor(numbers), _species=species)
        assert plan.with_graph(graph, None) is plan
        assert core._capacity_elements == len(species)
        assert plan._energy_offset.dtype == torch.float64
        assert plan._energy_offset.item() == offset
