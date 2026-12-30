# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Inference settings stay isolated across plans, domains and training."""
from concurrent.futures import ThreadPoolExecutor
import os
from types import SimpleNamespace

import pytest

from mace_ictc.interfaces import frozen_policy as policy


@pytest.fixture(autouse=True)
def clear_switches(monkeypatch):
    for key in tuple(os.environ):
        if key.startswith(("HPX_OMAT_", "HPX_MH1_", "HPX_FROZEN_NODE_", "HPX_PRETRAINED_FUSION")):
            monkeypatch.delenv(key)


@pytest.mark.parametrize("kind", ["omat", "mh1"])
def test_scoped_defaults_do_not_leak_into_environment_or_other_threads(kind):
    before = dict(os.environ)
    settings = policy.resolve(kind, eligible=True)
    assert settings.automatic
    with policy.scope(settings):
        assert policy.getenv("HPX_FROZEN_NODE_FUSION", "0") == "1"
        with ThreadPoolExecutor(1) as workers:
            assert workers.submit(policy.getenv, "HPX_FROZEN_NODE_FUSION", "0").result() == "0"
        # Owner/prefix plans and unscoped training keep the original choices.
        with policy.scope(policy.resolve(kind, eligible=False)):
            assert policy.getenv("HPX_FROZEN_NODE_FUSION", "0") == "0"
        assert policy.getenv("HPX_FROZEN_NODE_FUSION", "0") == "1"
    assert policy.getenv("HPX_FROZEN_NODE_FUSION", "0") == "0"
    assert dict(os.environ) == before


@pytest.mark.parametrize("key", ["HPX_PRETRAINED_FUSION", "HPX_FROZEN_NODE_FUSION"])
def test_master_opt_out_restores_coherent_original_defaults(monkeypatch, key):
    monkeypatch.setenv(key, "0")
    settings = policy.resolve("omat", eligible=True)
    assert not settings.automatic
    with policy.scope(settings):
        assert policy.getenv("HPX_FROZEN_NODE_FUSION", "0") == "0"
        assert policy.getenv("HPX_OMAT_FIRST_FUSION", "0") == "0"
        assert policy.getenv("HPX_OMAT_NODE_PAGE", "8192") == "8192"


def test_explicit_limits_and_plan_snapshots_survive_later_environment_changes(monkeypatch):
    monkeypatch.setenv("HPX_MH1_NODE_CACHE_BYTES", "0")
    mutable = policy.resolve("mh1", eligible=True)
    with policy.scope(mutable):
        policy.limit_default("HPX_MH1_NODE_CACHE_BYTES", 1024)
        policy.limit_default("HPX_MH1_SPLINE_PACK_BYTES", 4096)
    captured = mutable.snapshot()
    monkeypatch.setenv("HPX_MH1_NODE_CACHE_BYTES", "9999")
    with policy.scope(captured):
        assert policy.getenv("HPX_MH1_NODE_CACHE_BYTES") == "0"
        assert policy.getenv("HPX_MH1_SPLINE_PACK_BYTES") == "4096"
    with pytest.raises(TypeError):
        captured.values["HPX_MH1_NODE_CACHE_BYTES"] = "99"


def test_occupied_cell_default_optout_and_plan_capture(monkeypatch):
    key = "HPX_MH1_OCCUPIED_CELLS"
    active = policy.resolve("mh1", eligible=True).snapshot()
    owner = policy.resolve("mh1", eligible=False).snapshot()
    monkeypatch.setenv(key, "0")
    disabled = policy.resolve("mh1", eligible=True).snapshot()
    for settings, expected in ((active, "1"), (owner, "0"), (disabled, "0")):
        with policy.scope(settings):
            assert policy.getenv(key, "0") == expected
    assert policy.getenv(key) == "0"
    monkeypatch.delenv(key)
    monkeypatch.setenv("HPX_PRETRAINED_FUSION", "0")
    with policy.scope(policy.resolve("mh1", eligible=True)):
        assert policy.getenv(key, "0") == "0"


def test_call_restores_captured_settings_after_failure(monkeypatch):
    class Prepared:
        @policy.plan_call
        def __call__(self):
            assert policy.getenv("HPX_OMAT_FIRST_VECTOR", "0") == "1"
            raise RuntimeError("call interrupted")
    plan = Prepared()
    plan._frozen_settings = policy.resolve("omat", eligible=True).snapshot()
    monkeypatch.setenv("HPX_OMAT_FIRST_VECTOR", "0")
    with pytest.raises(RuntimeError, match="call interrupted"):
        plan()
    assert policy.getenv("HPX_OMAT_FIRST_VECTOR") == "0"


@pytest.mark.parametrize("kind", ["omat", "mh1"])
def test_factory_and_constructor_snapshot_without_mutating_process_state(monkeypatch, kind):
    monkeypatch.setattr(policy, "_eligible", lambda family, model, graph: graph == "complete")
    class Plan:
        @policy.constructor(kind)
        def __init__(self, model, graph):
            self.enabled = policy.getenv("HPX_FROZEN_NODE_FUSION", "0")
    @policy.factory(kind)
    def make(model, graph):
        return SimpleNamespace(enabled=policy.getenv("HPX_FROZEN_NODE_FUSION", "0"))
    for build in (Plan, make):
        complete, page = build(None, "complete"), build(None, "owner page")
        assert complete.enabled == "1" and page.enabled == "0"
        assert complete._frozen_settings.automatic and not page._frozen_settings.automatic
    assert policy.getenv("HPX_FROZEN_NODE_FUSION", "0") == "0"


def test_invalid_master_choice_is_reported(monkeypatch):
    monkeypatch.setenv("HPX_PRETRAINED_FUSION", "yes")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        policy.resolve("mh1", eligible=True)


def test_unsupported_automatic_node_layout_does_not_partially_install():
    stages = [SimpleNamespace(index=i) for i in range(2)]
    def build(stage):
        if stage.index:
            raise ValueError("unsupported readout")
        return object()
    with policy.scope(policy.resolve("mh1", eligible=True)):
        assert not policy.install_nodes(stages, build)
    assert all(not hasattr(stage, "frozen_vjp") for stage in stages)


def test_explicit_node_fusion_keeps_layout_errors(monkeypatch):
    monkeypatch.setenv("HPX_FROZEN_NODE_FUSION", "1")
    def build(stage):
        raise ValueError("unsupported readout")
    with policy.scope(policy.resolve("mh1", eligible=True)):
        with pytest.raises(ValueError, match="unsupported readout"):
            policy.install_nodes([SimpleNamespace()], build)


def test_automatic_node_installation_does_not_hide_runtime_failures():
    def build(stage):
        raise RuntimeError("device failure")
    with policy.scope(policy.resolve("mh1", eligible=True)):
        with pytest.raises(RuntimeError, match="device failure"):
            policy.install_nodes([SimpleNamespace()], build)


def test_stress_demotion_keeps_only_original_overrides_but_with_graph_refreshes(monkeypatch):
    from mace_ictc.interfaces.omat_inference import OMatInference

    monkeypatch.setattr(policy, "_eligible", lambda family, model, graph: graph._frozen_local)

    class Plan(OMatInference):
        @policy.constructor("omat")
        def __init__(self, model, graph, *, node_page=None, _reuse=None):
            self.model, self.graph = model, graph
            self._requested_node_page = node_page
            self.options = dict(node_page=node_page or int(policy.getenv("HPX_OMAT_NODE_PAGE", "8192")))
            self.vector = policy.getenv("HPX_OMAT_FIRST_VECTOR", "0")
            self.windows = policy.getenv("HPX_OMAT_FIRST_WINDOWS")

    graph = SimpleNamespace(_frozen_local=True)
    monkeypatch.setenv("HPX_OMAT_FIRST_WINDOWS", "0")
    plan = Plan(None, graph)
    assert plan.vector == "1" and plan.options["node_page"] == 32768
    monkeypatch.setenv("HPX_PRETRAINED_FUSION", "invalid")
    monkeypatch.setenv("HPX_OMAT_NODE_PAGE", "invalid")
    monkeypatch.setenv("HPX_OMAT_FIRST_WINDOWS", "1")
    plan._demote_frozen_graph()
    assert graph._frozen_local and not plan.graph._frozen_local
    assert not plan._frozen_settings.automatic and plan.options["node_page"] == 8192
    assert plan.windows == "0" and plan.vector == "0"
    with pytest.raises(ValueError, match="must be 0 or 1"):
        plan.with_graph(graph)
    monkeypatch.setenv("HPX_PRETRAINED_FUSION", "1")
    monkeypatch.setenv("HPX_OMAT_NODE_PAGE", "512")
    new = plan.with_graph(graph)
    assert new.windows == "1" and new.options["node_page"] == 512 and new.vector == "1"


@pytest.mark.parametrize("owned", [3, 4])
def test_changed_exchange_ownership_rejected_after_demotion(owned):
    import torch
    from mace_ictc.interfaces.omat_inference import OMatInference

    plan = OMatInference.__new__(OMatInference)
    plan.graph = SimpleNamespace(num_atoms=4, _owned_nodes=owned, device=torch.device("cpu"), _min_cells=1)
    plan.model = SimpleNamespace(training=False, parameters=lambda: iter(()))
    plan.frozen_local = False
    with pytest.raises(ValueError, match="Changed exchange ownership"):
        plan(torch.empty(4, 3), torch.empty(1, 3, 3), feature_exchange=SimpleNamespace(owned_nodes=2))


def test_pending_graph_does_not_report_previous_core_plan():
    from mace_ictc.hp.inference import PreparedInference

    stale = SimpleNamespace(_frozen_settings=policy.resolve("mh1", eligible=True).snapshot())
    core = SimpleNamespace(kind="mh1", _mh1_plan=stale)
    prepared = PreparedInference.__new__(PreparedInference)
    prepared.backend = SimpleNamespace(kind="mh1", depth=2, requested_execution_profile="auto",
                                       execution_profile="capacity", _capacity_backend=core)
    prepared._last_model_route = prepared._last_explicit = None
    info = prepared.diagnostics()
    assert info["schedule"] == "pending" and info["frozen_fusion"] == {}


def test_diagnostics_report_vector_storage_without_inactive_cache_limit():
    plan = SimpleNamespace(_frozen_settings=policy.resolve("mh1", eligible=True).snapshot(),
                           _frozen_local=True, node_stages=[SimpleNamespace(page=1024)],
                           radial_storage={"vector_pack_bytes": 4321})
    info = policy.diagnostics(plan)
    assert info["vector_pack_bytes"] == 4321
    assert info["node_cache_limit_bytes"] == 0
