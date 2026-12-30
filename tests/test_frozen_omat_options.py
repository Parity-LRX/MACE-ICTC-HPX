# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Resolve frozen OMat layout options without compiling a CUDA extension."""
from inspect import signature
import os
from types import SimpleNamespace

import pytest

pytest.importorskip("triton")
from mace_ictc.interfaces import frozen_policy as policy
from mace_ictc.interfaces import omat_gate_reduction as gates
from mace_ictc.interfaces import omat_joint_message as joint


@pytest.fixture
def options(monkeypatch):
    for key in tuple(os.environ):
        if key.startswith(("HPX_OMAT_", "HPX_FROZEN_NODE_", "HPX_PRETRAINED_FUSION")):
            monkeypatch.delenv(key)
    bind = signature(joint._extension).bind
    monkeypatch.setattr(joint, "_extension", lambda *args: bind(*args).arguments)
    monkeypatch.setattr(joint, "_layout", lambda plan: ())
    monkeypatch.setattr(joint, "_weight_tiles", lambda *args: None)
    spec = dict(plan=dict(bdim=0), projection=dict(static_rows=()), message_weights=(None,) * 4)

    def resolve(degree=7, *, certified=True, **overrides):
        for name, value in overrides.items():
            monkeypatch.setenv("HPX_OMAT_" + name, str(value))
        monkeypatch.setattr(gates, "plan", lambda *args: (None, 1) if certified else None)
        bank = SimpleNamespace(degree=degree, second=SimpleNamespace(new_empty=lambda *a, **kw: None))
        with policy.scope(policy.resolve("omat", eligible=True)):
            return joint.JointMessage(spec, bank, receiver_compact=True)

    return resolve


@pytest.mark.parametrize("degree,certified", [(3, True), (5, True), (7, False)])
def test_unreduced_bank_drops_implicit_stash(options, degree, certified):
    plan = options(degree, certified=certified)
    assert plan.extension["schedule"] == "inline"
    assert plan.stash == -1 and not plan.seeded


@pytest.mark.parametrize("schedule", ["inline", "edge"])
def test_nonprefetched_layout(options, schedule):
    plan = options(GATE_SCHEDULE=schedule)
    assert plan.extension["schedule"] == schedule
    assert plan.cubic_planes == 0 and plan.stash == -1
    with pytest.raises(ValueError, match="prefetched radial layout"):
        options(GATE_SCHEDULE=schedule, HALF_CUBIC=6)


@pytest.mark.parametrize("mode", [1, 2, 3])
def test_raw_moments_drop_implicit_staging(options, mode):
    assert options(ANGULAR_MOMENTS=mode).extension["staging"] == 0
    with pytest.raises(ValueError, match="raw harmonics"):
        options(ANGULAR_MOMENTS=mode, EDGE_STAGE=6)


def test_block_stage_uses_full_width(options):
    assert options(EDGE_STAGE=7).channels == 128
    with pytest.raises(ValueError, match="require 128 channels"):
        options(EDGE_STAGE=7, RECEIVER_CHANNELS=32)


def test_pinning_default_changes_reuse_signature(options, monkeypatch):
    with policy.scope(policy.resolve("omat", eligible=True)):
        original = policy.fingerprint()
    monkeypatch.setenv("HPX_OMAT_REVERSE_STASH", "48")
    with policy.scope(policy.resolve("omat", eligible=True)):
        assert policy.fingerprint() != original
    with pytest.raises(ValueError, match="reverse stash"):
        options(degree=3)
