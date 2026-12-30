# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Check training-only CUDA scheduling decisions without compiling a model."""
from types import SimpleNamespace

import pytest

pytest.importorskip("triton")
import torch.utils.cpp_extension

from mace_ictc.models.periodic import joint_message, live_message, polynomial


def _spec(channels=128, **kwargs):
    plan = dict(path_specs=((0, 1, 0, 0, 1, 0, 1),), xdim=channels, odim=channels,
                c=channels, p=1, ooffset={0: 0}, counts={0: 1}, csr_accumulator_limit=24)
    projection = dict(static_rows=(((0, 1.),),), hdim=1, bdim=1)
    return dict(plan=plan, projection=projection, live_gate_degree_layout=True, **kwargs)


@pytest.fixture(autouse=True)
def capture_sources(monkeypatch):
    # Neither populate a real extension cache with stubs nor reuse a previously
    # loaded module in place of the source whose launch geometry is under test.
    for module in (joint_message, live_message, polynomial):
        monkeypatch.setattr(module, "_extension", module._extension.__wrapped__)
    monkeypatch.setattr(torch.utils.cpp_extension, "load_inline", lambda **kw: SimpleNamespace(**kw))


def test_full_paired_training_slabs_keep_primal_and_tangent_coverage():
    spec = _spec(accelerated_training=True)
    primal, first = live_message.prepare(spec, 1, 64)
    mixed = joint_message.prepare(spec)
    for source in (primal.cuda_sources, mixed.cuda_sources):
        assert source.index("if (work>=N*4) return;") < source.index("task=work%N*4+work/N;")
    assert "first<true,true,true><<<e,64," in first.cuda_sources
    assert "atomicAdd(DR+e,dr)" in first.cuda_sources
    assert "channel=blockIdx.y*32" in mixed.cuda_sources
    assert "if(task>=E) return;" in mixed.cuda_sources
    assert "mixed<true><<<dim3((e+1)/2,4),64," in mixed.cuda_sources
    assert "mixed<false><<<dim3((e+1)/2,4),64," in mixed.cuda_sources

    legacy_primal, legacy_first = live_message.prepare(_spec(accelerated_training=False), 1, 64)
    legacy_mixed = joint_message.prepare(_spec(accelerated_training=False))
    for fast, legacy in ((primal, legacy_primal), (first, legacy_first), (mixed, legacy_mixed)):
        assert fast.name != legacy.name
        assert "task=work%N" not in legacy.cuda_sources
    assert "first<true,true,true>" not in legacy_first.cuda_sources
    assert "mixed<<<(e*4+3)/4,128," in legacy_mixed.cuda_sources


@pytest.mark.parametrize("flags", [
    dict(warps=4), dict(receiver_compact=True), dict(native_launch=True), dict(directed=True)
])
def test_polynomial_unrelated_routes_keep_original_traversal(flags):
    arguments = dict(warps=1, tile=64, degree=5)
    arguments.update(flags)
    normal = polynomial.prepare(_spec(), **arguments)
    requested = polynomial.prepare(_spec(accelerated_training=True), **arguments)
    assert normal.name == requested.name and normal.cuda_sources == requested.cuda_sources


@pytest.mark.parametrize("flags", [dict(tiled=True), dict(cotangent_tile=True)])
def test_joint_tiled_variants_keep_original_launch(flags):
    normal = joint_message.prepare(_spec(), **flags)
    requested = joint_message.prepare(_spec(accelerated_training=True), **flags)
    assert normal.name == requested.name and normal.cuda_sources == requested.cuda_sources


def test_empty_geometry_tangent_matches_compiled_backend():
    spec = _spec(channels=64, accelerated_training=True)
    assert joint_message.prepare(spec)._ictc_empty_tx
    for flags in (dict(tiled=True), dict(cotangent_tile=True)):
        assert not joint_message.prepare(spec, **flags)._ictc_empty_tx
    assert not joint_message.prepare(_spec(channels=128, accelerated_training=True))._ictc_empty_tx
    assert not joint_message.prepare(_spec(channels=64, accelerated_training=False))._ictc_empty_tx
