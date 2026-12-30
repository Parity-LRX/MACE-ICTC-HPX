"""The native allocator handoff needs no model, CUDA allocation or tile loop."""

from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace

import pytest

from mace_ictc.hp import native_allocator_handoff as handoff
from mace_ictc.hp.native_capacity_budget import CudaMemorySnapshot


def budget_info(**changes):
    info = dict(policy="native_host_foundation_available_bytes", kind="mh1",
                depth=2, num_atoms=40000000, nominal_tile_atoms=300000,
                nominal_max_tile_atoms=400000, effective_tile_atoms=120000,
                effective_max_tile_atoms=160000, scale_factor=.4,
                reason="available_bytes_pressure")
    info.update(changes)
    return info


def release(info=None, **changes):
    options = dict(device="cuda:0", budget_diagnostics=budget_info() if info is None else info,
                   kind="mh1", depth=2, execution_profile="capacity",
                   native_host_topology=True, distributed=False)
    options.update(changes)
    return handoff.native_allocator_handoff(**options)


@pytest.fixture
def fake_cuda(monkeypatch):
    import torch

    events = []

    @contextmanager
    def device_context(device):
        events.append(("enter", str(device)))
        try:
            yield
        finally:
            events.append(("exit", str(device)))

    monkeypatch.setattr(torch.cuda, "device", device_context)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty_cache"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: pytest.fail("Caller owns synchronization"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: pytest.fail("No new stream/barrier"))
    monkeypatch.setattr(handoff, "cuda_memory_snapshot", lambda *_: pytest.fail("Debug is off"))
    return events


@pytest.mark.parametrize("change", [
    dict(kind="ordinary"), dict(kind="other"), dict(depth=1), dict(depth=3),
    dict(execution_profile="speed"), dict(native_host_topology=False),
    dict(distributed=True), dict(topology_backend="cpu"), dict(bounds_explicit=True),
    dict(device="cpu"), dict(device=SimpleNamespace(type="cpu")),
])
def test_other_execution_paths_make_no_cuda_calls(fake_cuda, change):
    assert release(**change) is None
    assert fake_cuda == []


@pytest.mark.parametrize("info", [
    {}, [], "pressure", None,
    budget_info(policy="other"), budget_info(kind="omat"), budget_info(depth=3),
    budget_info(reason="default_bounds_fit"),
    budget_info(reason="native_capacity_budget_exhausted"),
    budget_info(scale_factor=0), budget_info(scale_factor=-.5),
    budget_info(scale_factor=1), budget_info(scale_factor=1.1),
    budget_info(scale_factor=float("nan")), budget_info(scale_factor=float("inf")),
    budget_info(scale_factor=True), budget_info(scale_factor=".5"),
])
def test_only_current_valid_pressure_receipts_trigger(fake_cuda, info):
    # Pass None explicitly to represent the no-diagnostics/full-tile fast path.
    assert release(budget_diagnostics=info) is None
    assert fake_cuda == []


def test_pressure_handoff_once_per_complete_call_without_mutating_plan(fake_cuda):
    info = budget_info()
    original = deepcopy(info)
    first = release(info=info)
    second = release(info=info)
    assert first == second == dict(policy="native_host_foundation_allocator_handoff",
                                  performed=True, device="cuda:0", kind="mh1", depth=2,
                                  reason="available_bytes_pressure",
                                  scale_factor=.4)
    assert fake_cuda == [("enter", "cuda:0"), "empty_cache", ("exit", "cuda:0"),
                         ("enter", "cuda:0"), "empty_cache", ("exit", "cuda:0")]
    assert info == original


def test_omat_pressure_uses_the_same_handoff_without_a_model(fake_cuda):
    assert release(info=budget_info(kind="omat"), kind="omat")["performed"] is True
    assert fake_cuda.count("empty_cache") == 1


@pytest.mark.parametrize("reserve", [None, True, 0, -1, "32", 1.5])
def test_ordinary_missing_or_invalid_reserve_never_touches_cuda(fake_cuda, reserve):
    info = dict(policy="native_ordinary_d2", native_return_reserve_bytes=reserve)
    assert release(info=info, kind="ordinary") is None
    assert fake_cuda == []


@pytest.mark.parametrize("change", [
    dict(distributed=True), dict(depth=3), dict(bounds_explicit=True),
    dict(kind="mh1"), dict(native_host_topology=False), dict(execution_profile="speed"),
])
def test_ordinary_handoff_requires_current_eligible_plan(fake_cuda, change):
    info = dict(policy="native_ordinary_d2", native_return_reserve_bytes=512 << 20)
    assert release(info=info, **dict({"kind": "ordinary"}, **change)) is None
    assert fake_cuda == []


def test_ample_driver_space_skips_allocator_statistics(fake_cuda, monkeypatch):
    import torch

    info = dict(policy="native_ordinary_d2", native_return_reserve_bytes=512 << 20)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (512 << 20, 8 << 30))
    assert release(info=info, kind="ordinary") is None
    assert fake_cuda == []


def test_ordinary_checks_live_pressure_and_reclaimable_cache_each_call(fake_cuda, monkeypatch):
    import torch

    mib = 1 << 20
    info = dict(policy="native_ordinary_d2", native_return_reserve_bytes=512*mib)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (256*mib, 8192*mib))
    snapshots = iter(CudaMemorySnapshot(free*mib, 8192*mib, (unused+512)*mib, 512*mib)
                     for free, unused in [(512, 640), (256, 63), (256, 640), (864, 32)])
    monkeypatch.setattr(handoff, "cuda_memory_snapshot", lambda _: next(snapshots))
    assert release(info=info, kind="ordinary") is None
    assert release(info=info, kind="ordinary") is None
    assert fake_cuda == []
    result = release(info=info, kind="ordinary", debug=True)
    assert result["policy"] == "native_ordinary_allocator_handoff"
    assert result["driver_free_bytes_before"] == 256*mib
    assert result["driver_free_bytes_after"] == 864*mib
    assert result["torch_reserved_unused_bytes"] == 640*mib
    assert fake_cuda == [("enter", "cuda:0"), "empty_cache", ("exit", "cuda:0")]


def test_domain_handoff_preserves_separate_policy_and_receipt(fake_cuda):
    from mace_ictc.hp.domain_capacity_budget import domain_allocator_handoff

    memory = CudaMemorySnapshot(10, 1024, 512, 64)
    info = dict(policy="native_domain_available_bytes", native_return_reserve_bytes=128)
    assert release(info=info, kind="ordinary") is None
    result = domain_allocator_handoff("cuda:0", info, memory_snapshot=memory)
    assert result["policy"] == "native_domain_allocator_handoff"
    assert result["performed"] and result["torch_reserved_unused_bytes"] == 448
    assert fake_cuda.count("empty_cache") == 1


def test_unindexed_device_uses_current_device_and_restores_context(fake_cuda):
    assert release(device="cuda")["device"] == "cuda:3"
    assert fake_cuda == [("enter", "cuda:3"), "empty_cache", ("exit", "cuda:3")]


def test_debug_receipts_are_original_integer_snapshots_in_order(fake_cuda, monkeypatch):
    before = CudaMemorySnapshot(1000, 10000, 8000, 2000)
    after = CudaMemorySnapshot(7000, 10000, 2000, 2000)
    snapshots = iter((before, after))

    def snapshot(device):
        fake_cuda.append(("snapshot", str(device)))
        return next(snapshots)

    monkeypatch.setattr(handoff, "cuda_memory_snapshot", snapshot)
    receipt = release(debug=True)
    assert receipt["before"] == dict(driver_free_bytes=1000, total_bytes=10000,
                                    torch_reserved_bytes=8000, torch_allocated_bytes=2000)
    assert receipt["after"] == dict(driver_free_bytes=7000, total_bytes=10000,
                                   torch_reserved_bytes=2000, torch_allocated_bytes=2000)
    assert fake_cuda == [("enter", "cuda:0"), ("snapshot", "cuda:0"), "empty_cache",
                         ("snapshot", "cuda:0"), ("exit", "cuda:0")]


def test_failure_propagates_and_device_context_is_restored(fake_cuda, monkeypatch):
    import torch

    def failed_release():
        fake_cuda.append("empty_cache")
        raise RuntimeError("allocator failure")

    monkeypatch.setattr(torch.cuda, "empty_cache", failed_release)
    with pytest.raises(RuntimeError, match="allocator failure"):
        release()
    assert fake_cuda == [("enter", "cuda:0"), "empty_cache", ("exit", "cuda:0")]


def test_native_adapter_synchronizes_before_handoff_and_keeps_every_live_output(monkeypatch):
    import torch

    from mace_ictc.interfaces.lammps_periodic_hp import KokkosPeriodicHP

    events = []
    outputs = dict(energy=torch.tensor([4.], dtype=torch.float64),
                   atomic_energy=torch.tensor([1., 3.], dtype=torch.float64),
                   forces=torch.ones(2, 3, dtype=torch.float32),
                   stress=torch.zeros(1, 3, 3, dtype=torch.float64))

    class Plan:
        last_explicit = True

        def __call__(self, positions, cell, *, stress):
            assert stress is True
            events.append("evaluate")
            return outputs

    def handoff_after_sync(*args, **kwargs):
        assert events[-1] == "synchronize"
        assert outputs["energy"].dtype == outputs["atomic_energy"].dtype == torch.float64
        assert outputs["forces"].dtype == torch.float32
        events.append("handoff")
        return dict(performed=True)

    monkeypatch.delenv("MFF_DEBUG_BUNDLE", raising=False)
    monkeypatch.setattr(handoff, "native_allocator_handoff", handoff_after_sync)
    # Opaque CPU tensors and mocked CUDA boundaries isolate adapter ordering.
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: SimpleNamespace(
        synchronize=lambda: events.append("synchronize")))
    backend = KokkosPeriodicHP.__new__(KokkosPeriodicHP)
    backend.execution_profile, backend.capacity_topology = "capacity", "cuda"
    backend._domain_capacity = backend._layered_capacity = False
    backend._native_host_topology, backend._capacity_bounds_explicit = True, False
    backend.kind, backend.depth = "mh1", 2
    backend._capacity_plan, backend._native_capacity_budget = Plan(), budget_info()
    numbers = torch.ones(2, dtype=torch.int64)
    backend.graph = SimpleNamespace(_numbers=numbers)
    for _ in range(2):
        result = backend.evaluate(torch.zeros(2, 3), torch.eye(3).unsqueeze(0),
                                  numbers, True, True, True)
        assert result[0] == 4. and result[4] is True
        assert all(actual is outputs[name] for actual, name in
                   zip(result[1:4], ("atomic_energy", "forces", "stress")))
    assert events == ["evaluate", "synchronize", "handoff"] * 2
