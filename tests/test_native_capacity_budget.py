"""Native page selection uses available bytes, never a model or timing probe."""
from types import SimpleNamespace

import pytest

from mace_ictc.hp import native_capacity_budget as budget


GIB = 1 << 30


def select(*, owners=300000, limit=400000, atoms=45158400, memory=None, **changes):
    options = dict(num_atoms=atoms, device="cuda:0", kind="mh1", depth=2,
                   execution_profile="capacity", native_host_topology=True,
                   distributed=False, host_bonds=True, memory_snapshot=memory)
    options.update(changes)
    return budget.native_capacity_bounds(owners, limit, **options)


def no_query(_):
    raise AssertionError("This path must not query CUDA memory")


@pytest.mark.parametrize("change", [
    dict(kind="ordinary"), dict(kind="other"), dict(depth=1), dict(depth=3),
    dict(execution_profile="speed"), dict(native_host_topology=False),
    dict(distributed=True), dict(host_bonds=False), dict(topology_backend="cpu"),
    dict(device="cpu"), dict(device=SimpleNamespace(type="cpu")),
])
def test_only_native_host_d2_foundation_capacity_is_eligible(monkeypatch, change):
    monkeypatch.setattr(budget, "cuda_memory_snapshot", no_query)
    assert select(**change) == (300000, 400000, None)


@pytest.mark.parametrize("owners,limit", [(8192, 400000), (300000, 900000), (8192, 32768)])
def test_either_explicit_bound_preserves_both_manual_values(monkeypatch, owners, limit):
    # The constructor marks this boolean for either CLI argument or either env
    # variable. Even one manual value must not alter the other resolved bound.
    monkeypatch.setattr(budget, "cuda_memory_snapshot", no_query)
    assert select(owners=owners, limit=limit, bounds_explicit=True) == (owners, limit, None)


@pytest.mark.parametrize("atoms", [0, 1, 299999, 300000])
def test_one_full_tile_path_is_untouched_even_under_memory_pressure(monkeypatch, atoms):
    monkeypatch.setattr(budget, "cuda_memory_snapshot", no_query)
    assert select(atoms=atoms) == (300000, 400000, None)


@pytest.mark.parametrize("total_gib", [24, 40, 80])
@pytest.mark.parametrize("kind,base", [("omat", (524288, 786432)), ("mh1", (300000, 400000))])
def test_roomy_devices_keep_already_scaled_nominal_bounds(total_gib, kind, base):
    # _default_tile_bounds has already applied the smaller-device scale. The
    # new policy must neither apply it twice nor upsize an 80-GiB device.
    owners, limit = [int(value * min(1., total_gib / 39.)) for value in base]
    stats = budget.CudaMemorySnapshot(total_gib * GIB, total_gib * GIB, 0, 0)
    actual, maximum, info = select(owners=owners, limit=limit, kind=kind, atoms=2000000, memory=stats)
    assert (actual, maximum) == (owners, limit)
    assert info["scale_factor"] == 1.
    assert info["reason"] == "default_bounds_fit"
    assert info["working_reference_bytes"] == min(total_gib * GIB, 39 * GIB) * 4 // 5


@pytest.mark.parametrize("total_gib", [24, 40, 80])
def test_pressure_reduces_core_and_halo_together_from_original_bounds(total_gib):
    atoms = 45158400
    reference = min(total_gib * GIB, 39 * GIB) * 4 // 5
    free = reference // 2 + 44 * atoms + (512 << 20)
    stats = budget.CudaMemorySnapshot(free, total_gib * GIB, 0, 0)
    owners, maximum, info = select(memory=stats)
    assert (owners, maximum) == (150000, 200000)
    assert info["scale_factor"] == .5
    assert info["future_output_bytes"] == 44 * atoms
    assert info["headroom_bytes"] == 512 << 20
    assert info["available_working_bytes"] == reference // 2
    assert info["reason"] == "available_bytes_pressure"


def test_cached_free_blocks_and_driver_free_blocks_have_identical_budget():
    # Allocator cache relocation changes neither live bytes nor reusable bytes.
    cached = budget.CudaMemorySnapshot(12 * GIB, 40 * GIB, 8 * GIB, 3 * GIB)
    released = budget.CudaMemorySnapshot(17 * GIB, 40 * GIB, 3 * GIB, 3 * GIB)
    first = select(memory=cached)
    second = select(memory=released)
    assert first[:2] == second[:2]
    assert first[2]["available_reusable_bytes"] == second[2]["available_reusable_bytes"] == 17 * GIB
    assert first[2]["scale_factor"] == second[2]["scale_factor"]
    assert first[2]["torch_reserved_unused_bytes"] == 5 * GIB
    assert second[2]["torch_reserved_unused_bytes"] == 0


def test_live_reserved_storage_is_not_counted_as_reusable_cache():
    live = budget.CudaMemorySnapshot(12 * GIB, 40 * GIB, 8 * GIB, 8 * GIB)
    unused = budget.CudaMemorySnapshot(12 * GIB, 40 * GIB, 8 * GIB, 3 * GIB)
    live_result = select(memory=live)
    unused_result = select(memory=unused)
    assert live_result[2]["available_reusable_bytes"] == 12 * GIB
    assert unused_result[0] > live_result[0]


def test_rebuilds_do_not_mutate_or_cumulatively_reduce_nominal_bounds():
    original = (300000, 400000)
    pressured = budget.CudaMemorySnapshot(12 * GIB, 40 * GIB, 3 * GIB, 3 * GIB)
    roomy = budget.CudaMemorySnapshot(38 * GIB, 40 * GIB, 0, 0)
    first = select(owners=original[0], limit=original[1], memory=pressured)
    again = select(owners=original[0], limit=original[1], memory=pressured)
    recovered = select(owners=original[0], limit=original[1], memory=roomy)
    assert first == again
    assert original == recovered[:2] == (300000, 400000)


def test_cache_counter_overlap_cannot_exceed_total_device_bytes():
    stats = budget.CudaMemorySnapshot(39 * GIB, 40 * GIB, 8 * GIB, 0)
    assert select(memory=stats)[2]["available_reusable_bytes"] == 40 * GIB


def test_inconsistent_allocator_samples_do_not_add_negative_cache():
    stats = budget.CudaMemorySnapshot(20 * GIB, 40 * GIB, 2 * GIB, 3 * GIB)
    info = select(memory=stats)[2]
    assert info["torch_reserved_unused_bytes"] == 0
    assert info["available_reusable_bytes"] == 20 * GIB


@pytest.mark.parametrize("remaining", [0, -1, 1])
def test_exhausted_estimate_is_distinct_from_a_cuda_allocation_failure(remaining):
    atoms = 45158400
    free = 44 * atoms + (512 << 20) + remaining
    stats = budget.CudaMemorySnapshot(free, 40 * GIB, 0, 0)
    with pytest.raises(budget.NativeCapacityBudgetExhausted) as error:
        select(memory=stats)
    assert error.value.diagnostics["available_working_bytes"] == remaining
    assert error.value.diagnostics["reason"] == "native_capacity_budget_exhausted"
    assert "cuda out of memory" not in str(error.value).lower()


def test_cuda_query_reads_selected_device_and_never_clears_cache(monkeypatch):
    import torch

    calls = []
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: calls.append(("reserved", str(device))) or 8 * GIB)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: calls.append(("allocated", str(device))) or 3 * GIB)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: calls.append(("driver", str(device))) or (12 * GIB, 40 * GIB))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: pytest.fail("The policy must not empty allocator caches"))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: pytest.fail("No SM-specific policy"))
    actual = budget.cuda_memory_snapshot("cuda")
    assert actual == budget.CudaMemorySnapshot(12 * GIB, 40 * GIB, 8 * GIB, 3 * GIB)
    assert calls == [("reserved", "cuda:2"), ("allocated", "cuda:2"), ("driver", "cuda:2")]


def test_native_rebuild_passes_effective_bounds_without_changing_nominal_defaults(monkeypatch):
    import torch

    from mace_ictc.hp.capacity import CapacityInference
    from mace_ictc.interfaces.lammps_periodic_hp import KokkosPeriodicHP

    class Prepared(Exception):
        pass

    captured = []

    def prepare(*args, **kwargs):
        captured.append(kwargs)
        raise Prepared

    monkeypatch.setattr(CapacityInference, "from_half_bonds", prepare)
    backend = KokkosPeriodicHP.__new__(KokkosPeriodicHP)
    backend.execution_profile, backend.capacity_topology = "capacity", "cuda"
    backend._domain_capacity = backend._layered_capacity = False
    backend._native_host_topology, backend._capacity_bounds_explicit = True, False
    backend._capacity_backend, backend._capacity_plan = object(), None
    backend.device, backend.kind, backend.depth = torch.device("cuda:0"), "mh1", 2
    backend.capacity_tile_atoms, backend.capacity_max_tile_atoms = 100, 200
    numbers = torch.ones(256, dtype=torch.int64)
    backend.graph = SimpleNamespace(_numbers=numbers)
    backend._capacity_pending = (torch.tensor([0]), torch.tensor([1]),
                                 torch.zeros(1, 3, dtype=torch.int32))
    reference = 39 * GIB * 4 // 5
    pressure = budget.CudaMemorySnapshot(reference // 2 + 44 * 256 + (512 << 20),
                                         40 * GIB, 0, 0)
    roomy = budget.CudaMemorySnapshot(39 * GIB, 40 * GIB, 0, 0)
    for memory in (pressure, roomy, pressure):
        monkeypatch.setattr(budget, "cuda_memory_snapshot", lambda _, m=memory: m)
        with pytest.raises(Prepared):
            backend.evaluate(torch.zeros(256, 3), torch.eye(3).unsqueeze(0),
                             numbers, False, False, False)
        assert (backend.capacity_tile_atoms, backend.capacity_max_tile_atoms) == (100, 200)
    assert captured == [dict(tile_atoms=50, max_tile_atoms=100),
                        dict(tile_atoms=100, max_tile_atoms=200),
                        dict(tile_atoms=50, max_tile_atoms=100)]
