"""Optional leaf quotas bound page counts without changing owner coverage."""
import threading

import numpy as np
import pytest

from mace_ictc.hp import domain_partition as partition
from mace_ictc.hp.capacity import _partition_cores


@pytest.mark.parametrize("count,limit", [
    (0, 262144), (1, 262144), (262143, 262144), (262144, 262144),
    (262145, 262144), (524288, 262144), (524289, 262144),
    (1048577, 262144), (1061234, 262144), (10**50+1, 10**49),
    (17, 1), (17, 2),
])
def test_count_only_plan_has_exact_balanced_leaf_quota(count, limit):
    sizes = partition.partition_leaf_sizes(count, limit, mode="balanced")
    expected = (count+limit-1)//limit
    assert len(sizes) == expected and sum(sizes) == count
    if sizes:
        assert min(sizes) > 0 and max(sizes) <= limit
        assert max(sizes)-min(sizes) <= 1


def test_million_owner_plan_removes_dyadic_leaf_inflation_without_arrays():
    balanced = partition.partition_leaf_sizes(1061234, 262144, mode="balanced")
    dyadic = partition.partition_leaf_sizes(1061234, 262144, mode="dyadic")
    assert len(balanced) == 5 and len(dyadic) == 8
    assert sorted(balanced) == [212246, 212247, 212247, 212247, 212247]
    assert sum(dyadic) == 1061234 and max(dyadic) == 132655


def _inputs(count=4099):
    rng = np.random.default_rng(812)
    nodes = rng.permutation(np.arange(1, 2*count+1, 2, dtype=np.int64))
    # A unique, dominant x axis makes left/right leaf order observable even
    # though each argpartition's internal row ordering is intentionally free.
    x = np.arange(2*count+1, dtype=np.float64)
    positions = np.column_stack((x, np.sin(x), np.cos(x)))
    return nodes, positions


def _parallel(monkeypatch, nodes, positions, limit, **options):
    monkeypatch.setattr(partition.os, "sched_getaffinity", lambda pid: set(range(8)), raising=False)
    options.setdefault("workers", 4)
    options.setdefault("memory_budget_bytes", partition.partition_workspace_bytes(len(nodes), limit, 4))
    return partition.partition_domain_cores(nodes, positions, limit, **options)


@pytest.mark.parametrize("workers", [1, 2, 4, 8])
def test_balanced_parallel_matches_serial_order_and_preserves_all_owners(monkeypatch, workers):
    nodes, positions = _inputs()
    original_nodes, original_positions = nodes.copy(), positions.copy()
    serial, _ = partition.partition_domain_cores(nodes, positions, 1024, workers=1, mode="balanced")
    cores, info = _parallel(monkeypatch, nodes, positions, 1024, workers=workers, mode="balanced",
        memory_budget_bytes=partition.partition_workspace_bytes(len(nodes), 1024, workers))
    assert tuple(map(len, cores)) == partition.partition_leaf_sizes(len(nodes), 1024, mode="balanced")
    assert len(cores) == 5 and info["split_calls"] == 4
    assert info["mode"] == "balanced" and info["target_leaf_count"] == 5
    for actual, reference in zip(cores, serial, strict=True):
        assert actual.ndim == 1 and actual.dtype == np.int64 and actual.flags.c_contiguous
        np.testing.assert_array_equal(actual, reference)
    combined = np.concatenate(cores)
    np.testing.assert_array_equal(np.sort(combined), np.sort(nodes))
    assert np.unique(combined).size == nodes.size
    for left, right in zip(cores, cores[1:]):
        assert positions[left, 0].max() < positions[right, 0].min()
    np.testing.assert_array_equal(nodes, original_nodes)
    np.testing.assert_array_equal(positions, original_positions)
    assert nodes.flags.writeable and positions.flags.writeable
    assert info["peak_active_nodes"] <= len(nodes)


def test_default_dyadic_keeps_the_original_partition_and_balanced_is_explicit(monkeypatch):
    nodes, positions = _inputs()
    monkeypatch.delenv("HPX_CAPACITY_PARTITION", raising=False)
    reference = _partition_cores(nodes, positions, 1024)
    default, info = _parallel(monkeypatch, nodes, positions, 1024)
    # One quarter already fits exactly; the other three split once more.
    assert info["mode"] == "dyadic" and len(default) == len(reference) == 7
    for actual, expected in zip(default, reference, strict=True):
        np.testing.assert_array_equal(actual, expected)
    monkeypatch.setenv("HPX_CAPACITY_PARTITION", "balanced")
    balanced, info = _parallel(monkeypatch, nodes, positions, 1024)
    assert len(balanced) == 5 and info["mode"] == "balanced"
    overridden, info = _parallel(monkeypatch, nodes, positions, 1024, mode="dyadic")
    assert info["mode"] == "dyadic"
    for actual, expected in zip(overridden, reference, strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("refusal", ["budget", "guard", "unknown"])
def test_refused_scratch_finishes_balanced_serial_without_starting_threads(monkeypatch, refusal):
    nodes, positions = _inputs()
    expected, _ = partition.partition_domain_cores(nodes, positions, 1024, workers=1, mode="balanced")

    def no_pool(*args, **kwargs):
        raise AssertionError("Refused parallel scratch must keep the serial fallback")

    monkeypatch.setattr(partition, "ThreadPoolExecutor", no_pool)
    options = dict(mode="balanced")
    if refusal == "budget":
        options["memory_budget_bytes"] = 0
        reason = "insufficient_partition_allowance"
    elif refusal == "guard":
        options["scratch_guard"] = lambda: False
        reason = "partition_scratch_guard"
    else:
        from mace_ictc.hp import host_topology_budget

        monkeypatch.setattr(host_topology_budget, "host_topology_index_budget",
                            lambda **kwargs: (None, None, {"reason": "unknown_test_limit"}))
        options["memory_budget_bytes"] = None
        reason = "unknown_test_limit"
    actual, info = _parallel(monkeypatch, nodes, positions, 1024, **options)
    assert info["workers"] == 1 and info["fallback_reason"] == reason
    for left, right in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(left, right)


def test_live_pressure_joins_workers_and_finishes_existing_leaf_quotas(monkeypatch):
    nodes, positions = _inputs()
    expected, _ = partition.partition_domain_cores(nodes, positions, 1024, workers=1, mode="balanced")
    checks = 0
    lock = threading.Lock()

    def guard():
        nonlocal checks
        with lock:
            checks += 1
            # Admit the pool and its first split, then stop new dispatch.
            return checks <= 2

    actual, info = _parallel(monkeypatch, nodes, positions, 1024, mode="balanced", scratch_guard=guard)
    assert checks >= 3 and info["workers"] == 4
    assert info["fallback_reason"] == "partition_scratch_guard"
    assert info["peak_inflight"] == 1 and info["split_calls"] == 4
    for left, right in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("count,limit", [(0, 4), (1, 4), (4, 4)])
def test_empty_and_one_leaf_inputs_keep_the_direct_serial_path(monkeypatch, count, limit):
    nodes, positions = _inputs(count)

    def no_pool(*args, **kwargs):
        raise AssertionError("A one-leaf partition must not start worker threads")

    monkeypatch.setattr(partition, "ThreadPoolExecutor", no_pool)
    cores, info = _parallel(monkeypatch, nodes, positions, limit, mode="balanced")
    assert len(cores) == int(count > 0) and info["workers"] == 1 and info["split_calls"] == 0
    if count:
        assert cores[0] is nodes


@pytest.mark.parametrize("mode", ["", "median", 0, False])
def test_unknown_modes_fail_before_partitioning(mode):
    nodes, positions = _inputs(9)
    with pytest.raises(ValueError, match="dyadic or balanced"):
        partition.partition_domain_cores(nodes, positions, 4, workers=1, mode=mode)
    with pytest.raises(ValueError, match="dyadic or balanced"):
        partition.partition_leaf_sizes(9, 4, mode=mode)
