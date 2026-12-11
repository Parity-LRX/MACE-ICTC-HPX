# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Conservative host-RAM admission for a temporary capacity incidence index.

This policy never changes CUDA budgets or model arithmetic. Unknown resource
limits keep the established streamed topology builder. An admitted index also
    receives a live RSS guard and remaining-payload byte reader, so cached page
    outputs and concurrent page allocations share a bounded extra RAM allowance.
"""
from __future__ import annotations

import os
from pathlib import Path


_MIB = 1 << 20
_MPI_SIZE_KEYS = ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MV2_COMM_WORLD_SIZE")


class HostTopologyIndexUnavailable(RuntimeError):
    """An explicitly requested CSR path did not obtain a usable temporary index."""


def _positive_integer(value):
    if isinstance(value, str) and value.isdecimal() and int(value) > 0:
        return int(value)
    return None


def _world_size(environment):
    # MPI communicator sizes take precedence over Slurm's allocation slots.
    # A job can launch fewer MPI ranks than the number of slots it reserved.
    declared = [(key, environment[key]) for key in _MPI_SIZE_KEYS if key in environment]
    if not declared:
        declared = [(key, environment[key]) for key in ("SLURM_NTASKS", "SLURM_NPROCS")
                    if key in environment]
    values = [_positive_integer(value) for _, value in declared]
    if not values or any(value is None for value in values):
        return None, "unknown_mpi_rank_count"
    if len(set(values)) != 1:
        return None, "conflicting_mpi_rank_counts"
    return values[0], ",".join(key for key, _ in declared)


def host_available_bytes():
    """Read Linux's current MemAvailable without touching project arrays."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            fields = line.split()
            if len(fields) == 3 and fields[0] == "MemAvailable:" and fields[2] == "kB":
                return int(fields[1]) * 1024
    except (OSError, ValueError):
        pass
    return None


def current_rss_bytes():
    """Current RSS, rather than the lifetime peak which cannot fall on close."""
    try:
        fields = Path("/proc/self/statm").read_text().split()
        return int(fields[1]) * int(os.sysconf("SC_PAGE_SIZE"))
    except (OSError, ValueError, IndexError):
        return None


def host_topology_index_budget(*, mode, cpu_topology, initial_core_pages,
                               required_bytes, environment=None,
                               available_reader=None, rss_reader=None):
    """Return ``(allowance_or_None, scratch_guard_or_None, receipt)``.

    The job limit is Slurm's per-node MiB grant. Each process may temporarily
    spend at most 1/12 of its equal rank share on CSR. At most half of currently
    available host RAM is shared across those ranks, and total RSS is capped at
    80% of each rank's job share. Unknown inputs never authorize allocation.
    Readers can be supplied by deterministic resource-policy tests.
    """
    if mode not in ("auto", "stream", "csr"):
        raise ValueError("HPX_CAPACITY_HOST_INDEX must be auto, stream or csr")
    if (type(cpu_topology) is not bool or type(initial_core_pages) is not int
            or initial_core_pages < 0 or type(required_bytes) is not int or required_bytes < 0):
        raise ValueError("Invalid host-topology budget dimensions")
    environment = os.environ if environment is None else environment
    available_reader = host_available_bytes if available_reader is None else available_reader
    rss_reader = current_rss_bytes if rss_reader is None else rss_reader
    receipt = dict(requested_mode=mode, selected_mode="stream", index_status="not_attempted",
                   initial_core_pages=initial_core_pages, estimated_additional_bytes=required_bytes,
                   memory_budget_bytes=None, rank_count=None, job_memory_bytes=None,
                   per_rank_job_bytes=None, rss_limit_bytes=None,
                   guard_checks=0, guard_refusals=0,
                   remaining_checks=0, remaining_refusals=0)

    def decline(reason):
        receipt["reason"] = reason
        return None, None, receipt

    if mode == "stream":
        return decline("forced_stream")
    if not cpu_topology:
        return decline("cpu_topology_required")
    if mode == "auto" and initial_core_pages <= 64:
        return decline("small_core_partition")
    ranks, rank_source = _world_size(environment)
    receipt.update(rank_count=ranks, rank_count_source=rank_source)
    if ranks is None:
        return decline(rank_source)
    node_mib = _positive_integer(environment.get("SLURM_MEM_PER_NODE"))
    if node_mib is None:
        return decline("unknown_job_memory_limit")
    job_bytes = node_mib * _MIB
    share = job_bytes // ranks
    rss_limit = share * 4 // 5
    available, rss = available_reader(), rss_reader()
    receipt.update(job_memory_bytes=job_bytes, per_rank_job_bytes=share,
                   rss_limit_bytes=rss_limit, host_available_bytes=available,
                   initial_rss_bytes=rss)
    if type(available) is not int or available < 0 or type(rss) is not int or rss < 0:
        return decline("unknown_host_memory_state")
    host_headroom = max(64 * _MIB, job_bytes // 20)
    allowance = min(share // 12, max(0, available - host_headroom) // (2 * ranks),
                    max(0, rss_limit - rss))
    receipt.update(memory_budget_bytes=allowance, host_headroom_bytes=host_headroom)
    if allowance <= 0 or required_bytes > allowance:
        return decline("insufficient_host_index_allowance")

    def scratch_guard():
        current, free = rss_reader(), available_reader()
        receipt["guard_checks"] += 1
        receipt.update(last_rss_bytes=current, last_host_available_bytes=free)
        valid = (type(current) is int and 0 <= current <= rss_limit
                 and type(free) is int and free >= host_headroom)
        if not valid:
            receipt["guard_refusals"] += 1
            receipt["guard_reason"] = "host_memory_pressure_or_unknown_state"
        return valid

    def remaining_bytes():
        # Called before a C++ page batch starts. Its shared allocator quota
        # charges simultaneous hash/vector growth and tensor payload before
        # allocation, rather than waiting for the post-batch RSS check.
        current, free = rss_reader(), available_reader()
        receipt["remaining_checks"] += 1
        receipt.update(last_rss_bytes=current, last_host_available_bytes=free)
        known = (type(current) is int and current >= 0
                 and type(free) is int and free >= 0)
        remaining = (min(max(0, rss_limit-current),
                         max(0, free-host_headroom)//(2*ranks)) if known else 0)
        receipt.update(last_remaining_bytes=remaining,
            remaining_reason=("host_payload_ram_available" if remaining else
                              "host_payload_ram_exhausted" if known else "unknown_host_memory_state"))
        if remaining == 0:
            receipt["remaining_refusals"] += 1
        return remaining

    # This optional attribute leaves the established Boolean guard API intact.
    # It is owned only by the temporary index and closes with that index.
    scratch_guard.remaining_bytes = remaining_bytes
    receipt.update(reason="host_index_budget_available", index_status="admitted")
    return allowance, scratch_guard, receipt
