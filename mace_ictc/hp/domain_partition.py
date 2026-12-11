# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Temporary, ordered CPU spatial partitioning for native MPI owner pages.

Only independent spatial splits may overlap. Ready cores, inflight parents
and completed leaves partition the original owner set. A parent stays alive
throughout a split and is retired only after both children have been attached.
Worker futures never carry core-array arguments. The default dyadic schedule
is unchanged; the balanced schedule carries a fixed leaf quota down the tree.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
import threading
import time
import traceback

import numpy as np

from .capacity import _split


_MAX_WORKERS = 8
_SPLIT_BYTES_PER_NODE = 64
_TREE_NODE_BYTES = 512
_WORKER_HEADROOM_BYTES = 8 << 20


class _Node:
    __slots__ = ("core", "children", "quota")

    def __init__(self, core, quota=0):
        self.core, self.children = core, None
        self.quota = quota


def _mode(requested):
    selected = os.environ.get("HPX_CAPACITY_PARTITION", "dyadic") if requested is None else requested
    if selected not in ("dyadic", "balanced"):
        raise ValueError("HPX_CAPACITY_PARTITION must be dyadic or balanced")
    return selected


def _balanced_cut(nodes, quota):
    left = quota//2
    return (nodes*left+quota-1)//quota, left, quota-left


def partition_leaf_sizes(nodes, limit, *, mode=None):
    """Plan ordered leaf cardinalities without allocating owner/position arrays.

    Balanced leaves have floor(N/P) or ceil(N/P) owners for P=ceil(N/limit).
    The Python integers also keep the count-only plan valid beyond int64.
    """
    if type(nodes) is not int or nodes < 0 or type(limit) is not int or limit < 1:
        raise ValueError("Invalid domain-partition plan dimensions")
    selected = _mode(mode)
    quota = (nodes+limit-1)//limit if selected == "balanced" else 0
    pending = [(nodes, quota)] if nodes else []
    result = []
    while pending:
        count, quota = pending.pop()
        if quota > 1 or not quota and count > limit:
            if quota:
                cut, left, right = _balanced_cut(count, quota)
            else:
                cut, left, right = count//2, 0, 0
            pending.extend(((count-cut, right), (cut, left)))
        else:
            result.append(count)
    return tuple(result)


def _spatial_split(core, xyz, quota):
    if not quota:
        return _split(core, xyz)
    cut, _, _ = _balanced_cut(len(core), quota)
    if cut == len(core)//2:
        return _split(core, xyz)
    axis = int(np.ptp(xyz[core], axis=0).argmax())
    order = np.argpartition(xyz[core, axis], cut)
    return core[order[:cut]], core[order[cut:]]


def _children(node, raw):
    left = node.quota//2
    return _Node(raw[0], left), _Node(raw[1], node.quota-left)


def _needs_split(node, limit):
    return node.quota > 1 if node.quota else len(node.core) > limit


def _workers(requested):
    if requested is None:
        # Resource admission and affinity still reduce this to the original
        # serial path when parallel scratch cannot be bounded.
        value = os.environ.get("HPX_CAPACITY_PARTITION_WORKERS", "8")
        if not value.isdecimal() or int(value) < 1:
            raise ValueError("HPX_CAPACITY_PARTITION_WORKERS must be a positive integer")
        requested = int(value)
    if type(requested) is not int or requested < 1:
        raise ValueError("Domain partition workers must be a positive integer")
    if requested == 1:
        return requested, 1
    try:
        affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = 1
    return requested, min(requested, _MAX_WORKERS, max(1, affinity))


def partition_workspace_bytes(nodes, limit, workers):
    """Conservative additional-byte admission, using unbounded Python ints.

    The 64 bytes per owner cover the three-coordinate gather, axis gather,
    argpartition indices/copy and both children while their inflight parent
    still exists. Active cores are disjoint, so these terms sum over at most N
    owners, rather than N per worker. Tree metadata and thread headroom are
    charged separately. This is an admission bound, not an allocator cache.
    """
    if (type(nodes) is not int or nodes < 0 or type(limit) is not int or limit < 1
            or type(workers) is not int or not 1 <= workers <= _MAX_WORKERS):
        raise ValueError("Invalid domain-partition workspace dimensions")
    leaves = 2*((nodes+limit-1)//limit) if nodes else 0
    tree_nodes = max(0, 2*leaves-1)
    return (nodes*_SPLIT_BYTES_PER_NODE + tree_nodes*_TREE_NODE_BYTES
            + workers*_WORKER_HEADROOM_BYTES)


def _serial(pending, xyz, limit, info):
    # Retain the original DFS loop, including each exact _split input and its
    # left/right order. The caller has dropped its own seed-array reference.
    cores = []
    while pending:
        core = pending.pop()
        if len(core) > limit:
            started = time.perf_counter()
            left, right = _split(core, xyz)
            info["split_call_seconds_sum"] += time.perf_counter()-started
            info["split_calls"] += 1
            pending.extend((right, left))
        else:
            cores.append(core)
    return cores


def _serial_balanced(pending, xyz, limit, info):
    work = [(core, (len(core)+limit-1)//limit) for core in pending]
    pending.clear()
    cores = []
    while work:
        core, quota = work.pop()
        if quota > 1:
            started = time.perf_counter()
            left, right = _spatial_split(core, xyz, quota)
            info["split_call_seconds_sum"] += time.perf_counter()-started
            info["split_calls"] += 1
            left_quota = quota//2
            work.extend(((right, quota-left_quota), (left, left_quota)))
        else:
            cores.append(core)
    return cores


def _collect(root, xyz, limit, info, *, finish):
    pending, cores = [root], []
    while pending:
        node = pending.pop()
        if node.children is None and _needs_split(node, limit):
            if not finish:
                raise RuntimeError("Domain partition workers left an unfinished core")
            started = time.perf_counter()
            children = _spatial_split(node.core, xyz, node.quota)
            info["split_call_seconds_sum"] += time.perf_counter()-started
            info["split_calls"] += 1
            node.children = _children(node, children)
            node.core = None
            children = None
        if node.children is None:
            cores.append(node.core)
        else:
            pending.extend(reversed(node.children))
    return cores


def partition_domain_cores(nodes, positions, limit, *, workers=None,
                           memory_budget_bytes=None, scratch_guard=None, mode=None):
    """Return ordered spatial cores plus temporary preparation diagnostics.

    Only DomainCapacity uses this helper. Unknown or insufficient host limits
    select the serial version of the requested schedule. A live guard can stop
    new parallel work; active splits join before remaining tree leaves finish
    serially. Neither outputs nor failed worker futures retain the tree.
    HPX_CAPACITY_PARTITION=balanced opts into ceil(N/limit) equally sized leaves;
    dyadic remains the default and the halo-size retry is owned by the caller.
    """
    if (not isinstance(nodes, np.ndarray) or nodes.ndim != 1
            or nodes.dtype != np.dtype(np.int64) or not nodes.flags.c_contiguous
            or not isinstance(positions, np.ndarray) or positions.ndim != 2
            or positions.shape[1] != 3 or positions.dtype != np.dtype(np.float64)
            or type(limit) is not int or limit < 1):
        raise ValueError("Domain partition requires int64 cores, FP64 xyz and a positive limit")
    if (memory_budget_bytes is not None
            and (type(memory_budget_bytes) is not int or memory_budget_bytes < 0)):
        raise ValueError("Domain partition memory budget must be a nonnegative integer")
    if scratch_guard is not None and not callable(scratch_guard):
        raise ValueError("Domain partition scratch guard must be callable")
    selected_mode = _mode(mode)
    requested, selected = _workers(workers)
    count = len(nodes)
    info = dict(requested_workers=requested, workers=1, split_calls=0,
                split_call_seconds_sum=0., peak_inflight=0, peak_active_nodes=0,
                workspace_bytes=0, memory_budget_bytes=None, fallback_reason=None,
                mode=selected_mode, target_leaf_count=(count+limit-1)//limit)
    # A read-only view does not change the caller's flags or copy xyz.
    xyz = positions.view()
    xyz.flags.writeable = False
    pending = [nodes] if count else []
    nodes = None

    def serial():
        function = _serial_balanced if selected_mode == "balanced" else _serial
        return function(pending, xyz, limit, info)

    if selected == 1 or count <= limit:
        return serial(), info
    required = partition_workspace_bytes(count, limit, selected)
    info["workspace_bytes"] = required
    if memory_budget_bytes is None:
        from .host_topology_budget import host_topology_index_budget

        allowance, guard, receipt = host_topology_index_budget(mode="csr", cpu_topology=True,
            initial_core_pages=0, required_bytes=required)
        info["memory_budget_bytes"] = allowance
        if allowance is None:
            info["fallback_reason"] = receipt["reason"]
            return serial(), info
        if scratch_guard is None:
            scratch_guard = guard
    else:
        info["memory_budget_bytes"] = memory_budget_bytes
        if required > memory_budget_bytes:
            info["fallback_reason"] = "insufficient_partition_allowance"
            return serial(), info
    if scratch_guard is not None and not scratch_guard():
        info["fallback_reason"] = "partition_scratch_guard"
        return serial(), info

    quota = (count+limit-1)//limit if selected_mode == "balanced" else 0
    root = _Node(pending.pop(), quota)
    ready = deque((root,))
    condition = threading.Condition()
    state = dict(active=0, active_nodes=0, stopped=False, pressure=False, error=None)
    futures = []
    info["workers"] = selected

    def worker():
        while True:
            node, active, size = None, False, 0
            children = raw = None
            try:
                with condition:
                    while not state["stopped"] and not ready and state["active"]:
                        condition.wait()
                    if state["stopped"] or not ready:
                        return
                    if scratch_guard is not None and not scratch_guard():
                        state["stopped"] = state["pressure"] = True
                        condition.notify_all()
                        return
                    node = ready.popleft()
                    size = len(node.core)
                    state["active"] += 1
                    state["active_nodes"] += size
                    active = True
                    info["peak_inflight"] = max(info["peak_inflight"], state["active"])
                    info["peak_active_nodes"] = max(info["peak_active_nodes"], state["active_nodes"])
                started = time.perf_counter()
                raw = _spatial_split(node.core, xyz, node.quota)
                elapsed = time.perf_counter()-started
                children = _children(node, raw)
                with condition:
                    # The inflight parent is retained until both children
                    # exist and have been transferred to their ordered slot.
                    node.children = children
                    node.core = None
                    # Do not let a preceding worker's raw result keep an
                    # ancestor array alive after a child becomes dispatchable.
                    raw = None
                    ready.extend(child for child in children if _needs_split(child, limit))
                    children = None
                    info["split_calls"] += 1
                    info["split_call_seconds_sum"] += elapsed
                    state["active"] -= 1
                    state["active_nodes"] -= size
                    active = False
                    condition.notify_all()
            except BaseException as error:
                with condition:
                    if state["error"] is None:
                        state["error"] = error
                    state["stopped"] = True
                    condition.notify_all()
                return
            finally:
                raw = children = None
                if active:
                    with condition:
                        state["active"] -= 1
                        state["active_nodes"] -= size
                        condition.notify_all()
                node = None

    try:
        with ThreadPoolExecutor(max_workers=selected, thread_name_prefix="hpx-domain-partition") as pool:
            try:
                futures = [pool.submit(worker) for _ in range(selected)]
                for future in futures:
                    future.result()
            except BaseException:
                with condition:
                    state["stopped"] = True
                    condition.notify_all()
                raise
        if state["error"] is not None:
            error = state["error"]
            traceback.clear_frames(error.__traceback__)
            raise error.with_traceback(None)
        if state["pressure"]:
            info["fallback_reason"] = "partition_scratch_guard"
        cores = _collect(root, xyz, limit, info, finish=state["pressure"])
        return cores, info
    finally:
        # All worker futures have joined before the shared xyz/parent slots
        # are retired, including partial failures and pressure downgrades.
        ready.clear()
        pending.clear()
        futures.clear()
        root = positions = xyz = None
