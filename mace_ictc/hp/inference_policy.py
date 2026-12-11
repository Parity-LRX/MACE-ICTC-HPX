# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Per-plan inference choices shared by Python and native LAMMPS."""

import os


def execution_profile(value=None):
    value = os.environ.get("HPX_EXECUTION_PROFILE", "auto") if value is None else value
    if value not in ("auto", "speed", "capacity"):
        raise ValueError("execution_profile must be auto, speed or capacity")
    return value


def multilayer_schedule(backend, topology, value=None):
    """Return the selected schedule and the reason for an automatic fallback.

    Selection uses model metadata. It never benchmarks a model, changes its
    parameters, or changes process-wide environment variables.
    """
    if backend.kind != "ordinary" or backend.depth < 3:
        return "prefix", None
    value = os.environ.get("HPX_CAPACITY_MULTILAYER_SCHEDULE", "auto") if value is None else value
    if value not in ("auto", "prefix", "layer_checkpoint", "layer_rolling"):
        raise ValueError("capacity_multilayer_schedule must be auto, prefix, layer_checkpoint or layer_rolling")
    if value == "prefix":
        return value, None
    if topology != "cuda":
        if value == "auto":
            return "prefix", "layer rolling requires CUDA topology"
        raise ValueError("layer_checkpoint/layer_rolling require HPX_CAPACITY_TOPOLOGY=cuda")
    from .layer_checkpoint_capacity import _validate_layer_checkpoint_backend

    try:
        _validate_layer_checkpoint_backend(backend)
    except ValueError as error:
        if value != "auto":
            raise
        return "prefix", str(error)
    return ("layer_rolling" if value == "auto" else value), None


def checkpoint_storage(schedule, value=None):
    value = os.environ.get("HPX_CAPACITY_STATE_STORAGE", "auto") if value is None else value
    if value == "auto":
        return "device" if schedule in ("owner_pages", "layer_rolling") else "host"
    if value not in ("host", "device"):
        raise ValueError("capacity_state_storage must be auto, host or device")
    return value


def domain_page_options():
    """Validate graph-independent MPI page switches, also on empty ranks."""
    result = {}
    for key, name in (("topology_cache", "HPX_MPI_PAGE_CACHE"),
                      ("first_message_cache", "HPX_MPI_FIRST_MESSAGE_CACHE"),
                      ("first_node_cache", "HPX_MPI_OMAT_FIRST_NODE_CACHE")):
        value = os.environ.get(name, "auto")
        if value not in ("0", "1", "auto"):
            raise ValueError(f"{name} must be 0, 1 or auto")
        result[key] = value
    partition = os.environ.get("HPX_CAPACITY_PARTITION", "dyadic")
    if partition not in ("dyadic", "balanced"):
        raise ValueError("HPX_CAPACITY_PARTITION must be dyadic or balanced")
    result["partition"] = partition
    return result


def capacity_options(*, distributed, topology, schedule, storage):
    """Validate graph-independent settings before any rank can enter F/R.

    Return a per-plan snapshot of options used by lazy checkpoint controllers.
    Empty ranks perform this same validation without constructing a controller.
    """
    if distributed and topology != "cuda":
        raise ValueError("Distributed capacity requires HPX_CAPACITY_TOPOLOGY=cuda")
    if distributed:
        domain_page_options()
    if schedule not in ("layer_checkpoint", "layer_rolling"):
        return {}
    if schedule == "layer_checkpoint" and storage != "host":
        raise ValueError("layer_checkpoint requires host checkpoint storage")
    transfer = os.environ.get("HPX_CAPACITY_CHECKPOINT_TRANSFER", "pageable")
    if transfer not in ("pageable", "pinned"):
        raise ValueError("HPX_CAPACITY_CHECKPOINT_TRANSFER must be pageable or pinned")
    options = dict(checkpoint_transfer=transfer)
    if schedule == "layer_rolling":
        recompute = os.environ.get("HPX_CAPACITY_ROLLING_RECOMPUTE_MESSAGES", "0")
        if recompute not in ("0", "1"):
            raise ValueError("HPX_CAPACITY_ROLLING_RECOMPUTE_MESSAGES must be 0 or 1")
        if storage == "device" and recompute == "1":
            raise ValueError("Device rolling checkpoints require HPX_CAPACITY_ROLLING_RECOMPUTE_MESSAGES=0")
        options["recompute_messages"] = recompute == "1"
        if storage == "device":
            geometry = os.environ.get("HPX_CAPACITY_ROLLING_CACHE_GEOMETRY", "1")
            if geometry not in ("0", "1"):
                raise ValueError("HPX_CAPACITY_ROLLING_CACHE_GEOMETRY must be 0 or 1")
            options["cache_geometry"] = geometry == "1"
    return options
