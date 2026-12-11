# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Evaluation-local device metadata/geometry for rolling checkpoints.

No checkpoint or geometric arithmetic lives here. Each cached context owns the
independent graph created by the existing page activation. Native stage calls
read that graph and its geometric primals; only the separately gathered neural
message is overwritten by the SC VJP. Nothing survives an evaluate call.
"""

import os
import weakref

import torch


def _tensors(value, prefix, result):
    if torch.is_tensor(value):
        result[prefix] = value
    elif isinstance(value, dict):
        for key, item in value.items():
            _tensors(item, prefix+"/"+str(key), result)
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            _tensors(item, prefix+"/"+str(index), result)


def _storage_bytes(fields):
    """Unique active CUDA storage bytes, including the backing of any views."""
    unique = {}
    for tensor in fields.values():
        if tensor is None or tensor.device.type != "cuda":
            continue
        storage = tensor.untyped_storage()
        unique[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
    return sum(unique.values())


class _RollingDeviceState:
    def __init__(self, owner, *, cache_geometry=None):
        self.owner = weakref.proxy(owner)
        if cache_geometry is None:
            option = os.environ.get("HPX_CAPACITY_ROLLING_CACHE_GEOMETRY", "1")
            if option not in ("0", "1"):
                raise ValueError("HPX_CAPACITY_ROLLING_CACHE_GEOMETRY must be 0 or 1")
            cache_geometry = option == "1"
        if type(cache_geometry) is not bool:
            raise ValueError("cache_geometry must be a boolean")
        self.cache_geometry = cache_geometry
        self.contexts = {}
        self.owner_types = self.active_graph = None
        self.reset()

    def reset(self):
        if self.contexts or self.owner_types is not None or self.active_graph is not None:
            raise RuntimeError("Device rolling state escaped its evaluation lifetime")
        self.builds = self.hits = 0
        self.message_peak = self.projection_peak = self.saved_peak = 0
        self.geometry_peak = self.topology_peak = self.context_peak = 0
        self.owner_types_peak = self.retained_peak = 0
        self.retained_peak_phase = None

    def begin(self):
        self.owner_types = self.owner.owner_types.to(self.owner.device)
        self.owner_types_peak = self.owner_types.numel()*self.owner_types.element_size()

    def _cached_tensors(self):
        geometry, topology = {}, {}
        for key, entry in self.contexts.items():
            context = entry["context"]
            for name, value in vars(context).items():
                if name not in ("graph", "types", "rows"):
                    _tensors(value, str(key)+"/"+name, geometry)
            _tensors(vars(context.graph), str(key)+"/graph", topology)
            _tensors((context.types, context.rows, entry["ids"]), str(key)+"/metadata", topology)
            _tensors(entry["backend"], str(key)+"/backend", topology)
        return geometry, topology

    def context(self, page, positions, cell, build):
        owner, backend = self.owner, self.owner.backend
        entry = self.contexts.get(id(page)) if self.cache_geometry else None
        if entry is not None:
            if entry["page"] is not page:
                raise RuntimeError("Device geometry page identity changed inside an evaluation")
            owner.stage.page, owner.stage.ids = page, entry["ids"]
            backend.feature_exchange = owner.stage
            for name, value in entry["backend"].items():
                setattr(backend, name, value)
            backend.graph = entry["context"].graph
            backend._capacity_active_tile = page
            owner._direct_topology_active = False
            self.active_graph = backend.graph
            self.hits += 1
            return entry["context"]
        context = build(page, positions, cell)
        self.active_graph = context.graph
        self.builds += 1
        if self.cache_geometry:
            self.contexts[id(page)] = dict(page=page, context=context, ids=owner.stage.ids,
                backend={name: getattr(backend, name) for name in
                         ("owned_mask", "atom_offsets", "total_offset", "exchange")})
            geometry, topology = self._cached_tensors()
            self.geometry_peak = max(self.geometry_peak, _storage_bytes(geometry))
            self.topology_peak = max(self.topology_peak, _storage_bytes(topology))
            self.context_peak = max(self.context_peak, _storage_bytes({**geometry, **topology}))
        return context

    def account(self, phase, fields):
        messages = {"saved_m/"+str(i): value for i, value in enumerate(self.owner.messages)}
        projected = {"saved_p/"+str(i): value for i, value in enumerate(self.owner.projected)}
        self.message_peak = max(self.message_peak, _storage_bytes(messages))
        self.projection_peak = max(self.projection_peak, _storage_bytes(projected))
        self.saved_peak = max(self.saved_peak, _storage_bytes({**messages, **projected}))
        geometry, topology = self._cached_tensors()
        total = _storage_bytes({**fields, **messages, **projected, **geometry, **topology,
                                "owner_types": self.owner_types})
        if total > self.retained_peak:
            self.retained_peak, self.retained_peak_phase = total, phase

    def finish(self):
        owner, backend = self.owner, self.owner.backend
        if backend.feature_exchange is owner.stage:
            if backend.graph is not None:
                backend._release_domain_plan(force=True)
            backend.exchange = None
            backend._capacity_active_tile = None
            backend.plan._packed_species_rows_cache = None
            owner._direct_topology_active = False
        self.contexts.clear()
        self.owner_types = self.active_graph = None
        owner.stage.page = owner.stage.ids = None

    def diagnostics(self):
        return dict(device_geometry_cache_enabled=self.cache_geometry,
            device_geometry_cache_scope="one evaluate only; includes independent page geometry and graph snapshots",
            device_page_context_builds=self.builds, device_page_context_hits=self.hits,
            device_page_context_current_entries=len(self.contexts),
            device_owner_types_current_bytes=0 if self.owner_types is None else self.owner_types.numel()*8,
            device_owner_types_peak_bytes=self.owner_types_peak,
            gpu_saved_owner_message_checkpoint_peak_bytes=self.message_peak,
            gpu_saved_imported_projection_checkpoint_peak_bytes=self.projection_peak,
            gpu_saved_neural_checkpoint_peak_bytes=self.saved_peak,
            gpu_page_geometry_cache_peak_bytes=self.geometry_peak,
            gpu_page_topology_metadata_cache_peak_bytes=self.topology_peak,
            gpu_page_context_cache_peak_bytes=self.context_peak,
            gpu_device_schedule_retained_storage_peak_bytes=self.retained_peak,
            gpu_device_schedule_retained_peak_phase=self.retained_peak_phase,
            gpu_device_schedule_memory_scope="unique active CUDA backing storages at controller boundaries: rolling fields, saved neural checkpoints, cached page geometry/topology and owner types; excludes uncached page workspace, neural/force temporaries, outputs, transport/runtime caches and allocator reserve",
            gpu_device_schedule_peak_is_nvml=False,
            gpu_total_depth_independent=False)
