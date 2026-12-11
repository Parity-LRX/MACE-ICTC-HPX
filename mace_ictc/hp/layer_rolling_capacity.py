# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Layer checkpointing with a GPU rolling window.

Current owner h/g and the imported p remain on GPU. Device storage keeps
early m/p on GPU and reuses page geometry within one evaluation. Its retained
payload grows with depth. Explicit host storage moves the early checkpoints
to CPU. Negotiated host boundaries also keep rolling owner states on CPU;
only the current page or original projection/skip chunk is uploaded. An
explicit, separately budgeted owner tier may instead keep current/next h/g
on GPU while projections, cotangents and native boundary carriers stay CPU.
An alternative GPU rank window retains the current projections/cotangents
too, while the same native carrier and all earlier checkpoints remain CPU.
"""

import os

import torch

from .layer_checkpoint_capacity import LayerCheckpointCapacity


class RollingLayerCheckpointCapacity(LayerCheckpointCapacity):
    """Reduce neural checkpoint traffic at the cost of live GPU rank fields.

    Tile bounds retain their caller-provided meaning. No automatic tile or
    size threshold changes, no math fusion and no new transport are applied.
    """

    _device_checkpoints_supported = True

    def __init__(self, *args, recompute_messages=None, cache_geometry=None,
                 host_owner_device=False, host_rank_device=False, **kwargs):
        from .inference_policy import checkpoint_storage

        storage = checkpoint_storage("layer_rolling", kwargs.get("state_storage"))
        kwargs["state_storage"] = storage
        for name, value in (("host_owner_device", host_owner_device), ("host_rank_device", host_rank_device)):
            if type(value) is not bool:
                raise ValueError(name+" must be a boolean")
        if host_owner_device and host_rank_device:
            raise ValueError("host_owner_device and host_rank_device are mutually exclusive")
        if (host_owner_device or host_rank_device) and (
                storage != "host" or not kwargs.get("distributed", True)
                or kwargs.get("boundary_nodes") is None):
            tier = "host_owner_device" if host_owner_device else "host_rank_device"
            raise ValueError(tier+" requires negotiated distributed host boundaries")
        self.host_owner_device = host_owner_device
        self.host_rank_device = host_rank_device
        if recompute_messages is None:
            recompute = os.environ.get("HPX_CAPACITY_ROLLING_RECOMPUTE_MESSAGES", "0")
            if recompute not in ("0", "1"):
                raise ValueError("HPX_CAPACITY_ROLLING_RECOMPUTE_MESSAGES must be 0 or 1")
            recompute_messages = recompute == "1"
        if type(recompute_messages) is not bool:
            raise ValueError("recompute_messages must be a boolean")
        self.recompute_messages = recompute_messages
        if storage == "device" and self.recompute_messages:
            raise ValueError("Device rolling checkpoints require HPX_CAPACITY_ROLLING_RECOMPUTE_MESSAGES=0")
        super().__init__(*args, **kwargs)
        native = self.backend.native
        if native.circuits[-1].input_size != native.product_maps[-2].output_size:
            raise ValueError("layer_rolling requires equal last-message and previous-state widths")
        self.device_state = None
        if self.state_storage == "device":
            from .rolling_device import _RollingDeviceState

            self.device_state = _RollingDeviceState(self, cache_geometry=cache_geometry)
        self._reset_rolling_memory()

    def _reset_rolling_memory(self):
        self.rolling_gpu_logical_peak_bytes = 0
        self.rolling_gpu_logical_peak_fields = []
        self.rolling_gpu_logical_peak_phase = None
        self.rolling_gpu_max_field_count = 0
        self.reverse_message_recomputations = 0
        if self.device_state is not None:
            self.device_state.reset()

    def _account_gpu(self, phase, **fields):
        # Count logical live rank/owner fields, not storage capacity or the
        # allocator's reserved/NVML footprint. Identity F/R may alias its input.
        unique = {}
        for name, tensor in fields.items():
            if tensor is None or not tensor.numel():
                continue
            key = (str(tensor.device), tensor.untyped_storage().data_ptr())
            payload = tensor.numel()*tensor.element_size()
            if key in unique:
                unique[key]["roles"].append(name)
                unique[key]["bytes"] = max(unique[key]["bytes"], payload)
            else:
                unique[key] = dict(roles=[name], shape=list(tensor.shape), bytes=payload)
        records = list(unique.values())
        live_bytes = sum(row["bytes"] for row in records)
        self.rolling_gpu_max_field_count = max(self.rolling_gpu_max_field_count, len(records))
        if live_bytes > self.rolling_gpu_logical_peak_bytes:
            self.rolling_gpu_logical_peak_bytes = live_bytes
            self.rolling_gpu_logical_peak_fields = records
            self.rolling_gpu_logical_peak_phase = phase
        if self.device_state is not None:
            self.device_state.account(phase, fields)

    def diagnostics(self):
        info = super().diagnostics()
        direct = self.direct or self._last_fallback is not None
        native = self.backend.native
        device = self.device_state is not None
        device_carrier = (self.boundary_exchange is not None and self.boundary_exchange.device_carrier)
        message_bytes = (0 if direct or self.recompute_messages else
                         4*self.owned*sum(c.input_size for c in native.circuits[:-1]))
        projection_bytes = 0 if direct else 4*self.graph.num_atoms*sum(self.widths[:-1])
        info.update(multilayer_schedule="layer_rolling",
            schedule="direct" if self.direct else "exact_fallback" if direct else "layer_rolling_owner_pages",
            interlayer_state_storage="device_checkpoints_with_device_rolling" if device else "host_checkpoints_with_device_rolling",
            owner_message_checkpoint_bytes=0 if device else message_bytes,
            imported_projection_checkpoint_bytes=0 if device else projection_bytes,
            gpu_owner_message_checkpoint_planned_bytes=message_bytes if device else 0,
            gpu_imported_projection_checkpoint_planned_bytes=projection_bytes if device else 0,
            final_owner_gradient_bytes=0,
            final_owner_gradient_storage="device",
            rolling_final_owner_gradient_gpu_bytes=0 if direct else 4*self.owned*native.channels,
            cpu_checkpoint_policy=("none in direct/fallback call" if direct else
                "none; early m and imported p remain on device" if device else
                "D-2 imported p only; no message/h/g CPU checkpoint" if self.recompute_messages else
                "D-1 owner messages and D-2 imported p; no h/g CPU checkpoint"),
            rolling_recompute_messages_requested=self.recompute_messages,
            rolling_recompute_messages_active=self.recompute_messages and not direct,
            rolling_recompute_messages_actual=self.reverse_message_recomputations > 0,
            message_checkpoint_policy=("direct/fallback" if direct else
                "store_early_messages_device" if device else
                "recompute_current_layer_message" if self.recompute_messages else "store_early_messages_host"),
            reverse_message_recomputation_page_calls=self.reverse_message_recomputations,
            expected_reverse_message_recomputation_page_calls=(self.depth-1)*len(self.pages)
                if self.recompute_messages and not direct else 0,
            transient_owner_states="current/next GPU only; final message overwrites consumed previous h",
            gpu_rolling_logical_peak_bytes=self.rolling_gpu_logical_peak_bytes,
            gpu_rolling_logical_peak_phase=self.rolling_gpu_logical_peak_phase,
            gpu_rolling_logical_peak_fields=self.rolling_gpu_logical_peak_fields,
            gpu_rolling_max_logical_field_count=self.rolling_gpu_max_field_count,
            gpu_rolling_peak_scope="current live rolling rank/owner fields at controller boundaries; logical returned F/R fields included; excludes saved checkpoints, cached geometry/topology, page workspace, outputs, native packet/cache allocations and allocator reserve",
            gpu_rolling_peak_is_nvml=False,
            reverse_cotangent_storage="device; sequential page index_add with unique page nodes",
            skip_policy="page skip disabled; original chunk skip VJP replayed after R",
            projection_policy="page projection disabled; original chunk U retained before F",
            tile_bounds_modified=False)
        info.update(host_owner_device_requested=self.host_owner_device,
            host_owner_device_active=self.host_owner_device and not direct,
            host_rank_device_requested=self.host_rank_device,
            host_rank_device_active=self.host_rank_device and not direct,
            owner_state_tier=("direct_or_fallback" if direct else
                "host" if self.boundary_exchange is not None
                    and not (self.host_owner_device or self.host_rank_device) else "device"),
            rolling_projection_tier=("direct_or_fallback" if direct else
                "host" if self.boundary_exchange is not None and not self.host_rank_device else "device"),
            rolling_cotangent_tier=("direct_or_fallback" if direct else
                "host" if self.boundary_exchange is not None and not self.host_rank_device else "device"))
        info.update(device_boundary_carrier=device_carrier,
            exchange_carrier=("cuda_full_rank_fp32" if device_carrier else
                "cpu_boundary_fp32" if self.boundary_exchange is not None else "full_rank"))
        if device:
            info.update(self.device_state.diagnostics())
        if self.boundary_exchange is not None and not direct:
            if self.host_rank_device:
                states = [mapping.output_size for mapping in native.product_maps]
                owner_peak_width = max([states[0], native.circuits[-1].input_size+states[-1]]
                    + [previous+current for previous, current in zip(states, states[1:])])
                info.update(interlayer_state_storage="host_checkpoints_with_device_rank_rolling",
                    gpu_rank_rolling_planned_peak_bytes=(4*self.owned*owner_peak_width
                        + 8*self.graph.num_atoms*max(self.widths)),
                    gpu_rank_rolling_planned_peak_scope="logical owner window plus at most two current full-rank FP32 fields; excludes boundary-adapter GPU scratch, page/chunk workspace, outputs, geometry/topology and allocator reserve",
                    cpu_boundary_carrier=("not used; complete CUDA fields enter the native callback"
                        if device_carrier else "only negotiated rows; current full-rank p/cotangent stay on GPU"),
                    reverse_cotangent_storage="device; original sequential page index_add order",
                    projection_policy=("original chunk U retained on GPU before full-field CUDA exchange"
                        if device_carrier else "original chunk U retained on GPU before CPU-boundary exchange"),
                    transient_owner_states="current/next GPU owner fields; current p/cotangent on GPU; early m/p checkpoints on CPU",
                    gpu_rolling_peak_scope="current live rolling rank/owner fields at controller boundaries; logical returned F/R fields included; excludes saved CPU checkpoints, boundary-adapter GPU scratch, geometry/topology, page/chunk workspace, outputs, native packet/cache allocations and allocator reserve")
                return info
            info.update(
                reverse_cotangent_storage="host; original sequential page index_add order",
                projection_policy=("original chunk U reads GPU owner states; projections downloaded by chunk"
                    if self.host_owner_device else "original chunk U applied to uploaded owner-state chunks"))
            if self.host_owner_device:
                states = [mapping.output_size for mapping in native.product_maps]
                owner_peak_width = max([states[0], native.circuits[-1].input_size+states[-1]]
                    + [previous+current for previous, current in zip(states, states[1:])])
                info.update(interlayer_state_storage="host_checkpoints_with_device_owner_rolling",
                    final_owner_gradient_bytes=0,
                    final_owner_gradient_storage="device",
                    rolling_final_owner_gradient_gpu_bytes=4*self.owned*native.channels,
                    gpu_owner_rolling_planned_peak_bytes=4*self.owned*owner_peak_width,
                    gpu_owner_rolling_planned_peak_scope="current/next h or g and aliased last message only; excludes page/chunk workspaces and outputs",
                    cpu_checkpoint_policy=("D-2 imported p only; owner h/g remain on device and messages recomputed"
                        if self.recompute_messages else "D-1 owner messages and D-2 imported p; owner h/g remain on device"),
                    transient_owner_states="current/next GPU owner fields only; final message reuses consumed previous h; no full-rank GPU projection or cotangent")
            else:
                info.update(interlayer_state_storage="host_checkpoints_with_host_rolling",
                    final_owner_gradient_bytes=4*self.owned*native.channels,
                    final_owner_gradient_storage="host",
                    rolling_final_owner_gradient_gpu_bytes=0,
                    cpu_checkpoint_policy=("D-2 imported p and rolling h/g on host; messages recomputed"
                        if self.recompute_messages else "D-1 owner messages, D-2 imported p and rolling h/g on host"),
                    transient_owner_states="current/next CPU only; bounded GPU page and projection/skip chunks")
        return info

    @torch.no_grad()
    def evaluate(self, positions, cell, numbers, total_energy, atomic_energy, stress):
        self._reset_rolling_memory()
        return super().evaluate(positions, cell, numbers, total_energy, atomic_energy, stress)

    def _context(self, page, positions, cell):
        if self.device_state is None:
            return super()._context(page, positions, cell)
        return self.device_state.context(page, positions, cell, super()._context)

    def _run_layers(self, positions, cell, atomic, force, stress_sum, stress):
        if self.boundary_exchange is not None:
            if self.host_rank_device:
                # Host checkpoints retain the original GPU current window.
                # LayerBoundaryExchange gathers/scatters only CPU halo rows.
                return self._run_rolling_layers(positions, cell, atomic, force, stress_sum, stress)
            if self.host_owner_device:
                return self._run_host_boundary_gpu_owner_layers(positions, cell, atomic, force, stress_sum, stress)
            return self._run_host_boundary_layers(positions, cell, atomic, force, stress_sum, stress)
        if self.device_state is None:
            return self._run_rolling_layers(positions, cell, atomic, force, stress_sum, stress)
        try:
            self.device_state.begin()
            return self._run_rolling_layers(positions, cell, atomic, force, stress_sum, stress)
        finally:
            self.device_state.finish()

    def _run_host_boundary_layers(self, positions, cell, atomic, force, stress_sum, stress):
        """Keep the rolling arithmetic, staging only page/chunk owner states.

        The same page order, chunked U, skip VJP and readout seeds are used as
        the device rolling window. Complete projections and cotangents remain
        CPU FP32; the transport extracts only negotiated native halo rows.
        """
        native, nodes = self.backend.native, self.graph.num_atoms
        current_state = current_projection = gradient = last_message = None
        self.messages, self.projected = [], []
        for index in range(self.depth):
            last = index+1 == self.depth
            if last:
                message_field = next_state = None
                last_message = current_state
                if (last_message.numel() and last_message.untyped_storage().data_ptr()
                        == current_projection.untyped_storage().data_ptr()):
                    raise RuntimeError("Rolling last message cannot overwrite an aliased imported projection")
                gradient = torch.empty(self.owned, native.product_maps[index].output_size,
                                       dtype=torch.float32)
            else:
                message_field = (None if self.recompute_messages else
                    torch.empty(self.owned, native.circuits[index].input_size, dtype=torch.float32))
                next_state = torch.empty(self.owned, native.product_maps[index].output_size,
                                         dtype=torch.float32)
            self.messages.append(message_field)
            self._account_host(current_state, current_projection, next_state, last_message, gradient)
            for page in self.pages:
                context = self._context(page, positions, cell)
                core, owner_ids = page.nodes[:page.core], self.stage.ids[:page.core]
                prior = (None if current_state is None else
                         self.checkpoint_transfer.upload(current_state.index_select(0, core)))
                imported = (None if current_projection is None else
                            self.checkpoint_transfer.upload(current_projection.index_select(0, page.nodes)))
                page_atomic = atomic.index_select(0, owner_ids)
                message, state, projected, final_gradient = native.capacity_layer_forward(
                    context, index, page_atomic, previous=prior, imported=imported, return_projection=False)
                atomic.index_copy_(0, owner_ids, page_atomic)
                if last:
                    # The independent page gather consumed old h before this
                    # core's rows become the saved final message.
                    last_message.index_copy_(0, core, self.checkpoint_transfer.download(message))
                    gradient.index_copy_(0, core, self.checkpoint_transfer.download(final_gradient))
                else:
                    if message_field is not None:
                        message_field.index_copy_(0, core, self.checkpoint_transfer.download(message))
                    next_state.index_copy_(0, core, self.checkpoint_transfer.download(state))
                del context, core, owner_ids, prior, imported, page_atomic, message, state, projected, final_gradient
            if last:
                current_state = None
                break
            current_state = current_projection = None
            field = torch.zeros(nodes, self.widths[index], dtype=torch.float32)
            self._account_host(next_state, field)
            for begin in range(0, self.owned, self.tile_atoms):
                section = slice(begin, min(begin+self.tile_atoms, self.owned))
                types = self.owner_types[section].to(self.device)
                state = self.checkpoint_transfer.upload(next_state[section])
                projected = native.linear_ups[index].apply(state, types)
                field[section].copy_(self.checkpoint_transfer.download(projected))
                del types, state, projected
            current_projection = self.transport(field, False)
            # The adapter returns this controller-owned CPU field, never a
            # borrowed callback buffer. Earlier projections survive until R.
            self.projected.append(None if index+2 == self.depth else current_projection)
            current_state, next_state = next_state, None
            self._account_host(current_state, current_projection)
            del field, message_field

        for index in range(self.depth-1, -1, -1):
            if index and current_projection is None:
                current_projection = self.projected[index-1]
                self.projected[index-1] = None
            cotangent = (torch.zeros(nodes, self.widths[index-1], dtype=torch.float32)
                         if index else None)
            self._account_host(gradient, current_projection, last_message, cotangent)
            for page in self.pages:
                context = self._context(page, positions, cell)
                core = page.nodes[:page.core]
                local_gradient = self.checkpoint_transfer.upload(gradient.index_select(0, core))
                imported = (None if current_projection is None else
                            self.checkpoint_transfer.upload(current_projection.index_select(0, page.nodes)))
                if index+1 == self.depth:
                    message = self.checkpoint_transfer.upload(last_message.index_select(0, core))
                elif self.recompute_messages:
                    message = native.capacity_message_forward(context, index, imported=imported)
                    self.reverse_message_recomputations += 1
                else:
                    message = self.checkpoint_transfer.upload(self.messages[index].index_select(0, core))
                result = native.capacity_layer_vjp(context, index, message, local_gradient,
                                                   imported=imported, stress=stress, need_skip=False)
                self._add_geometry(result, force, stress_sum, stress)
                if index:
                    # Unique page node IDs preserve the existing one addition
                    # per row/column and the original inter-page order.
                    cotangent.index_add_(0, page.nodes,
                        self.checkpoint_transfer.download(result["projection_gradient"]))
                del context, core, message, local_gradient, imported, result
            self.messages[index] = None
            current_projection = last_message = None
            if not index:
                gradient = None
                break
            returned = self.transport(cotangent, True)
            del cotangent
            next_gradient = torch.empty(self.owned, native.product_maps[index-1].output_size,
                                        dtype=torch.float32)
            self._account_host(gradient, returned, next_gradient)
            for begin in range(0, self.owned, self.tile_atoms):
                section = slice(begin, min(begin+self.tile_atoms, self.owned))
                types = self.owner_types[section].to(self.device)
                local_gradient = self.checkpoint_transfer.upload(gradient[section])
                local_returned = self.checkpoint_transfer.upload(returned[section])
                skip = native.capacity_skip_vjp(index-1, local_gradient, types)
                prior = native.capacity_previous_gradient(index-1, local_returned, skip, types)
                next_gradient[section].copy_(self.checkpoint_transfer.download(prior))
                del types, local_gradient, local_returned, skip, prior
            gradient, next_gradient = next_gradient, None
            del returned
            self._account_host(gradient)

    def _run_host_boundary_gpu_owner_layers(self, positions, cell, atomic, force, stress_sum, stress):
        """Keep owner h/g on GPU without full-rank GPU p or cotangents.

        Page and chunk calls follow the host rolling schedule in the same
        order. Only owner-state copies are removed. Earlier m/p checkpoints,
        sequential cotangent accumulation and every native carrier stay CPU.
        This branch deliberately does not create a _RollingDeviceState.
        """
        native, nodes = self.backend.native, self.graph.num_atoms
        current_state = current_projection = gradient = last_message = None
        self.messages, self.projected = [], []
        for index in range(self.depth):
            last = index+1 == self.depth
            if last:
                message_field = next_state = None
                last_message = current_state
                gradient = torch.empty(self.owned, native.product_maps[index].output_size,
                                       device=self.device, dtype=torch.float32)
            else:
                message_field = (None if self.recompute_messages else
                    torch.empty(self.owned, native.circuits[index].input_size, dtype=torch.float32))
                next_state = torch.empty(self.owned, native.product_maps[index].output_size,
                                         device=self.device, dtype=torch.float32)
            self.messages.append(message_field)
            self._account_host(current_projection)
            self._account_gpu("host_boundary_forward_pages_"+str(index+1),
                previous_h=current_state, next_h=next_state, last_m=last_message, g=gradient)
            for page in self.pages:
                context = self._context(page, positions, cell)
                core, owner_ids = page.nodes[:page.core], self.stage.ids[:page.core]
                prior = None if current_state is None else current_state.index_select(0, owner_ids)
                imported = (None if current_projection is None else
                            self.checkpoint_transfer.upload(current_projection.index_select(0, page.nodes)))
                page_atomic = atomic.index_select(0, owner_ids)
                message, state, projected, final_gradient = native.capacity_layer_forward(
                    context, index, page_atomic, previous=prior, imported=imported, return_projection=False)
                atomic.index_copy_(0, owner_ids, page_atomic)
                if last:
                    # The independent prior gather has consumed this core's
                    # old h before the same rows become its final m checkpoint.
                    last_message.index_copy_(0, owner_ids, message)
                    gradient.index_copy_(0, owner_ids, final_gradient)
                else:
                    if message_field is not None:
                        message_field.index_copy_(0, core, self.checkpoint_transfer.download(message))
                    next_state.index_copy_(0, owner_ids, state)
                del context, core, owner_ids, prior, imported, page_atomic, message, state, projected, final_gradient
            if last:
                current_state = None
                break
            current_state = current_projection = None
            field = torch.zeros(nodes, self.widths[index], dtype=torch.float32)
            self._account_host(field)
            self._account_gpu("host_boundary_forward_project_"+str(index+1), next_h=next_state)
            for begin in range(0, self.owned, self.tile_atoms):
                section = slice(begin, min(begin+self.tile_atoms, self.owned))
                types = self.owner_types[section].to(self.device)
                projected = native.linear_ups[index].apply(next_state[section], types)
                field[section].copy_(self.checkpoint_transfer.download(projected))
                del types, projected
            current_projection = self.transport(field, False)
            self.projected.append(None if index+2 == self.depth else current_projection)
            current_state, next_state = next_state, None
            self._account_host(current_projection)
            self._account_gpu("host_boundary_forward_return_"+str(index+1), h=current_state)
            del field, message_field

        for index in range(self.depth-1, -1, -1):
            if index and current_projection is None:
                current_projection = self.projected[index-1]
                self.projected[index-1] = None
            cotangent = (torch.zeros(nodes, self.widths[index-1], dtype=torch.float32)
                         if index else None)
            self._account_host(current_projection, cotangent)
            self._account_gpu("host_boundary_reverse_pages_"+str(index+1), g=gradient, last_m=last_message)
            for page in self.pages:
                context = self._context(page, positions, cell)
                core, owner_ids = page.nodes[:page.core], self.stage.ids[:page.core]
                local_gradient = gradient.index_select(0, owner_ids)
                imported = (None if current_projection is None else
                            self.checkpoint_transfer.upload(current_projection.index_select(0, page.nodes)))
                if index+1 == self.depth:
                    message = last_message.index_select(0, owner_ids)
                elif self.recompute_messages:
                    message = native.capacity_message_forward(context, index, imported=imported)
                    self.reverse_message_recomputations += 1
                else:
                    message = self.checkpoint_transfer.upload(self.messages[index].index_select(0, core))
                result = native.capacity_layer_vjp(context, index, message, local_gradient,
                                                   imported=imported, stress=stress, need_skip=False)
                self._add_geometry(result, force, stress_sum, stress)
                if index:
                    cotangent.index_add_(0, page.nodes,
                        self.checkpoint_transfer.download(result["projection_gradient"]))
                del context, core, owner_ids, message, local_gradient, imported, result
            self.messages[index] = None
            current_projection = last_message = None
            if not index:
                gradient = None
                break
            returned = self.transport(cotangent, True)
            del cotangent
            next_gradient = torch.empty(self.owned, native.product_maps[index-1].output_size,
                                        device=self.device, dtype=torch.float32)
            self._account_host(returned)
            self._account_gpu("host_boundary_reverse_combine_"+str(index), g=gradient, next_g=next_gradient)
            for begin in range(0, self.owned, self.tile_atoms):
                section = slice(begin, min(begin+self.tile_atoms, self.owned))
                types = self.owner_types[section].to(self.device)
                local_returned = self.checkpoint_transfer.upload(returned[section])
                skip = native.capacity_skip_vjp(index-1, gradient[section], types)
                prior = native.capacity_previous_gradient(index-1, local_returned, skip, types)
                next_gradient[section].copy_(prior)
                del types, local_returned, skip, prior
            gradient, next_gradient = next_gradient, None
            del returned
            self._account_gpu("host_boundary_reverse_combined_"+str(index), g=gradient)

    def _run_rolling_layers(self, positions, cell, atomic, force, stress_sum, stress):
        native, nodes = self.backend.native, self.graph.num_atoms
        device = self.device_state is not None
        current_state = current_projection = gradient = last_message = None
        self.messages, self.projected = [], []
        for index in range(self.depth):
            last = index+1 == self.depth
            if last:
                # Each core's skip consumes only its previous owner rows. Its
                # imported message uses the independent materialized p field.
                # After that core finishes, h rows can become its saved m_D.
                message_field = next_state = None
                last_message = current_state
                if (last_message.numel() and last_message.untyped_storage().data_ptr()
                        == current_projection.untyped_storage().data_ptr()):
                    raise RuntimeError("Rolling last message cannot overwrite an aliased imported projection")
                gradient = torch.empty(self.owned, native.product_maps[index].output_size,
                                       device=self.device, dtype=torch.float32)
            else:
                message_field = (None if self.recompute_messages else
                    torch.empty(self.owned, native.circuits[index].input_size,
                                device=self.device if device else "cpu", dtype=torch.float32))
                next_state = torch.empty(self.owned, native.product_maps[index].output_size,
                                         device=self.device, dtype=torch.float32)
            self.messages.append(message_field)
            self._account_host()
            self._account_gpu("forward_pages_"+str(index+1), previous_h=current_state,
                imported_p=current_projection, next_h=next_state, last_m=last_message, g=gradient)
            for page in self.pages:
                context = self._context(page, positions, cell)
                owner_ids = self.stage.ids[:page.core]
                prior = None if current_state is None else current_state.index_select(0, owner_ids)
                imported = None if current_projection is None else current_projection.index_select(0, self.stage.ids)
                page_atomic = atomic.index_select(0, owner_ids)
                message, state, projected, final_gradient = native.capacity_layer_forward(
                    context, index, page_atomic, previous=prior, imported=imported, return_projection=False)
                atomic.index_copy_(0, owner_ids, page_atomic)
                if last:
                    # prior is an independent page gather and has been fully
                    # consumed by skip before these same owner rows change.
                    last_message.index_copy_(0, owner_ids, message)
                    gradient.index_copy_(0, owner_ids, final_gradient)
                else:
                    if message_field is not None:
                        if device:
                            message_field.index_copy_(0, owner_ids, message)
                        else:
                            message_field.index_copy_(0, page.nodes[:page.core], self.checkpoint_transfer.download(message))
                    next_state.index_copy_(0, owner_ids, state)
                # The API's page projection is disabled and returns None;
                # chunked projection below avoids staging it through the CPU.
                del context, owner_ids, prior, imported, page_atomic, message, state, projected, final_gradient
            if device:
                self._account_gpu("forward_pages_complete_"+str(index+1), previous_h=current_state,
                    imported_p=current_projection, next_h=next_state, last_m=last_message, g=gradient)
            if last:
                current_state = None  # last_message is now the only h/m alias.
                break
            # All pages consumed old h and p. A callback may reuse its buffers:
            # no old projection may remain live at the next F boundary.
            current_state = current_projection = None
            field = torch.zeros(nodes, self.widths[index], device=self.device, dtype=torch.float32)
            self._account_gpu("forward_project_"+str(index+1), next_h=next_state, outgoing_p=field)
            for begin in range(0, self.owned, self.tile_atoms):
                section = slice(begin, min(begin+self.tile_atoms, self.owned))
                types = (self.device_state.owner_types[section] if device else
                         self.owner_types[section].to(self.device))
                projected = native.linear_ups[index].apply(next_state[section], types)
                field[section].copy_(projected)
                del types, projected
            current_projection = self.transport(field, False)
            self._account_gpu("forward_return_"+str(index+1), next_h=next_state,
                              outgoing_p=field, imported_p=current_projection)
            # The final imported p is needed immediately by last forward and
            # first reverse. An earlier device checkpoint must own its storage:
            # the transport is allowed to return a borrowed/reusable buffer.
            self.projected.append(None if index+2 == self.depth else
                current_projection.clone() if device else self.checkpoint_transfer.download(current_projection))
            if device:
                self._account_gpu("forward_saved_"+str(index+1), next_h=next_state,
                                  outgoing_p=field, imported_p=current_projection)
            self._account_host()
            current_state, next_state = next_state, None
            del field, message_field

        for index in range(self.depth-1, -1, -1):
            if index and current_projection is None:
                current_projection = (self.projected[index-1] if device else
                                      self.checkpoint_transfer.upload(self.projected[index-1]))
                self.projected[index-1] = None
            cotangent = (torch.zeros(nodes, self.widths[index-1], device=self.device, dtype=torch.float32)
                         if index else None)
            self._account_gpu("reverse_pages_"+str(index+1), g=gradient, imported_p=current_projection,
                              last_m=last_message, cotangent=cotangent)
            for page in self.pages:
                context = self._context(page, positions, cell)
                owner_ids = self.stage.ids[:page.core]
                local_gradient = gradient.index_select(0, owner_ids)
                imported = None if current_projection is None else current_projection.index_select(0, self.stage.ids)
                if index+1 == self.depth:
                    message = last_message.index_select(0, owner_ids)
                elif self.recompute_messages:
                    message = native.capacity_message_forward(context, index, imported=imported)
                    self.reverse_message_recomputations += 1
                else:
                    # SC's VJP writes out=message. Gather a separate page tensor
                    # so that the compact rank checkpoint stays unchanged.
                    message = (self.messages[index].index_select(0, owner_ids) if device else
                        self.checkpoint_transfer.upload(self.messages[index].index_select(0, page.nodes[:page.core])))
                result = native.capacity_layer_vjp(context, index, message, local_gradient,
                                                   imported=imported, stress=stress, need_skip=False)
                self._add_geometry(result, force, stress_sum, stress)
                if index:
                    # A page contains unique node IDs; overlapping pages add
                    # in their existing order on the same current CUDA stream.
                    cotangent.index_add_(0, self.stage.ids, result["projection_gradient"])
                del context, owner_ids, message, local_gradient, imported, result
            if device:
                self._account_gpu("reverse_pages_complete_"+str(index+1), g=gradient,
                    imported_p=current_projection, last_m=last_message, cotangent=cotangent)
            self.messages[index] = None
            # Native R is allowed to reuse any old p buffer. No page tensor or
            # last-message primal survives this boundary; g alone feeds skip.
            current_projection = last_message = None
            if not index:
                gradient = None
                break
            returned = self.transport(cotangent, True)
            self._account_gpu("reverse_return_"+str(index), g=gradient,
                              outgoing_cotangent=cotangent, returned=returned)
            del cotangent
            next_gradient = torch.empty(self.owned, native.product_maps[index-1].output_size,
                                        device=self.device, dtype=torch.float32)
            self._account_gpu("reverse_combine_"+str(index), g=gradient,
                              returned=returned, next_g=next_gradient)
            for begin in range(0, self.owned, self.tile_atoms):
                section = slice(begin, min(begin+self.tile_atoms, self.owned))
                types = (self.device_state.owner_types[section] if device else
                         self.owner_types[section].to(self.device))
                skip = native.capacity_skip_vjp(index-1, gradient[section], types)
                prior = native.capacity_previous_gradient(index-1, returned[section], skip, types)
                next_gradient[section].copy_(prior)
                del types, skip, prior
            gradient, next_gradient = next_gradient, None
            del returned
            self._account_host()
