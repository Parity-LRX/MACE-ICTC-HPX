# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Experimental layerwise owner-page checkpoint schedule for ordinary D>=3.

Owner messages and imported projections live on the CPU for one evaluation.
Each neural layer runs once forward and once backward, on one-hop pages.
Only the current/next owner state survives a forward boundary; reverse skips
and linear-readout seeds do not require those state primals. Negotiated native
transport sees only halo rows at each F1..F(D-1), R(D-1)..R1 boundary.
Unnegotiated callers retain full-rank transport.
"""

import json
import os
import sys

import torch

from .layer_capacity import LayerCapacity


class _CheckpointPage:
    def __init__(self):
        self.page = self.ids = None

    def __call__(self, values, adjoint):
        raise RuntimeError("A checkpoint page cannot issue a model or MPI exchange")


class _CheckpointTransfer:
    """Reuse one bounded pinned buffer; every CUDA chunk finishes before reuse.

    Rank fields and downloaded outputs remain pageable. The only GPU target
    is the same-shaped tensor that the original CPU ``to(device)`` creates.
    No stream, whole-field pinned mirror or implicit contiguous GPU copy is
    introduced. This changes transfer mechanics, not checkpoint arithmetic.
    """

    MAX_PINNED_BYTES = 64*1024*1024

    def __init__(self, device, policy=None):
        self.device = torch.device(device)
        self.policy = os.environ.get("HPX_CAPACITY_CHECKPOINT_TRANSFER", "pageable") if policy is None else policy
        if self.policy not in ("pageable", "pinned"):
            raise ValueError("HPX_CAPACITY_CHECKPOINT_TRANSFER must be pageable or pinned")
        self._staging = None
        self._allocation_failure = None
        self._reported_fallbacks = set()
        self.reset()

    def reset(self):
        self.bytes = {"pinned_d2h": 0, "pinned_h2d": 0, "pageable_d2h": 0, "pageable_h2d": 0}
        self.chunks = {"d2h": 0, "h2d": 0}
        self.fallbacks = {}

    def diagnostics(self):
        pinned = self.bytes["pinned_d2h"]+self.bytes["pinned_h2d"]
        pageable = self.bytes["pageable_d2h"]+self.bytes["pageable_h2d"]
        actual = ("pinned_chunks_with_pageable_fallback" if pinned and pageable else
                  "pinned_chunks" if pinned else "pageable" if pageable else "not_used")
        return dict(checkpoint_transfer_requested=self.policy, checkpoint_transfer_actual=actual,
            checkpoint_transfer_byte_scope="current evaluation, selected FP32 neural checkpoint payload only",
            checkpoint_transfer_bytes=dict(self.bytes), checkpoint_transfer_chunks=dict(self.chunks),
            checkpoint_transfer_fallbacks=dict(self.fallbacks),
            checkpoint_transfer_pinned_max_bytes=self.MAX_PINNED_BYTES if self.policy == "pinned" else 0,
            checkpoint_transfer_pinned_current_bytes=0 if self._staging is None else self._staging.numel()*4,
            checkpoint_transfer_pinned_scope="one retained staging tensor; excludes allocator/runtime pinned caches",
            checkpoint_transfer_synchronization="current CUDA stream after every pinned DMA chunk")

    def _fallback(self, source, direction, reason=None):
        if reason is not None:
            self.fallbacks[reason] = self.fallbacks.get(reason, 0)+1
            if reason not in self._reported_fallbacks:
                self._reported_fallbacks.add(reason)
                print("[HPX_CHECKPOINT_TRANSFER_FALLBACK] "+json.dumps(dict(
                    rank=int(os.environ.get("PMI_RANK", "0")), requested=self.policy,
                    direction=direction, reason=reason, exact_copy=True)), file=sys.stderr, flush=True)
        # Preserve the v1 calls, including their layout/dtype behavior.
        result = source.cpu() if direction == "d2h" else source.to(self.device)
        if source.device != result.device:
            self.bytes["pageable_"+direction] += source.numel()*source.element_size()
        return result

    def _buffer(self, source, direction):
        if self.policy == "pageable":
            return None, None
        if (source.layout != torch.strided or source.dtype != torch.float32
                or not source.is_contiguous()):
            return None, "requires_contiguous_strided_fp32"
        expected = "cuda" if direction == "d2h" else "cpu"
        if source.device.type != expected or self.device.type != "cuda":
            return None, "requires_cpu_cuda_checkpoint_boundary"
        if self._allocation_failure is not None:
            return None, self._allocation_failure
        if self._staging is None:
            # Surface pending producer errors outside the allocation fallback.
            torch.cuda.current_stream(self.device).synchronize()
            try:
                self._staging = torch.empty(self.MAX_PINNED_BYTES//4, device="cpu",
                                            dtype=torch.float32, pin_memory=True)
            except RuntimeError as error:
                message = str(error)
                known_resource_failure = ("out of memory" in message.lower()
                    or "pin_memory allocator" in message.lower()
                    or "pinned memory allocator" in message.lower())
                if not known_resource_failure:
                    raise
                # Only a recognized allocation/resource failure may fall back.
                # CUDA copy/synchronization failures always propagate.
                self._allocation_failure = "pin_memory_allocation_failed: "+message
                return None, self._allocation_failure
        return self._staging, None

    def download(self, source):
        if not source.numel():
            return source.cpu()
        staging, reason = self._buffer(source, "d2h")
        if staging is None:
            return self._fallback(source, "d2h", reason)
        output = torch.empty(source.shape, device="cpu", dtype=torch.float32)
        # Eligibility is checked before view: reshape/contiguous could create
        # an extra full GPU tensor and silently invalidate the memory bound.
        flat_source, flat_output = source.view(-1), output.view(-1)
        stream = torch.cuda.current_stream(source.device)
        for begin in range(0, source.numel(), staging.numel()):
            count = min(staging.numel(), source.numel()-begin)
            chunk = staging.narrow(0, 0, count)
            chunk.copy_(flat_source.narrow(0, begin, count), non_blocking=True)
            stream.synchronize()  # CPU may read only after D2H has completed.
            flat_output.narrow(0, begin, count).copy_(chunk)
            self.chunks["d2h"] += 1
        self.bytes["pinned_d2h"] += source.numel()*4
        return output

    def upload(self, source):
        if not source.numel():
            return source.to(self.device)
        staging, reason = self._buffer(source, "h2d")
        if staging is None:
            return self._fallback(source, "h2d", reason)
        output = torch.empty(source.shape, device=self.device, dtype=torch.float32)
        flat_source, flat_output = source.view(-1), output.view(-1)
        stream = torch.cuda.current_stream(output.device)
        for begin in range(0, source.numel(), staging.numel()):
            count = min(staging.numel(), source.numel()-begin)
            chunk = staging.narrow(0, 0, count)
            chunk.copy_(flat_source.narrow(0, begin, count))
            flat_output.narrow(0, begin, count).copy_(chunk, non_blocking=True)
            stream.synchronize()  # Do not overwrite pinned memory still in use.
            self.chunks["h2d"] += 1
        self.bytes["pinned_h2d"] += source.numel()*4
        return output


def _validate_layer_checkpoint_backend(backend, *, wide_prefix=False):
    """Check every stage before page preparation or the first F boundary.

    No model/tensor arithmetic is performed here. The existing frozen model
    eligibility remains authoritative; these metadata checks additionally
    protect the page API, scalar last readout and rolling h-to-message alias.
    """
    if backend.kind != "ordinary" or backend.native is None or backend.plan is None:
        raise ValueError("layer_checkpoint requires an already eligible ordinary frozen backend")
    native, model, depth = backend.native, backend.plan.model, backend.depth
    # A single-GPU prefix reuses the shape checks for its working set.
    # This does not qualify wider operators for rolling checkpoints or MPI.
    if wide_prefix:
        if depth < 3 or type(native.channels) is not int or native.channels <= 128 or native.degree != 3:
            raise ValueError("Wide prefix budgeting requires ordinary C>128 hidden-L3 D>=3")
    elif depth < 3 or native.channels not in (64, 128) or native.degree != 3:
        raise ValueError("layer_checkpoint requires ordinary C64/C128 hidden-L3 D>=3 native inference")
    if model.num_interaction != depth:
        raise ValueError("Checkpoint depth D must equal the backbone's num_interaction")
    stages = dict(interactions=getattr(model, "interactions", ()), products=getattr(model, "products", ()),
                  circuits=getattr(native, "circuits", ()), product_maps=getattr(native, "product_maps", ()))
    boundaries = dict(readouts=getattr(model, "layer_energy_readouts", ()),
        specs=getattr(native, "specs", ()), linear_ups=getattr(native, "linear_ups", ()),
        message_maps=getattr(native, "message_maps", ()), skips=getattr(native, "skips", ()),
        linear_readouts=getattr(native, "linear_readouts", ()), widths=backend.exchange_widths)
    if any(len(values) != depth for values in stages.values()) or any(
            len(values) != depth-1 for values in boundaries.values()):
        raise ValueError("Checkpoint stages must have length D and all boundary/readout groups length D-1")
    if any(product.target_lmax != 3 for product in model.products[:-1]) or model.products[-1].target_lmax != 0:
        raise ValueError("Checkpoint states require hidden L3 at every earlier layer and a scalar final product")
    zbl = getattr(backend.plan, "_ordinary_zbl", None)
    if zbl is not None:
        from ..models.periodic.ordinary_zbl import OrdinaryZBL

        if type(zbl) is not OrdinaryZBL or getattr(native, "_ordinary_zbl", None) is not zbl:
            raise ValueError("Checkpoint pages require the qualified ordinary ZBL snapshot")
    if (model.long_range_module is not None or model.dispersion is not None
            or (getattr(model, "zbl_enabled", False) and zbl is None)
            or getattr(model, "pair_repulsion", False)
            or any(spec.get("auxiliary") is not None for spec in native.specs)):
        raise ValueError("layer_checkpoint cannot omit an auxiliary, repulsion or nonstandard energy term")
    # PureCartesianICTDFix.forward uses head 0 for ALL intermediate readouts,
    # head 1 for the final MLP. These are two head kinds, not D layer scales.
    heads = model.readout_head_scales
    if heads is not None and tuple(heads.shape) != (2,):
        raise ValueError("Checkpoint inference requires the original two-kind readout head scaling")
    channels, species = native.channels, native.species
    if species != len(model.atomic_numbers) or species < 1:
        raise ValueError("Checkpoint species metadata disagrees with the frozen model")
    hidden_width = channels*16
    for index, (circuit, mapping) in enumerate(zip(native.circuits, native.product_maps, strict=True)):
        state_width = channels if index+1 == depth else hidden_width
        if (circuit.input_size != hidden_width or mapping.input_size != circuit.output_size
                or mapping.output_size != state_width or mapping.bias is not None):
            raise ValueError(f"Invalid checkpoint message/product/state width at layer {index+1}")
    if native.circuits[-1].input_size != native.product_maps[-2].output_size:
        raise ValueError("The final message must fit the consumed previous h storage used by rolling")
    for index in range(depth-1):
        up, message, spec = native.linear_ups[index], native.message_maps[index], native.specs[index]
        if (up.input_size != native.product_maps[index].output_size
                or up.output_size != backend.exchange_widths[index] or up.output_size <= 0
                or up.output_size != spec["plan"]["xdim"]
                or message.input_size != spec["plan"]["odim"]
                or message.output_size != native.circuits[index+1].input_size
                or up.bias is not None or message.bias is not None):
            raise ValueError(f"Invalid checkpoint projection/message chain at boundary {index+1}")
        # The last skip acts only on l=0. Earlier skips cover all L3 degrees;
        # the adjoint's full previous-state output is zero outside those rows.
        skip = native.skips[index]
        degrees = 1 if index+2 == depth else 4
        if len(skip) != degrees or any(tuple(weight.shape) != (species, channels, channels)
                                      or weight.dtype != torch.float32 for weight in skip):
            raise ValueError(f"Invalid species-linear skip at boundary {index+1}")
        readout = native.linear_readouts[index]
        if readout.numel() != channels or readout.dtype != torch.float64 or not readout.is_contiguous():
            raise ValueError(f"Invalid FP64 intermediate scalar readout at layer {index+1}")
    if (tuple(native.final_readout.shape) != (native.hidden, channels)
            or native.final_readout.dtype != torch.float64 or not native.final_readout.is_contiguous()
            or native.energy2_output.numel() != native.hidden
            or native.energy2_output.dtype != torch.float64 or not native.energy2_output.is_contiguous()):
        raise ValueError("The final readout must use the original scalar MLP and FP64 weights")
    if native.first_sc is not None and (tuple(native.first_sc.shape) != (species, channels)
                                       or native.first_sc.dtype != torch.float32):
        raise ValueError("Invalid first-layer species scalar skip")


class LayerCheckpointCapacity(LayerCapacity):
    """Explicit host-checkpoint variant of the layer-wise capacity scheduler.

    This implementation deliberately accepts only ordinary C64/C128,
    hidden L3, D>=3 frozen backbones. It neither strips
    wrappers nor discards auxiliary energies. Unsupported schemas fail
    before communication. Short bonds and empty-edge pages retain the
    existing exact full-rank fallback, with its unbounded workspace warning.
    """

    _device_checkpoints_supported = False

    def __init__(self, backend, graph, positions, source, receiver, lattice, *, owned,
                 callback, tile_atoms, max_tile_atoms, distributed=True, state_storage=None,
                 checkpoint_transfer=None, boundary_nodes=None):
        _validate_layer_checkpoint_backend(backend)
        native = backend.native
        from .inference_policy import checkpoint_storage

        storage = checkpoint_storage("layer_checkpoint", state_storage)
        if storage != "host" and not (storage == "device" and self._device_checkpoints_supported):
            raise ValueError("layer_checkpoint requires HPX_CAPACITY_STATE_STORAGE=host (or unset)")
        super().__init__(backend, graph, positions, source, receiver, lattice, owned=owned,
            callback=callback, tile_atoms=tile_atoms, max_tile_atoms=max_tile_atoms,
            distributed=distributed, state_storage=storage, boundary_nodes=boundary_nodes)
        if not self.direct:
            self.stage = _CheckpointPage()
            backend.feature_exchange = self.stage
        # Metadata and all retained neural checkpoints are explicitly host
        # resident. Neither list is valid across a call/coordinate update.
        numbers = [] if self.direct else graph._numbers[:owned].tolist()
        self.owner_types = torch.tensor([native._element_indices[z] for z in numbers], dtype=torch.long)
        self.owner_offsets = torch.tensor([backend.offsets[z] for z in numbers], dtype=torch.float64)
        self.messages, self.projected = [], []
        self.host_rank_tensor_peak_bytes = 0
        self.evaluations = 0
        self.checkpoint_transfer = _CheckpointTransfer(self.device, checkpoint_transfer)

    def diagnostics(self):
        info = super().diagnostics()
        direct = self.direct or self._last_fallback is not None
        message_bytes = 4*self.owned*sum(c.input_size for c in self.backend.native.circuits)
        projection_bytes = 4*self.graph.num_atoms*sum(self.widths)
        info.update(multilayer_schedule="layer_checkpoint",
            schedule=("direct" if self.direct else "exact_fallback" if direct else "layer_checkpoint_owner_pages"),
            fallback_reason=self._last_fallback,
            checkpoint_dtype="float32", energy_accumulation="float64, E0 added once",
            geometry_accumulation="float64 per page/layer", cuda_graph=False,
            owner_message_checkpoint_bytes=0 if self.direct else message_bytes,
            imported_projection_checkpoint_bytes=0 if self.direct else projection_bytes,
            final_owner_gradient_bytes=0 if self.direct else 4*self.owned*self.backend.native.channels,
            host_owner_metadata_bytes=0 if self.direct else self.owned*16,
            transient_owner_states="current and next only; no depth-wide h checkpoint",
            host_rank_tensor_peak_bytes=self.host_rank_tensor_peak_bytes,
            host_peak_scope="retained rank tensors; excludes pinned staging, page copies, topology and Python/runtime",
            neural_forward_sweeps=1 if direct else self.depth,
            neural_reverse_sweeps=1 if direct else self.depth,
            prefix_replay=False, bounded_neural_workspace=not direct)
        info.update(self.checkpoint_transfer.diagnostics())
        return info

    def _account_host(self, *working):
        tensors = [self.owner_types, self.owner_offsets, *self.messages, *self.projected, *working]
        unique = {id(t): t for t in tensors if t is not None and t.device.type == "cpu"}
        self.host_rank_tensor_peak_bytes = max(self.host_rank_tensor_peak_bytes,
            sum(t.numel()*t.element_size() for t in unique.values()))

    def _context(self, page, positions, cell):
        local = self._activate(page, positions)
        elements, _ = self.backend.plan._validate(self.backend.graph, local, cell)
        types = self.backend.graph._native_model_types(elements)
        return self.backend.native.capacity_geometry(self.backend.graph, local, cell, types, page.core)

    def _add_geometry(self, result, force, stress_sum, stress):
        force.index_add_(0, self.stage.ids, result["forces"])
        if stress:
            # _finish already symmetrizes and divides by the cell volume.
            stress_sum.add_(result["stress"])

    def _run_layers(self, positions, cell, atomic, force, stress_sum, stress):
        native, nodes = self.backend.native, self.graph.num_atoms
        previous = gradient = None
        self.messages, self.projected = [], []
        for index in range(self.depth):
            message_field = torch.empty(self.owned, native.circuits[index].input_size, dtype=torch.float32)
            self.messages.append(message_field)
            last = index+1 == self.depth
            next_state = (None if last else
                torch.empty(self.owned, native.product_maps[index].output_size, dtype=torch.float32))
            field = None if last else torch.zeros(nodes, self.widths[index], dtype=torch.float32)
            if last:
                gradient = torch.empty(self.owned, native.product_maps[index].output_size, dtype=torch.float32)
            self._account_host(previous, next_state, field, gradient)
            for page in self.pages:
                core = page.nodes[:page.core]
                context = self._context(page, positions, cell)
                prior = None if previous is None else self.checkpoint_transfer.upload(previous.index_select(0, core))
                imported = (None if index == 0 else
                    self.checkpoint_transfer.upload(self.projected[index-1].index_select(0, page.nodes)))
                page_atomic = atomic.index_select(0, self.stage.ids[:page.core])
                message, state, projected, final_gradient = native.capacity_layer_forward(
                    context, index, page_atomic, previous=prior, imported=imported)
                message_field.index_copy_(0, core, self.checkpoint_transfer.download(message))
                atomic.index_copy_(0, self.stage.ids[:page.core], page_atomic)
                if last:
                    gradient.index_copy_(0, core, self.checkpoint_transfer.download(final_gradient))
                else:
                    next_state.index_copy_(0, core, self.checkpoint_transfer.download(state))
                    field.index_copy_(0, core, self.checkpoint_transfer.download(projected))
                # A Python loop retains its last values. Release every page
                # geometry/activation before allocating full-rank MPI fields.
                del context, prior, imported, page_atomic, message, state, projected, final_gradient
            previous = next_state
            next_state = None
            if not last:
                exchange_field = (field if self.boundary_exchange is not None else
                                  self.checkpoint_transfer.upload(field))
                imported_field = self.transport(exchange_field, False)
                self.projected.append(imported_field if self.boundary_exchange is not None else
                                      self.checkpoint_transfer.download(imported_field))
                self._account_host(previous, field)
                del exchange_field, imported_field, field
            else:
                self._account_host(gradient)
            # Avoid retaining the most recent checkpoint under a second name
            # after its list entry is released in the reverse sweep.
            del message_field
        previous = None
        for index in range(self.depth-1, -1, -1):
            if index:
                cotangent = torch.zeros(nodes, self.widths[index-1], dtype=torch.float32)
                skip_field = torch.empty(self.owned, native.product_maps[index-1].output_size, dtype=torch.float32)
                self._account_host(gradient, cotangent, skip_field)
            for page in self.pages:
                core = page.nodes[:page.core]
                context = self._context(page, positions, cell)
                message = self.checkpoint_transfer.upload(self.messages[index].index_select(0, core))
                local_gradient = self.checkpoint_transfer.upload(gradient.index_select(0, core))
                imported = (None if index == 0 else
                    self.checkpoint_transfer.upload(self.projected[index-1].index_select(0, page.nodes)))
                result = native.capacity_layer_vjp(context, index, message, local_gradient,
                    imported=imported, stress=stress)
                self._add_geometry(result, force, stress_sum, stress)
                if index:
                    cotangent.index_add_(0, page.nodes, self.checkpoint_transfer.download(result["projection_gradient"]))
                    skip_field.index_copy_(0, core, self.checkpoint_transfer.download(result["skip_gradient"]))
                del context, message, local_gradient, imported, result
            self.messages[index] = None
            gradient = None
            if not index:
                break
            self.projected[index-1] = None
            exchange_cotangent = (cotangent if self.boundary_exchange is not None else
                                 self.checkpoint_transfer.upload(cotangent))
            returned_field = self.transport(exchange_cotangent, True)
            returned = (returned_field[:self.owned].clone() if self.boundary_exchange is not None else
                        self.checkpoint_transfer.download(returned_field[:self.owned]))
            self._account_host(cotangent, returned, skip_field)
            del exchange_cotangent, returned_field, cotangent
            # U^T, skip and linear-readout seeds are owner-local. Bound their
            # GPU workspace without constructing geometry or entering MPI.
            gradient = torch.empty_like(skip_field)
            self._account_host(returned, skip_field, gradient)
            for begin in range(0, self.owned, self.tile_atoms):
                section = slice(begin, min(begin+self.tile_atoms, self.owned))
                local_returned = self.checkpoint_transfer.upload(returned[section])
                local_skip = self.checkpoint_transfer.upload(skip_field[section])
                types = self.owner_types[section].to(self.device)
                prior_gradient = native.capacity_previous_gradient(index-1, local_returned, local_skip, types)
                gradient[section].copy_(self.checkpoint_transfer.download(prior_gradient))
                del local_returned, local_skip, types, prior_gradient
            del returned, skip_field

    @torch.no_grad()
    def evaluate(self, positions, cell, numbers, total_energy, atomic_energy, stress):
        self.checkpoint_transfer.reset()
        self._forward = self._reverse = 0
        self.transport.forward = self.transport.reverse = 0
        if self.direct:
            result = self._evaluate_direct(positions, cell, total_energy, atomic_energy, stress)
            self._check_exchanges()
            return result
        fallback = (self._collective_fallback if hasattr(self, "_collective_fallback")
                    else self._fallback_reason(positions, cell))
        if fallback is not None:
            result = self._evaluate_direct(positions, cell, total_energy, atomic_energy, stress, fallback)
            self._check_exchanges()
            return result
        self._last_fallback = None
        self.host_rank_tensor_peak_bytes = 0
        force = torch.zeros(self.graph.num_atoms, 3, device=self.device, dtype=torch.float64)
        atomic = torch.zeros(self.owned, device=self.device, dtype=torch.float64)
        stress_sum = torch.zeros(1, 3, 3, device=self.device, dtype=torch.float64) if stress else None
        try:
            with self.backend.native._host_lock, torch.cuda.device(self.device):
                self._run_layers(positions, cell, atomic, force, stress_sum, stress)
                energy = self.backend.native.capacity_owner_energy(atomic, cell) if total_energy else None
        finally:
            self.messages, self.projected = [], []
            self.stage.page = self.stage.ids = None
        self._check_exchanges()
        # Match the ordinary adapter: interaction scale/shift has already
        # been applied by final_readout, and E0 is an independent FP64 add.
        offset = self.owner_offsets.to(self.device) if total_energy or atomic_energy else None
        energy_value = energy.item()+offset.sum().item() if total_energy else 0.
        atomic_result = None
        if atomic_energy:
            atomic_result = torch.zeros(self.graph.num_atoms, device=self.device, dtype=torch.float64)
            atomic_result[:self.owned] = atomic+offset
        self.evaluations += 1
        if os.environ.get("MFF_DEBUG_BUNDLE"):
            print("[HPX_LAYER_CHECKPOINT_MEMORY] "+json.dumps(dict(
                rank=int(os.environ.get("PMI_RANK", "0")), evaluation=self.evaluations,
                **self.diagnostics())), file=sys.stderr, flush=True)
        torch.cuda.current_stream(self.device).synchronize()
        return energy_value, atomic_result, force.float(), stress_sum, True
