# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Device-resident HPX inference with local-energy ownership for Kokkos/MPI."""

import math
import json
import os
import sys
from types import SimpleNamespace

import torch
from ase.data import chemical_symbols

from .._defaults import DEFAULT_RADIAL_LOWER_A
from ..hp import PeriodicGraph, configure_model, prepare_periodic
from .foundation_hp import FoundationHP, load_foundation_checkpoint
from .lammps_mliap import LAMMPS_MLIAP_MFF


class KokkosPeriodicHP:
    def __getattr__(self, name):
        backend = self.__dict__.get("_capacity_backend")
        if backend is not None:
            return getattr(backend, name)
        raise AttributeError(f"{type(self).__name__!s} has no attribute {name!r}")

    def __init__(self, checkpoint, device, atomic_numbers_by_type, cutoff, *, lower=None,
                 degree_workspace=False, model_kind="auto", head="omat_pbe",
                 radial_mode="auto", radial_bank="auto", feature_exchange=None,
                 receiver_workspace="auto", channel_projection="auto",
                 execution_profile=None, capacity_tile_atoms=None, capacity_max_tile_atoms=None,
                 capacity_multilayer_schedule=None, capacity_state_storage=None, omat_options=None,
                 native_capacity_control=False):
        from ..models.fp32_policy import strict_fp32
        from ..hp.inference_policy import execution_profile as resolve_profile

        if torch.is_autocast_enabled("cuda"):
            raise ValueError("FP32 inference requires CUDA autocast disabled")
        strict_fp32()
        self._native_host_topology = False
        self._native_capacity_budget = None
        self._auto_complete_admission = None
        self._native_allocator_handoff = None
        # Only a new native bridge negotiates the integer control protocol.
        # Standalone callbacks and older native binaries keep their old ABI.
        self._native_capacity_control = bool(native_capacity_control and feature_exchange is not None)
        self._native_multilayer_boundary = False
        self._domain_boundary_nodes = None
        self._domain_budget = None
        self._domain_selected_storage = None
        self._domain_transport_storage = None
        self._domain_transport_pending = False
        self._domain_topology_dirty = True
        self._domain_empty_nodes = None
        self._domain_last_owned = None
        self.requested_execution_profile = resolve_profile(execution_profile)
        self.execution_profile = ("capacity" if self.requested_execution_profile == "auto"
                                  else self.requested_execution_profile)
        if self.execution_profile == "capacity":
            self._domain_capacity = feature_exchange is not None
            self.capacity_topology = os.environ.get("HPX_CAPACITY_TOPOLOGY", "cuda")
            if self.capacity_topology not in ("cpu", "cuda"):
                raise ValueError("HPX_CAPACITY_TOPOLOGY must be cpu or cuda")
            if self._domain_capacity and self.capacity_topology != "cuda":
                raise ValueError("Distributed capacity requires HPX_CAPACITY_TOPOLOGY=cuda")
            # The inner backend owns just the active tile. Never inherit the
            # environment profile here or recursively construct capacity plans.
            inner = type(self)(checkpoint, device, atomic_numbers_by_type, cutoff,
                lower=lower, degree_workspace=degree_workspace, model_kind=model_kind,
                head=head, radial_mode=radial_mode, radial_bank=radial_bank,
                feature_exchange=feature_exchange,
                receiver_workspace=receiver_workspace, channel_projection=channel_projection,
                execution_profile="speed", omat_options=omat_options)
            if inner.kind == "ordinary" and inner.native is not None:
                inner.native._c64_capacity_guard = True
                from ..hp.auto_messages import enabled

                inner.native._auto_messages_enabled = enabled(self.requested_execution_profile)
            from ..hp.capacity import _default_tile_bounds

            owners, limit = _default_tile_bounds(inner)
            self._capacity_bounds_explicit = (
                capacity_tile_atoms is not None or capacity_max_tile_atoms is not None
                or "HPX_CAPACITY_TILE_ATOMS" in os.environ
                or "HPX_CAPACITY_MAX_TILE_ATOMS" in os.environ)
            self.capacity_tile_atoms = (int(os.environ.get("HPX_CAPACITY_TILE_ATOMS", owners))
                                        if capacity_tile_atoms is None else capacity_tile_atoms)
            self.capacity_max_tile_atoms = (int(os.environ.get("HPX_CAPACITY_MAX_TILE_ATOMS", limit))
                                            if capacity_max_tile_atoms is None else capacity_max_tile_atoms)
            if (any(type(v) is not int or v < 1 for v in
                    (self.capacity_tile_atoms, self.capacity_max_tile_atoms))
                    or self.capacity_max_tile_atoms < self.capacity_tile_atoms):
                raise ValueError("Capacity tile bounds must be positive integers with max >= tile")
            self._capacity_backend, self._capacity_plan = inner, None
            if self._domain_capacity and not (inner.depth == 2 or
                                              inner.kind == "ordinary" and inner.depth >= 3):
                raise ValueError("Distributed capacity requires a supported interaction architecture")
            self._layered_capacity = (inner.kind == "ordinary" and inner.depth >= 3
                                      and self.capacity_topology == "cuda")
            from ..hp.inference_policy import capacity_options, checkpoint_storage, multilayer_schedule

            # All ranks, including empty owners, select from the same model
            # metadata before the first collective. D2/foundation plans retain
            # their existing scheduler. Unsupported rolling schemas use prefix.
            schedule_request = (os.environ.get("HPX_CAPACITY_MULTILAYER_SCHEDULE", "auto")
                                if capacity_multilayer_schedule is None else capacity_multilayer_schedule)
            self._capacity_schedule_request = schedule_request
            self.capacity_multilayer_schedule, self.capacity_schedule_reason = multilayer_schedule(
                inner, self.capacity_topology, schedule_request)
            storage_schedule = self.capacity_multilayer_schedule if inner.depth >= 3 else "owner_pages"
            self._capacity_state_request = (os.environ.get("HPX_CAPACITY_STATE_STORAGE", "auto")
                                            if capacity_state_storage is None else capacity_state_storage)
            self.capacity_state_storage = checkpoint_storage(storage_schedule, capacity_state_storage)
            auto_single = (
                self._layered_capacity and not self._domain_capacity and not self._capacity_bounds_explicit
                and self.requested_execution_profile == schedule_request == self._capacity_state_request == "auto")
            self._auto_single_rolling = auto_single and self.capacity_multilayer_schedule == "layer_rolling"
            self._auto_wide_prefix = (auto_single and self.capacity_multilayer_schedule == "prefix"
                                      and getattr(inner.native, "channels", 0) > 128)
            self._capacity_options = capacity_options(distributed=self._domain_capacity,
                topology=self.capacity_topology, schedule=self.capacity_multilayer_schedule,
                storage=self.capacity_state_storage)
            self._capacity_pending = None
            self.device, self.kind, self.depth = inner.device, inner.kind, inner.depth
            self.exchange_widths = inner.exchange_widths
            self.graph = None
            self.feature_exchange = feature_exchange
            return
        if model_kind not in ("auto", "ordinary", "mh1", "omat"):
            raise ValueError("model_kind must be auto, ordinary, mh1 or omat")
        if receiver_workspace not in ("auto", "compact", "full"):
            raise ValueError("receiver_workspace must be auto, compact or full")
        source = load_foundation_checkpoint(checkpoint)
        detected = ("ordinary" if isinstance(source, dict) else "omat" if
                    type(source.interactions[0]).__name__ == "RealAgnosticDensityInteractionBlock" else "mh1")
        if model_kind != "auto" and model_kind != detected:
            raise ValueError(f"Checkpoint architecture is {detected}, requested {model_kind}")
        self.kind = detected
        if omat_options and self.kind != "omat":
            raise ValueError("omat_options applies only to OMat checkpoints")
        if channel_projection not in ("auto", "triton", "cublas", "legacy"):
            raise ValueError("channel_projection must be auto, triton, cublas or legacy")
        if self.kind != "ordinary" and channel_projection != "auto":
            raise ValueError("channel_projection applies to ordinary-model native inference")
        self.channel_projection = channel_projection
        self.degree_workspace_requested = degree_workspace
        self.lower = DEFAULT_RADIAL_LOWER_A if lower is None else float(lower)
        self.radial_bank = radial_bank
        self.device = torch.device(device)
        self.feature_exchange = feature_exchange
        self.exchange = None
        elements = list(dict.fromkeys(z for z in atomic_numbers_by_type if z))
        self._capacity_elements = len(elements)
        self.plan, self.native, self.graph = None, None, None
        self._mh1_plan = None
        if self.kind == "ordinary":
            from ..models.periodic.frozen_first_exchange import restore_exchange_table
            from ..models.periodic.ordinary_zbl import unwrap_zbl

            wrapper = LAMMPS_MLIAP_MFF.from_checkpoint(
                checkpoint, [chemical_symbols[z] for z in elements], device=device,
                operator_plan="checkpoint").wrapper
            core, zbl_config = unwrap_zbl(wrapper.model)
            core = core.eval().requires_grad_(False)
            core.skip_input_validation = True
            core.preserve_edge_order = True
            configure_model(core, policy="generated", layout="fused_pack", species_schedule="indexed",
                message_schedule="roles", graph_reduction="csr", topology_backend="device",
                geometry_schedule="streamed", csr_accumulator_limit=24, csr_slice_search=True,
                message_chunk_edges=81920, inference_message_layout="degree")
            if degree_workspace is None:
                hidden_lmax = max(product.target_lmax for product in core.products)
                degree_workspace = (hidden_lmax >= 2 and core.channels >= 128
                                    and core.channels % 64 == 0
                                    and self.channel_projection not in ("legacy", "triton"))
            self.plan = prepare_periodic(core, lower=self.lower, intervals=768, degree=3,
                                         native_inference=True, degree_workspace=degree_workspace,
                                         channel_projection=self.channel_projection,
                                         ordinary_zbl=zbl_config)
            self.native = self.plan._native_inference
            self.native.receiver_workspace = receiver_workspace
            self.depth = len(core.interactions)
            restore_exchange_table(self.plan, feature_exchange)
            self.exchange_widths = ([self.native.first_map.output_size] if self.depth == 2 else
                                    [mapping.output_size for mapping in self.native.linear_ups])
            radius = core.max_radius
            self.offsets = dict(zip(wrapper.atomic_energy_keys.tolist(),
                                    wrapper.atomic_energy_values.tolist(), strict=True))
        elif self.kind == "omat":
            from .omat_inference import load_omat

            self.model = load_omat(source, device=device)
            self.options = dict(lower=self.lower, mode=radial_mode)
            if omat_options is not None:
                allowed = {"radial_cache_bytes", "bounded_workspace", "page_edges", "node_page",
                           "intervals", "degree", "moment_edge_schedule"}
                unknown = set(omat_options) - allowed
                if unknown:
                    raise ValueError(f"Unknown OMat inference options: {sorted(unknown)}")
                self.options.update(omat_options)
            self.depth = len(self.model.core.interactions)
            self.exchange_widths = [sum((2*ell+1)*adapter.weight.size(0)
                                       for ell, adapter in enumerate(layer.linear_up.adapters.values()))
                                    for layer in self.model.core.interactions[1:]]
            radius = self.model.core.max_radius
            self.offsets = dict(zip(self.model.atomic_numbers.tolist(),
                                   self.model.atomic_energies.double().tolist(), strict=True))
        else:
            self.model = FoundationHP(source, head=head).to(device=device, dtype=torch.float32).eval().requires_grad_(False)
            self.model.configure_inference(chunk_edges=32768)
            self.depth = len(self.model.convolutions)
            self.exchange_widths = [layer.linear_up.irreps_out.dim
                                    for layer in self.model.native.interactions[1:]]
            radius = float(self.model.native.r_max)
            atomic = self.model.native.atomic_energies_fn.atomic_energies[self.model.head_index].double()
            self.offsets = dict(zip(self.model.native.atomic_numbers.tolist(), atomic.tolist(), strict=True))
        if not math.isclose(float(radius), cutoff, rel_tol=0., abs_tol=1e-7):
            raise ValueError(f"LAMMPS cutoff {cutoff} must match model cutoff {float(radius)}")
        if not math.isfinite(self.lower) or not 0 < self.lower < cutoff:
            raise ValueError("radial_lower must be positive and below the model cutoff")

    def _release_domain_plan(self, *, force=False):
        """Keep immutable coefficients without keeping a dead MPI graph alive."""
        if self.graph is None or (self.feature_exchange is None and not force):
            return None
        reuse = None
        if self.kind == "omat" and self.plan is not None:
            old = self.plan
            reuse = SimpleNamespace(model=old.model, _radial_signature=old._radial_signature,
                                    bank=old.bank, table_plan=SimpleNamespace(
                                        parts=None if old.table_plan is None else old.table_plan.parts,
                                        first_specs=getattr(old.table_plan, "first_specs", None),
                                        odd=getattr(old.table_plan, "odd", None),
                                        weights=getattr(old.table_plan, "weights", None)))
            self.plan = None
        elif self.kind == "mh1" and self._mh1_plan is not None:
            old = self._mh1_plan
            reuse = SimpleNamespace(model=old.model, intervals=old.intervals, r_min=old.r_min,
                                    graph=SimpleNamespace(pairs=old.graph.pairs),
                                    layers=[SimpleNamespace(full=layer.full, radial=layer.radial)
                                            for layer in old.layers])
            self._mh1_plan = None
        elif self.native is not None:
            self.native._host_schedule = None
            self.native._c64_spec = None
            self.native._c64_first = None
            self.native._ordinary_receiver_specs = {}
            self.native._ordinary_forward_specs = {}
            # A short-bond exact call can retain its full graph through
            # stress/species caches. Retire those before returning to pages.
            plan = self.plan
            while plan is not None:
                plan._virial_cache = None
                plan._packed_species_rows_cache = None
                plan = getattr(plan, "_direct_plan", None)
        self.graph = None
        self.owned_mask = self.atom_offsets = None
        return reuse

    def enable_native_multilayer_boundary(self, abi, exchange_widths):
        """Negotiate deep native controls separately from selecting host state.

        An old native bridge never calls this optional method. A new bridge
        checks the full width sequence before any graph/halo preparation.
        Explicit device storage and standalone callbacks keep the old route.
        """
        if type(abi) is not int or abi != 1:
            raise ValueError("Unsupported native multilayer boundary ABI")
        widths = tuple(exchange_widths)
        if (any(type(width) is not int or width < 1 for width in widths)
                or widths != tuple(self.exchange_widths)):
            raise ValueError("Native multilayer projected widths disagree with the checkpoint")
        enabled = (self.execution_profile == "capacity" and self.kind == "ordinary"
                   and self.depth >= 3 and self.__dict__.get("_domain_capacity", False)
                   and self.__dict__.get("_native_capacity_control", False)
                   and self._capacity_state_request in ("host", "auto"))
        self._native_multilayer_boundary = bool(enabled)
        return self._native_multilayer_boundary

    def _uses_native_domain_budget(self):
        return (self.__dict__.get("_native_capacity_control", False)
                and self.__dict__.get("_domain_capacity", False)
                and (self.depth == 2 or self.__dict__.get("_native_multilayer_boundary", False)))

    def prefers_host_topology(self):
        """Let negotiated native LAMMPS bound topology-export scratch."""
        policy = os.environ.get("HPX_LAMMPS_TOPOLOGY", "auto")
        if policy not in ("auto", "device"):
            raise ValueError("HPX_LAMMPS_TOPOLOGY must be auto or device")
        return (policy == "auto" and self.execution_profile == "capacity"
                and (self.depth == 2 or self.__dict__.get("_native_multilayer_boundary", False)) and
                (not self._domain_capacity or self.__dict__.get("_native_capacity_control", False)))

    def enable_native_host_topology(self):
        """Opt native LAMMPS into streamed host preparation explicitly.

        Standalone capacity callers keep their established device preparation
        until the native bridge negotiates this capability. Receiving CPU
        tensors alone therefore cannot change the PT reference schedule. The
        native bridge also prepares cell-determinant resources on its calling
        thread before graph/page allocations and their memory-budget query.
        """
        self._native_host_topology = self.prefers_host_topology()
        # Native D>=3 single-rank calls export device topology even in auto.
        self._native_single_rolling = self.__dict__.get("_auto_single_rolling", False)
        self._native_wide_prefix = self.__dict__.get("_auto_wide_prefix", False)
        inner = self.__dict__.get("_capacity_backend")
        if inner is not None:
            default_incidence = "stable" if self.__dict__.get("kind") == "mh1" else "torch"
            page_incidence = os.environ.get("HPX_NATIVE_PAGE_CSR", default_incidence)
            if page_incidence not in ("torch", "stable"):
                raise ValueError("HPX_NATIVE_PAGE_CSR must be torch or stable")
            inner._native_page_incidence_backend = (page_incidence
                if self._native_host_topology and self.depth == 2 else "torch")
        target = self.__dict__.get("device")
        if (target is not None and torch.device(target).type == "cuda"
                and not self.__dict__.get("_native_linalg_prepared", False)):
            target = torch.device(target)
            with torch.no_grad(), torch.cuda.device(target):
                stream = torch.cuda.default_stream(target)
                with torch.cuda.stream(stream):
                    # Match the real FP64 [1,3,3] cell.det() backend without
                    # evaluating model weights or changing the physical cell.
                    identity = torch.eye(3, device=target, dtype=torch.float64).reshape(1,3,3)
                    identity.det()
                    stream.synchronize()
            self._native_linalg_prepared = True
            if os.environ.get("MFF_DEBUG_BUNDLE") is not None:
                print("[HPX_NATIVE_LINALG_PREPARED] " + json.dumps(dict(
                    device=str(target),dtype="float64",shape=[1,3,3])),file=sys.stderr,flush=True)
        return self._native_host_topology

    def begin_native_topology_rebuild(self):
        """Release the old graph before native allocates its host replacement.

        The bridge completes both CUDA producers before entering this hook.
        Frozen models and fitted coefficient banks survive; graph, tile and
        workspace references do not. Standalone and device routes are inert.
        """
        if (not self.__dict__.get("_native_host_topology", False)
                or self.execution_profile != "capacity"
                or not (self.depth == 2 or self.__dict__.get("_native_multilayer_boundary", False))
                or self._domain_capacity and not self.__dict__.get("_native_capacity_control", False)):
            return
        self._native_single_direct = None
        self._auto_complete_admission = None
        self._capacity_plan = self._capacity_pending = None
        self.graph = None
        self._domain_topology_dirty = True
        inner = self._capacity_backend
        reuse = inner._release_domain_plan(force=True)
        if reuse is not None:
            inner._capacity_reuse = reuse
        inner._capacity_active_tile = None
        if inner.kind == "ordinary":
            # Exact fallback plans can cache a tile graph for stress reduction
            # and species packing. Retain their prepared coefficients, but not
            # graph-specific caches, including those in the direct-plan chain.
            plan = inner.plan
            while plan is not None:
                plan._virial_cache = None
                plan._packed_species_rows_cache = None
                plan = getattr(plan, "_direct_plan", None)

    def select_native_periodic_topology(self, atoms, half_bonds):
        """Choose the export placement from the complete native neighbor list.

        The bridge calls this after retiring the old graph and counting all
        skin-list half bonds, but before allocating their host/device payload.
        Only a budgeted single-rank ordinary D2 auto graph can bypass pages.
        Every rebuild redoes admission; explicit page bounds and MPI are inert.
        """
        self._native_single_direct = None
        if not (self.requested_execution_profile == "auto"
                and self.execution_profile == "capacity" and self.kind == "ordinary"
                and self.depth == 2 and self.device.type == "cuda"
                and self.__dict__.get("_native_host_topology", False)
                and not self._domain_capacity and self.capacity_topology == "cuda"
                and not self._capacity_bounds_explicit):
            return True
        mode = os.environ.get("HPX_NATIVE_SINGLE_DIRECT", "1")
        if mode not in ("0", "1"):
            raise ValueError("HPX_NATIVE_SINGLE_DIRECT must be 0 or 1")
        if mode == "0":
            return True
        if type(atoms) is not int or type(half_bonds) is not int or atoms < 1 or half_bonds < 0:
            raise ValueError("Native topology counts must be positive atoms and nonnegative half bonds")
        inner = self._capacity_backend
        if self.graph is not None or inner.graph is not None:
            # No admission against an incompletely retired preceding graph.
            return True
        from ..hp.native_ordinary_pages import native_ordinary_pages

        budget = native_ordinary_pages(inner, atoms=atoms, edges=half_bonds,
            nominal_owners=self.capacity_tile_atoms, nominal_limit=self.capacity_max_tile_atoms)
        if budget is None or not budget.diagnostics["direct_block_admitted"]:
            return True
        self._native_single_direct = (atoms, half_bonds)
        self._native_capacity_budget = dict(budget.diagnostics, route="direct",
            tiles=1, topology_storage="device", topology_backend="cuda_native_direct",
            planned_peak_bytes=budget.diagnostics["direct_peak_bytes"], cache_enabled=False)
        if os.environ.get("MFF_DEBUG_BUNDLE") is not None:
            print("[HPX_NATIVE_SINGLE_DIRECT] " + json.dumps(self._native_capacity_budget),
                  file=sys.stderr, flush=True)
        return False

    def configure_native_adjacency_retirement(self, adjacency_bytes, native_rows, rank=0):
        """Accept a native-exclusive adjacency lease without changing routing.

        Only the new bridge calls this after checking list ownership and an
        activation mode. Default admission requires a projected rank field to
        exceed the entire GPU for either host or automatic storage. Explicit 1
        retains small/empty host diagnostics; auto always needs the same proof.
        The original collective storage policy still makes the final decision.
        """
        if not (self.execution_profile == "capacity"
                and (self.depth == 2 or self.__dict__.get("_native_multilayer_boundary", False))
                and self.__dict__.get("_domain_capacity", False)
                and self.__dict__.get("_native_capacity_control", False)
                and self.__dict__.get("_native_host_topology", False)):
            return False
        from ..hp.native_adjacency_lease import (
            NativeAdjacencyLease, adjacency_activation_mode, auto_state_requires_host)

        activation = adjacency_activation_mode(os.environ.get("HPX_NATIVE_RETIRE_ADJACENCY"))
        if activation == "disabled":
            return False
        requested = self.__dict__.get("_capacity_state_request")
        qualification = dict(requested_state_storage=requested, activation_mode=activation)
        if requested == "host" and self.capacity_state_storage == "host":
            qualification["reason"] = "explicit_host_state"
        elif requested != "auto":
            return False
        if activation == "default" or requested == "auto":
            graph = self.__dict__.get("graph")
            if graph is None:
                return False
            nodes = int(graph.num_atoms)
            if nodes <= 0:
                return False
            width = int(max(self.exchange_widths))
            total = int(torch.cuda.get_device_properties(self.device).total_memory)
            if not auto_state_requires_host(nodes, width, total):
                return False
            qualification.update(reason="rank_field_exceeds_entire_device",
                                 rank_nodes=nodes, feature_width=width,
                                 minimum_device_field_bytes=4 * nodes * width,
                                 device_total_bytes=total)

        if type(rank) is not int or rank < 0:
            raise ValueError("Native adjacency rank must be a nonnegative integer")
        self._native_adjacency_lease = NativeAdjacencyLease(adjacency_bytes, native_rows)
        self._native_adjacency_rank = rank
        self._native_adjacency_state_qualification = qualification
        return True

    def finish_native_adjacency_retirement(self):
        """Retire the GPU page only after the bridge consumed all outputs.

        The CPU controller/topology survives.  Direct and isolated/short-bond
        fallbacks reset their topology flag as well, so their next invocation
        must recreate its device graph.  Model coefficients survive unchanged.
        """
        lease = self.__dict__.get("_native_adjacency_lease")
        if lease is None:
            raise RuntimeError("Native adjacency handoff has no negotiated lease")
        from ..hp.native_adjacency_lease import (
            NativeAdjacencyHandoffExhausted, handoff_native_adjacency)

        with torch.cuda.device(self.device):
            # Covers the returned force.float() conversion too.  Its native
            # consumers and references have already completed in the bridge.
            torch.cuda.current_stream(self.device).synchronize()
            inner = self._capacity_backend
            controller = self._capacity_plan
            route = ("empty" if controller is None else
                     "direct" if getattr(controller, "_direct_topology_active", False) else "paged")
            reuse = inner._release_domain_plan(force=True)
            if reuse is not None:
                inner._capacity_reuse = reuse
            inner._capacity_active_tile = None
            inner.exchange = None
            if controller is not None:
                controller._direct_topology_active = False
            if inner.kind == "ordinary":
                plan = inner.plan
                while plan is not None:
                    plan._virial_cache = None
                    plan._packed_species_rows_cache = None
                    plan = getattr(plan, "_direct_plan", None)
            # Do not retain a local alias to any previous graph/workspace.
            del reuse
            try:
                receipt = handoff_native_adjacency(self.device, lease)
            except NativeAdjacencyHandoffExhausted as error:
                receipt = error.receipt
                receipt.update(route=route, active_page_retired=True, rank=self._native_adjacency_rank,
                               activation_mode=self._native_adjacency_state_qualification["activation_mode"],
                               state_qualification=self._native_adjacency_state_qualification)
                self._native_adjacency_handoff = receipt
                print("[HPX_NATIVE_ADJACENCY_HANDOFF] " + json.dumps(receipt), file=sys.stderr, flush=True)
                raise
        receipt.update(route=route, active_page_retired=True, rank=self._native_adjacency_rank,
                       activation_mode=self._native_adjacency_state_qualification["activation_mode"],
                       state_qualification=self._native_adjacency_state_qualification)
        self._native_adjacency_handoff = receipt
        print("[HPX_NATIVE_ADJACENCY_HANDOFF] " + json.dumps(receipt), file=sys.stderr, flush=True)

    @torch.no_grad()
    def set_topology(self, numbers, source, receiver, lattice, owned_count=-1, *, capacity_layer_atoms=None):
        if torch.is_autocast_enabled("cuda"):
            raise ValueError("FP32 inference requires CUDA autocast disabled")
        self._auto_complete_admission = None
        if self.execution_profile == "speed" and self.kind == "ordinary" and self.native is not None:
            self.native._c64_spec = self.native._c64_first = None
            self.native._ordinary_receiver_specs = {}
            self.native._ordinary_forward_specs = {}
        if owned_count < -1 or owned_count > numbers.numel():
            raise ValueError("Invalid local atom count")
        if capacity_layer_atoms is not None:
            boundary_prefix = bool(getattr(self.feature_exchange, "capacity_boundary_prefix", False))
            if (self.execution_profile != "speed" or (self.feature_exchange is not None and not boundary_prefix)
                    or self.kind not in ("ordinary", "omat", "mh1") or self.depth != 2
                    or len(capacity_layer_atoms) != 2
                    or any(type(count) is not int for count in capacity_layer_atoms)
                    or not 0 < capacity_layer_atoms[1] <= capacity_layer_atoms[0] <= numbers.numel()
                    or capacity_layer_atoms[1] != owned_count):
                raise ValueError("Invalid two-layer capacity prefixes")
        if self.execution_profile == "capacity":
            if not self._domain_capacity and owned_count not in (-1, numbers.numel()):
                raise ValueError("Capacity inference requires a complete single-rank graph")
            self._capacity_owned_count = numbers.numel() if owned_count < 0 else owned_count
            direct = self.__dict__.get("_native_single_direct")
            if direct is not None:
                if (direct != (numbers.numel(), source.numel())
                        or any(value.device != self.device for value in (numbers, source, receiver, lattice))):
                    raise ValueError("Native direct topology differs from its admitted device graph")
                inner = self._capacity_backend
                inner._capacity_bounded = False
                inner.set_topology(numbers, source, receiver, lattice, owned_count)
                self.graph = inner.graph
                self._capacity_plan = self._capacity_pending = None
                return
            if self._domain_capacity and self.capacity_topology != "cuda":
                raise ValueError("Distributed capacity currently requires CUDA topology construction")
            self._capacity_plan = self._capacity_pending = None
            self._domain_topology_dirty = True
            if not self._domain_capacity and self.kind == "ordinary" and self.depth >= 3:
                self._native_capacity_budget = None
            # A rebuild must not retain the previous tile's graph/workspace
            # beside the new graph. Preserve only fitted immutable banks.
            inner = self._capacity_backend
            if (self.capacity_topology == "cuda" and
                    (self.__dict__.get("_native_host_topology", False) and source.device.type == "cpu"
                     or self._uses_native_domain_budget()
                     or self.requested_execution_profile == "auto" and not self._domain_capacity
                        and self.kind == "ordinary" and self.depth >= 3)):
                reuse = inner._release_domain_plan(force=True)
                if reuse is not None:
                    inner._capacity_reuse = reuse
                inner._capacity_active_tile = None
            if self.capacity_topology == "cuda":
                from ..hp.capacity import _HalfGraph

                self.graph = _HalfGraph(numbers.cpu(), source.cpu(), receiver.cpu(), lattice.cpu())
                # Negotiated MPI pages consume the canonical CPU topology. Do
                # not retain or re-upload an entire rank's edge scratch.
                self._capacity_pending = ((self.graph._source, self.graph._receiver, self.graph._lattice)
                    if self._uses_native_domain_budget()
                    else (source, receiver, lattice))
            else:
                self.graph = PeriodicGraph._from_single_cell_half_bonds(
                    numbers.cpu(), source.cpu(), receiver.cpu(), lattice.cpu())
            return
        reuse = self._release_domain_plan(force=getattr(self, "_capacity_bounded", False))
        if reuse is None:
            reuse = self.__dict__.pop("_capacity_reuse", None)
        incidence_options = {}
        if (self.kind == "omat" and getattr(self,"_capacity_bounded",False)
                and self.__dict__.get("_native_page_incidence_backend","torch") != "torch"):
            incidence_options["incidence_backend"] = self._native_page_incidence_backend
        elif (self.kind == "mh1" and getattr(self,"_capacity_bounded",False)
                and self.__dict__.get("_native_page_incidence_backend","torch") == "stable"):
            # MH-1 builds its own blocked directed/source CSR below. It never
            # reads the generic interleaved CSR of this geometry/species graph.
            incidence_options["with_incidence"] = False
        graph = PeriodicGraph._from_single_cell_half_bonds(numbers, source, receiver, lattice, **incidence_options)
        if capacity_layer_atoms is not None:
            graph._capacity_layer_atoms = tuple(capacity_layer_atoms)
            if self.kind == "ordinary":
                first, core = capacity_layer_atoms
                invalid = ((source < core) & (receiver >= first)) | ((receiver < core) & (source >= first))
                if bool(invalid.any()):
                    raise ValueError("Capacity layer prefix omits an owner message neighbor")
                if not boundary_prefix:
                    from .layer_prefix import DependencyPrefix

                    graph._capacity_exchange = DependencyPrefix(first)
        self.owned_mask = (None if owned_count < 0 or owned_count == graph.num_atoms else
                           torch.arange(graph.num_atoms, device=graph.device) < owned_count)
        if self.feature_exchange is not None:
            from .ghost_features import DomainExchange, owned_pointer

            graph._owned_nodes = (capacity_layer_atoms[0] if capacity_layer_atoms is not None
                                  else graph.num_atoms if owned_count < 0 else owned_count)
            # Message primals only feed owner node updates. Keep the original
            # full CSR for final force collection, including ghost forces.
            if graph._pointer is not None:
                graph._message_pointer = owned_pointer(graph._pointer, graph._owned_nodes)
            self.exchange = DomainExchange(self.feature_exchange, graph._owned_nodes)
        # Preserve -1 versus an explicit all-owner count across species binds.
        # The latter can still be a bounded page without any halo atoms.
        graph._topology_owned_count = owned_count
        graph._frozen_local = (
            self.feature_exchange is None and self.owned_mask is None
            and capacity_layer_atoms is None
            and (owned_count < 0 or not getattr(self, "_capacity_bounded", False))
        )
        self.graph = graph
        offsets = torch.tensor([self.offsets[z] for z in graph._species],
                               device=numbers.device, dtype=torch.float64)
        self.atom_offsets = offsets[graph._node_type]
        selected = self.atom_offsets if self.owned_mask is None else self.atom_offsets * self.owned_mask
        self.total_offset = selected.sum().item()
        if self.kind == "omat":
            from .omat_inference import OMatInference

            self.plan = (OMatInference(self.model, graph, **self.options, _reuse=reuse) if self.plan is None else
                         self.plan.with_graph(graph))
        elif self.kind == "mh1":
            from .mh1_inference._schedule import make_hpx_mh1
            from .mh1_inference.half_bonds import HalfBonds

            half = HalfBonds.__new__(HalfBonds)
            half.representatives = torch.arange(graph.num_bonds, device=graph.device)
            half.edges = torch.stack((source, receiver))
            half.gather = half.representatives.repeat(2)
            half.parity = torch.cat((torch.ones_like(source), -torch.ones_like(source))).float()[:, None]
            native_numbers = self.model.native.atomic_numbers.tolist()
            elements, _ = graph._model_species(native_numbers)
            species = graph._native_model_types(elements)
            src, dst, _ = graph._directed()
            data = dict(positions=torch.empty(graph.num_atoms, 3, device=graph.device, dtype=torch.float64),
                node_attrs=torch.nn.functional.one_hot(species, len(native_numbers)).float(),
                edge_index=torch.stack((src, dst)),
                shifts=torch.zeros(src.numel(), 3, device=graph.device, dtype=torch.float64))
            data["owned_nodes"] = getattr(graph, "_owned_nodes", graph.num_atoms)
            data["_frozen_local"] = graph._frozen_local
            if capacity_layer_atoms is not None:
                data["_capacity_layer_atoms"] = tuple(capacity_layer_atoms)
            self._mh1_plan = make_hpx_mh1(self.model, data, half, min_bond_A=self.lower,
                                          radial_bank=self.radial_bank,
                                          reuse=self._mh1_plan if reuse is None else reuse)
        if os.environ.get("MFF_DEBUG_BUNDLE") is not None:
            info = dict(model_kind=self.kind, depth=self.depth, atoms=graph.num_atoms,
                        owned_atoms=graph.num_atoms if owned_count < 0 else owned_count,
                        half_bonds=graph.num_bonds, radial_lower_A=self.lower,
                        feature_exchange=self.feature_exchange is not None,
                        feature_widths=self.exchange_widths,
                        dynamic_execution=True, energy_accumulation="float64 including ZBL")
            info["incidence_preparation"] = dict(graph._incidence_preparation)
            if self.kind == "omat":
                info.update(self.plan.diagnostics())
            elif self.kind == "mh1":
                info.update(plan=type(self._mh1_plan).__name__,
                            full_radial_bank=bool(self._mh1_plan.layers[0].full),
                            radial_intervals=self._mh1_plan.intervals,
                            node_page=self._mh1_plan.node_stages[0].page)
            else:
                info.update(plan=type(self.native).__name__,
                            channel_projection=self.channel_projection,
                            degree_workspace_requested=self.degree_workspace_requested,
                            degree_workspace=bool(self.native._degree_workspaces),
                            receiver_workspace=self.native.receiver_workspace,
                            compact_receivers=self.native.compact_receivers_enabled(
                                graph, getattr(graph, "_capacity_exchange", self.exchange)))
            print("[USER-MFFTORCH] execution plan " + json.dumps(info, sort_keys=True),
                  file=sys.stderr, flush=True)

    def _prepare_domain_budget(self, nodes, owned):
        """Negotiate one common D2 storage plan, including ranks with no owners.

        Every full native invocation first enters the same integer collective.
        Only a global topology/plan change captures the LAMMPS boundary lists
        and negotiates effective bounds. Thus an empty or unchanged local rank
        cannot enter a feature exchange while another rank is still preparing.
        """
        if self.__dict__.get("_native_multilayer_boundary", False):
            return self._prepare_multilayer_budget(nodes, owned)
        if not (self.__dict__.get("_native_capacity_control", False) and self._domain_capacity and self.depth == 2):
            return
        inner = self._capacity_backend
        ordinary_eligible = False
        ordinary_deferred = False
        if inner.kind == "ordinary":
            from ..hp.ordinary_page_budget import ordinary_page_budget_metadata

            ordinary_deferred = (inner.native.receiver_workspace != "full"
                and os.environ.get("HPX_MPI_DEFER_FIRST_READOUT", "1") == "1")
            # A shape-only probe precedes any topology scan or new control
            # request. Unsupported schemas retain their established protocol.
            ordinary_eligible = ordinary_page_budget_metadata(inner,
                rank_half_edges=0,max_degree=0,packet_rows=0,send_rows=0,
                defer_first_readout=ordinary_deferred) is not None
        dirty = bool(self._domain_topology_dirty or self._domain_empty_nodes != nodes
                     or self.__dict__.get("_domain_last_owned") != owned
                     or owned and self._capacity_plan is None)
        request = [-71001, int(dirty)]
        if inner.kind == "ordinary":
            request.extend((int(ordinary_eligible),-int(ordinary_eligible)))
        rebuild = self.feature_exchange(torch.tensor(request, dtype=torch.int64), False)
        if inner.kind == "ordinary" and int(rebuild[2]) != -int(rebuild[3]):
            raise ValueError("All MPI ranks must agree on the ordinary page-budget schema")
        if not bool(rebuild[1]):
            return
        from ..hp.domain_capacity_budget import domain_capacity_bounds, native_device_pair_budget_fields
        from ..hp.native_capacity_budget import cuda_memory_snapshot, NativeCapacityBudgetExhausted

        # All ranks retire the previous page workspace before the byte query,
        # even if just one of their neighbor lists changed.
        self._capacity_plan = None
        reuse = inner._release_domain_plan(force=True)
        if reuse is not None:
            inner._capacity_reuse = reuse
        inner._capacity_active_tile = None
        if owned:
            self._capacity_pending = (self.graph._source, self.graph._receiver, self.graph._lattice)
        boundary = self.feature_exchange(torch.tensor([-71002], dtype=torch.int64), False)
        if boundary.device.type != "cpu" or boundary.dtype != torch.int64 or boundary.ndim != 1:
            raise ValueError("Native domain transport returned invalid boundary row IDs")
        self._domain_boundary_nodes = boundary
        scalar_width = inner.native.channels if inner.kind == "ordinary" else 0
        memory = cuda_memory_snapshot(self.device)
        budget_options = dict(
            num_atoms=int(nodes), owned_atoms=int(owned), feature_width=int(self.exchange_widths[0]),
            boundary_rows=int(boundary.numel()), scalar_width=int(scalar_width),
            bounds_explicit=self._capacity_bounds_explicit,
            memory_snapshot=memory)
        # This read-only control adds no MPI collective. All architectures can
        # acquire late Kokkos Pair buffers, even those using the legacy page
        # policy. The ordinary topology scan below remains schema-specific.
        transport = self.feature_exchange(torch.tensor([-71003], dtype=torch.int64), False)
        if (transport.device.type != "cpu" or transport.dtype != torch.int64
                or transport.ndim != 1 or transport.numel() not in (5,10)):
            raise ValueError("Native domain transport returned invalid packet dimensions")
        transport_values = list(map(int,transport.tolist()))
        packet_rows,send_rows,rows,rank_owned,rank_nodes = transport_values[:5]
        if ((rows,rank_owned,rank_nodes) != (boundary.numel(),owned,nodes)
                or packet_rows < 0 or not 0 <= send_rows <= rows):
            raise ValueError("Native packet dimensions do not match the current domain")
        private_options,transport_budget = native_device_pair_budget_fields(
            transport_values,feature_width=budget_options["feature_width"])
        budget_options.update(private_options)
        if ordinary_eligible:
            half_edges = max_degree = 0
            if owned:
                source, receiver = self.graph._source, self.graph._receiver
                half_edges = source.numel()
                # Sum incidence counts without ever materializing a 2E endpoint
                # array. The canonical topology lives on CPU at this boundary.
                degree = torch.bincount(source, minlength=nodes)
                degree.add_(torch.bincount(receiver, minlength=nodes))
                max_degree = int(degree.max()) if nodes else 0
                del degree
            degree_bound = self.feature_exchange(torch.tensor([-71001,max_degree], dtype=torch.int64), False)
            max_degree = int(degree_bound[1])
            ordinary_page = ordinary_page_budget_metadata(inner,
                rank_half_edges=half_edges, max_degree=max_degree,
                packet_rows=packet_rows, send_rows=send_rows,
                defer_first_readout=ordinary_deferred)
            if ordinary_page is None:
                raise RuntimeError("The ordinary page-budget schema changed during preparation")
            budget_options["ordinary_page"] = ordinary_page
        _, _, storage, _ = domain_capacity_bounds(
            self.capacity_tile_atoms, self.capacity_max_tile_atoms,
            state_storage=self._capacity_state_request, **budget_options)
        mode = {"auto": 0, "host": 1, "device": 2}[self._capacity_state_request]
        choice = self.feature_exchange(torch.tensor(
            [-71001, int(storage == "host"), mode, -mode], dtype=torch.int64), False)
        if int(choice[2]) != -int(choice[3]):
            raise ValueError("All MPI ranks must request the same capacity state-storage mode")
        selected = "host" if bool(choice[1]) else "device"
        # Recompute the page budget for the agreed storage. A rank which first
        # preferred device state must not constrain a host bank using its old
        # full-rank device-field allowance.
        owners, maximum, _, budget = domain_capacity_bounds(
            self.capacity_tile_atoms, self.capacity_max_tile_atoms,
            state_storage=selected, **budget_options)
        bounds = self.feature_exchange(torch.tensor(
            [-71001, -owners, -maximum, int(budget["budget_exhausted"])], dtype=torch.int64), False)
        if bool(bounds[3]):
            budget["reason"] = "native_capacity_budget_exhausted"
            raise NativeCapacityBudgetExhausted(budget)
        self._domain_selected_storage = selected
        self._domain_tile_atoms, self._domain_max_tile_atoms = -int(bounds[1]), -int(bounds[2])
        budget.update(requested_state_storage=self._capacity_state_request,
                      interlayer_state_storage=selected,
                      effective_tile_atoms=self._domain_tile_atoms,
                      effective_max_tile_atoms=self._domain_max_tile_atoms,
                      collective_selection=True,native_device_private_transport=transport_budget,
                      native_packet_rows=packet_rows,native_send_rows=send_rows)
        self._domain_budget = budget
        self._domain_topology_dirty = False
        self._domain_empty_nodes = nodes
        self._domain_last_owned = owned
        if (os.environ.get("MFF_DEBUG_BUNDLE") is not None
                or os.environ.get("HPX_CAPACITY_BUILD_TRACE") == "1"):
            print("[HPX_DOMAIN_CAPACITY_BUDGET] " + json.dumps(budget), file=sys.stderr, flush=True)

    def _prepare_multilayer_budget(self, nodes, owned):
        """Agree host/device and page bounds before F1, also on empty ranks."""
        dirty = bool(self._domain_topology_dirty or self._domain_empty_nodes != nodes
                     or self._domain_last_owned != owned or owned and self._capacity_plan is None)
        schedule = {"prefix": 0, "layer_checkpoint": 1, "layer_rolling": 2}[self.capacity_multilayer_schedule]
        rebuild = self.feature_exchange(torch.tensor(
            [-71001, int(dirty), schedule, -schedule], dtype=torch.int64), False)
        if int(rebuild[2]) != -int(rebuild[3]):
            raise ValueError("MPI ranks must select the same multilayer page schedule")
        if not bool(rebuild[1]):
            return
        from ..hp.multilayer_capacity_budget import multilayer_capacity_bounds, multilayer_direct_budget_metadata
        from ..hp.native_capacity_budget import cuda_memory_snapshot, NativeCapacityBudgetExhausted
        from ..hp.inference_policy import capacity_options

        inner = self._capacity_backend
        self._capacity_plan = None
        reuse = inner._release_domain_plan(force=True)
        if reuse is not None:
            inner._capacity_reuse = reuse
        inner._capacity_active_tile = None
        if owned:
            self._capacity_pending = (self.graph._source, self.graph._receiver, self.graph._lattice)
        boundary = self.feature_exchange(torch.tensor([-71002], dtype=torch.int64), False)
        if boundary.device.type != "cpu" or boundary.dtype != torch.int64 or boundary.ndim != 1:
            raise ValueError("Native multilayer transport returned invalid boundary IDs")
        transport = self.feature_exchange(torch.tensor([-71003], dtype=torch.int64), False)
        if (transport.device.type != "cpu" or transport.dtype != torch.int64 or transport.ndim != 1
                or transport.numel() not in (5, 10)):
            raise ValueError("Native multilayer transport returned invalid packet dimensions")
        values = list(map(int, transport.tolist()))
        packet, send, rows, rank_owned, rank_nodes = values[:5]
        if (any(value < 0 for value in values) or (rows, rank_owned, rank_nodes) != (boundary.numel(), owned, nodes)
                or not 0 <= send <= rows or send and not packet):
            raise ValueError("Native multilayer packet dimensions disagree with the rank graph")
        halo = self.feature_exchange(torch.tensor([-71005], dtype=torch.int64), False)
        if (halo.device.type != "cpu" or halo.dtype != torch.int64
                or halo.ndim != 1 or halo.numel() != 3):
            raise ValueError("Native multilayer transport returned invalid halo-plan dimensions")
        total_send, total_receive, send_packets = map(int, halo.tolist())
        native = inner.native
        geometry = os.environ.get("HPX_CAPACITY_ROLLING_CACHE_GEOMETRY", "1")
        if geometry not in ("0", "1"):
            raise ValueError("HPX_CAPACITY_ROLLING_CACHE_GEOMETRY must be 0 or 1")
        options = dict(num_atoms=int(nodes), owned_atoms=int(owned),
            widths=tuple(map(int, self.exchange_widths)),
            message_widths=tuple(int(c.input_size) for c in native.circuits),
            state_widths=tuple(int(m.output_size) for m in native.product_maps),
            boundary_rows=int(boundary.numel()), packet_rows=packet, send_rows=send,
            total_send_rows=total_send, total_receive_rows=total_receive, send_packets=send_packets,
            rank_half_edges=0 if not owned else int(self.graph._source.numel()),
            angular_size=(native.degree+1)**2, schedule=self.capacity_multilayer_schedule,
            bounds_explicit=self._capacity_bounds_explicit, memory_snapshot=cuda_memory_snapshot(self.device),
            cache_geometry=geometry == "1", private_device_route=len(values) == 5 or bool(values[5]),
            direct_metadata=multilayer_direct_budget_metadata(inner),
            release_adjoint_scratch=os.environ.get("ICTC_HP_RELEASE_ADJOINT_SCRATCH", "1") == "1")
        _, _, storage, _ = multilayer_capacity_bounds(self.capacity_tile_atoms, self.capacity_max_tile_atoms,
            state_storage=self._capacity_state_request, **options)
        mode = {"auto": 0, "host": 1, "device": 2}[self._capacity_state_request]
        choice = self.feature_exchange(torch.tensor(
            [-71001, int(storage == "host"), mode, -mode], dtype=torch.int64), False)
        if int(choice[2]) != -int(choice[3]):
            raise ValueError("MPI ranks must request the same multilayer state storage")
        selected = "host" if bool(choice[1]) else "device"
        owners, maximum, _, budget = multilayer_capacity_bounds(
            self.capacity_tile_atoms, self.capacity_max_tile_atoms, state_storage=selected, **options)
        bounds = self.feature_exchange(torch.tensor(
            [-71001, -owners, -maximum, int(budget["budget_exhausted"])], dtype=torch.int64), False)
        if bool(bounds[3]):
            budget["reason"] = "native_multilayer_budget_exhausted"
            raise NativeCapacityBudgetExhausted(budget)
        # This new opcode is used only after the optional deep bridge handshake.
        # It must precede all model feature calls, including direct/fallback.
        self.feature_exchange(torch.tensor([-71004, int(selected == "host")], dtype=torch.int64), False)
        self._domain_selected_storage = selected
        self._domain_boundary_nodes = boundary
        self._domain_transport_storage = selected
        self._domain_transport_pending = selected == "host"
        # Explicit per-rank pages may intentionally differ. Layer boundaries
        # are collective; the number and size of independent owner pages are
        # not. A locally admitted complete block also retains its nominal
        # bounds: it has no paged rolling state, and its independent full-model
        # peak was already checked. Every rank still enters the same F/R ABI.
        self._domain_tile_atoms, self._domain_max_tile_atoms = (
            (owners, maximum) if self._capacity_bounds_explicit or budget["direct_block_admitted"]
            else (-int(bounds[1]), -int(bounds[2])))
        self._capacity_options = capacity_options(distributed=True, topology=self.capacity_topology,
            schedule=self.capacity_multilayer_schedule, storage=selected)
        if selected == "host" and self.capacity_multilayer_schedule == "layer_rolling":
            self._capacity_options["host_rank_device"] = budget["host_rank_workspace"] == "device"
            self._capacity_options["host_owner_device"] = budget["host_owner_workspace"] == "device"
        budget.update(requested_state_storage=self._capacity_state_request,
            effective_tile_atoms=self._domain_tile_atoms, effective_max_tile_atoms=self._domain_max_tile_atoms,
            collective_selection=True, native_transport_metadata=values,
            multilayer_feature_carrier="cpu_boundary" if selected == "host" else "device_full_rank",
            native_halo_plan_metadata=[total_send,total_receive,send_packets])
        self._domain_budget = budget
        self._domain_topology_dirty = False
        self._domain_empty_nodes, self._domain_last_owned = nodes, owned
        if os.environ.get("MFF_DEBUG_BUNDLE") is not None or os.environ.get("HPX_CAPACITY_BUILD_TRACE") == "1":
            print("[HPX_DOMAIN_CAPACITY_BUDGET] " + json.dumps(budget), file=sys.stderr, flush=True)

    def _domain_fallback(self, positions=None, cell=None):
        """Agree on the existing exact fallback before any compact feature swap."""
        if self._domain_selected_storage != "host":
            return False
        reason = (self._capacity_plan._fallback_reason(positions, cell)
                  if positions is not None else None)
        collective = self.feature_exchange(torch.tensor([-71001, int(reason is not None)], dtype=torch.int64), False)
        fallback = bool(collective[1])
        if self._capacity_plan is not None:
            self._capacity_plan._collective_fallback = (
                reason or "collective_exact_fallback" if fallback else None)
        return fallback

    def _handoff_domain_allocator(self):
        if self._domain_budget is None:
            return
        from ..hp.domain_capacity_budget import domain_allocator_handoff

        self._native_allocator_handoff = domain_allocator_handoff(
            self.device, self._domain_budget, debug=bool(os.environ.get("MFF_DEBUG_BUNDLE")))
        if self._native_allocator_handoff is not None and os.environ.get("MFF_DEBUG_BUNDLE") is not None:
            print("[HPX_NATIVE_ALLOCATOR_HANDOFF] " + json.dumps(self._native_allocator_handoff),
                  file=sys.stderr, flush=True)

    def _select_multilayer_host_workspace(self):
        """Use prepared page sizes to retain the largest fitting CUDA window.

        Host ranks share the same CPU boundary ABI regardless of their local
        window tier. This selection needs no additional collective or page
        build and runs before the first neural page allocates its fields.
        """
        plan = self._capacity_plan
        if (not self._native_multilayer_boundary or self._domain_selected_storage != "host"
                or self.capacity_multilayer_schedule != "layer_rolling" or plan.direct
                or not plan.owned or not plan.pages):
            return
        from ..hp.multilayer_capacity_budget import (
            multilayer_direct_budget_metadata, multilayer_host_workspace_tier)
        from ..hp.native_capacity_budget import cuda_memory_snapshot

        metadata = multilayer_direct_budget_metadata(self._capacity_backend)
        if metadata is None:
            return
        memory = cuda_memory_snapshot(self.device)
        unused = max(0, memory.torch_reserved_bytes-memory.torch_allocated_bytes)
        reusable = min(memory.total_bytes, memory.driver_free_bytes+unused)
        common = (self._domain_budget["future_output_bytes"]
                  + self._domain_budget["native_scratch_bytes"]+self._domain_budget["headroom_bytes"])
        tier = multilayer_host_workspace_tier(metadata,
            page_nodes=max(int(page.nodes.numel()) for page in plan.pages),
            page_owners=max(page.core for page in plan.pages),
            page_edges=max(int(page.source.numel()) for page in plan.pages),
            chunk_owners=min(plan.tile_atoms, plan.owned),
            num_atoms=plan.graph.num_atoms, owned_atoms=plan.owned, widths=plan.widths,
            angular_size=(self._capacity_backend.native.degree+1)**2,
            available_bytes=max(0, reusable-common))
        if tier is None:
            return
        plan.host_rank_device = tier["tier"] == "rank_device"
        plan.host_owner_device = tier["tier"] == "owner_device"
        retained = (tier["rank_window_bytes"] if plan.host_rank_device else
                    tier["owner_window_bytes"] if plan.host_owner_device else 0)
        self._domain_budget.update(host_workspace_post_plan=tier,
            host_rank_workspace="device" if plan.host_rank_device else "host",
            host_owner_workspace="device" if plan.host_owner_device else "host",
            retained_device_state_bytes=retained,
            available_working_bytes=max(0, reusable-common-retained),
            host_rank_device_window_bytes=tier["rank_window_bytes"] if plan.host_rank_device else 0,
            host_owner_device_window_bytes=tier["owner_window_bytes"] if plan.host_owner_device else 0,
            host_owner_device_policy="prepared page/chunk payload and current available CUDA bytes",
            host_field_scope=("current full-rank p/cotangent on CUDA; early checkpoints and native carrier on CPU"
                if plan.host_rank_device else "full-rank p/cotangent and native carrier on CPU; optional CUDA owner window"),
            host_full_rank_projection_cuda_bytes=(4*plan.graph.num_atoms*max(plan.widths)
                                                 if plan.host_rank_device else 0))
        if os.environ.get("MFF_DEBUG_BUNDLE") is not None or os.environ.get("HPX_CAPACITY_BUILD_TRACE") == "1":
            print("[HPX_MULTILAYER_HOST_WORKSPACE] " + json.dumps(tier), file=sys.stderr, flush=True)

    def _finalize_multilayer_transport(self, nodes, owned):
        """Agree a fitting carrier after every rank has prepared its pages.

        Early checkpoints may remain on the host while current rank fields
        and the established native packet kernels stay on the GPU. Empty
        ranks enter this same rebuild-only collective before the fallback
        vote and F1. Compact CPU routing remains the capacity route.
        """
        if not self._native_multilayer_boundary or not self._domain_transport_pending:
            return
        from ..hp.multilayer_capacity_budget import (
            multilayer_direct_budget_metadata, multilayer_gpu_carrier_admission)
        from ..hp.native_capacity_budget import cuda_memory_snapshot

        memory = cuda_memory_snapshot(self.device)
        reusable = min(memory.total_bytes, memory.driver_free_bytes
                       + max(0, memory.torch_reserved_bytes-memory.torch_allocated_bytes))
        budget = self._domain_budget
        common = budget["future_output_bytes"]+budget["native_scratch_bytes"]+budget["headroom_bytes"]
        plan = self._capacity_plan
        allowed = (self.capacity_multilayer_schedule == "layer_rolling"
                   and os.environ.get("HPX_NATIVE_RETIRE_ADJACENCY") != "1"
                   and multilayer_direct_budget_metadata(self._capacity_backend) is not None)
        admission = multilayer_gpu_carrier_admission(budget,
            num_atoms=int(nodes), owned_atoms=int(owned), direct=bool(plan is not None and plan.direct),
            rank_window=bool(plan is not None and getattr(plan, "host_rank_device", False)),
            available_bytes=max(0, reusable-common))
        choice = self.feature_exchange(torch.tensor(
            [-71001, int(not (allowed and admission["admitted"]))], dtype=torch.int64), False)
        host = bool(choice[1])
        self.feature_exchange(torch.tensor([-71004, int(host)], dtype=torch.int64), False)
        self._domain_transport_storage = "host" if host else "device"
        self._domain_transport_pending = False
        if plan is not None and plan.boundary_exchange is not None:
            plan.boundary_exchange.device_carrier = not host
        budget.update(multilayer_feature_carrier="cpu_boundary" if host else "device_full_rank",
                      host_gpu_transport_admission=admission)
        if not host:
            if plan is not None and plan.direct:
                retained = budget["direct_block_estimate"]["additional_peak_bytes"]
            elif owned:
                retained = budget["host_workspace_post_plan"]["rank_window_bytes"]+admission["transport_bytes"]
            else:
                retained = 12*int(nodes)*max(self.exchange_widths)+admission["transport_bytes"]
            budget.update(retained_device_state_bytes=retained,
                available_working_bytes=max(0,reusable-common-retained),
                host_field_scope="early neural checkpoints on CPU; current rank window and native feature carrier on CUDA")
        if os.environ.get("MFF_DEBUG_BUNDLE") is not None or os.environ.get("HPX_CAPACITY_BUILD_TRACE") == "1":
            print("[HPX_MULTILAYER_FEATURE_CARRIER] " + json.dumps(dict(
                carrier=self._domain_transport_storage, admission=admission)), file=sys.stderr, flush=True)

    def _evaluate_page(self, positions, cell, numbers, total_energy, atomic_energy, stress):
        """Keep an internal owner page on the producing Torch stream.

        DomainCapacity owns the complete evaluation and its final native
        handoff. Its device-page callback never enters MPI; rank-wide F/R
        exchanges retain their existing stream barriers.
        """
        return self.evaluate(positions, cell, numbers, total_energy, atomic_energy, stress,
                             _page_device_output=True)

    def _handoff_single_rank_allocator(self, device):
        """Preserve the native rebuild reserve on both admitted and paged calls."""
        self._native_allocator_handoff = None
        if self.__dict__.get("_native_capacity_budget") is None:
            return
        from ..hp.native_allocator_handoff import native_allocator_handoff

        debug = os.environ.get("MFF_DEBUG_BUNDLE") is not None
        self._native_allocator_handoff = native_allocator_handoff(
            device, self._native_capacity_budget, kind=self.kind, depth=self.depth,
            execution_profile=self.execution_profile,
            native_host_topology=self.__dict__.get("_native_host_topology", False),
            distributed=self._domain_capacity, topology_backend=self.capacity_topology,
            bounds_explicit=self.__dict__.get("_capacity_bounds_explicit", True), debug=debug)
        if debug and self._native_allocator_handoff is not None:
            print("[HPX_NATIVE_ALLOCATOR_HANDOFF] " + json.dumps(self._native_allocator_handoff),
                  file=sys.stderr, flush=True)

    def _auto_complete_bounds(self, *, nodes, edges, owners, limit):
        """Admit a complete multilayer call without changing nominal page limits.

        Retain the controller and its identity boundary. Explicit schedules,
        MPI, two-layer fallbacks and rejected complete graphs keep their
        existing page policy. The budget charges every backward workspace.
        """
        if (self.requested_execution_profile != "auto" or self.execution_profile != "capacity"
                or self.kind != "ordinary"
                or self.depth < 3 or self._domain_capacity or self.device.type != "cuda"
                or self.capacity_topology != "cuda" or self._capacity_bounds_explicit
                or self.__dict__.get("_capacity_schedule_request") != "auto"
                or self._capacity_state_request != "auto"
                or self.__dict__.get("_native_capacity_budget") is not None
                or not self._capacity_backend.native._auto_messages_enabled
                or nodes <= owners and nodes <= limit):
            return owners, limit
        from ..hp.auto_complete import complete_admission

        info = complete_admission(self._capacity_backend, nodes=nodes, edges=edges)
        if info is None:
            return owners, limit
        selected = (nodes, max(limit, nodes)) if info["admitted"] else (owners, limit)
        self._auto_complete_admission = dict(info, previous_tile_atoms=owners,
            previous_max_tile_atoms=limit, selected_tile_atoms=selected[0], selected_max_tile_atoms=selected[1])
        return selected

    @torch.no_grad()
    def evaluate(self, positions, cell, numbers, total_energy, atomic_energy, stress,
                 *, _page_device_output=False):
        if torch.is_autocast_enabled("cuda"):
            raise ValueError("FP32 inference requires CUDA autocast disabled")
        if _page_device_output and (self.execution_profile != "speed"
                or self.kind not in ("ordinary", "omat")
                or not getattr(self.feature_exchange, "capacity_page_device_output", False)):
            raise RuntimeError("Device page outputs require an internal ordinary/OMat owner page")
        if self.execution_profile == "capacity":
            if self.__dict__.get("_native_single_direct") is not None:
                result = self._capacity_backend.evaluate(
                    positions, cell, numbers, total_energy, atomic_energy, stress)
                # A live species change may rebind the inner graph without a
                # native neighbor rebuild. Do not retain the preceding CSR.
                self.graph = self._capacity_backend.graph
                self._handoff_single_rank_allocator(positions.device)
                return result
            from ..hp.capacity import CapacityInference

            if not torch.equal(numbers.cpu(), self.graph._numbers):
                self.set_topology(numbers, self.graph._source, self.graph._receiver, self.graph._lattice,
                                  self._capacity_owned_count)
            if self._uses_native_domain_budget():
                self._prepare_domain_budget(int(positions.shape[0]), self._capacity_owned_count)
            if self._capacity_plan is None:
                if self._domain_capacity or self._layered_capacity:
                    from ..hp.domain_capacity import DomainCapacity
                    from ..hp.layer_capacity import LayerCapacity

                    scheduler = DomainCapacity if self.depth == 2 else LayerCapacity
                    if self.depth >= 3 and self.capacity_multilayer_schedule == "layer_checkpoint":
                        from ..hp.layer_checkpoint_capacity import LayerCheckpointCapacity

                        scheduler = LayerCheckpointCapacity
                    elif self.depth >= 3 and self.capacity_multilayer_schedule == "layer_rolling":
                        from ..hp.layer_rolling_capacity import RollingLayerCheckpointCapacity

                        scheduler = RollingLayerCheckpointCapacity
                    negotiated = self._uses_native_domain_budget()
                    options = dict(state_storage=(self._domain_selected_storage if negotiated
                                                   else self.capacity_state_storage))
                    options.update(self._capacity_options)
                    if negotiated and (self.depth == 2 or self._domain_selected_storage == "host"):
                        options["boundary_nodes"] = self._domain_boundary_nodes
                    if negotiated and self.depth == 2:
                        options["page_cache_native_budget"] = self._domain_budget
                    if self.depth != 2:
                        options["distributed"] = self._domain_capacity
                    topology = (self._capacity_pending if negotiated else
                                tuple(value.to(self.device) for value in self._capacity_pending))
                    owners = self._domain_tile_atoms if negotiated else self.capacity_tile_atoms
                    limit = self._domain_max_tile_atoms if negotiated else self.capacity_max_tile_atoms
                    if self.__dict__.get("_native_single_rolling", False) and self.device.type == "cuda":
                        from ..hp.multilayer_capacity_budget import single_rank_rolling_bounds

                        owners, limit, self._native_capacity_budget = single_rank_rolling_bounds(
                            self._capacity_backend, nodes=self._capacity_owned_count,
                            edges=topology[0].numel(), owners=owners, limit=limit)
                    elif self.__dict__.get("_native_wide_prefix", False) and self.device.type == "cuda":
                        from ..hp.multilayer_capacity_budget import single_rank_prefix_bounds

                        owners, limit, budget = single_rank_prefix_bounds(
                            self._capacity_backend, nodes=self._capacity_owned_count,
                            edges=topology[0].numel(), owners=owners, limit=limit)
                        self._native_capacity_budget = None if budget is None else budget.diagnostics
                        if budget is not None:
                            options["page_budget"] = budget
                    owners, limit = self._auto_complete_bounds(
                        nodes=self.graph.num_atoms, edges=topology[0].numel(), owners=owners, limit=limit)
                    self._capacity_plan = scheduler(self._capacity_backend,self.graph,positions,*topology,
                        owned=self._capacity_owned_count,
                        callback=self.feature_exchange if self._domain_capacity else lambda values, adjoint: values,
                        tile_atoms=owners, max_tile_atoms=limit, **options)
                    self._capacity_pending = None
                    if self.depth >= 3:
                        self._select_multilayer_host_workspace()
                        if negotiated:
                            self._finalize_multilayer_transport(int(positions.shape[0]), self._capacity_owned_count)
                elif self.capacity_topology == "cuda":
                    topology = self._capacity_pending
                    if not self.__dict__.get("_native_host_topology", False):
                        topology = tuple(value.to(self.device) for value in topology)
                    tile_atoms, max_tile_atoms = self.capacity_tile_atoms, self.capacity_max_tile_atoms
                    self._native_capacity_budget = None
                    page_options = {}
                    if (self.__dict__.get("_native_host_topology", False)
                            and not self.__dict__.get("_capacity_bounds_explicit", True)):
                        # Sample after native arrays are live and the previous
                        # graph has retired. Never feed back effective bounds.
                        host_bonds = all(value.device.type == "cpu" for value in topology)
                        budget = None
                        if self.depth == 2 and self.device.type == "cuda" and host_bonds:
                            if self.kind == "ordinary":
                                from ..hp.native_ordinary_pages import native_ordinary_pages as select
                            else:
                                from ..hp.native_foundation_pages import native_foundation_pages as select

                            budget = select(self._capacity_backend, atoms=int(positions.shape[0]),
                                            edges=topology[0].numel(), nominal_owners=tile_atoms,
                                            nominal_limit=max_tile_atoms)
                        if budget is not None:
                            tile_atoms, max_tile_atoms = budget.owners, budget.limit
                            page_options["page_budget"] = budget
                        elif self.kind in ("omat", "mh1"):
                            from ..hp.native_capacity_budget import native_capacity_bounds

                            tile_atoms, max_tile_atoms, self._native_capacity_budget = native_capacity_bounds(
                                tile_atoms, max_tile_atoms, num_atoms=int(positions.shape[0]),
                                device=self.device, kind=self.kind, depth=self.depth,
                                execution_profile=self.execution_profile, native_host_topology=True,
                                distributed=self._domain_capacity, host_bonds=host_bonds,
                                topology_backend=self.capacity_topology)
                    self._capacity_plan = CapacityInference.from_half_bonds(
                        self._capacity_backend, self.graph, positions,
                        *topology,
                        tile_atoms=tile_atoms, max_tile_atoms=max_tile_atoms, **page_options)
                    if page_options:
                        self._native_capacity_budget = self._capacity_plan.native_page_budget
                    if (self._native_capacity_budget is not None
                            and os.environ.get("MFF_DEBUG_BUNDLE") is not None):
                        print("[HPX_NATIVE_CAPACITY_BUDGET] " + json.dumps(self._native_capacity_budget),
                              file=sys.stderr, flush=True)
                    self._capacity_pending = None
                    # Page metadata is independent of the uploaded scratch.
                    # Retire it before the first neural page.
                    del topology
                else:
                    self._capacity_plan = CapacityInference(self._capacity_backend, self.graph, positions,
                        tile_atoms=self.capacity_tile_atoms, max_tile_atoms=self.capacity_max_tile_atoms)
                if os.environ.get("MFF_DEBUG_BUNDLE") is not None:
                    info = self._capacity_plan.diagnostics()
                    if self.__dict__.get("_native_capacity_budget") is not None:
                        info["native_capacity_budget"] = self._native_capacity_budget
                    if self._auto_complete_admission is not None:
                        info["auto_complete_admission"] = self._auto_complete_admission
                    print("[USER-MFFTORCH] execution plan " + json.dumps(info),
                          file=sys.stderr, flush=True)
            if self._domain_capacity or self._layered_capacity:
                if self._uses_native_domain_budget():
                    self._domain_fallback(positions, cell)
                result = self._capacity_plan.evaluate(positions,cell,numbers,total_energy,atomic_energy,stress)
                if self._uses_native_domain_budget():
                    # DomainCapacity has completed its producing CUDA stream.
                    self._handoff_domain_allocator()
                return result
            result = self._capacity_plan(positions, cell, stress=stress)
            torch.cuda.current_stream(positions.device).synchronize()
            self._handoff_single_rank_allocator(positions.device)
            return (result["energy"].item() if total_energy else 0.,
                    result["atomic_energy"] if atomic_energy else None,
                    result["forces"], result.get("stress"), self._capacity_plan.last_explicit)
        graph = self.graph
        if not torch.equal(numbers, graph._numbers):
            count = getattr(graph, "_topology_owned_count", None)
            if count is None:
                count = -1 if self.owned_mask is None else int(self.owned_mask.sum())
            prefixes = getattr(graph, "_capacity_layer_atoms", None)
            options = dict(capacity_layer_atoms=prefixes) if prefixes is not None else {}
            self.set_topology(numbers, graph._source, graph._receiver, graph._lattice, count, **options)
            graph = self.graph
        if self.kind == "ordinary":
            elements, _ = self.plan._validate(graph, positions, cell)
            if not graph.num_bonds:
                self.native._c64_spec = None
                self.native._c64_first = None
                self.native._ordinary_receiver_specs = {}
                self.native._ordinary_forward_specs = {}
            exchange = getattr(graph, "_capacity_exchange", self.exchange)
            from ..hp.auto_messages import message_scope

            with message_scope(self, graph, exchange, stress=stress):
                result = (self.native.evaluate_device(graph, positions, cell, graph._native_model_types(elements),
                    stress=stress, owned_mask=self.owned_mask, feature_exchange=exchange)
                    if graph.num_bonds else None)
            explicit = result is not None
            if result is None:
                result = self.plan._direct_inference().energy_and_forces(
                    graph, positions, cell, stress=stress, owned_mask=self.owned_mask,
                    feature_exchange=self.exchange)
            energy = ((result["energy"] if _page_device_output else result["energy"].item())
                      + self.total_offset) if total_energy else 0.
            atomic = result["atomic_energy"] + self.atom_offsets if atomic_energy else None
        elif self.kind == "omat":
            result = self.plan(positions, cell, owned_mask=self.owned_mask, stress=stress,
                               feature_exchange=self.exchange)
            explicit = True
            energy = (result["energy"] if _page_device_output else result["energy"].item()) if total_energy else 0.
            atomic = result["atomic_energy"] if atomic_energy else None
        else:
            self._mh1_plan.graph.half_shifts = graph._lattice.double() @ cell[0].double()
            with torch.enable_grad():
                result = self._mh1_plan(positions, owned_mask=self.owned_mask, stress=stress, return_details=True,
                                       feature_exchange=self.exchange)
            if stress:
                result["stress"] = (result["virial_derivative"] / cell.double().det().abs()[0]).view(1, 3, 3)
            explicit = True
            energy = result["energy"].item() + self.total_offset if total_energy else 0.
            atomic = result["atomic_energy"] + self.atom_offsets if atomic_energy else None
        # Hand off to the independent Kokkos execution space after all force
        # producers, including fallbacks and graph-specific masks, have finished.
        if not _page_device_output:
            torch.cuda.current_stream(positions.device).synchronize()
        return energy, atomic, result["forces"].detach().float(), result.get("stress"), explicit

    @torch.no_grad()
    def evaluate_empty(self, nodes):
        """Empty owners still participate in the same forward/reverse swaps."""
        if self.feature_exchange is not None:
            negotiated = self.execution_profile == "capacity" and self._uses_native_domain_budget()
            if negotiated:
                self._prepare_domain_budget(int(nodes), 0)
                if self.depth >= 3:
                    self._finalize_multilayer_transport(int(nodes), 0)
                fallback = self._domain_fallback()
                host = ((self._domain_transport_storage == "host") if self.depth >= 3 else
                        self._domain_selected_storage == "host" and not fallback)
                rows = int(self._domain_boundary_nodes.numel()) if host else nodes
                placement = torch.device("cpu") if host else self.device
            trace = self.execution_profile == "capacity" and self.depth >= 3 and os.environ.get("MFF_DEBUG_BUNDLE")
            def record(index, width, adjoint):
                if trace:
                    print("[HPX_LAYER_EXCHANGE] "+json.dumps(dict(
                        rank=int(os.environ.get("PMI_RANK", "0")),layer=index+1,
                        direction="reverse" if adjoint else "forward",width=width,
                        owned=0,nodes=nodes,transport=("native_cpu_boundary" if negotiated and host else "native"),
                        empty_owners=True)),file=sys.stderr,flush=True)
            for index, width in enumerate(self.exchange_widths):
                self.feature_exchange(torch.zeros(rows if negotiated else nodes, width,
                    device=placement if negotiated else self.device, dtype=torch.float32), False)
                record(index, width, False)
            for index in reversed(range(len(self.exchange_widths))):
                width = self.exchange_widths[index]
                self.feature_exchange(torch.zeros(rows if negotiated else nodes, width,
                    device=placement if negotiated else self.device, dtype=torch.float32), True)
                record(index, width, True)
            if negotiated:
                torch.cuda.current_stream(self.device).synchronize()
                self._handoff_domain_allocator()
