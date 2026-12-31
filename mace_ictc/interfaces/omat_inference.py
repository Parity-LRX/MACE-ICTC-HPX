# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Frozen OMat density/Agnesi/ZBL inference on complete periodic half bonds.

Checkpoint conversion is in memory. No experiment adapter, parameter-map file,
dataset, benchmark configuration or preconverted checkpoint is needed.
"""
from __future__ import annotations

import copy
from math import isfinite
from numbers import Integral
from os import PathLike

import torch
from torch import nn
from torch.nn import functional as F

from .._defaults import DEFAULT_RADIAL_LOWER_A
from ..models.operator_plans import supports_triton_cuda
from .frozen_policy import constructor, fingerprint, getenv, omat_window_diagnostics, plan_call

class FrozenOMat(nn.Module):
    """Converted ICTC core and the unmodified OMat auxiliary modules.

    Use ``load_omat`` to construct this object. Its parameters are frozen;
    force inference is supported, parameter training and double backward are not.
    """

    def __init__(self, core, native, conversion):
        super().__init__()
        self.core = core
        self.radial_embedding = copy.deepcopy(native.radial_embedding)
        self.pair_repulsion = copy.deepcopy(native.pair_repulsion_fn)
        self.density_functions = nn.ModuleList(copy.deepcopy([x.density_fn for x in native.interactions]))
        self.register_buffer("atomic_numbers", native.atomic_numbers.detach().clone().reshape(-1))
        self.register_buffer("atomic_energies", native.atomic_energies_fn.atomic_energies.detach().clone().reshape(-1))
        self.register_buffer("interaction_scale", native.scale_shift.scale.detach().clone().reshape(()))
        self.conversion = conversion


def load_omat(checkpoint, *, device="cuda"):
    """Convert an official single-head, two-layer OMat checkpoint for inference.

    ``checkpoint`` may be a trusted local checkpoint path or a loaded native
    ScaleShiftMACE module. Conversion copies the source, retains all elements
    and readout heads, and never modifies the caller's model or checkpoint.
    Native checkpoints use pickle: load only checkpoints you trust.
    """
    from mace.modules.blocks import RealAgnosticInteractionBlock, RealAgnosticResidualInteractionBlock

    from .foundation_hp import _LOAD_LOCK, load_foundation_checkpoint
    from .mace_converter import convert_mace_to_ictd
    from ..cli.convert_mace import _extract_mace_config, build_ictd_from_mace_config
    from ..hp.runtime import configure_model

    native = (load_foundation_checkpoint(checkpoint) if isinstance(checkpoint, (str, PathLike))
              else copy.deepcopy(checkpoint))
    native = native.cpu().float().eval().requires_grad_(False)
    cfg = _extract_mace_config(native)
    names = [type(layer).__name__ for layer in native.interactions]
    if (names != ["RealAgnosticDensityInteractionBlock", "RealAgnosticDensityResidualInteractionBlock"]
            or len(cfg.get("heads", ["Default"])) != 1 or cfg.get("use_last_readout_only", False)
            or cfg.get("distance_transform") != "Agnesi" or not cfg.get("pair_repulsion")
            or not getattr(native.radial_embedding, "apply_cutoff", True)):
        raise ValueError("OMat inference requires two density interactions, one head, Agnesi and input-cutoff ZBL")
    # Fill only metadata absent from checkpoints written by older MACE versions.
    for name, value in dict(heads=cfg["heads"], num_heads=1, apply_cutoff=True,
                            use_last_readout_only=False, embedding_specs=None,
                            cueq_config=None, oeq_config=None).items():
        if not hasattr(native, name):
            setattr(native, name, value)
    algebra = copy.deepcopy(native).double()
    algebra.interactions[0].__class__ = RealAgnosticInteractionBlock
    algebra.interactions[1].__class__ = RealAgnosticResidualInteractionBlock
    del algebra.pair_repulsion_fn
    del algebra.radial_embedding.distance_transform
    core_cfg = _extract_mace_config(algebra)
    # The converter constructs temporary modules in the default dtype. Restore
    # the process setting even on failure, and serialize with the checkpoint loader.
    with _LOAD_LOCK:
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            core = build_ictd_from_mace_config(core_cfg, product_backend="ictd-bridge-u",
                                               dtype=torch.float64, device=torch.device("cpu"))
            report = convert_mace_to_ictd(algebra, core)
        finally:
            torch.set_default_dtype(previous)
    readouts = {key: value.detach().clone() for key, value in core.state_dict().items()
                if key in ("energy_output_scale", "energy_output_shift") or
                (key.endswith(".weight") and key.startswith(("layer_energy_readouts.", "last_layer_energy_readout.")))}
    core = core.float().eval().requires_grad_(False)
    # These execution dtypes are plain attributes, not tensors; Module.float()
    # does not update them after the FP64 conversion/calibration step.
    core.edge_compute_dtype = torch.float32
    for module in core.modules():
        if hasattr(module, "internal_compute_dtype"):
            module.internal_compute_dtype = torch.float32
    core.install_energy_readouts_fp64(readouts)
    core = core.to(device=device)
    core.preserve_edge_order = True
    core.skip_input_validation = True
    # Match the native FP32 direct-message operator recipe. The 'training'
    # configuration selects unfused selectors, not trainable parameters.
    core.train()
    configure_model(core, training=True, policy="generated", layout="fused_pack",
        message_schedule="roles", species_schedule="indexed", graph_reduction="csr",
        topology_backend="device", csr_accumulator_limit=24, csr_slice_search=True,
        geometry_schedule="streamed", inference_message_layout="native", gate_cache_bytes=0,
        message_chunk_edges=65536, training_gate_schedule="recompute", mixed_channel_tile=64,
        radial_checkpoint=False)
    # Node replay revisits the same immutable SC bank in every page/VJP.
    # Reuse its versioned projection without changing the chosen basis kernels.
    for product in core.products:
        product.symmetric_contractions._cache_frozen_projected_bank = True
    return FrozenOMat(core, native, report).to(device=device).eval().requires_grad_(False)


def _both_endpoints(value, graph):
    # Density reductions are narrow. Sum their nonnegative FP32 values in
    # FP64 before returning FP32 node features, avoiding graph-order noise in
    # density normalization without widening any message/feature workspace.
    terms = value.double() if value.dtype == torch.float32 else value
    output = terms.new_zeros(graph.num_atoms, *value.shape[1:])
    output.index_add_(0, graph._receiver, terms).index_add_(0, graph._source, terms)
    return output.to(value.dtype)


def _repulsion(model, distance, graph):
    from mace.modules.radial import PolynomialCutoff

    potential, numbers = model.pair_repulsion, graph._numbers
    source, target = graph._source, graph._receiver
    s, t = numbers[source], numbers[target]
    powers = numbers.pow(potential.a_exp)
    a = (potential.a_prefactor * .529) / (powers[source] + powers[target])
    r = distance.flatten()
    ratio, c = r / a, potential.c
    screening = (c[0]*torch.exp(-3.2*ratio) + c[1]*torch.exp(-.9423*ratio)
                 + c[2]*torch.exp(-.4028*ratio) + c[3]*torch.exp(-.2016*ratio))
    cutoff = potential.covalent_radii[s] + potential.covalent_radii[t]
    envelope = PolynomialCutoff.calculate_envelope(r, cutoff, potential.p)
    # Each physical pair contributes half to each endpoint; cast BEFORE the sum.
    value = (.5 * ((14.3996*s*t)/r * screening)) * envelope
    return _both_endpoints(value.double(), graph)


def _message_spec(layer, page_edges):
    from ..models.bond_projection import projection_plan
    from ..models.fused_message import _plan
    from ..models.streamed_gate_message import _folded_weights

    sample = layer.fc[-1].weight
    plan = dict(_plan(layer.tp, range(layer.input_lmax+1), sample.device, True),
                inference_degree_layout=True, csr_accumulator_limit=24,
                csr_neighbor_warps=1, csr_slice_search=True)
    projection = projection_plan(layer.tp, layer.tp._get_bond_projectors(sample.device, sample.dtype),
                                 sample.device, sample.dtype)
    unit, gate, bias = _folded_weights(layer.tp, layer.fc[-1], sample)
    if bias.numel():
        raise ValueError("OMat direct messages require unbiased radial projections")
    return dict(plan=plan, projection=projection, unit=unit, gate=gate,
                page_edges=page_edges, channel_tile=64 if layer.channels % 64 == 0 else 32,
                message_weights=tuple(layer.message_linear.weights[str(l)]
                                      for l in range(layer.target_lmax+1)))


class OMatInference:
    """Graph-specific dynamic inference plan returned by prepare_omat_inference."""

    # Plans assembled by low-level replay clients start on the ordinary route.
    frozen_local = False
    geometry = None
    direction_harmonics = None

    @constructor("omat")
    def __init__(self, model, graph, *, mode="auto", radial_cache_bytes=None,
                 lower=DEFAULT_RADIAL_LOWER_A, intervals=None, degree=7, page_edges=None, node_page=None,
                 bounded_workspace=True, moment_edge_schedule="indexed", _reuse=None):
        from ..hp.periodic_graph import PeriodicGraph
        from ..models.fp32_policy import strict_fp32
        from ..models.packed_species import PackedSpeciesRows
        from ..models.periodic.pair_radial import fit, plan_pair_storage

        if torch.is_autocast_enabled("cuda"):
            raise ValueError("FP32 inference requires CUDA autocast disabled")
        strict_fp32()
        if not isinstance(model, FrozenOMat) or not isinstance(graph, PeriodicGraph):
            raise TypeError("Expected a frozen OMat model and a PeriodicGraph")
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("OMat inference requires frozen evaluation weights")
        sample = next(model.parameters())
        if (sample.device != graph.device or sample.dtype != torch.float32
                or not supports_triton_cuda(sample.device)):
            raise ValueError("OMat inference requires matching FP32 CUDA model/graph on SM80 or newer")
        if mode not in ("auto", "table", "hidden", "live"):
            raise ValueError("mode must be auto, table, hidden or live")
        if type(bounded_workspace) is not bool:
            raise ValueError("bounded_workspace must be a boolean")
        if moment_edge_schedule not in ("indexed", "scan"):
            raise ValueError("moment_edge_schedule must be indexed or scan")
        if radial_cache_bytes is None:
            radial_cache_bytes = (1024 if bounded_workspace else 512) << 20
        if isinstance(radial_cache_bytes, bool) or not isinstance(radial_cache_bytes, Integral) or radial_cache_bytes < 0:
            raise ValueError("radial_cache_bytes must be a nonnegative integer")
        if intervals is None:
            intervals = 256
        if page_edges is None:
            if bounded_workspace:
                # First messages retain the full gate width; second messages
                # materialize only one output degree. Bound either page by
                # model dimensions and device memory, independently of N.
                second = model.core.interactions[-1]
                width = max(model.core.interactions[0].fc[-1].out_features,
                            *(weight.size(1) for weight in second.message_linear.weights.values()))
                budget = min(768 << 20, torch.cuda.get_device_properties(sample.device).total_memory // 16)
                page_edges = max(1, (budget // (4*width)) // 16384 * 16384)
            else:
                page_edges = 65536
        if not isfinite(lower) or not 0 < lower < model.core.max_radius:
            raise ValueError("lower must be positive and below the model cutoff")
        self._requested_node_page = node_page
        if node_page is None:
            local_page = (getattr(graph, "_frozen_local", True)
                and getattr(graph, "_capacity_layer_atoms", None) is None
                and getattr(graph, "_owned_nodes", graph.num_atoms) == graph.num_atoms)
            node_page = int(getenv("HPX_OMAT_NODE_PAGE", "8192")) if local_page else 8192
        if any(type(size) is not int or size < 1 for size in (page_edges, node_page)):
            raise ValueError("page_edges and node_page must be positive integers")
        self.model, self.graph = model, graph
        self.geometry = None
        self.direction_harmonics = None
        self.frozen_local = (
            getattr(graph, "_frozen_local", True) is True
            and getattr(graph, "_capacity_layer_atoms", None) is None
            and getattr(graph, "_owned_nodes", graph.num_atoms) == graph.num_atoms
        )
        self.options = dict(mode=mode, radial_cache_bytes=radial_cache_bytes, lower=lower,
                            intervals=intervals, degree=degree, page_edges=page_edges, node_page=node_page,
                            bounded_workspace=bounded_workspace, moment_edge_schedule=moment_edge_schedule)
        elements, rows = graph._model_species(model.core.atomic_numbers)
        self.species = graph._native_model_types(elements)
        self.energy_offsets = model.atomic_energies[self.species].double()
        self.rows = PackedSpeciesRows(rows, graph.num_atoms)
        self.attrs = F.one_hot(self.species, model.atomic_numbers.numel()).float()
        radii = model.radial_embedding.distance_transform.covalent_radii[
            model.atomic_numbers.index_select(0, elements)].double()
        widths = (model.core.interactions[0].fc[-1].in_features,
                  model.core.interactions[-1].fc[-1].out_features,
                  sum(int(fn.hs[-1]) for fn in model.density_functions))
        # Expanded coefficients coexist with their packed degree copies during
        # preparation. Narrow tables need no such copy, so may use the full bank budget.
        expanded_budget = radial_cache_bytes // 2 if bounded_workspace else radial_cache_bytes
        self.selection = plan_pair_storage(radii, widths, intervals=intervals, degree=degree,
            cache_bytes=expanded_budget, device_memory_bytes=torch.cuda.get_device_properties(sample.device).total_memory)
        self.selection["requested_cache_bytes"] = radial_cache_bytes
        if mode in ("auto", "hidden") and (mode == "hidden" or
                (bounded_workspace and self.selection["selected"] == "live")):
            hidden_widths = (widths[0], model.core.interactions[-1].fc[-1].in_features, widths[-1])
            narrow = plan_pair_storage(radii, hidden_widths, intervals=intervals, degree=degree,
                cache_bytes=radial_cache_bytes,
                device_memory_bytes=torch.cuda.get_device_properties(sample.device).total_memory)
            self.selection["hidden_storage"] = narrow
            if narrow["selected"] == "table":
                self.selection["selected"] = "hidden"
        self.selection.update(requested=mode, selected=self.selection["selected"] if mode == "auto" else mode)
        self.specs = tuple(_message_spec(layer, page_edges) for layer in model.core.interactions)
        if bounded_workspace:
            for spec in self.specs:
                spec["cache_gates"] = False
            self.specs[1]["degree_workspace"] = True
        self.bank, self.table_plan, self.live_plan = None, None, None
        self.unpaged_first_windows = self.unpaged_first_bonds = None
        selected = self.selection["selected"]

        # Packed message banks depend on their executor and receiver layout.
        # A bank whose second field was consumed by a full-graph executor must
        # not be reused as a different page/exchange executor's source table.
        self._radial_signature = (
            tuple(graph._species), selected, float(lower), intervals, degree,
            self.frozen_local, getattr(graph, "_capacity_layer_atoms", None) is not None,
            self.frozen_local and getenv("HPX_OMAT_FUSED_MESSAGE", "0") == "1",
            fingerprint() if self.frozen_local else (),
        )
        reusable = (_reuse is not None and _reuse.model is model and
                    _reuse._radial_signature == self._radial_signature)
        self.selection["reused_coefficients"] = bool(reusable and _reuse.bank is not None)
        self.selection["reused_first_weights"] = False
        if selected in ("table", "hidden"):
            self.bank = (_reuse.bank if reusable else fit(model, elements, lower=lower, intervals=intervals,
                degree=degree, include_density=True, second_hidden=selected == "hidden"))
        if selected == "table":
            from .omat_table import TablePlan
            packed = _reuse.table_plan.parts if reusable else None
            previous = _reuse.table_plan if reusable else None
            frozen_first = tuple(getattr(previous, name, None) for name in ("first_specs", "odd", "weights"))
            if any(value is None for value in frozen_first):
                frozen_first = None
            self.table_plan = TablePlan(self, elements, node_page, packed_parts=packed,
                                        frozen_first=frozen_first)
            self.selection["reused_first_weights"] = frozen_first is not None
            if bounded_workspace:
                self.table_plan.moment_page = node_page
            # Degree workspaces own the packed second bank; retain no duplicate.
            self.bank = self.table_plan.bank
        elif selected == "hidden":
            from .omat_table import HiddenTablePlan

            self.live_plan = HiddenTablePlan(self, self.bank, node_page)
        elif bounded_workspace or getattr(graph, "_capacity_layer_atoms", None) is not None:
            from .omat_table import LivePlan

            self.live_plan = LivePlan(self, node_page)
        else:
            from .omat_first_bonds import prepare
            from .omat_table import _live_first_windows

            self.unpaged_first_bonds = prepare(self)
            if self.unpaged_first_bonds is None:
                self.unpaged_first_windows = _live_first_windows(self, node_page)
        if self.frozen_local and getenv("HPX_OMAT_FROZEN_ENDPOINTS", "0") == "1":
            from .omat_frozen_endpoints import FrozenEndpoints

            self.frozen_endpoints = FrozenEndpoints(self)
            if self.table_plan is not None:
                self.table_plan.frozen_endpoints = self.frozen_endpoints
        if self.frozen_local and getenv("HPX_OMAT_GEOMETRY", "0") == "1":
            from .omat_geometry import FrozenGeometry

            self.geometry = FrozenGeometry.make(graph)
        if self.frozen_local and getenv("HPX_OMAT_VECTOR_HARMONICS", "0") == "1":
            from .omat_angular import harmonics

            self.direction_harmonics = harmonics

    def with_graph(self, graph):
        """Rebuild topology plans; reuse immutable coefficients for the same elements."""
        options = dict(self.options, node_page=getattr(self, "_requested_node_page", self.options["node_page"]))
        return type(self)(self.model, graph, **options, _reuse=self)

    def _demote_frozen_graph(self):
        """Retire full-local packing before accepting a different call scope."""
        graph = copy.copy(self.graph)
        graph._frozen_local = False
        model = self.model
        options = dict(self.options, node_page=getattr(self, "_requested_node_page", self.options["node_page"]))
        # The packed executor has consumed bank.second. Refit from the model,
        # after retiring its tensors, rather than sharing it with the old path.
        self.table_plan = self.bank = self.live_plan = None
        self.__dict__.pop("frozen_endpoints", None)
        self.__init__(model, graph, _demote_settings=getattr(self, "_frozen_settings", None), **options)

    def diagnostics(self):
        plan = self.table_plan if self.table_plan is not None else self.live_plan
        first, installed = omat_window_diagnostics(self)
        window = None if first is None else dict(rows=first.size.rows, senders=first.size.senders,
            workspace_bytes=first.size.workspace_bytes, budget_bytes=first.size.budget_bytes,
            active_elements=first.species)
        bonds = (getattr(plan, "first_bonds", None) if plan is not None else
                 getattr(self, "unpaged_first_bonds", None))
        route = ("bond_pages" if bonds is not None else "window" if first is not None else
                 "moments" if self.table_plan is not None else "legacy")
        return dict(self.selection, all_element_banks_retained=True,
                    elements_in_checkpoint=self.model.atomic_numbers.numel(),
                    active_elements=len(self.graph._species), dynamic_execution=True,
                    energy_accumulation="float64 including ZBL", force_assembly="float64",
                    feature_precision="native float32", first_moment_window=window,
                    first_message=route, first_bond_page=None if bonds is None else vars(bonds.page).copy(),
                    bounded_workspace=self.options["bounded_workspace"],
                    moment_edge_schedule=self.options["moment_edge_schedule"],
                    message_page_edges=self.options["page_edges"], node_page=self.options["node_page"],
                    coefficient_bytes=0 if self.bank is None else self.bank.layout["coefficient_bytes"],
                    **installed)

    def _live(self, vectors, radius, harmonics, feature_exchange=None):
        from ..models.periodic.materialized import message
        from ..models.periodic.message_projection import linear_up_packed

        if self.live_plan is None and (self.options["bounded_workspace"] or feature_exchange is not None
                                      or getattr(self.graph, "_capacity_layer_atoms", None) is not None):
            from .omat_table import LivePlan

            self.live_plan = LivePlan(self, self.options["node_page"])
        if self.live_plan is not None:
            return self.live_plan(radius, harmonics, feature_exchange=feature_exchange)
        model, graph, core = self.model, self.graph, self.model.core
        radial, cutoff = model.radial_embedding(radius, self.attrs,
            torch.stack((graph._source, graph._receiver)), model.atomic_numbers)
        if cutoff is not None:
            raise ValueError("OMat inference requires cutoff inside the radial input")
        density = tuple(_both_endpoints(fn(radial).square().tanh(), graph) for fn in model.density_functions)

        def for_layer(layer, spec):
            def evaluate(features):
                hidden = radial
                for module in layer.fc[:-1]:
                    hidden = module(hidden)
                if layer is core.interactions[0] and self.unpaged_first_windows is not None:
                    return self.unpaged_first_windows(harmonics, hidden.contiguous(), None, None,
                                                       active=graph.num_atoms)
                packed = linear_up_packed(features, layer.linear_up)
                if layer is core.interactions[0] and self.unpaged_first_bonds is not None:
                    return self.unpaged_first_bonds(packed, harmonics, hidden)
                return message(packed, harmonics, hidden, graph, spec)
            return evaluate

        messages = tuple(for_layer(layer, spec) for layer, spec in zip(core.interactions, self.specs))
        def normalize(index, value):
            # Preserve FP32 order: fixed-average normalization, element selector,
            # then the checkpoint's learned density normalization.
            return value * (float(core.interactions[index].avg_num_neighbors) / (density[index] + 1))

        dummy = vectors.new_empty(graph.num_atoms, 3)
        return core(dummy, graph._numbers, graph._batch, graph._source, graph._receiver,
                    vectors[:0], vectors.new_empty(graph._min_cells, 3, 3),
                    _periodic_messages=messages, _periodic_species_rows=self.rows,
                    pre_product_state_callback=normalize, _fp64_energy=True).reshape(-1)

    @plan_call
    def __call__(self, positions, cell, *, owned_mask=None, stress=False, feature_exchange=None):
        """Return device tensors energy[B], interaction_energy[B], forces[N,3].

        Positions [N,3] and cells [B,3,3] are matching FP32 or FP64 CUDA tensors.
        FP64 coordinates are subtracted before conversion to FP32 features.
        owned_mask selects local atomic energies before the force adjoint;
        forces include ghost derivatives for the caller's reverse communication. This
        method computes first derivatives internally, including under no_grad.
        Rebuild with with_graph whenever topology, elements or batch changes.
        """
        from ..models import generated_direction_harmonics as angular
        from ..models.fp32_policy import strict_fp32

        graph, model = self.graph, self.model
        if torch.is_inference_mode_enabled() or torch.is_autocast_enabled("cuda"):
            raise ValueError("Force inference requires inference_mode and autocast disabled")
        if (positions.device != graph.device or cell.device != graph.device
                or positions.dtype not in (torch.float32, torch.float64) or cell.dtype != positions.dtype
                or positions.shape != (graph.num_atoms, 3) or cell.ndim != 3
                or cell.shape[1:] != (3, 3) or cell.size(0) < graph._min_cells):
            raise ValueError("Expected matching FP32/FP64 positions [N,3] and cells [B,3,3]")
        if owned_mask is not None and (owned_mask.shape != (graph.num_atoms,) or owned_mask.requires_grad
                or owned_mask.dtype != torch.bool or owned_mask.device != graph.device):
            raise ValueError("owned_mask must be a fixed boolean [N] tensor on the graph device")
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("Freeze the OMat model before force inference")
        owned = getattr(graph, "_owned_nodes", graph.num_atoms)
        if (feature_exchange is not None and getattr(graph, "_capacity_layer_atoms", None) is None
                and getattr(feature_exchange, "owned_nodes", owned) != owned):
            raise ValueError("Changed exchange ownership requires a graph prepared with matching owned nodes")
        strict_fp32()
        if self.frozen_local and (stress or owned_mask is not None or feature_exchange is not None):
            plan = self.table_plan
            accelerated = (
                hasattr(self, "frozen_endpoints")
                or self.geometry is not None
                or self.direction_harmonics is not None
                or any(hasattr(stage, "frozen_vjp") for stage in getattr(self.live_plan, "stages", ()))
                or (plan is not None and (
                    hasattr(plan.parts[0][0], "forward_joint")
                    or any(hasattr(stage, "frozen_vjp") for stage in plan.stages)
                ))
            )
            if accelerated:
                # Low-level callers may request stress or add ownership after
                # preparation. Retain the original schedule after demotion.
                del plan
                self._demote_frozen_graph()
                # Enter the replacement plan's captured settings as well as
                # its original bounded operators for this very call.
                return self(positions, cell, owned_mask=owned_mask, stress=stress,
                            feature_exchange=feature_exchange)
        with torch.enable_grad():
            geometry_executor = self.geometry
            if geometry_executor is not None and not geometry_executor.supports(
                    positions, cell, stress=stress, owned_mask=owned_mask,
                    feature_exchange=feature_exchange):
                geometry_executor = None
            geometry = (graph._vectors(positions, cell) if geometry_executor is None
                        else geometry_executor.vectors(positions, cell))
            vectors = geometry.float().detach().requires_grad_()
            radius = vectors.norm(dim=-1, keepdim=True)
            direction = vectors / radius.clamp_min(1e-8)
            use_table = self.table_plan is not None and not bool((radius.detach() < self.bank.lower).any())
            if (use_table and self.direction_harmonics is not None and not stress
                    and owned_mask is None and feature_exchange is None):
                harmonics = self.direction_harmonics(direction, model.core.ictd_fix_edge_lmax)
            else:
                harmonics = angular._Harmonics.apply(
                    direction, angular._plan(direction, model.core.ictd_fix_edge_lmax))
            if not use_table:
                retire = getattr(feature_exchange, "capacity_live_fallback", None)
                if retire is not None:
                    retire()
            from .ghost_features import FeatureVJP

            try:
                atomic = (self.table_plan(radius, harmonics, feature_exchange=feature_exchange) if use_table else
                          self._live(vectors, radius, harmonics, feature_exchange))
            except FeatureVJP as boundary:
                gradient, = torch.autograd.grad(boundary.values,vectors,grad_outputs=boundary.gradient)
                atomic = vectors.new_zeros(graph.num_atoms,dtype=torch.float64)
                selected = atomic
            else:
                repulsion = (self.frozen_endpoints.repulsion(radius) if hasattr(self, "frozen_endpoints")
                             else _repulsion(model, radius, graph))
                atomic = atomic + model.interaction_scale.double() * repulsion
                selected = atomic if owned_mask is None else atomic * owned_mask.to(atomic)
                gradient, = torch.autograd.grad(selected.sum(), vectors)
        if geometry_executor is None:
            forces = torch.zeros_like(positions, dtype=torch.float64)
            forces.index_add_(0, graph._source, gradient.double())
            forces.index_add_(0, graph._receiver, -gradient.double())
        else:
            forces = geometry_executor.forces(gradient)
        offset = self.energy_offsets
        total = atomic.detach() + offset
        if owned_mask is not None:
            total = total * owned_mask.to(total)
        if geometry_executor is None:
            energy = atomic.new_zeros(cell.size(0)).index_add_(0, graph._batch, total)
            interaction = atomic.new_zeros(cell.size(0)).index_add_(0, graph._batch, selected.detach())
        else:
            energy, interaction = geometry_executor.totals(total, selected.detach())
        result = dict(energy=energy, interaction_energy=interaction, forces=forces.float(),
                      atomic_energy=atomic.detach() + offset)
        if stress:
            from ..models.bond_virial import BondVirial

            if getattr(self, "_virial", None) is None or self._virial.graphs != cell.size(0):
                self._virial = (BondVirial.single(geometry) if cell.size(0) == 1 else
                                BondVirial(graph._batch[graph._source], cell.size(0)))
            result["stress"] = self._virial.stress(geometry.detach(), gradient.detach(), cell.detach())
        return result


def prepare_omat_inference(checkpoint, graph, *, device=None, **options):
    """Load once and prepare the default bounded-cache OMat inference schedule.

    Accepts an official checkpoint, a native module or a FrozenOMat returned by
    load_omat. Auto first considers expanded gate tables, then narrow hidden
    tables, within a coefficient budget (1 GiB by default and at most 1/8 of
    device memory); otherwise it evaluates the original networks. Frozen force
    workspaces are bounded and FP32.
    Set mode='live' for original radial functions, or mode='table'/'hidden' to
    override the cache budget. Short bonds always evaluate directly. Setting
    bounded_workspace=False restores the previous schedule and cache budget.
    """
    model = checkpoint if isinstance(checkpoint, FrozenOMat) else load_omat(
        checkpoint, device=graph.device if device is None else device)
    return OMatInference(model, graph, **options)
