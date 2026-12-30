# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Periodic half-bond inference and parameter training for the HP backbone."""

from functools import partial
from math import isfinite
from os import getenv

import torch

from .._defaults import DEFAULT_RADIAL_LOWER_A
from .periodic_graph import PeriodicGraph


def prepare_periodic(model, *, training=False, lower=None, intervals=None, degree=None,
                     adjoint_layout=None, joint_adjoint=True, training_workspace="default", page_edges=None,
                     bessel_basis: tuple[torch.Tensor, torch.Tensor] | None = None, auxiliary=None,
                     fp64_scalar_product=False, native_inference=False, channel_projection="auto",
                     degree_workspace=False, first_message_schedule=None,
                     species_linear_schedule=None, fp64_training=None,
                     fp64_first_projection=None, ordinary_zbl=None, training_execution="auto",
                     _training_frame=False):
    """Prepare a half-bond schedule for a short-range HP backbone.

    For live training, training_execution="auto" uses the accelerated
    direct, degree-major schedule when compatible. "legacy" restores the
    original training kernels, species packing and contraction reductions.

    Inference evaluates the original radial network by default. Setting
    degree or intervals requests the interpolated inference schedule.
    Generated operators require NVIDIA CUDA compute capability 8.0 or newer.
    Explicit inference uses FP64 geometry, first channel projection and
    energy accumulation. Interpolated graphs with bonds shorter than lower
    use direct half-bond evaluation. Inference supports cubic, quintic and
    septic interpolation. FP64 inference and training can reuse the source
    checkpoint's Bessel frequencies and prefactor as bessel_basis.
    The optional auxiliary callable takes (graph, distance) and returns an
    FP64 radial basis [bonds, basis], two FP32 receiver factors [atoms, 1],
    and an FP64 scaled auxiliary energy [atoms]. Factors multiply each
    interaction's usual fixed normalization. Keep the adapter frozen and use
    a topology valid for both the backbone and its auxiliary terms.
    fp64_scalar_product evaluates the last bridge-U contraction in FP64.
    native_inference enables explicit first adjoints for supported frozen
    models with a radial table. With native_inference="auto", eligible
    models use explicit adjoints for any channel count. Other models use the
    periodic evaluator. The interpolation range starts at 0.05 Å by
    default. The native channel projection can be selected as
    "auto", "legacy", "triton", or "cublas" on a fixed checkpoint.
    Auto keeps hidden-L>=2 maps with at least 64 channels on strict FP32
    cuBLAS across domain sizes. Legacy restores the earlier channel/row-count
    dispatch. Explicit triton/cublas selections override either schedule.
    degree_workspace enables reuse across two groups of output degrees for
    native inference with at least 128 channels and 64-channel tiles.
    Training regenerates radial coefficients from live parameters at every
    forward. Periodic energy readout and reductions use FP64.
    first_message_schedule="direct" applies the ordinary half-bond message
    kernels to the first layer instead of forming a receiver/species moment
    tensor. species_linear_schedule="batched" packs the live element channel
    maps into bounded batched GEMMs. Training defaults to direct/batched;
    moments/grouped explicitly restores the previous training schedule.
    Inference defaults to moments/grouped and rejects the new training options.
    These schedules support any layer count accepted by the periodic evaluator;
    padding overflow retains grouped GEMMs.
    fp64_training=True uses FP64 bond geometry, radial jets and first-moment
    projections while feature/message kernels remain FP32. When omitted,
    direct first messages use FP64 preparation; other schedules retain the
    established architecture-based precision choice. Direct training defaults
    to a 0.05-Angstrom lower interpolation bound.
    fp64_first_projection may separately keep first-moment channel maps in
    FP32 while retaining FP64 geometry and radial preparation.
    A known ZBLRepulsionWrapper is preserved as an independent FP64 pair
    contribution after the backbone scale and shift. ordinary_zbl accepts
    the same configuration when the unwrapped backbone is passed directly.
    """
    from ..models.operator_plans import generated_plan_unavailable
    from ..models.pure_cartesian_ictd_fix import ICTDResidualInteractionBlock, PureCartesianICTDFix, _Normalize2MomSiLU
    from ..models.zbl import ZBLConfig, ZBLRepulsionWrapper

    inherited_zbl = None
    if isinstance(model, ZBLRepulsionWrapper):
        from ..models.periodic.ordinary_zbl import unwrap_zbl

        model, inherited_zbl = unwrap_zbl(model)
    if ordinary_zbl is not None:
        if inherited_zbl is not None:
            raise ValueError("Specify ordinary ZBL through either the wrapper or the plan, once")
        if not isinstance(ordinary_zbl, ZBLConfig):
            raise TypeError("ordinary_zbl must be a ZBLConfig")
        from ..models.periodic.ordinary_zbl import _snapshot

        ordinary_zbl = _snapshot(ordinary_zbl)
        if not ordinary_zbl.enabled:
            ordinary_zbl = None
    else:
        ordinary_zbl = inherited_zbl

    if torch.is_inference_mode_enabled():
        raise ValueError("Prepare the force plan with grad or no_grad enabled")
    if training_execution not in ("auto", "legacy"):
        raise ValueError("training_execution must be auto or legacy")
    if not training and training_execution != "auto":
        raise ValueError("training_execution requires training=True")
    if first_message_schedule is None:
        first_message_schedule = "direct" if training else "moments"
    if species_linear_schedule is None:
        species_linear_schedule = "batched" if training else "grouped"
    if first_message_schedule not in ("moments", "direct"):
        raise ValueError("first_message_schedule must be moments or direct")
    if species_linear_schedule not in ("grouped", "batched"):
        raise ValueError("species_linear_schedule must be grouped or batched")
    if not training and (first_message_schedule != "moments" or species_linear_schedule != "grouped"):
        raise ValueError("First-message and species-linear training schedules require training=True")
    if fp64_training is not None and type(fp64_training) is not bool:
        raise TypeError("fp64_training must be a bool or None")
    if not training and fp64_training is not None:
        raise ValueError("fp64_training requires training=True")
    if fp64_first_projection is not None and type(fp64_first_projection) is not bool:
        raise TypeError("fp64_first_projection must be a bool or None")
    if not training and fp64_first_projection is not None:
        raise ValueError("fp64_first_projection requires training=True")
    if type(model) is not PureCartesianICTDFix:
        raise ValueError("Prepare the periodic schedule on the short-range HP backbone")
    if ordinary_zbl is not None and (not isfinite(float(model.max_radius))
                                    or ordinary_zbl.outer_cutoff > float(model.max_radius)):
        raise ValueError("ZBL outer cutoff must not exceed the finite backbone cutoff")
    reasons = generated_plan_unavailable(model, training=training)
    if reasons:
        raise ValueError(". ".join(reasons))
    sample = next(model.parameters())
    exact = not training and intervals is None and degree is None
    capability = torch.cuda.get_device_capability(sample.device)
    if type(native_inference) is not bool and native_inference != "auto":
        raise ValueError('native_inference must be True, False or "auto"')
    native_available = not training and not exact and not fp64_scalar_product
    if native_inference is True and not native_available:
        raise ValueError("Native inference requires a frozen interpolated plan with the ordinary scalar contraction")
    use_native = native_inference is True or (native_inference == "auto" and native_available)
    if lower is None:
        lower = DEFAULT_RADIAL_LOWER_A
    has_channel_tail = model.channels % 32 != 0
    fused_interpolation = (not training and not exact
                           and (use_native or has_channel_tail or fp64_scalar_product or capability == (8, 9)))
    fp64_inference = exact or fused_interpolation
    if channel_projection not in ("auto", "legacy", "triton", "cublas"):
        raise ValueError("Expected channel_projection='auto', 'legacy', 'triton' or 'cublas'")
    if channel_projection != "auto" and not use_native:
        raise ValueError("A projection override requires native periodic inference")
    if type(degree_workspace) is not bool:
        raise ValueError("degree_workspace must be True or False")
    if degree_workspace and not use_native:
        raise ValueError("Degree workspace reuse requires native periodic inference with radial interpolation")
    tile = 64 if model.channels % 64 == 0 else 32
    use_degree_workspace = degree_workspace and tile == 64 and model.channels >= 128
    if use_degree_workspace and channel_projection == "triton":
        raise ValueError("Degree workspace reuse requires cuBLAS channel projection")
    if torch.is_autocast_enabled("cuda"):
        raise ValueError("Prepare the periodic schedule with CUDA autocast disabled")
    if (model.training != training or len(model.interactions) < 2 or model.long_range_module is not None
            or model.dispersion is not None or not 1 <= model.ictd_fix_edge_lmax <= 3
            or model.function_type != "bessel" or model.polynomial_cutoff_p is None):
        raise ValueError("Expected a short-range model with at least two interactions in the requested mode and Bessel cutoff")
    if getattr(model, "_deployment_harmonics", None) is not None:
        raise ValueError("Prepare periodic bonds before applying deployment-specific harmonics")
    for layer in model.interactions:
        if (type(layer) is not ICTDResidualInteractionBlock or layer.avg_num_neighbors is None
                or getattr(layer, "_deployment_message", None) is not None
                or layer.tp.internal_compute_dtype != torch.float32 or layer.tp.weight.requires_grad
                or len(layer.fc) != 7 or any(layer.fc[i].bias is not None for i in (0, 2, 4, 6))
                or any(layer.fc[i].out_features != 64 or type(layer.fc[i+1]) is not _Normalize2MomSiLU
                       for i in (0, 2, 4))):
            raise ValueError("Expected fixed TP paths, a fixed neighbor normalization and unbiased 64-wide radial layers")
    if model.interactions[0].input_lmax != 0 or model.node_embedding.bias is not None:
        raise ValueError("The periodic first interaction requires unbiased scalar element embeddings")
    numbers = model.atomic_number_to_index.detach().cpu().tolist()
    if any(z >= len(numbers) or numbers[z] != i for i, z in enumerate(model.atomic_numbers)):
        raise ValueError("The model's atomic number table must agree with its embedding order")
    if degree is None:
        degree = 5
    if intervals is None:
        if training:
            intervals = 192 if degree == 3 else 128
        elif use_native:
            intervals = 768 if degree == 3 else 128
        else:
            intervals = 72
    interpolation_degrees = (3, 5) if training else (3, 5, 7)
    if not exact and (not isfinite(lower) or not 0 < lower < model.max_radius or type(intervals) is not int
                      or intervals < 4 or degree not in interpolation_degrees):
        raise ValueError("Expected a positive lower bound and a supported interpolation order with at least four intervals")
    if adjoint_layout is None:
        adjoint_layout = "path" if training_workspace == "bounded" else "degree"
    if adjoint_layout != "degree" and (not training or adjoint_layout != "path"):
        raise ValueError("Adjoint layout must be degree, or path for training")
    if (training_workspace not in ("default", "bounded")
            or (training_workspace == "bounded" and (not training or not joint_adjoint))):
        raise ValueError("Bounded workspace requires periodic training with the joint adjoint")
    paths = max(layer.tp.num_paths for layer in model.interactions) * model.channels
    if not exact and intervals * (degree + 1) * paths > torch.iinfo(torch.int32).max:
        raise ValueError("The radial table exceeds the CUDA coefficient index range")
    if page_edges is not None and (not exact or type(page_edges) is not int or page_edges < 1):
        raise ValueError("Positive page_edges is supported by exact periodic inference")
    if auxiliary is not None and (not exact or not callable(auxiliary) or bessel_basis is not None):
        raise ValueError("An auxiliary radial adapter requires exact periodic inference and owns the Bessel basis")
    if auxiliary is not None and len(model.interactions) != 2:
        raise ValueError("The auxiliary adapter supplies exactly two receiver normalizers")
    if fp64_scalar_product and not fp64_inference:
        raise ValueError("FP64 scalar contraction requires inference")
    if (training or fp64_inference) and auxiliary is None and bessel_basis is None:
        bessel_basis = getattr(model, "_mace_bessel_basis", None)
    if bessel_basis is not None:
        weights, prefactor = bessel_basis
        if (not (training or fp64_inference) or weights.shape != (model.number_of_basis,) or prefactor.numel() != 1
                or not weights.is_floating_point() or not prefactor.is_floating_point()
                or not torch.isfinite(weights).all() or not torch.isfinite(prefactor).all()):
            raise ValueError("Expected finite source Bessel constants for training or FP64 inference")
        bessel_basis = (weights.detach().to(device=sample.device, dtype=torch.float64, copy=True),
                        prefactor.detach().to(device=sample.device, dtype=torch.float64, copy=True).reshape(()))

    from ..models.bond_projection import projection_plan
    from ..models.fp32_policy import strict_fp32
    from ..models.fused_message import _plan
    from ..models.periodic import frozen_radial, live_message, live_radial, polynomial

    strict_fp32()

    first = model.interactions[0]
    first_specs = []
    odd = 0
    for group, projector in zip(first.tp._groups, first.tp._get_bond_projectors(sample.device, sample.dtype)):
        if len(group["segments"]) != 1:
            raise ValueError("Expected one first-interaction path per degree")
        path, l, start, end = group["segments"][0]
        if (group["l1"] != 0 or group["l2"] != l or l != len(first_specs)
                or start != 0 or end != 2 * l + 1 or projector.shape != (end, end)):
            raise ValueError("Expected scalar-to-harmonic first-interaction paths")
        if first.message_linear.weights[str(l)].shape != (model.channels, model.channels):
            raise ValueError("Expected a single channel projection for each first-interaction degree")
        first_specs.append((path, l, projector))
        if l % 2:
            odd |= ((1 << end) - 1) << (l * l)
    degrees = list(range(model.ictd_fix_edge_lmax + 1))
    if len(first_specs) != len(degrees):
        raise ValueError("The first interaction must emit every harmonic degree")
    if fp64_training is None:
        fp64_training = training and (first_message_schedule == "direct" or has_channel_tail or capability == (8, 9))
    if fp64_first_projection is None:
        fp64_first_projection = fp64_training
    pack_channel_tail = (use_native and model.channels > 32 and model.channels % 32 == 1
                         and getenv("ICTC_HP_PACK_ADJOINT_TAIL") == "1")
    accelerated = (training and training_execution == "auto" and training_workspace == "default"
                   and joint_adjoint and adjoint_layout == "degree" and first_message_schedule == "direct")
    fast_frame = (_training_frame and accelerated and fp64_training and capability == (8,0)
                  and model.channels == 64 and model.ictd_fix_edge_lmax == 3
                  and len(model.interactions) == 2 and model.interactions[1].input_lmax == 1
                  and (degree, intervals) in ((5,128), (3,768),(3,1536)) and species_linear_schedule == "batched")
    common = {"fp64_inference": fp64_inference, "fused_interpolation": fused_interpolation,
              "fp64_training": fp64_training, "fp64_first_projection": fp64_first_projection,
              "fused_bond_geometry": (accelerated and fp64_training) or (not training and not fp64_inference),
              "channel_tile": tile}
    if training:
        radial = live_radial.prepare(model, lower=lower, intervals=intervals, degree=degree,
                                    bessel_basis=bessel_basis, fp64=fp64_training)
        joint_available = (
            joint_adjoint and hasattr(torch._C, "_current_graph_task_id")
            and hasattr(torch._C, "_will_engine_execute_node")
            and hasattr(torch.autograd.Variable._execution_engine, "queue_callback")
        )
        if training_workspace == "bounded" and not joint_available:
            raise ValueError("Bounded workspace requires PyTorch graph-task adjoints")
        common.update(live_gate_degree=degree, live_gate_shards=8, accelerated_training=accelerated,
                      fast_frame=fast_frame and joint_available,
                      training_execution=training_execution,
                      live_gate_degree_layout=adjoint_layout == "degree", joint_adjoint=joint_available,
                      bounded_training_workspace=training_workspace == "bounded")
    else:
        radial = None if exact else frozen_radial.fit(model, lower, intervals, degree, bessel_basis=bessel_basis)
        common["bessel_basis"] = bessel_basis
        if fp64_scalar_product:
            from ..models.periodic.product import prepare_scalar

            common["scalar_product"] = prepare_scalar(model.products[-1])
        if exact:
            common["auxiliary"] = auxiliary
            common["page_edges"] = page_edges if page_edges is not None else max(1, min(49152, (48 << 20)//(4*paths)))
            later_dtype = torch.float32 if capability == (8, 9) else torch.float64
            common["radial_hidden_weights"] = tuple(
                tuple(layer.fc[i].weight.detach().to(dtype=torch.float64 if index == 0 else later_dtype)
                      for i in (0, 2, 4))
                for index, layer in enumerate(model.interactions))

    specs = []
    for index, layer in enumerate(model.interactions[1:]):
        tp = layer.tp
        projection = projection_plan(tp, tp._get_bond_projectors(sample.device, sample.dtype), sample.device, sample.dtype)
        if projection["keys"] != degrees:
            raise ValueError("Later interactions must use every harmonic degree")
        # For Ada's C64, Lh=1, Le=3 bilayer, one receiver traversal can
        # accumulate all 40 angular components without spilling. Keeping
        # those paths together avoids reloading each bond's topology,
        # harmonics and polynomial coordinates for separate path groups.
        # Other devices and architectures retain the existing schedule.
        accumulator_limit = 48 if (fast_frame and joint_available) or (
            use_native and not training and not exact and capability == (8, 9)
            and model.channels == 64 and model.ictd_fix_edge_lmax == 3
            and len(model.interactions) == 2 and layer.input_lmax == 1
        ) else 24
        layout = dict(_plan(tp, range(layer.input_lmax + 1), sample.device, True),
                      inference_degree_layout=True, csr_accumulator_limit=accumulator_limit)
        spec = dict(common, plan=layout, projection=projection)
        if training:
            layout["accelerated_training"] = accelerated
            spec["live_gate_extensions"] = live_message.prepare(spec, 1, tile)
        else:
            spec["unit"] = torch.ones_like(tp.weight).contiguous()
            spec["message_weights"] = tuple(layer.message_linear.weights[str(l)] for l in degrees)
            if exact:
                spec["radial_mlp"] = layer.fc
                spec["radial_index"] = index + 1
                spec["radial_weight"] = layer.fc[-1].weight.detach() * tp.weight.detach().reshape(-1, 1)
            else:
                spec["radial_table"] = radial.messages[index]
                spec["polynomial_extension"] = polynomial.prepare(
                    spec, 1, tile, degree, interleave_bonds=fused_interpolation and tile == 64,
                    accumulate_angular=use_native and len(model.interactions) > 2 and model.channels <= tile,
                    pack_channel_tail=pack_channel_tail)
        specs.append(spec)
    first_message_spec = None
    if training and first_message_schedule == "direct":
        tp = first.tp
        projection = projection_plan(tp, tp._get_bond_projectors(sample.device, sample.dtype), sample.device, sample.dtype)
        layout = dict(_plan(tp, (0,), sample.device, True), inference_degree_layout=True, csr_accumulator_limit=24)
        first_message_spec = dict(common, plan=layout, projection=projection)
        layout["accelerated_training"] = accelerated
        first_message_spec["live_gate_extensions"] = live_message.prepare(first_message_spec, 1, tile)
    plan = PeriodicPlan(model, training, radial, tuple(specs), tuple(first_specs), odd, sample.device,
                        first_message_spec=first_message_spec, species_linear_schedule=species_linear_schedule,
                        ordinary_zbl=ordinary_zbl)
    if use_native:
        from ..models.periodic.frozen_inference import prepare

        plan._native_inference = prepare(plan, channel_projection=channel_projection)
        if plan._native_inference is None and (native_inference is True or channel_projection != "auto"):
            raise ValueError("The backbone is outside the native periodic inference configuration")
        if use_degree_workspace and plan._native_inference is not None:
            plan._native_inference.prepare_degree_workspaces(2)
    return plan


class PeriodicPlan:
    """Prepared schedule for one backbone. Use :func:`prepare_periodic`."""

    _ordinary_zbl = None
    _ordinary_zbl_config = None

    def __init__(self, model, training, radial, specs, first_specs, odd, device, *,
                 first_message_spec=None, species_linear_schedule="grouped", ordinary_zbl=None):
        self.model = model
        self.training = training
        self._radial = radial
        self._message_specs = specs
        # Common settings are also available to the single-message diagnostics.
        self._spec = specs[0]
        self.training_execution = self._spec.get("training_execution")
        self._accelerated_training = self._spec.get("accelerated_training", False)
        self._first_specs = first_specs
        self._odd = odd
        self._device = device
        self._frozen_parameters = None if training else self._parameter_versions()
        self._first_weight_cache = None
        self._direct_plan = None
        self._native_inference = None
        self._first_message_spec = first_message_spec
        self._species_linear_schedule = species_linear_schedule
        self._packed_species_rows_cache = None
        self._virial_cache = None
        self._ordinary_zbl_config = ordinary_zbl
        self._ordinary_zbl = None
        if ordinary_zbl is not None:
            from ..models.periodic.ordinary_zbl import OrdinaryZBL

            self._ordinary_zbl = OrdinaryZBL(model.atomic_numbers, ordinary_zbl, device)

    def _parameter_versions(self):
        buffers = (self.model.energy_output_scale, self.model.energy_output_shift, self.model.mace_first_layer_sc0)
        return tuple((id(value), value._version, value.data_ptr(), value.device, value.dtype, value.requires_grad)
                     for value in (*self.model.parameters(), *buffers) if value is not None)

    def _validate(self, graph, positions, cell):
        sample = next(self.model.parameters())
        if (self.model.training != self.training or sample.device != self._device or sample.dtype != torch.float32
                or any(layer.tp.weight.requires_grad for layer in self.model.interactions)):
            raise ValueError("Restore the model mode, device, dtype and TP trainability, or prepare a new plan")
        if self._frozen_parameters is not None and self._parameter_versions() != self._frozen_parameters:
            raise ValueError("Prepare a new periodic plan after updating frozen model parameters")
        valid_geometry_dtype = positions.dtype == torch.float32 or (
            self._spec["fp64_inference"] and positions.dtype == torch.float64)
        if (graph.device != self._device or positions.device != self._device or cell.device != self._device
                or positions.shape != (graph.num_atoms, 3) or cell.ndim != 3 or cell.shape[1:] != (3, 3)
                or cell.size(0) < graph._min_cells or not valid_geometry_dtype or cell.dtype != positions.dtype):
            raise ValueError("Expected a matching periodic graph, positions [N,3] and cells [B,3,3] with a supported dtype")
        if torch.is_autocast_enabled("cuda"):
            raise ValueError("The periodic schedule requires FP32 execution with autocast disabled")
        elements, rows = graph._model_species(self.model.atomic_numbers)
        if self._species_linear_schedule == "batched":
            cached = self._packed_species_rows_cache
            if cached is None or cached[0] is not rows:
                from ..models.packed_species import PackedSpeciesRows
                cached = rows, PackedSpeciesRows(rows, graph.num_atoms, accelerated=self._accelerated_training,
                                                training_metadata=self._spec.get("fast_frame", False))
                self._packed_species_rows_cache = cached
            rows = cached[1]
        return elements, rows

    def _exact_required(self, distance):
        return self._radial is not None and bool((~torch.isfinite(distance) | (distance < self._radial.lower)).any().item())

    def _radial_coordinates(self, distance):
        if self._spec["fused_interpolation"]:
            from ..models.periodic.polynomial import inference_coordinates

            return inference_coordinates(distance, self._radial)
        return None, self._exact_required(distance)

    def _exact_energy(self, graph, positions, cell):
        atomic = self.model(positions, graph._numbers, graph._batch, *graph._directed(), cell,
                            _fp64_energy=True).reshape(-1)
        if self._ordinary_zbl is not None:
            atomic = atomic + self._ordinary_zbl.torch_atomic(graph, self._bond_vectors(graph, positions, cell))
        return atomic

    def _bond_vectors(self, graph, positions, cell):
        fp64 = self._spec["fp64_inference"] or self._spec["fp64_training"]
        return graph._vectors(positions, cell, fp64=fp64)

    def _direct_inference(self):
        if self._direct_plan is None:
            self._direct_plan = prepare_periodic(self.model, bessel_basis=self._spec["bessel_basis"],
                                                 fp64_scalar_product="scalar_product" in self._spec,
                                                 ordinary_zbl=self._ordinary_zbl_config)
        return self._direct_plan

    def _large_dense_graph(self, graph):
        return graph.num_atoms >= 1024 and graph.num_bonds >= 16 * graph.num_atoms

    def _bounded_workspace(self, graph, spec=None):
        specs = self._message_specs if spec is None else (spec,)
        return any(s["bounded_training_workspace"] and graph.num_atoms * s["plan"]["odim"] * 4 > (64 << 20)
                   for s in specs)

    def _use_joint_adjoint(self, graph, spec=None):
        return self._spec["joint_adjoint"] and (self._large_dense_graph(graph) or self._bounded_workspace(graph, spec))

    def _prepare_joint_adjoint(self, *, bounded=False, spec=None):
        from ..models.periodic import joint_message

        spec = self._spec if spec is None else spec
        if "joint_extension" not in spec:
            degree_layout = spec["live_gate_degree_layout"]
            extension = joint_message.prepare(spec, tiled=degree_layout and self.model.channels >= 128)
            spec.update(joint_extension=extension, joint_gate_shards=2 if degree_layout else 1)
        if bounded and "tiled_cotangent_extension" not in spec:
            spec["tiled_cotangent_extension"] = joint_message.prepare(spec, cotangent_tile=True)
        return joint_message.Message

    def _energy_from_bonds(self, graph, positions, cell, vectors, distance, elements, rows, *,
                           joint=False, direction=None, interpolation=None, feature_exchange=None):
        from ..models import generated_direction_harmonics as angular
        from ..models.periodic import live_message, live_radial, polynomial
        from ..models.periodic.message_projection import ProjectJointMessage, ProjectMessage, linear_up_packed
        from ..models.periodic.moments import first_message, first_weights, fold_selector_weights
        from ..models.streamed_gate_message import _folded_weights

        first = self.model.interactions[0]
        radial, spec = self._radial, self._spec
        fused_interpolation = spec["fused_interpolation"]
        fuse_moments = (self._first_message_spec is None and joint
                        and spec.get("fused_live_moments", self._large_dense_graph(graph)))
        selector = frozen_selector = None
        bounded = joint and self._bounded_workspace(graph)
        if (self.training and fuse_moments and bounded) or fused_interpolation:
            from ..models.pure_cartesian_ictd_fix import ElementConditionedLinearSO3

            candidate = first.message_selector
            if not first.use_self_connection and type(candidate) is ElementConditionedLinearSO3 and candidate.bias is None:
                if self.training:
                    selector = candidate
                else:
                    frozen_selector = candidate
        if direction is None:
            direction = vectors / distance[:, None].clamp_min(1e-8)
        direction = direction.float()
        degree = self.model.ictd_fix_edge_lmax
        angular_plan = angular._plan(direction, degree)
        if angular_plan is None:
            from ..models.ictd_irreps import direction_harmonics_all

            harmonics = torch.cat(direction_harmonics_all(direction, degree), dim=-1)
        else:
            harmonics = angular._Harmonics.apply(direction, angular_plan)
        normalization, atomic_auxiliary = (None,) * len(self.model.interactions), None
        if radial is None:
            from ..models.periodic import exact_message
            from ..models.radial_basis import mace_radial_embedding

            auxiliary = spec["auxiliary"]
            if auxiliary is None:
                embed = partial(mace_radial_embedding, r_max=self.model.max_radius,
                    number_of_basis=self.model.number_of_basis, function_type=self.model.function_type,
                    polynomial_cutoff_p=self.model.polynomial_cutoff_p,
                    sqrt_num_basis_norm=self.model.radial_sqrt_num_basis,
                    bessel_basis=spec["bessel_basis"])
                basis = exact_message.RadialEmbedding.apply(distance, embed, self.model.number_of_basis,
                                                            spec["page_edges"])
            else:
                basis, normalization, atomic_auxiliary = auxiliary(graph, distance)
        elif interpolation is None:
            coordinate, interval = polynomial.coordinates(distance, radial)
            coordinate = coordinate.float()
        else:
            coordinate, interval = interpolation
        endpoints = graph._source, graph._receiver, graph._pointer, graph._incidences

        def first_layer(_node_features):
            if self._first_message_spec is not None:
                return later_message(_node_features, first, self._first_message_spec, None)
            if self.training:
                table = live_radial.coefficients(first.fc, radial).to(positions)
                weights = first_weights(first, self.model.node_embedding, elements, self._first_specs,
                                        fp64=spec["fp64_first_projection"])
                if fuse_moments:
                    return first_message(graph, harmonics, self._first_specs, self._odd, weights, None,
                                         live=(coordinate, interval, table), selector=selector, rows=rows,
                                         normalizer=1/max(first.avg_num_neighbors, 1e-8),
                                         checkpoint_projection=bounded)
                hidden = live_radial._LiveValues.apply(coordinate, interval, table)
                return first_message(graph, harmonics, self._first_specs, self._odd, weights, hidden)
            cached = self._first_weight_cache
            if cached is None or cached[0] is not elements:
                weights = first_weights(first, self.model.node_embedding, elements, self._first_specs,
                                        fp64=spec["fp64_inference"])
                if frozen_selector is not None:
                    weights = fold_selector_weights(weights, frozen_selector, rows, 1 / max(first.avg_num_neighbors, 1e-8))
                cached = elements, weights
                self._first_weight_cache = cached
            if radial is None:
                message = exact_message.first_message(graph, harmonics, self._first_specs, self._odd, cached[1],
                    basis, first.fc, spec["radial_hidden_weights"][0], spec["page_edges"])
                return message if normalization[0] is None else message * normalization[0]
            return first_message(graph, harmonics, self._first_specs, self._odd, cached[1], None,
                                 polynomial=(coordinate, interval, self._radial), rows=rows,
                                 fuse_angular=fused_interpolation)

        first_layer.selector_folded = selector is not None or frozen_selector is not None
        if (self._accelerated_training and self._first_message_spec is not None and joint and not bounded
                and self._first_message_spec["live_gate_degree_layout"]
                and not self._bounded_workspace(graph, self._first_message_spec)
                and getattr(rows, "layout", None) is not None):
            from ..models.pure_cartesian_ictd_fix import ElementConditionedLinearSO3
            if (not first.use_self_connection and type(first.message_selector) is ElementConditionedLinearSO3
                    and first.message_selector.bias is None):
                selector = first.message_selector
                first_layer.selector_folded = True

        def later_message(node_features, layer, message_spec, receiver_scale):
            from ..interfaces.ghost_features import project_owned

            x = project_owned(lambda values: linear_up_packed(values, layer.linear_up,
                                                             accelerated=self._accelerated_training),
                              node_features, feature_exchange)
            if not self.training:
                if radial is None:
                    message = exact_message.Message.apply(x, harmonics, basis, *endpoints, message_spec)
                    return message if receiver_scale is None else message * receiver_scale
                return polynomial.Message.apply(x, harmonics, coordinate, interval, *endpoints, message_spec)
            unit, gate, _ = _folded_weights(layer.tp, layer.fc[-1], x)
            table = live_radial.projected_coefficients(layer.fc, radial, gate)
            weights = tuple(layer.message_linear.weights[str(l)] for l in range(layer.target_lmax + 1))
            args = x, harmonics, coordinate, interval, table, unit, *endpoints, message_spec
            if joint and x.requires_grad and self._use_joint_adjoint(graph, message_spec):
                layer_bounded = self._bounded_workspace(graph, message_spec)
                message = self._prepare_joint_adjoint(bounded=layer_bounded, spec=message_spec)
                if layer_bounded:
                    return ProjectJointMessage.apply(*args, *weights)
            else:
                message = live_message.Message
            out = message.apply(*args)
            if layer is first and selector is not None:
                if (self._spec.get("fast_frame") and joint and not bounded and out.size(0)>=8192
                        and getattr(rows,"layout",None) is not None
                        and out.shape == (x.size(0), len(weights)**2 * 64)
                        and all(w.shape == (64,64) and selector.weights[str(l)].shape[1:] == (64,64)
                                and message_spec["plan"]["counts"][l] == 1
                                and message_spec["plan"]["ooffset"][l] == l*l*64
                                for l,w in enumerate(weights))):
                    from ..models.periodic.selector_packing import folded
                    return folded(out,weights,selector,rows,first.avg_num_neighbors)
                from ..models.packed_species import packed_species_linear
                from ..models.periodic.message_projection import _JoinDegrees
                widths = tuple(w.size(1) * (2*l+1) * out.size(0) for l,w in enumerate(weights))
                blocks = out.flatten().split(widths)
                projected = []
                for l,(flat,w) in enumerate(zip(blocks, weights)):
                    features = flat.view(out.size(0), 2*l+1, w.size(1)).transpose(1,2)
                    combined = (selector.weights[str(l)] @ w) / max(first.avg_num_neighbors,1e-8)
                    value = packed_species_linear(features,combined,rows)
                    projected.append(value.flatten(1))
                return _JoinDegrees.apply(*projected)
            if self._spec.get("fast_frame") and joint and not bounded and layer is not first and layer.use_self_connection:
                weights=tuple(w/max(layer.avg_num_neighbors,1e-8) for w in weights)
            return ProjectMessage.apply(out, message_spec["plan"], *weights)

        messages = (first_layer, *(partial(later_message, layer=layer, message_spec=message_spec, receiver_scale=scale)
                                  for layer, message_spec, scale in zip(
                                      self.model.interactions[1:], self._message_specs, normalization[1:], strict=True)))
        if self._spec.get("fast_frame") and joint and not bounded:
            for callback,layer in zip(messages[1:],self.model.interactions[1:]):
                callback.selector_folded=bool(layer.use_self_connection)
        atomic = self.model(positions, graph._numbers, graph._batch, None, None, None, cell,
                            _periodic_messages=messages, _periodic_species_rows=rows,
                            _periodic_flat_contraction=bounded or self._accelerated_training, _fp64_energy=True,
                            _periodic_training_execution=self.training_execution or "auto",
                            _periodic_scalar_product=spec.get("scalar_product")).reshape(-1)
        if atomic_auxiliary is not None:
            atomic = atomic + atomic_auxiliary
        if self._ordinary_zbl is not None and not (
                self._accelerated_training and joint and distance.dtype == torch.float64 and distance.numel() > 8192
                and bool((distance.detach().amin() > self._ordinary_zbl.outer * (1.+1.e-10)+1.e-10).item())):
            atomic = atomic + self._ordinary_zbl.torch_atomic(graph, vectors)
        return atomic

    def atomic_energy(self, graph: PeriodicGraph, positions, cell):
        """Return per-atom interaction energy for a reusable graph."""
        if torch.is_inference_mode_enabled():
            raise ValueError("Use no_grad for periodic energy-only inference")
        elements, rows = self._validate(graph, positions, cell)
        vectors = self._bond_vectors(graph, positions, cell)
        distance = vectors.norm(dim=-1)
        interpolation, use_direct = self._radial_coordinates(distance)
        if use_direct:
            if not self.training:
                return self._direct_inference().atomic_energy(graph, positions, cell)
            return self._exact_energy(graph, positions, cell)
        return self._energy_from_bonds(graph, positions, cell, vectors, distance, elements, rows,
                                       interpolation=interpolation)

    def energy_and_forces(self, graph: PeriodicGraph, positions, cell, *, stress=False, owned_mask=None,
                          create_graph=None, feature_exchange=None):
        """Evaluate energy, force and optional symmetric stress on a prepared graph.

        Energies exclude external atomic offsets. Force-loss training retains the
        graph for a second backward targeting model parameters.
        """
        create_graph = self.training if create_graph is None else bool(create_graph)
        if create_graph and not self.training:
            raise ValueError("Use a training periodic plan for force-loss derivatives")
        if feature_exchange is not None and self.training:
            raise ValueError("Ghost feature transport is for frozen inference")
        if torch.is_inference_mode_enabled():
            raise ValueError("Full forces require autograd; use no_grad instead of inference_mode")
        if owned_mask is not None and (owned_mask.shape != (graph.num_atoms,) or owned_mask.requires_grad):
            raise ValueError("owned_mask must be a fixed [N] tensor")
        elements, rows = self._validate(graph, positions, cell)
        fused_interpolation = self._spec["fused_interpolation"]
        if self._native_inference is not None and (not graph.num_bonds or cell.size(0) != 1):
            self._native_inference._c64_spec = None
            self._native_inference._c64_first = None
            self._native_inference._ordinary_receiver_specs = {}
            self._native_inference._ordinary_forward_specs = {}
        if self._native_inference is not None and cell.size(0) == 1 and graph.num_bonds:
            types = graph._native_model_types(elements)
            result = self._native_inference.evaluate(graph, positions, cell, types, stress=stress,
                                                     owned_mask=owned_mask, feature_exchange=feature_exchange)
            if result is not None:
                return result
            return self._direct_inference().energy_and_forces(graph, positions, cell, stress=stress,
                                                              owned_mask=owned_mask, feature_exchange=feature_exchange)

        def reduce(atomic):
            selected = atomic if owned_mask is None else atomic * owned_mask.to(atomic)
            if graph._min_cells == 1:
                total = selected.sum().view(1)
                return torch.cat((total, total.new_zeros(cell.size(0) - 1))) if cell.size(0) > 1 else total
            return selected.new_zeros(cell.size(0)).index_add(0, graph._batch, selected)

        with torch.enable_grad():
            vectors = self._bond_vectors(graph, positions, cell).requires_grad_(True)
            stress_value = None
            direction = None
            if self._spec.get("fused_bond_geometry"):
                from ..models.periodic.geometry import BondGeometry

                direction, distance = BondGeometry.apply(vectors)
            else:
                distance = vectors.norm(dim=-1)
            interpolation, use_direct = self._radial_coordinates(distance)
            if use_direct:
                if not self.training:
                    return self._direct_inference().energy_and_forces(graph, positions, cell, stress=stress,
                                                                      owned_mask=owned_mask, feature_exchange=feature_exchange)
                pos = positions if positions.requires_grad else positions.detach().requires_grad_(True)
                if stress:
                    strain = cell.new_zeros(cell.shape, requires_grad=True)
                    deformation = torch.eye(3, device=cell.device, dtype=cell.dtype) + .5 * (strain + strain.mT)
                    deformed = torch.bmm(pos.unsqueeze(1), deformation[graph._batch]).squeeze(1)
                    atomic = self._exact_energy(graph, deformed, cell @ deformation)
                    targets = pos, strain
                else:
                    atomic = self._exact_energy(graph, pos, cell)
                    targets = (pos,)
                energy = reduce(atomic)
                total = energy.sum() + sum(target.sum() * 0. for target in targets)
                derivative = torch.autograd.grad(total, targets, create_graph=create_graph)
                force = -derivative[0]
                virial = derivative[1] if stress else None
            else:
                atomic = self._energy_from_bonds(graph, positions, cell, vectors, distance, elements, rows,
                                                joint=create_graph, direction=direction, interpolation=interpolation,
                                                feature_exchange=feature_exchange)
                energy = reduce(atomic)
                derivative, = torch.autograd.grad(energy.sum(), vectors, create_graph=create_graph)
                force = torch.zeros_like(positions, dtype=derivative.dtype).index_add_(0, graph._source, derivative)
                force.index_add_(0, graph._receiver, -derivative)
                virial = None
                if stress:
                    from ..models.bond_virial import BondVirial

                    cached = self._virial_cache
                    if cached is None or cached[0] is not graph or cached[1] != cell.size(0):
                        reduction = (BondVirial.single(vectors) if cell.size(0) == 1 else
                                     BondVirial(graph._batch[graph._source], cell.size(0)))
                        cached = graph, cell.size(0), reduction
                        self._virial_cache = cached
                    stress_value = cached[2].stress(vectors if create_graph else vectors.detach(), derivative, cell)
            result = {"energy": energy, "forces": force.to(positions), "atomic_energy": atomic}
            if stress:
                if stress_value is not None:
                    result["stress"] = stress_value
                else:
                    volume = cell.to(virial).det().abs().clamp_min(1e-10).view(-1, 1, 1)
                    result["stress"] = (virial / volume).to(cell)
        return result if create_graph else {key: value.detach() for key, value in result.items()}

    def energy_and_forces_host(self, graph: PeriodicGraph, positions, cell, *, stress=False, owned_mask=None):
        """Evaluate a frozen plan with a CPU or plan-device cell and return CPU tensors."""
        if torch.is_inference_mode_enabled():
            raise ValueError("Use no_grad for periodic host inference")
        if self.training or positions.device.type != "cpu" or (cell.device.type != "cpu" and cell.device != self._device):
            raise ValueError("Host inference requires a frozen periodic plan, CPU positions and a CPU or plan-device cell")

        from ..models.periodic.frozen_inference import host_outputs

        return host_outputs(self, graph, positions, cell, stress=stress, owned_mask=owned_mask)
