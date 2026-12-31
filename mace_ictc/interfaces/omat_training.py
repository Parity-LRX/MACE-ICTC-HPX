# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Live canonical OMat parameters with dynamic HPX force/stress training.

Conversion and its affine parameter map are prepared in memory. No converted
checkpoint, experiment runtime or model-specific parameter-map file is needed.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, replace
from math import isfinite
from os import PathLike

import torch
from torch import nn
from torch.nn import functional as F

from .._defaults import DEFAULT_RADIAL_LOWER_A
from .._training_autograd import training_autograd
from ..models.operator_plans import supports_triton_cuda


@dataclass(frozen=True)
class OMatTrainingConfig:
    """Explicit half bonds with current-forward radial compression by default.

    ``tabulate_radial=False`` selects the direct recipe. The default quintic
    interpolant rebuilds all learned coefficients on every forward; it never
    saves an inference table or learned activation across optimizer steps.
    ``min_bond_A`` is the interpolation lower bound (r_min). Shorter bonds use
    the complete original direct radial path for that call.
    ``topology_schedule`` selects the dataset preparation default; preprocessed
    snapshots avoid pairing directed neighbors again in each microbatch.
    """

    edge_chunk_size: int = 65536
    cache_gates: bool = True
    joint_mixed: bool = True
    species_linear_schedule: str = "batched"
    adjoint_tile: int | None = None
    tabulate_radial: bool = True
    min_bond_A: float = DEFAULT_RADIAL_LOWER_A
    intervals: int = 384
    radial_table_layout: str = "occupied"
    radial_linear_schedule: str = "split"
    radial_pair_sharing: bool = True
    radial_basis_cache_bytes: int = 64 << 20
    radial_projection_schedule: str = "bounded"
    radial_projection_chunk_bytes: int = 256 << 20
    radial_message_schedule: str = "projected"
    training_execution: str = "auto"
    topology_schedule: str = "preprocessed"

    def __post_init__(self):
        if self.topology_schedule not in ("preprocessed", "directed"):
            raise ValueError("topology_schedule must be preprocessed or directed")
        if self.training_execution not in ("auto", "legacy"):
            raise ValueError("training_execution must be auto or legacy")
        if type(self.edge_chunk_size) is not int or self.edge_chunk_size < 1:
            raise ValueError("edge_chunk_size must be a positive integer")
        if type(self.cache_gates) is not bool or type(self.joint_mixed) is not bool:
            raise TypeError("cache_gates and joint_mixed must be bools")
        if self.species_linear_schedule not in ("batched", "grouped"):
            raise ValueError("species_linear_schedule must be batched or grouped")
        if self.adjoint_tile is not None and (
                type(self.adjoint_tile) is not int or self.adjoint_tile not in (32, 64)):
            raise ValueError("adjoint_tile must be None, 32 or 64")
        if type(self.tabulate_radial) is not bool:
            raise TypeError("tabulate_radial must be a bool")
        if not isfinite(self.min_bond_A) or self.min_bond_A <= 0:
            raise ValueError("min_bond_A must be finite and positive")
        if type(self.intervals) is not int or self.intervals < 4:
            raise ValueError("intervals must be an integer of at least four")
        if self.radial_table_layout not in ("full", "occupied"):
            raise ValueError("radial_table_layout must be full or occupied")
        if self.radial_linear_schedule not in ("stacked", "split"):
            raise ValueError("radial_linear_schedule must be stacked or split")
        if type(self.radial_pair_sharing) is not bool:
            raise TypeError("radial_pair_sharing must be a bool")
        if type(self.radial_basis_cache_bytes) is not int or self.radial_basis_cache_bytes < 0:
            raise ValueError("radial_basis_cache_bytes must be a nonnegative integer")
        if self.radial_projection_schedule not in ("bounded", "full"):
            raise ValueError("radial_projection_schedule must be bounded or full")
        if type(self.radial_projection_chunk_bytes) is not int or self.radial_projection_chunk_bytes < 1:
            raise ValueError("radial_projection_chunk_bytes must be a positive integer")
        if self.radial_message_schedule not in ("projected", "hidden"):
            raise ValueError("radial_message_schedule must be projected or hidden")


class OMatTrainingTopology:
    """Immutable validated host half bonds, independent of coordinates/weights.

    Validate each dataset graph once with ``from_directed``. ``batch`` composes
    those snapshots without re-pairing edges; ``prepare_training_graph`` still
    builds the current device CSR. Rebuild snapshots when neighbors change.
    """

    @classmethod
    def from_directed(cls, numbers, batch, source, receiver, unit_shifts):
        from ..hp.periodic_graph import PeriodicGraph

        graph = PeriodicGraph.from_directed(numbers, batch, source, receiver, unit_shifts, device="cpu")
        value = cls.__new__(cls)
        value._fields = tuple(getattr(graph, name) for name in
                              ("_numbers", "_batch", "_source", "_receiver", "_lattice"))
        value._num_graphs = graph._min_cells
        return value

    @classmethod
    def from_mace(cls, data, atomic_numbers):
        attrs = data["node_attrs"].detach().cpu()
        numbers = torch.as_tensor(atomic_numbers).detach().cpu().reshape(-1)
        if (attrs.ndim != 2 or attrs.size(1) != numbers.numel()
                or not torch.equal(attrs, F.one_hot(attrs.argmax(-1), attrs.size(1)).to(attrs))):
            raise ValueError("Use the complete checkpoint element bank for OMat topology")
        source, receiver = data["edge_index"]
        batch = data.get("batch")
        if batch is None:
            batch = torch.zeros(attrs.size(0), dtype=torch.long)
        return cls.from_directed(numbers[attrs.argmax(-1)], batch, source, receiver, data["unit_shifts"])

    @classmethod
    def batch(cls, topologies):
        items = tuple(topologies)
        if not items or any(not isinstance(item, cls) for item in items):
            raise ValueError("Supply one or more validated OMatTrainingTopology snapshots")
        fields = [[] for _ in range(5)]
        nodes = graphs = 0
        for item in items:
            numbers, batch, source, receiver, lattice = item._fields
            for target, part in zip(fields, (numbers, batch + graphs, source + nodes, receiver + nodes, lattice)):
                target.append(part)
            nodes += numbers.numel()
            graphs += item._num_graphs
        value = cls.__new__(cls)
        value._fields = tuple(torch.cat(parts) for parts in fields)
        value._num_graphs = graphs
        return value

    def _device_graph(self, device, *, accelerated=False):
        from ..hp.periodic_graph import PeriodicGraph

        numbers, batch, source, receiver, lattice = (part.to(device) for part in self._fields)
        return PeriodicGraph._from_validated_half_bonds(numbers, batch, source, receiver, lattice,
                                                       num_graphs=self._num_graphs, split_species=accelerated)


class _OMatModules(nn.Module):
    def __init__(self, core, native):
        super().__init__()
        self.core = core
        self.radial_embedding = copy.deepcopy(native.radial_embedding)
        self.pair_repulsion = copy.deepcopy(native.pair_repulsion_fn)
        self.density_functions = nn.ModuleList(
            copy.deepcopy([layer.density_fn for layer in native.interactions]))
        self.register_buffer("atomic_numbers", native.atomic_numbers.detach().clone().reshape(-1))
        self.register_buffer("atomic_energies", native.atomic_energies_fn.atomic_energies.detach().clone().reshape(-1))
        self.register_buffer("interaction_scale", native.scale_shift.scale.detach().clone().reshape(()))


def _algebra(native):
    from mace.modules.blocks import RealAgnosticInteractionBlock, RealAgnosticResidualInteractionBlock

    result = copy.deepcopy(native)
    result.interactions[0].__class__ = RealAgnosticInteractionBlock
    result.interactions[1].__class__ = RealAgnosticResidualInteractionBlock
    del result.pair_repulsion_fn
    del result.radial_embedding.distance_transform
    return result


def _training_modules(native):
    """Recover and validate the converter's affine map, as in the training recipe."""
    from .foundation_hp import _LOAD_LOCK
    from .mace_converter import convert_mace_to_ictd
    from ..cli.convert_mace import _extract_mace_config, build_ictd_from_mace_config

    with _LOAD_LOCK, torch.no_grad():
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            source = copy.deepcopy(native).double()
            original = {name: value.detach().clone() for name, value in source.state_dict().items()}
            cfg = _extract_mace_config(_algebra(source))
            core = build_ictd_from_mace_config(cfg, product_backend="ictd-bridge-u",
                                             dtype=torch.float64, device=torch.device("cpu"))
            target = _OMatModules(core, source)

            def transfer():
                target.radial_embedding.load_state_dict(source.radial_embedding.state_dict())
                target.pair_repulsion.load_state_dict(source.pair_repulsion_fn.state_dict())
                for density, layer in zip(target.density_functions, source.interactions, strict=True):
                    density.load_state_dict(layer.density_fn.state_dict())
                convert_mace_to_ictd(_algebra(source), target.core)

            transfer()
            target.requires_grad_(True)
            for layer in target.core.interactions:
                layer.tp.weight.requires_grad_(False)
            canonical = list(source.named_parameters())
            outputs = [(name, value) for name, value in target.named_parameters() if value.requires_grad]
            count = sum(parameter.numel() for _, parameter in canonical)
            if sum(parameter.numel() for _, parameter in outputs) != count:
                raise ValueError("OMat conversion does not preserve the canonical parameter count")

            def fill(vector):
                start = 0
                for _, parameter in canonical:
                    size = parameter.numel()
                    parameter.copy_(vector[start:start + size].reshape_as(parameter))
                    start += size
                transfer()
                return {name: parameter.detach().clone() for name, parameter in outputs}

            zero = fill(torch.zeros(count, dtype=torch.float64))
            one = fill(torch.ones(count, dtype=torch.float64))
            coded = fill(torch.arange(1, count + 1, dtype=torch.float64))
            mapping, all_indices = {}, []
            for name, parameter in outputs:
                gain = one[name] - zero[name]
                if not bool((gain.abs() > 1e-14).all()):
                    raise ValueError(f"OMat conversion has an unmapped parameter: {name}")
                decoded = (coded[name] - zero[name]) / gain
                indices = decoded.round().long() - 1
                if (int(indices.min()) < 0 or int(indices.max()) >= count
                        or float((decoded - decoded.round()).abs().max()) >= 1e-3):
                    raise ValueError(f"OMat conversion is not a diagonal affine parameter map: {name}")
                mapping[name] = dict(indices=indices, gain=gain, offset=zero[name], shape=list(parameter.shape))
                all_indices.append(indices.flatten())
            if not torch.equal(torch.sort(torch.cat(all_indices)).values, torch.arange(count)):
                raise ValueError("OMat conversion must map every canonical parameter exactly once")
            del zero, one, coded, all_indices
            probe = torch.randn(count, generator=torch.Generator().manual_seed(20261118), dtype=torch.float64)
            actual = fill(probe)
            maximum_error = 0.
            for name, spec in mapping.items():
                predicted = probe[spec["indices"]] * spec["gain"] + spec["offset"]
                maximum_error = max(maximum_error, float((predicted - actual[name]).abs().max()))
                if not torch.allclose(predicted, actual[name], rtol=1e-9, atol=1e-10):
                    raise ValueError(f"OMat affine parameter map failed an independent probe: {name}")
            source.load_state_dict(original, strict=True)
            transfer()  # Retain this checkpoint's actual coupling tensors, not probe weights.
            for spec in mapping.values():
                spec["gain"], spec["offset"] = spec["gain"].float(), spec["offset"].float()
            report = dict(native_names=[name for name, _ in canonical], target=mapping,
                          parameters=count, probe_max_abs=maximum_error)
            target = target.float().requires_grad_(False)
            target.core.edge_compute_dtype = torch.float32
            target.core.preserve_edge_order = target.core.skip_input_validation = True
            for module in target.core.modules():
                if hasattr(module, "internal_compute_dtype"):
                    module.internal_compute_dtype = torch.float32
            return target, report
        finally:
            torch.set_default_dtype(previous)


class _Execution(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, prepared, positions, cell, training, compute_force, compute_stress):
        from .half_bond_repulsion import half_bond_repulsion
        from ..models import generated_direction_harmonics as angular
        from ..models.fused_message import _PathBlocks
        from ..models.paired_training import Message
        from ..models.periodic.message_projection import linear_up_packed
        from ..models.streamed_gate_message import _folded_weights

        model, graph = self.model, prepared.graph
        core = model.core
        source, receiver = graph._source, graph._receiver
        # Avoid cancellation in periodic displacements before FP32 features.
        vectors = graph._vectors(positions, cell, fp64=True).float().detach().requires_grad_(compute_force or compute_stress)
        radius = vectors.norm(dim=-1, keepdim=True)
        direction = vectors / radius.clamp_min(1e-8)
        harmonics = angular._Harmonics.apply(direction, angular._plan(direction, core.ictd_fix_edge_lmax))
        grid = prepared.radial_grid
        tabulate = grid is not None and not bool((radius.detach() < grid.lower).any())
        prepared.radial_route = "table" if tabulate else "direct"
        optimized = prepared.radial_config.training_execution == "auto"
        if tabulate:
            from .omat_live_radial import tables

            coordinate, interval, gates, units, density_edge = tables(model, grid, radius,
                linear_schedule=prepared.radial_config.radial_linear_schedule,
                projection_schedule=prepared.radial_config.radial_projection_schedule,
                projection_chunk_bytes=prepared.radial_config.radial_projection_chunk_bytes,
                message_schedule=prepared.radial_config.radial_message_schedule, accelerated=optimized)
            density_terms = density_edge.split(1, dim=1)
        else:
            radial, cutoff = model.radial_embedding(radius, prepared.attrs,
                torch.stack((source, receiver)), model.atomic_numbers)
            if cutoff is not None:
                raise ValueError("OMat training requires the original radial input cutoff")
            density_terms = tuple(function(radial).square().tanh() for function in model.density_functions)
        density = []
        for terms in density_terms:
            summed = terms.new_zeros(graph.num_atoms, 1)
            density.append(summed.index_add(0, receiver, terms).index_add(0, source, terms))


        from ..models.pure_cartesian_ictd_fix import ElementConditionedLinearSO3, ICTDBridgeUProductBasisBlockSO3
        components = (tabulate and optimized and prepared.radial_config.radial_message_schedule == "projected"
                      and getattr(prepared.rows, "layout", None) is not None and graph.num_atoms >= 8192
                      and len(core.interactions) == len(core.products) == 2 and core.channels == 128
                      and not core.interactions[0].use_self_connection
                      and type(core.interactions[0].message_selector) is ElementConditionedLinearSO3
                      and core.interactions[0].message_selector.bias is None
                      and core.interactions[1].use_self_connection
                      and all(type(product) is ICTDBridgeUProductBasisBlockSO3 for product in core.products)
                      and all(type(layer.message_norm) is nn.Identity and type(layer.message_output_scale) is nn.Identity
                              and len(layer.message_linear.weights) == 4 and spec["plan"]["lmax"] == 3
                              and spec["plan"]["inference_degree_layout"] for layer,spec in zip(core.interactions, prepared.specs)))
        def message_for(index, layer, spec):
            from ..models.pure_cartesian_ictd_fix import ElementConditionedLinearSO3
            fold = (optimized and index == 0 and tabulate and getattr(prepared.rows, "layout", None) is not None
                    and not layer.use_self_connection and type(layer.message_selector) is ElementConditionedLinearSO3
                    and layer.message_selector.bias is None and spec["plan"]["inference_degree_layout"])

            def message(features):
                packed = linear_up_packed(features, layer.linear_up, accelerated=optimized)
                if tabulate:
                    if prepared.radial_config.radial_message_schedule == "hidden":
                        from .omat_hidden_polynomial import hidden_polynomial

                        coefficients, weight = gates[index]
                        hidden = hidden_polynomial(coefficients, coordinate, interval)
                        paths = Message.apply(packed, harmonics, hidden, weight, units[index], source, receiver,
                            graph._pointer, graph._incidences, spec["parity"], spec)
                    else:
                        live = prepared.live_specs[index]
                        if fold and components and training and compute_force and prepared.radial_config.joint_mixed:
                            from . import omat_l0
                            if (omat_l0.canonical_source(core)
                                    and omat_l0.supported(live, packed, harmonics, gates[index], interval, coordinate)):
                                composed=omat_l0.project(packed,layer,prepared.rows,gates[index],interval,graph)
                                if composed is not None:
                                    return omat_l0.Message.apply(harmonics,coordinate,*composed,source,receiver,
                                                                 graph._pointer,graph._incidences)
                        paths = live["live_message_function"].apply(packed, harmonics, coordinate, interval,
                            gates[index], units[index], source, receiver, graph._pointer, graph._incidences, live)
                    if fold:
                        from ..models.packed_species import packed_species_linear
                        blocks = _PathBlocks.apply(paths, spec["plan"])
                        result = []
                        for degree, block in enumerate(blocks):
                            w = layer.message_linear.weights[str(degree)]
                            selector = layer.message_selector.weights[str(degree)]
                            weight = (selector @ w)/max(layer.avg_num_neighbors, 1e-8)
                            term = packed_species_linear(block, weight, prepared.rows)
                            result.append((term.transpose(-2,-1) if components else term).flatten(1))
                        from ..models.periodic.message_projection import _JoinDegrees
                        return _JoinDegrees.apply(*result)
                    if optimized and spec["plan"]["inference_degree_layout"]:
                        from ..models.periodic.message_projection import ProjectMessage
                        weights = tuple(layer.message_linear.weights.values())
                        return ProjectMessage.apply(paths, dict(spec["plan"],accelerated_training=True,
                                                                components=components), *weights)
                    return layer.message_linear(dict(enumerate(_PathBlocks.apply(paths, spec["plan"]))), degree_layout=optimized)
                # Keep radial activations; gates live only in this autograd context.
                hidden = layer.fc[:-1](radial)
                unit, gate, bias = _folded_weights(layer.tp, layer.fc[-1], hidden)
                if bias.numel():
                    raise ValueError("OMat half-bond training requires unbiased radial projections")
                paths = Message.apply(packed, harmonics, hidden, gate, unit, source, receiver,
                    graph._pointer, graph._incidences, spec["parity"], spec)
                return layer.message_linear(dict(enumerate(_PathBlocks.apply(paths, spec["plan"]))), degree_layout=optimized)
            message.selector_folded = fold or (components and index == 1)
            return message

        messages = tuple(message_for(index, layer, spec) for index, (layer, spec) in
                         enumerate(zip(core.interactions, prepared.specs, strict=True)))

        def normalize(index, message):
            factor = float(core.interactions[index].avg_num_neighbors) / (density[index] + 1)
            if optimized:
                from .omat_message_scale import scale
                if components and index==1:
                    return scale(message,factor/max(core.interactions[index].avg_num_neighbors,1.e-8),True)
                return scale(message, factor)
            return message * factor

        dummy = vectors.new_empty(graph.num_atoms, 3)
        atomic = core(dummy, graph._numbers, graph._batch, source, receiver, vectors[:0], cell,
            _periodic_messages=messages, _periodic_species_rows=prepared.rows,
            pre_product_state_callback=normalize, _fp64_energy=True,
            _periodic_flat_contraction="components" if components else optimized,
            _periodic_training_execution=prepared.radial_config.training_execution).reshape(-1)
        pair = half_bond_repulsion(model.pair_repulsion, radius, source, receiver, graph._numbers)
        atomic = atomic + model.interaction_scale.double() * pair
        offsets = model.atomic_energies.double().index_select(0, prepared.species)
        interaction = atomic.new_zeros(cell.size(0)).index_add(0, graph._batch, atomic)
        energy = atomic.new_zeros(cell.size(0)).index_add(0, graph._batch, atomic + offsets)
        result = dict(energy=energy, interaction_energy=interaction, atomic_energy=atomic + offsets)
        if compute_force or compute_stress:
            with training_autograd(vectors, enabled=training and optimized):
                gradient, = torch.autograd.grad(atomic.sum(), vectors, create_graph=training, retain_graph=training)
        if compute_force:
            forces = gradient.new_zeros((graph.num_atoms, 3), dtype=torch.float64)
            forces.index_add_(0, source, gradient.double()).index_add_(0, receiver, -gradient.double())
            result["forces"] = forces.float()
        if compute_stress:
            result["stress"] = prepared._stress(vectors, gradient, cell)
            if not training:
                result["stress"] = result["stress"].detach()
        return result


class OMatTrainHP(nn.Module):
    """Train original two-density OMat weights through explicit HPX half bonds.

    The native copy owns all learned parameters and optimizer state. Prepare on
    CUDA FP32 after moving the model. Save ``native.state_dict()`` for recovery
    or the complete ``native`` model for frozen inference/LAMMPS deployment.
    """

    def __init__(self, checkpoint, *, config=None):
        super().__init__()
        from .foundation_hp import load_foundation_checkpoint
        from ..cli.convert_mace import _extract_mace_config

        if isinstance(checkpoint, (str, PathLike)):
            native = load_foundation_checkpoint(checkpoint)
        else:
            from e3nn.o3._spherical_harmonics import _spherical_harmonics

            # Fresh e3nn models can hold a non-pickleable ScriptFunction. Use
            # the same mathematical function as the checkpoint loader, without
            # changing the caller's module or the process-wide e3nn JIT mode.
            memo = {id(module.sph_func): _spherical_harmonics for module in checkpoint.modules()
                    if module.__class__.__name__ == "SphericalHarmonics"
                    and isinstance(getattr(module, "sph_func", None), torch.jit.ScriptFunction)}
            native = copy.deepcopy(checkpoint, memo)
        native = native.cpu().float()
        cfg = _extract_mace_config(native)
        names = [type(layer).__name__ for layer in native.interactions]
        if (names != ["RealAgnosticDensityInteractionBlock", "RealAgnosticDensityResidualInteractionBlock"]
                or len(cfg.get("heads", ["Default"])) != 1 or cfg.get("use_last_readout_only", False)
                or cfg.get("distance_transform") != "Agnesi" or not cfg.get("pair_repulsion")
                or not getattr(native.radial_embedding, "apply_cutoff", True)):
            raise ValueError("OMat training requires two density interactions, one head, Agnesi and input-cutoff ZBL")
        for name, value in dict(heads=cfg["heads"], num_heads=1, apply_cutoff=True,
                use_last_readout_only=False, embedding_specs=None, cueq_config=None, oeq_config=None).items():
            if not hasattr(native, name):
                setattr(native, name, value)
        self.native = native.requires_grad_(True)
        target, self._mapping = _training_modules(native)
        self.execution = _Execution(target)
        self._generation = 0
        self._binding = self._specs = None
        self.configure_training(config or OMatTrainingConfig())

    def _apply(self, function, recurse=True):
        result = super()._apply(function, recurse=recurse)
        self._binding = self._specs = None
        self._basis_reuse = None
        self._generation = getattr(self, "_generation", 0) + 1
        return result

    def configure_training(self, config=None, **options):
        if config is not None and options:
            raise ValueError("Pass a config or keyword settings, not both")
        config = config or OMatTrainingConfig(**options)
        if not isinstance(config, OMatTrainingConfig):
            raise TypeError("config must be OMatTrainingConfig")
        self.training_config = config
        self._basis_reuse = None
        self._binding = self._specs = None
        self._generation += 1
        return dict(**asdict(config), first_message="polynomial" if config.tabulate_radial else "direct",
                    radial_activations="current-forward coefficients" if config.tabulate_radial else "retained",
                    canonical_binding="local", energy_accumulation="float64 including ZBL")

    def check_training(self):
        sample = next(self.native.parameters())
        core = self.execution.model.core
        reasons = []
        if sample.device.type != "cuda" or sample.dtype != torch.float32:
            reasons.append("OMat training requires CUDA FP32")
        elif not supports_triton_cuda(sample.device):
            reasons.append("Generated OMat training requires SM80 or newer")
        tile = self.training_config.adjoint_tile or (64 if core.channels % 64 == 0 else 32)
        if core.channels % tile or not 1 <= core.ictd_fix_edge_lmax <= 3:
            reasons.append("Explicit OMat training requires complete 32/64-channel tiles and edge L1-3")
        return {**asdict(self.training_config), "supported": not reasons, "reasons": reasons,
                "canonical_parameters": self._mapping["parameters"],
                "parameter_map_probe_max_abs": self._mapping["probe_max_abs"], "adjoint_tile": tile}

    def _prepare_execution(self):
        from .canonical_binding import LocalBinding
        from ..hp.runtime import configure_model
        from ..models.fp32_policy import strict_fp32
        from ..models.paired_training import prepare_layer

        status = self.check_training()
        if not status["supported"]:
            raise ValueError("; ".join(status["reasons"]))
        strict_fp32()
        if self._specs is None:
            cfg, core = self.training_config, self.execution.model.core
            configure_model(core, training=True, policy="generated", layout="fused_pack",
                message_schedule="roles", species_schedule="indexed", graph_reduction="csr",
                topology_backend="device", csr_accumulator_limit=24, csr_slice_search=True,
                geometry_schedule="streamed", inference_message_layout="native", gate_cache_bytes=0,
                message_chunk_edges=cfg.edge_chunk_size, training_gate_schedule="recompute",
                mixed_channel_tile=status["adjoint_tile"], radial_checkpoint=False)
            self._specs = tuple(prepare_layer(layer, edge_chunk_size=cfg.edge_chunk_size,
                adjoint_tile=status["adjoint_tile"], cache_gates=cfg.cache_gates, joint_mixed=cfg.joint_mixed)
                for layer in core.interactions)
            self._binding = LocalBinding(list(self.native.named_parameters()), self._mapping)
        return self._specs

    def _bound(self):
        result = self._binding()
        native = self.native
        prefixes = [("radial_embedding", native.radial_embedding), ("pair_repulsion", native.pair_repulsion_fn)]
        prefixes += [(f"density_functions.{i}", layer.density_fn) for i, layer in enumerate(native.interactions)]
        for prefix, module in prefixes:
            for name, value in module.named_buffers():
                result[f"model.{prefix}.{name}"] = value
        result.update({"model.atomic_numbers": native.atomic_numbers.reshape(-1),
            "model.atomic_energies": native.atomic_energies_fn.atomic_energies.reshape(-1),
            "model.interaction_scale": native.scale_shift.scale.reshape(()),
            "model.core.energy_output_scale": native.scale_shift.scale.reshape(()),
            "model.core.energy_output_shift": native.scale_shift.shift.reshape(())})
        return result

    def prepare_dataset(self, records, *, topology_schedule=None, reciprocal_shift_atol_A=1e-6):
        """Snapshot CPU records, preparing half bonds once by default.

        Use torch.utils.data.DataLoader(..., collate_fn=dataset.collate_fn).
        Already-running training and custom raw directed batches are unchanged.
        """
        from .omat_dataset import OMatTrainingDataset

        if self.training_config.topology_schedule == "directed" and topology_schedule == "preprocessed":
            raise ValueError("Configure topology_schedule='preprocessed' before preparing preprocessed data")
        return OMatTrainingDataset(records, self.native.atomic_numbers,
            topology_schedule=self.training_config.topology_schedule if topology_schedule is None else topology_schedule,
            reciprocal_shift_atol_A=reciprocal_shift_atol_A)

    def prepare_training_graph(self, data, *, topology=None, reciprocal_shift_atol_A=1e-6,
                               tabulate_radial=None, min_bond_A=None, intervals=None, radial_table_layout=None,
                               radial_pair_sharing=None, radial_basis_cache_bytes=None,
                               radial_projection_schedule=None, radial_projection_chunk_bytes=None,
                               radial_message_schedule=None):
        return prepare_omat_training(self, data, topology=topology,
            reciprocal_shift_atol_A=reciprocal_shift_atol_A, tabulate_radial=tabulate_radial,
            min_bond_A=min_bond_A, intervals=intervals, radial_table_layout=radial_table_layout,
            radial_pair_sharing=radial_pair_sharing, radial_basis_cache_bytes=radial_basis_cache_bytes,
            radial_projection_schedule=radial_projection_schedule,
            radial_projection_chunk_bytes=radial_projection_chunk_bytes,
            radial_message_schedule=radial_message_schedule)

    def forward(self, data, *, training=True, compute_force=True, compute_stress=False):
        return self.prepare_training_graph(data)(training=training, compute_force=compute_force,
                                                  compute_stress=compute_stress)


class _PreparedTraining:
    def __init__(self, owner, graph, positions, cell, attrs, species, rows, shift_atol, radial_config,
                 previous_radial_grid=None, topology_route="directed"):
        self.model, self.graph = owner, graph
        self.positions, self.cell, self.attrs, self.species, self.rows = positions, cell, attrs, species, rows
        self.reciprocal_shift_atol_A = shift_atol
        self.specs, self.generation = owner._specs, owner._generation
        self._virial = None
        self.radial_config, self.radial_grid = radial_config, None
        self.topology_route = topology_route
        self.live_specs = None
        self.radial_route = "not evaluated"
        if radial_config.tabulate_radial and graph.num_bonds:
            from .omat_live_radial import RadialGrid, prepare_message
            from types import SimpleNamespace

            # Public dataset calls often prepare an independent topology for each
            # batch. Reuse the existing, versioned, bounded fixed radial metadata
            # without retaining any topology, features or learned coefficients.
            token = graph.device, torch.cuda.current_stream(graph.device).cuda_stream
            store = owner._basis_reuse
            if getattr(previous_radial_grid, "token", token) != token:
                previous_radial_grid = None
            if previous_radial_grid is None and store is not None and token == store.token:
                previous_radial_grid = store
            # Build pair metadata once from the canonical buffers used inside
            # functional_call, not first from the converted module's copies.
            self.radial_grid = RadialGrid(owner.execution.model, graph, species, radial_config,
                                         native_radial=owner.native.radial_embedding, previous=previous_radial_grid,
                                         defer_pairs=True)
            grid = self.radial_grid
            grid.token = token
            owner._basis_reuse = None
            if radial_config.training_execution == "auto" and radial_config.radial_basis_cache_bytes:
                owner._basis_reuse = SimpleNamespace(token=token, fixed=grid.fixed,
                    _geometry=grid._geometry, attrs=grid.attrs, radii=grid.radii, inverse=grid.inverse)
            if radial_config.radial_message_schedule == "projected":
                tile = owner.check_training()["adjoint_tile"]
                self.live_specs = tuple(prepare_message(spec, joint_mixed=radial_config.joint_mixed,
                    adjoint_tile=tile, accelerated=radial_config.training_execution == "auto") for spec in self.specs)

    def _stress(self, vectors, derivative, cell):
        if self._virial is None:
            from ..models.bond_virial import BondVirial

            self._virial = (BondVirial.single(vectors) if self.cell.size(0) == 1 else
                            BondVirial(self.graph._batch[self.graph._source], self.cell.size(0)))
        return self._virial.stress(vectors, derivative, cell)

    def with_graph(self, data, *, topology=None):
        return prepare_omat_training(self.model, data, topology=topology,
            reciprocal_shift_atol_A=self.reciprocal_shift_atol_A,
            tabulate_radial=self.radial_config.tabulate_radial, min_bond_A=self.radial_config.min_bond_A,
            intervals=self.radial_config.intervals, radial_table_layout=self.radial_config.radial_table_layout,
            radial_pair_sharing=self.radial_config.radial_pair_sharing,
            radial_basis_cache_bytes=self.radial_config.radial_basis_cache_bytes,
            radial_projection_schedule=self.radial_config.radial_projection_schedule,
            radial_projection_chunk_bytes=self.radial_config.radial_projection_chunk_bytes,
            radial_message_schedule=self.radial_config.radial_message_schedule,
            _previous_radial_grid=self.radial_grid)

    @torch.enable_grad()
    def __call__(self, positions=None, cell=None, *, training=True, compute_force=True, compute_stress=False):
        from ..models.fp32_policy import strict_fp32

        owner = self.model
        if self.generation != owner._generation:
            raise ValueError("Prepare the OMat graph again after moving or reconfiguring the model")
        if torch.is_inference_mode_enabled() or torch.is_autocast_enabled("cuda"):
            raise ValueError("OMat force training requires inference_mode and autocast disabled")
        if type(training) is not bool or type(compute_force) is not bool or type(compute_stress) is not bool:
            raise TypeError("training, compute_force and compute_stress must be bools")
        positions = self.positions if positions is None else positions.to(self.positions)
        cell = self.cell if cell is None else cell.to(self.cell).reshape(-1, 3, 3)
        if positions.shape != self.positions.shape or cell.shape != self.cell.shape:
            raise ValueError("Positions/cells must match the prepared OMat graph")
        strict_fp32()
        with torch.cuda.device(self.graph.device):
            return torch.func.functional_call(owner.execution, owner._bound(),
                (self, positions, cell, training, compute_force, compute_stress), strict=False)

    def backward_loss(self, loss):
        parameters = tuple(p for p in self.model.native.parameters() if p.requires_grad)
        if not parameters:
            raise ValueError("No canonical OMat parameters are trainable")
        with training_autograd(loss, enabled=self.radial_config.training_execution == "auto"):
            loss.backward(inputs=parameters)

    def diagnostics(self):
        return dict(**asdict(self.radial_config), canonical_parameters=self.model._mapping["parameters"],
            half_bonds=self.graph.num_bonds, first_message="polynomial" if self.radial_route == "table" else "direct",
            radial_route=self.radial_route,
            topology_route=self.topology_route,
            radial_counts={} if self.radial_grid is None else dict(self.radial_grid.last_counts),
            radial_basis_cache={} if self.radial_grid is None else self.radial_grid.basis_cache_info(),
            radial_coefficient_dtype="float64" if self.radial_grid is not None else None,
            radial_consumer_dtype="float32" if self.radial_grid is not None else None,
            radial_table_storage_dtype=("float64" if self.radial_config.radial_message_schedule == "hidden"
                                        else "float32") if self.radial_grid is not None else None,
            radial_adjoint=(("joint" if self.radial_config.joint_mixed else "separate") + " polynomial"
                            if self.radial_route == "table" else "explicit half bonds"),
            canonical_binding="local",
            joint_mixed_calls=[spec.get("joint_mixed_calls", 0) for spec in self.specs],
            dynamic_execution=True, energy_accumulation="float64 including ZBL")


def prepare_omat_training(model, data, *, topology=None, reciprocal_shift_atol_A=1e-6,
                          tabulate_radial=None, min_bond_A=None, intervals=None, radial_table_layout=None,
                          radial_pair_sharing=None, radial_basis_cache_bytes=None,
                          radial_projection_schedule=None, radial_projection_chunk_bytes=None,
                          radial_message_schedule=None,
                          _previous_radial_grid=None):
    """Prepare an OMatTrainHP on a complete, reciprocal MACE AtomicData batch.

    Metadata, row grouping and CSR persist; radial activations and gates are
    evaluated from current canonical parameters separately on every forward.
    Radial options override the model configuration for this prepared graph,
    using the same names as MH-1's training interface. The optional table uses
    FP64 value/slope/curvature jets and shared FP32 polynomial mixed adjoints.
    ``radial_basis_cache_bytes`` bounds retained fixed basis jets and metadata;
    zero disables the cache. Any trainable basis remains live on every call.
    """
    from math import isfinite
    from ..hp.periodic_graph import PeriodicGraph
    from ..models.packed_species import PackedSpeciesRows

    if not isinstance(model, OMatTrainHP):
        raise TypeError("Construct OMatTrainHP before preparing its training graph")
    embedded_topology = data["omat_topology"] if "omat_topology" in data else None
    if embedded_topology is not None:
        if not isinstance(embedded_topology, OMatTrainingTopology):
            raise TypeError("omat_topology must be a validated OMatTrainingTopology snapshot")
        if topology is not None and topology is not embedded_topology:
            raise ValueError("Explicit topology conflicts with the batch's omat_topology")
        if topology is None and model.training_config.topology_schedule == "directed":
            raise ValueError("Rebuild the dataset with topology_schedule='directed' for the directed route")
        topology = embedded_topology
    radial_config = replace(model.training_config, **{key: value for key, value in dict(
        tabulate_radial=tabulate_radial, min_bond_A=min_bond_A, intervals=intervals,
        radial_table_layout=radial_table_layout, radial_pair_sharing=radial_pair_sharing,
        radial_basis_cache_bytes=radial_basis_cache_bytes,
        radial_projection_schedule=radial_projection_schedule,
        radial_projection_chunk_bytes=radial_projection_chunk_bytes,
        radial_message_schedule=radial_message_schedule).items() if value is not None})
    if radial_config.min_bond_A >= float(model.execution.model.core.max_radius):
        raise ValueError("min_bond_A must be smaller than the OMat radial cutoff")
    if not isfinite(reciprocal_shift_atol_A) or reciprocal_shift_atol_A < 0:
        raise ValueError("reciprocal_shift_atol_A must be finite and nonnegative")
    model._prepare_execution()
    sample = next(model.native.parameters())
    positions = data["positions"].detach().to(sample)
    attrs = data["node_attrs"].detach().to(sample)
    cell = data["cell"].detach().to(sample).reshape(-1, 3, 3)
    if data["batch"].dtype not in (torch.int32, torch.int64):
        raise ValueError("OMat batch indices must be integers")
    batch = data["batch"].detach().to(device=sample.device, dtype=torch.long)
    if (positions.ndim != 2 or positions.size(1) != 3
            or attrs.shape != (positions.size(0), model.native.atomic_numbers.numel())):
        raise ValueError("Expected positions [N,3] and one-hot attributes over the full OMat element bank")
    species = attrs.argmax(-1)
    if not torch.equal(attrs, torch.zeros_like(attrs).scatter_(1, species[:, None], 1.)):
        raise ValueError("Expected positions [N,3] and one-hot attributes over the full OMat element bank")
    if "head" in data and bool((data["head"] != 0).any()):
        raise ValueError("The supported OMat training architecture has one head")
    if (batch.shape != (positions.size(0),) or batch.numel() == 0
            or not torch.equal(batch.unique(sorted=True), torch.arange(cell.size(0), device=sample.device))):
        raise ValueError("Each nonempty OMat batch graph must have a cell and contiguous graph index")
    numbers = model.native.atomic_numbers.index_select(0, species)
    if topology is None:
        if "edge_index" not in data or "unit_shifts" not in data:
            raise ValueError("Supply a preprocessed OMat batch or complete directed edges and unit_shifts")
        if data["edge_index"].dtype not in (torch.int32, torch.int64):
            raise ValueError("OMat edge indices must be integers")
        source, receiver = data["edge_index"].detach().to(device=sample.device, dtype=torch.long)
        units = data["unit_shifts"].detach().to(sample)
        graph = PeriodicGraph.from_directed(numbers, batch, source, receiver, units, device=sample.device)
        expected_shifts = torch.einsum("ei,eij->ej", units, cell.index_select(0, batch[source]))
        if "shifts" in data and not torch.allclose(data["shifts"].to(sample), expected_shifts,
                                                  rtol=0., atol=reciprocal_shift_atol_A):
            raise ValueError("Cartesian shifts disagree with unit_shifts and cells")
    else:
        if not isinstance(topology, OMatTrainingTopology):
            raise TypeError("topology must be a validated OMatTrainingTopology snapshot")
        graph = topology._device_graph(sample.device, accelerated=radial_config.training_execution=="auto")
        if not torch.equal(graph._numbers, numbers) or not torch.equal(graph._batch, batch):
            raise ValueError("OMat topology must match the current batch's species and atom order")
    _, rows = graph._model_species(tuple(model.native.atomic_numbers.tolist()))
    if model.training_config.species_linear_schedule == "batched":
        rows = PackedSpeciesRows(rows, graph.num_atoms,
                                 accelerated=radial_config.training_execution == "auto")
    return _PreparedTraining(model, graph, positions, cell, attrs, species, rows, reciprocal_shift_atol_A, radial_config,
                             _previous_radial_grid, topology_route="preprocessed" if topology is not None else "directed")


__all__ = ["OMatTrainHP", "OMatTrainingConfig", "OMatTrainingTopology", "prepare_omat_training"]
