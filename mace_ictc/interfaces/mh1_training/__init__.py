"""Dynamic MH-1 energy, force and stress training on a reciprocal graph."""

from __future__ import annotations

from math import isfinite

import torch

from mace_ictc._defaults import DEFAULT_RADIAL_LOWER_A
from mace_ictc._training_autograd import training_autograd
from mace_ictc.hp import direction_harmonics

from ..foundation_training import FoundationTrainHP, FoundationTrainingConfig
from .half_bonds import TrainingHalfBonds
from .live_message import LiveMessages, RadialGrid
from .occupied_radial import OccupiedRadialGrid

__all__ = ["FoundationTrainHP", "FoundationTrainingConfig", "prepare_mh1_training"]


class _PreparedTraining:
    def __init__(self, model, graph, half, intervals, lower, previous, tabulate_radial, radial_table_layout,
                 radial_basis_cache_bytes, radial_table_fusion, reciprocal_shift_atol_A):
        self.model = model
        self.attrs = graph["node_attrs"]
        self.positions = graph["positions"]
        self.src, self.dst = graph["edge_index"]
        self.species = self.attrs.argmax(dim=1)
        self.batch, self.graph_count = graph["batch"], graph["graph_count"]
        self.half = half
        self.shifts = graph["shifts"].index_select(0, half.representatives)
        self.cell = graph.get("cell")
        self._virial = None
        self.lower, self.intervals = lower, intervals
        radial = model.native.radial_embedding
        self.tabulate_radial = tabulate_radial
        self.radial_table_layout = radial_table_layout
        self.radial_basis_cache_bytes = radial_basis_cache_bytes
        self.radial_table_fusion = radial_table_fusion
        self.reciprocal_shift_atol_A = reciprocal_shift_atol_A
        tabulate = tabulate_radial and self.src.numel() > 0 and not any(p.requires_grad for p in radial.parameters())
        old_grid = previous.grid if previous is not None else None
        grid_type = RadialGrid if radial_table_layout == "full" else OccupiedRadialGrid
        options = {} if radial_table_layout == "full" else dict(basis_cache_bytes=radial_basis_cache_bytes,
                                                               fused=radial_table_fusion)
        self.grid = grid_type(model, self.species, self.src, self.dst, intervals, lower, old_grid, **options) if tabulate else None
        if previous is not None and (old_grid is not None) == tabulate:
            self.layers = previous.layers
        else:
            self.layers = [LiveMessages(conv, layer, tabulate=tabulate)
                           for conv, layer in zip(model.convolutions, model.native.interactions, strict=True)]

    def with_graph(self, graph):
        """Prepare another graph using this model's unchanged radial basis and schedules."""
        sample = next(self.model.native.parameters())
        previous = self if sample.device == self.positions.device and sample.dtype == self.positions.dtype else None
        return _prepare(self.model, graph, self.lower, self.intervals, previous, self.tabulate_radial,
                        self.radial_table_layout, self.radial_basis_cache_bytes, self.radial_table_fusion,
                        self.reciprocal_shift_atol_A)

    def geometry(self, vectors):
        if self.grid is None or any(p.requires_grad for p in self.model.native.radial_embedding.parameters()):
            return self.half.features(self.model, vectors, self.attrs, self.src, self.dst)
        radii = vectors.norm(dim=-1, keepdim=True)
        if bool((radii < self.lower).any()):
            return self.half.features(self.model, vectors, self.attrs, self.src, self.dst)
        basis = direction_harmonics(vectors / radii.clamp_min(1e-12), self.model.edge_lmax, policy="generated")
        harmonics = tuple(
            x.index_select(0, self.half.gather) * self.half.parity if degree % 2 else
            x.index_select(0, self.half.gather)
            for degree, x in enumerate(basis))
        lengths = radii.index_select(0, self.half.gather)
        return lengths, lengths, None, harmonics

    def repulsion(self, lengths):
        native = self.model.native
        if not hasattr(native, "pair_repulsion"):
            return lengths.new_zeros(len(self.attrs))
        from mace.modules.radial import PolynomialCutoff

        repulsion = native.pair_repulsion_fn
        r = lengths.index_select(0, self.half.representatives)
        src, dst = self.half.edges
        numbers = native.atomic_numbers[self.species]
        zs, zt = numbers[src, None], numbers[dst, None]
        screening = repulsion.a_prefactor * 0.529 / (zs.pow(repulsion.a_exp) + zt.pow(repulsion.a_exp))
        ratio = r / screening
        c = repulsion.c
        phi = c[0] * torch.exp(-3.2 * ratio) + c[1] * torch.exp(-0.9423 * ratio)
        phi = phi + c[2] * torch.exp(-0.4028 * ratio) + c[3] * torch.exp(-0.2016 * ratio)
        cutoff = repulsion.covalent_radii[zs] + repulsion.covalent_radii[zt]
        envelope = PolynomialCutoff.calculate_envelope(r, cutoff, repulsion.p)
        values = (0.5 * (14.3996 * zs * zt) / r * phi * envelope).double()
        energy = values.new_zeros((len(self.attrs), 1))
        return energy.index_add_(0, src, values).index_add_(0, dst, values).squeeze(1)

    @torch.enable_grad()
    def __call__(self, positions=None, *, training=True, compute_force=True, compute_stress=False):
        """Evaluate energy and optional forces/stress with canonical gradients.

        Stress is the symmetric strain derivative divided by volume [eV/A^3].
        It shares the force adjoint and retains parameter derivatives when
        training=True. Use with_graph after cell or periodic-shift changes.
        """
        from ...models.fp32_policy import strict_fp32

        if type(training) is not bool or type(compute_force) is not bool or type(compute_stress) is not bool:
            raise TypeError("training, compute_force and compute_stress must be bools")
        if torch.is_inference_mode_enabled() or torch.is_autocast_enabled("cuda"):
            raise ValueError("MH-1 force/stress training requires inference_mode and autocast disabled")
        sample = next(self.model.native.parameters())
        if sample.dtype != torch.float32 or sample.device != self.positions.device:
            raise ValueError("Prepare the MH-1 training graph again after moving the model")
        if positions is None:
            positions = self.positions
        if not positions.is_floating_point() or positions.shape != self.positions.shape:
            raise ValueError("Positions must be floating point and match the prepared atom list")
        positions = positions.to(self.positions)
        left, right = self.half.edges
        cells = self.cell
        if compute_stress and (cells is None or cells.shape != (self.graph_count, 3, 3)):
            raise ValueError("MH-1 stress requires one cell [B,3,3] per prepared graph")
        strict_fp32()
        with torch.cuda.device(sample.device), torch.autocast("cuda", enabled=False):
            vectors = (positions[right] - positions[left] + self.shifts).detach().requires_grad_(compute_force or compute_stress)
            node = self.model.forward_vectors(vectors, self.species, self.src, self.dst, prepared=self)
            references = self.model.atomic_energies_fn.atomic_energies[self.model.head_index]
            atomic = references.double().index_select(0, self.species)
            interaction = node.new_zeros(self.graph_count).index_add(0, self.batch, node)
            offset = atomic.new_zeros(self.graph_count).index_add(0, self.batch, atomic)
            result = dict(energy=interaction + offset, interaction_energy=interaction)
            if compute_force or compute_stress:
                with training_autograd(vectors, enabled=training and self.model.training_config.training_execution == "auto"):
                    gradient, = torch.autograd.grad(node.sum(), vectors, create_graph=training, retain_graph=training)
            if compute_force:
                forces = torch.zeros_like(positions).index_add(0, left, gradient)
                result["forces"] = forces.index_add(0, right, -gradient)
            if compute_stress:
                if self._virial is None:
                    from ...models.bond_virial import BondVirial

                    self._virial = (BondVirial.single(vectors) if self.graph_count == 1 else
                                    BondVirial(self.batch[left], self.graph_count))
                result["stress"] = self._virial.stress(vectors, gradient, cells)
                if not training:
                    result["stress"] = result["stress"].detach()
            return result

    def backward_loss(self, loss):
        """Differentiate energy/force/stress losses with respect to canonical parameters."""
        with training_autograd(loss, enabled=self.model.training_config.training_execution == "auto"):
            loss.backward(inputs=[param for param in self.model.native.parameters() if param.requires_grad])


def prepare_mh1_training(model, graph, *, min_bond_A=DEFAULT_RADIAL_LOWER_A, intervals=384, tabulate_radial=True,
                         radial_table_layout="occupied", radial_basis_cache_bytes=64 << 20, radial_table_fusion=None,
                         reciprocal_shift_atol_A=1e-6):
    """Prepare live-weight energy/force/stress training for a single-head MH-1 model.

    Move a FoundationTrainHP to CUDA FP32 and disable TF32 before preparing
    the graph. Call the returned object for each optimizer step and use its
    backward_loss method for force-loss gradients. Use plan.with_graph(data)
    to prepare changed topology, atom identities or periodic shifts with the
    same model and radial basis. Prepare a new plan after loading a checkpoint.
    Gates and projections use the current trainable weights on every call.
    tabulate_radial=False explicitly evaluates the radial basis directly;
    this option is retained when replacing the graph with with_graph.
    The default 384-interval occupied layout builds the interpolant only for
    pair/interval cells visited by the current forward. Set the layout to
    "full" to retain the complete-grid reference route.
    radial_basis_cache_bytes bounds the occupied layout's retained fixed jets;
    zero disables this cache. Learned network values are never stored there.
    radial_table_fusion=None enables fusion for the occupied layout and disables
    it for the full layout. Explicit False disables fusion. The fused route
    combines normalization/SiLU jets and envelope/Hermite construction without
    storing their intermediate tensors.
    reciprocal_shift_atol_A allows per-component absolute FP32 rounding differences between
    opposite Cartesian shifts (Angstrom); integer image shifts and endpoints
    must still pair exactly. Zero requests the original strict shift check.
    """
    if not isinstance(tabulate_radial, bool):
        raise ValueError("tabulate_radial must be a bool")
    if radial_table_layout not in ("full", "occupied"):
        raise ValueError("radial_table_layout must be full or occupied")
    if radial_table_fusion is None:
        radial_table_fusion = radial_table_layout == "occupied"
    if isinstance(radial_basis_cache_bytes, bool) or not isinstance(radial_basis_cache_bytes, int) or radial_basis_cache_bytes < 0:
        raise ValueError("radial_basis_cache_bytes must be a nonnegative integer")
    if not isinstance(radial_table_fusion, bool) or (radial_table_fusion and radial_table_layout != "occupied"):
        raise ValueError("radial_table_fusion must be a bool and requires the occupied layout when enabled")
    if (isinstance(reciprocal_shift_atol_A, bool) or not isinstance(reciprocal_shift_atol_A, (int, float))
            or not isfinite(reciprocal_shift_atol_A) or reciprocal_shift_atol_A < 0):
        raise ValueError("reciprocal_shift_atol_A must be finite and nonnegative")
    return _prepare(model, graph, min_bond_A, intervals, None, tabulate_radial, radial_table_layout,
                    radial_basis_cache_bytes, radial_table_fusion, float(reciprocal_shift_atol_A))


@torch.no_grad()
def _prepare(model, graph, min_bond_A, intervals, previous, tabulate_radial, radial_table_layout,
             radial_basis_cache_bytes, radial_table_fusion, reciprocal_shift_atol_A):
    status = model.check_training()
    if not status["supported"]:
        raise ValueError(". ".join(status["reasons"]))
    native = model.native
    sample = next(native.parameters())
    if not isfinite(min_bond_A) or not 0 < min_bond_A < float(native.r_max):
        raise ValueError("min_bond_A must lie between zero and the model cutoff")
    if isinstance(intervals, bool) or not isinstance(intervals, int) or intervals < 1:
        raise ValueError("intervals must be a positive integer")
    if type(native.radial_embedding.distance_transform).__name__ != "AgnesiTransform":
        raise ValueError("MH-1 half-bond geometry requires the symmetric Agnesi transform")
    if hasattr(native, "pair_repulsion") and type(native.pair_repulsion_fn).__name__ != "ZBLBasis":
        raise ValueError("MH-1 half-bond repulsion requires ZBLBasis")

    positions = graph["positions"]
    atoms = len(positions)
    if positions.shape != (atoms, 3) or not atoms or not positions.is_floating_point():
        raise ValueError("Expected nonempty floating positions shaped [atoms, 3]")
    attrs = graph["node_attrs"]
    if attrs.shape != (atoms, len(native.atomic_numbers)):
        raise ValueError("Node attributes must have one column per checkpoint element")
    edges = graph["edge_index"]
    shifts = graph["shifts"]
    units = graph["unit_shifts"]
    if edges.dtype != torch.long or edges.ndim != 2 or edges.size(0) != 2:
        raise ValueError("Expected int64 edge_index shaped [2, directed edges]")
    if shifts.shape != (edges.size(1), 3) or units.shape != shifts.shape or not shifts.is_floating_point():
        raise ValueError("Expected unit and Cartesian shifts shaped [directed edges, 3]")
    device = sample.device
    batch = graph.get("batch")
    ptr = graph.get("ptr")
    if batch is None and ptr is None:
        batch = torch.zeros(atoms, dtype=torch.long, device=device)
        count = 1
    elif batch is not None and ptr is not None:
        count = ptr.numel() - 1
        if (batch.shape != (atoms,) or batch.dtype != torch.long or ptr.dtype != torch.long
                or ptr.ndim != 1 or count < 1):
            raise ValueError("Expected a valid MACE batch vector and graph pointer")
        batch = batch.detach().to(device, copy=True)
        ptr = ptr.detach().to(device)
        sizes = ptr.diff()
        if not bool((ptr[0] == 0) & (ptr[-1] == atoms) & (sizes >= 0).all()):
            raise ValueError("Expected a valid MACE graph pointer")
        expected = torch.arange(count, device=device).repeat_interleave(sizes, output_size=atoms)
        if not torch.equal(batch, expected):
            raise ValueError("Batch indices disagree with the graph pointer")
    else:
        raise ValueError("Pass both batch and ptr for a batched graph")
    head = graph.get("head")
    if head is not None and not bool((head == model.head_index).all()):
        raise ValueError("All graphs must use the model's selected head")

    with torch.cuda.device(device), torch.autocast("cuda", enabled=False):
        attrs = attrs.detach().to(device, copy=True)
        edges = edges.detach().to(device, copy=True)
        shifts = shifts.detach().to(device)
        units = units.detach().to(device)
        if not bool(((attrs == 0) | (attrs == 1)).all() & (attrs.sum(1) == 1).all()):
            raise ValueError("Expected one-hot node attributes")
        if edges.numel() and not bool(((edges >= 0) & (edges < atoms)).all()):
            raise ValueError("Edge indices refer outside the atom list")
        if count > 1 and not torch.equal(batch[edges[0]], batch[edges[1]]):
            raise ValueError("Edges cannot connect different graphs in a batch")
        half = TrainingHalfBonds.from_cuda(edges, units, shifts, atoms=atoms, shift_atol_A=reciprocal_shift_atol_A)
        prepared = dict(positions=positions.detach().to(sample, copy=True), node_attrs=attrs.to(sample),
                        edge_index=edges, shifts=shifts.to(sample),
                        cell=None if graph.get("cell") is None else graph["cell"].detach().to(sample).reshape(-1, 3, 3),
                        batch=batch, graph_count=count)
        return _PreparedTraining(model, prepared, half, intervals, float(min_bond_A), previous, tabulate_radial,
                                 radial_table_layout, radial_basis_cache_bytes, radial_table_fusion,
                                 reciprocal_shift_atol_A)
