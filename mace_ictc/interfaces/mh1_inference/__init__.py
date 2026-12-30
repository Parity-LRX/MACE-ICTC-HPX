"""Dynamic energy and force inference for frozen nonlinear MACE-MH-1 checkpoints."""

from __future__ import annotations

from math import isfinite

import torch

from ..._defaults import DEFAULT_RADIAL_LOWER_A
from ..foundation_hp import FoundationHP, load_foundation_checkpoint
from ...models.fp32_policy import strict_fp32
from .half_bonds import HalfBonds

__all__ = ["prepare_mh1_inference", "load_foundation_checkpoint"]


def _require_autocast_disabled():
    if torch.is_autocast_enabled("cuda"):
        raise ValueError("Frozen MH-1 inference requires CUDA autocast disabled")


class _PreparedMH1:
    def __init__(self, plan, atomic_energy):
        self._plan = plan
        self._atomic_energy = atomic_energy

    @torch.inference_mode(False)
    @torch.enable_grad()
    def __call__(self, positions=None, *, owned_mask=None):
        """Return total FP64 energy and FP32 Cartesian forces for the supplied positions."""
        _require_autocast_disabled()
        strict_fp32()
        if positions is not None:
            expected = self._plan.positions
            if positions.shape != expected.shape or not positions.is_floating_point():
                raise ValueError(f"Expected floating positions shaped {tuple(expected.shape)}")
            positions = positions.detach().to(expected)
        energy, forces = self._plan(positions, owned_mask=owned_mask)
        offset = (self._atomic_energy.sum() if owned_mask is None else
                  (self._atomic_energy * owned_mask.to(self._atomic_energy)).sum())
        return offset + energy.detach(), forces.detach()

    @torch.inference_mode(False)
    @torch.enable_grad()
    def energy_and_forces(self, positions=None, *, owned_mask=None, stress=False):
        """Return local energy, atomic energies and all local/ghost force derivatives.

        Reverse ghost communication belongs to the caller. With stress=True,
        virial_derivative is unnormalized and uses a symmetric strain.
        """
        _require_autocast_disabled()
        strict_fp32()
        if positions is not None:
            expected = self._plan.positions
            if positions.shape != expected.shape or not positions.is_floating_point():
                raise ValueError(f"Expected floating positions shaped {tuple(expected.shape)}")
            positions = positions.detach().to(expected)
        result = self._plan(positions, owned_mask=owned_mask, stress=stress, return_details=True)
        offset = self._atomic_energy
        selected = offset if owned_mask is None else offset * owned_mask.to(offset)
        result["energy"] = result["energy"] + selected.sum()
        result["atomic_energy"] = result["atomic_energy"] + offset
        return {key: value.detach() for key, value in result.items()}


@torch.inference_mode(False)
@torch.no_grad()
def prepare_mh1_inference(model, graph, *, head="omat_pbe", device=None, min_bond_A=DEFAULT_RADIAL_LOWER_A,
                          radial_bank="auto", intervals=192, node_page=None):
    """Prepare one reciprocal MACE graph for a frozen single-head CUDA calculation.

    The graph contains positions, one-hot node_attrs, edge_index and matching
    unit_shifts and Cartesian shifts. Call the returned plan with updated
    positions while the graph and shifts are current, and prepare a new plan
    after a neighbor rebuild or cell change. The checkpoint is copied.
    Use radial_bank="full" for projected gate tables or "compact" for paged
    hidden-feature tables. The default "auto" uses graph size and composition.
    The interpolation grid uses the requested positive number of intervals.
    node_page optionally sets the maximum atoms in each node-stage tile.
    Node matrices use native FP32 on all supported GPUs. TF32, TF32x3 and
    decomposed compensated matrix kernels are unsupported. The same policy
    applies to the force adjoint, including large graphs; no precision-mode
    argument or size-dependent reduced-precision path is exposed.
    """
    _require_autocast_disabled()
    from ._schedule import make_hpx_mh1

    positions = graph["positions"]
    if positions.ndim != 2 or positions.shape[1] != 3 or not positions.size(0) or not positions.is_floating_point():
        raise ValueError("Expected nonempty floating positions shaped [atoms, 3]")
    if device is None:
        device = positions.device if positions.is_cuda else torch.device("cuda")
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("MH-1 HPX inference requires a CUDA device")
    if not isfinite(min_bond_A) or not 0 < min_bond_A < float(model.r_max):
        raise ValueError("min_bond_A must lie between zero and the model cutoff")
    if radial_bank not in ("auto", "full", "compact"):
        raise ValueError("radial_bank must be auto, full or compact")
    if isinstance(intervals, bool) or not isinstance(intervals, int) or intervals < 1:
        raise ValueError("intervals must be a positive integer")
    if node_page is not None and (
            isinstance(node_page, bool) or not isinstance(node_page, int) or node_page < 1):
        raise ValueError("node_page must be a positive integer or None")

    attrs = graph["node_attrs"].detach().cpu()
    if attrs.shape != (positions.size(0), len(model.atomic_numbers)):
        raise ValueError("Node attributes must have one column per checkpoint element")
    if not bool(((attrs == 0) | (attrs == 1)).all()) or not bool((attrs.sum(1) == 1).all()):
        raise ValueError("Expected one-hot node attributes")
    edges = graph["edge_index"].detach().cpu()
    shifts = graph["shifts"].detach().cpu()
    units = graph["unit_shifts"].detach().cpu()
    if edges.dtype != torch.long or edges.ndim != 2 or edges.size(0) != 2:
        raise ValueError("Expected int64 edge_index shaped [2, directed edges]")
    if shifts.shape != (edges.size(1), 3) or units.shape != shifts.shape or not shifts.is_floating_point():
        raise ValueError("Expected unit and Cartesian shifts shaped [directed edges, 3]")
    if edges.numel() and (int(edges.min()) < 0 or int(edges.max()) >= positions.size(0)):
        raise ValueError("Edge indices refer outside the atom list")

    adapter = FoundationHP(model, head=head).to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    adapter.configure_inference(chunk_edges=32768)
    with torch.cuda.device(device):
        half = HalfBonds(dict(edge_index=edges, unit_shifts=units, shifts=shifts), device=device)
        prepared = dict(positions=positions.detach().to(device=device, copy=True),
                        node_attrs=attrs.to(device=device, dtype=torch.float32, copy=True),
                        edge_index=edges.to(device), shifts=shifts.to(device))
        plan = make_hpx_mh1(adapter, prepared, half, min_bond_A=float(min_bond_A),
                            radial_bank=radial_bank, intervals=intervals, node_page=node_page)
        atomic = adapter.native.atomic_energies_fn.atomic_energies[adapter.head_index].double()
        atomic_energy = prepared["node_attrs"].double() @ atomic
    return _PreparedMH1(plan, atomic_energy)
