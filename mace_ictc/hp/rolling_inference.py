# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Single-device adapter for the native checkpoint inference backend.

No LAMMPS executable, process, MPI launcher or simulation input is used. The
existing Python checkpoint adapter supplies the same FrozenInference kernels,
E0 and eligibility rules. The public default entry point is prepare_inference.
"""

import os

import numpy as np
import torch

from .periodic_graph import PeriodicGraph


class RollingCapacityInference:
    def __init__(self, backend, graph, positions):
        self.backend = backend
        self.device = torch.device(backend.device)
        if self.device.type != "cuda":
            raise ValueError("Checkpoint inference requires a CUDA device")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.with_graph(graph, positions)

    def with_graph(self, graph, positions):
        """Rebind this plan in place after a neighbor/species change; return self.

        No context/checkpoint is shared across graphs. Page preparation is lazy
        on the next call, using that call's live positions. This plan is a
        serialized single-device object and must not be called concurrently.
        """
        if not isinstance(graph, PeriodicGraph) or graph._min_cells != 1:
            raise ValueError("Checkpoint inference requires one PeriodicGraph cell")
        if (positions.shape != (graph.num_atoms, 3)
                or positions.dtype not in (torch.float32, torch.float64)):
            raise ValueError("Expected FP32/FP64 positions shaped [atoms, 3]")
        if not np.isfinite(positions.detach().cpu().double().numpy()).all():
            raise ValueError("Tile preparation requires finite positions")
        topology_device = self.device if self.backend.execution_profile == "speed" else "cpu"
        self.backend.set_topology(graph._numbers.to(topology_device), graph._source.to(topology_device),
                                  graph._receiver.to(topology_device), graph._lattice.to(topology_device))
        self.graph = self.backend.graph
        self._last_explicit = self._last_model_route = None
        return self

    @property
    def controller(self):
        """Read the already-created schedule without triggering preparation."""
        return getattr(self.backend, "_capacity_plan", None)

    def diagnostics(self):
        info = dict(api="standalone_python_layer_rolling", lammps_executable=False,
            actual_plan_ready=self.controller is not None,
            actual_explicit_adjoint=self._last_explicit, actual_model_route=self._last_model_route,
            topology_lifetime="with_graph; call-local device context cache never crosses a call",
            page_preparation="lazy on first evaluate after construction/with_graph",
            energy_dtype="float64", neural_dtype="float32", cuda_graph=False)
        if self.controller is not None:
            info.update(self.controller.diagnostics())
        return info

    @torch.no_grad()
    def __call__(self, positions, cell, *, stress=False):
        if torch.is_inference_mode_enabled() or torch.is_autocast_enabled("cuda"):
            raise ValueError("Force inference requires inference_mode and autocast disabled")
        if (positions.shape != (self.graph.num_atoms, 3) or cell.shape != (1, 3, 3)
                or positions.dtype not in (torch.float32, torch.float64) or cell.dtype != positions.dtype
                or cell.device != positions.device):
            raise ValueError("Expected matching FP32/FP64 positions [N,3] and cell [1,3,3]")
        if positions.device.type != "cpu" and positions.device != self.device:
            raise ValueError("Inputs must reside on CPU or the target device")
        self._last_explicit = self._last_model_route = None
        total, atomic, force, tensor, explicit = self.backend.evaluate(
            positions.to(self.device).contiguous(), cell.to(self.device).contiguous(),
            self.graph._numbers, True, True, stress)
        self._last_explicit = bool(explicit)
        self._last_model_route = "native_explicit" if explicit else "exact_fallback"
        result = dict(energy=torch.tensor([total], device=self.device, dtype=torch.float64),
                      atomic_energy=atomic, forces=force)
        if stress:
            result["stress"] = tensor
        return result


def prepare_rolling_capacity_inference(checkpoint, graph, positions, *, device="cuda",
                                       tile_atoms=None, max_tile_atoms=None,
                                       model_kind="ordinary", head="omat_pbe", **options):
    """Explicit Python rolling API for eligible ordinary C64/C128 L3 D>=3.

    This compatibility entry point requires
    HPX_CAPACITY_MULTILAYER_SCHEDULE=layer_rolling. Device storage retains
    GPU messages/projections and evaluation-local geometry reuse. Explicit
    HPX_CAPACITY_STATE_STORAGE=host selects host checkpoints instead. Device
    storage requires message recomputation disabled. Supply GPU coordinates
    during timed calls to avoid input-coordinate uploads inside that timing.
    """
    if os.environ.get("HPX_CAPACITY_MULTILAYER_SCHEDULE") != "layer_rolling":
        raise ValueError("Set HPX_CAPACITY_MULTILAYER_SCHEDULE=layer_rolling for this experimental API")
    if not isinstance(graph, PeriodicGraph):
        raise TypeError("Expected a PeriodicGraph")
    if options.get("feature_exchange") is not None:
        raise ValueError("Standalone rolling inference has an identity boundary, not MPI")
    from ..interfaces.lammps_periodic_hp import KokkosPeriodicHP
    from .capacity import _checkpoint_cutoff
    from .layer_checkpoint_capacity import _validate_layer_checkpoint_backend

    options.setdefault("degree_workspace", None)
    backend = KokkosPeriodicHP(checkpoint, device, graph._species, _checkpoint_cutoff(checkpoint),
        model_kind=model_kind, head=head, execution_profile="capacity",
        capacity_tile_atoms=tile_atoms, capacity_max_tile_atoms=max_tile_atoms, **options)
    if backend.kind != "ordinary" or backend.depth < 3:
        raise ValueError("Standalone rolling inference is restricted to ordinary D>=3 backbones")
    _validate_layer_checkpoint_backend(backend._capacity_backend)
    return RollingCapacityInference(backend, graph, positions)
