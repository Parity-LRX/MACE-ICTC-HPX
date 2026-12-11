# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Default dynamic inference for ordinary, OMat-0 and MH-1 checkpoints."""

import torch

from .periodic_graph import PeriodicGraph
from .rolling_inference import RollingCapacityInference


class PreparedInference(RollingCapacityInference):
    """A serialized single-device plan with explicit graph replacement.

    ``with_graph`` rebinds this object in place and returns it. Model parameters
    stay frozen. Coordinates and the cell are supplied afresh on every call.
    """

    def with_graph(self, graph, positions):
        super().with_graph(graph, positions)
        core = getattr(self.backend, "_capacity_backend", self.backend)
        numbers = self.graph._numbers.detach().cpu().long()
        counts = torch.bincount(numbers).double()
        offsets = torch.zeros_like(counts)
        for number, value in core.offsets.items():
            if number < offsets.numel():
                offsets[number] = value
        self._energy_offset = (counts * offsets).sum().to(self.device)
        return self

    def diagnostics(self):
        info = super().diagnostics()
        info.update(api="prepare_inference", model_kind=self.backend.kind, depth=self.backend.depth,
            requested_execution_profile=self.backend.requested_execution_profile,
            execution_profile=self.backend.execution_profile,
            capacity_multilayer_schedule=getattr(self.backend, "capacity_multilayer_schedule", None),
            capacity_state_storage=getattr(self.backend, "capacity_state_storage", None),
            automatic_schedule_reason=getattr(self.backend, "capacity_schedule_reason", None))
        if self.controller is None:
            info["schedule"] = "full_graph" if self.backend.execution_profile == "speed" else "pending"
            if self.backend.execution_profile == "speed":
                info.update(actual_plan_ready=self.backend.graph is not None,
                            page_preparation="full graph prepared by with_graph")
        elif "schedule" not in info:
            info["schedule"] = "direct" if info["tiles"] == 1 else "receptive_field_tiles"
        return info

    @torch.no_grad()
    def __call__(self, positions, cell, *, stress=False):
        result = super().__call__(positions, cell, stress=stress)
        result["interaction_energy"] = result["energy"] - self._energy_offset
        return result


def prepare_inference(checkpoint, graph, positions, *, device="cuda", model_kind="auto",
                      head="omat_pbe", execution_profile=None, tile_atoms=None,
                      max_tile_atoms=None, multilayer_schedule=None, state_storage=None,
                      **options):
    """Prepare automatic full-graph or paged energy/force/stress inference.

    Accepts one complete periodic cell with a reciprocal candidate graph.
    The default profile is ``auto`` (or HPX_EXECUTION_PROFILE). A complete
    single tile uses the original full-graph neural kernels. Paged ordinary
    C64/C128 hidden/edge-L3 backbones with D>=3 use GPU rolling checkpoints.
    Two-layer ordinary/OMat-0/MH-1 pages retain complete two-hop geometry and update
    only owner-plus-one-hop nodes in layer one and owners in layer two.
    Other supported backbones use complete receptive-field tiles.

    ``execution_profile='speed'`` selects full-graph inference. Explicit
    ``multilayer_schedule='prefix', state_storage='host'`` selects the original
    multi-layer capacity scheduler. Both settings are per plan and take
    precedence over environment variables. Tile bounds are node limits, not
    a guarantee of a particular byte footprint or an OOM-recovery mechanism.

    This frozen inference API does not supply training parameter derivatives.
    Geometry may be FP32 or FP64; neural arithmetic remains FP32 and energy
    accumulation is FP64, including E0 and supported auxiliary terms.
    """
    if not isinstance(graph, PeriodicGraph):
        raise TypeError("Expected a PeriodicGraph")
    if options.get("feature_exchange") is not None:
        raise ValueError("The Python inference entry point requires a complete single-device graph")
    from ..interfaces.lammps_periodic_hp import KokkosPeriodicHP
    from .capacity import _checkpoint_cutoff

    options.setdefault("degree_workspace", None)
    backend = KokkosPeriodicHP(checkpoint, device, graph._species, _checkpoint_cutoff(checkpoint),
        model_kind=model_kind, head=head, execution_profile=execution_profile,
        capacity_tile_atoms=tile_atoms, capacity_max_tile_atoms=max_tile_atoms,
        capacity_multilayer_schedule=multilayer_schedule, capacity_state_storage=state_storage,
        **options)
    return PreparedInference(backend, graph, positions)
