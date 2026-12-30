# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Bound whole-network inference by an exact, overlapping receptive field.

Topology is retained on the host. Native D2 may also retain the static page
graphs on the accelerator when they fit alongside one active neural workspace.
"""

from dataclasses import dataclass

import numpy as np
import torch

from .periodic_graph import PeriodicGraph
from .domain_page_cache import PageTopologyState, retire_page_geometry


def _default_tile_bounds(backend):
    """Qualified starting points, scaled down for smaller devices/architectures."""
    owners, limit = 131072, 262144
    if backend.kind == "omat":
        # Retain the same halo-inclusive bound while allowing more complete
        # graphs to use one bounded-workspace evaluation without halo repeats.
        owners, limit = 524288, 786432
    elif backend.kind == "mh1":
        owners, limit = 300000, 400000
    elif backend.kind == "ordinary":
        channels = backend.native.channels
        if channels <= 64 and backend.native.degree <= 3:
            owners, limit = 262144, 524288
    factor = min(1., 2. / max(2, backend.depth))
    if backend.kind == "ordinary":
        factor *= min(1., 128. / backend.native.channels)
        factor *= min(1., 16. / (backend.native.degree+1)**2)
    device = torch.device(backend.device)
    if device.type == "cuda":
        factor *= min(1., torch.cuda.get_device_properties(device).total_memory / (39*2**30))
    return max(1, int(owners*factor)), max(1, int(limit*factor))


@dataclass(frozen=True)
class _Tile:
    nodes: torch.Tensor
    core: int
    source: torch.Tensor
    receiver: torch.Tensor
    lattice: torch.Tensor
    layer_atoms: tuple = ()


@dataclass(frozen=True)
class _HalfGraph:
    _numbers: torch.Tensor
    _source: torch.Tensor
    _receiver: torch.Tensor
    _lattice: torch.Tensor

    @property
    def num_atoms(self):
        return self._numbers.numel()

    @property
    def num_bonds(self):
        return self._source.numel()


def _split(nodes, positions):
    axis = int(np.ptp(positions[nodes], axis=0).argmax())
    middle = len(nodes) // 2
    order = np.argpartition(positions[nodes, axis], middle)
    return nodes[order[:middle]], nodes[order[middle:]]


def _partition_cores(nodes, positions, limit):
    """Retain the qualified spatial bisection and its original workspace bounds."""
    pending, cores = [nodes], []
    while pending:
        core = pending.pop()
        if len(core) <= limit:
            cores.append(core)
            continue
        left, right = _split(core, positions)
        pending.extend((right, left))
    return cores


def _layer_prefixes(backend):
    return (backend.depth == 2 and backend.kind in ("ordinary", "omat", "mh1")
            and (backend.kind != "ordinary" or backend.native.receiver_workspace != "full"))


def _incident(graph, nodes):
    pointer = graph._pointer.numpy()
    begin, end = pointer[nodes], pointer[nodes + 1]
    counts = end - begin
    total = int(counts.sum())
    offsets = np.repeat(begin - (np.cumsum(counts) - counts), counts)
    return np.unique(graph._incidences.numpy()[offsets + np.arange(total)] // 2)


def _receptive_field(graph, core, depth, *, layer_prefixes=False):
    source, receiver = graph._source.numpy(), graph._receiver.numpy()
    nodes, frontier, edges = np.sort(core), core, []
    shells = [nodes]
    first_count = len(nodes)
    for _ in range(depth):
        bonds = _incident(graph, frontier)
        edges.append(bonds)
        neighbors = np.union1d(source[bonds], receiver[bonds])
        frontier = np.setdiff1d(neighbors, nodes, assume_unique=True)
        shells.append(frontier)
        nodes = np.union1d(nodes, frontier)
        if len(shells) == 2:
            first_count = len(nodes)
        if not len(frontier):
            break
    bonds = np.unique(np.concatenate(edges))
    # Owners form the prefix required by every existing local-energy backend.
    core = np.sort(core)
    halo = np.setdiff1d(nodes, core, assume_unique=True)
    ordered = np.concatenate(shells) if layer_prefixes else np.concatenate((core, halo))
    # Search in sorted nodes, then map back to the owner-prefix ordering.
    inverse = np.empty(len(nodes), dtype=np.int64)
    inverse[np.searchsorted(nodes, ordered)] = np.arange(len(nodes))
    index_dtype = np.int32 if len(nodes) < 2**31 else np.int64
    return _Tile(torch.from_numpy(ordered), len(core),
                 torch.from_numpy(inverse[np.searchsorted(nodes, source[bonds])].astype(index_dtype)),
                 torch.from_numpy(inverse[np.searchsorted(nodes, receiver[bonds])].astype(index_dtype)),
                 graph._lattice[bonds].contiguous(),
                 (first_count, len(core)) if layer_prefixes else ())


class CapacityInference:
    """Single-device, single-cell energy/force/stress inference with host tiles.

    Each atomic output is owned once. A tile includes all incident bonds at
    each of the model's message layers, including periodic images. Forces
    from overlapping halos are summed; halo energies are never counted twice.
    Two-layer pages order their dependency shells so each node
    stage can evaluate only the prefix required by its owner outputs.
    This is a scheduling change, with no neighbor cap or change to weights.
    """

    # A cache is owned by a single immutable graph plan, never by the model.
    _page_states = None
    _page_cache_hits = 0
    native_page_budget = None

    def __init__(self, backend, graph, positions, *, tile_atoms=None,
                 max_tile_atoms=None):
        default_owners, default_limit = _default_tile_bounds(backend)
        tile_atoms = default_owners if tile_atoms is None else tile_atoms
        max_tile_atoms = default_limit if max_tile_atoms is None else max_tile_atoms
        if any(type(v) is not int or v < 1 for v in (tile_atoms, max_tile_atoms)):
            raise ValueError("tile_atoms and max_tile_atoms must be positive integers")
        if max_tile_atoms < tile_atoms:
            raise ValueError("max_tile_atoms must be at least tile_atoms")
        if not isinstance(graph, PeriodicGraph) or graph._min_cells != 1:
            raise ValueError("Capacity inference requires one PeriodicGraph cell")
        if backend.feature_exchange is not None:
            raise ValueError("Capacity inference currently requires a complete single-device graph")
        if positions.shape != (graph.num_atoms, 3) or not positions.is_floating_point():
            raise ValueError("Expected floating positions shaped [atoms, 3]")
        xyz = positions.detach().cpu().double().numpy()
        if not np.isfinite(xyz).all():
            raise ValueError("Tile preparation requires finite positions")
        self.backend = backend
        if backend.kind == "ordinary" and getattr(backend, "native", None) is not None:
            backend.native._c64_capacity_guard = True
            backend.native._c64_spec = None
            backend.native._c64_first = None
            backend.native._ordinary_receiver_specs = {}
            backend.native._ordinary_forward_specs = {}
        backend._capacity_bounded = True
        self.device = torch.device(backend.device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.tile_atoms, self.max_tile_atoms = tile_atoms, max_tile_atoms
        # Copy only immutable topology, never a model or graph-wide feature bank.
        self.graph = graph if graph.device.type == "cpu" else PeriodicGraph._from_validated_half_bonds(
            graph._numbers.cpu(), graph._batch.cpu(), graph._source.cpu(),
            graph._receiver.cpu(), graph._lattice.cpu(), num_graphs=1)
        layer_prefixes = _layer_prefixes(backend)
        pending = list(reversed(_partition_cores(
            np.arange(graph.num_atoms, dtype=np.int64), xyz, tile_atoms)))
        self.tiles = []
        while pending:
            core = pending.pop()
            if len(core) > tile_atoms:
                left, right = _split(core, xyz)
                pending.extend((right, left))
                continue
            tile = _receptive_field(self.graph, core, backend.depth, layer_prefixes=layer_prefixes)
            if tile.nodes.numel() > max_tile_atoms:
                if len(core) == 1:
                    raise ValueError("One atom's complete receptive field exceeds max_tile_atoms")
                left, right = _split(core, xyz)
                pending.extend((right, left))
                continue
            self.tiles.append(tile)
        self.tiles = tuple(self.tiles)

    def diagnostics(self):
        return dict(execution_profile="capacity", topology_storage="host",
                    model_kind=self.backend.kind, depth=self.backend.depth,
                    tiles=len(self.tiles), tile_atoms=self.tile_atoms,
                    max_tile_atoms=self.max_tile_atoms,
                    largest_tile_atoms=max(t.nodes.numel() for t in self.tiles),
                    evaluated_atoms=sum(t.nodes.numel() for t in self.tiles),
                    core_partition="spatial_bisection",
                    layer_evaluated_atoms=(tuple(sum(t.layer_atoms[index] for t in self.tiles)
                        for index in range(self.backend.depth))
                        if self.tiles and all(t.layer_atoms for t in self.tiles) else None),
                    atoms=self.graph.num_atoms, half_bonds=self.graph.num_bonds,
                    topology_cache_entries=len(self._page_states or ()),
                    topology_cache_hits=self._page_cache_hits,
                    halo_policy="complete message receptive field", dynamic_execution=True,
                    topology_backend=getattr(self, "topology_backend", "cpu"),
                    actual_explicit_adjoint=getattr(self, "last_explicit", None))

    @classmethod
    def from_half_bonds(cls, backend, graph, positions, gpu_source, gpu_receiver, gpu_lattice,
                        *, tile_atoms=None, max_tile_atoms=None, page_budget=None):
        """Build exact CUDA tiles from device or bounded streamed host bonds."""
        from ..models.capacity_topology import build_tiles

        # Keep the established keyword names; native LAMMPS may now supply
        # contiguous CPU tensors to the same exact tiling implementation.
        source, receiver, lattice = gpu_source, gpu_receiver, gpu_lattice
        if backend.kind == "ordinary" and getattr(backend, "native", None) is not None:
            backend.native._c64_capacity_guard = True
            backend.native._c64_spec = None
            backend.native._c64_first = None
            backend.native._ordinary_receiver_specs = {}
            backend.native._ordinary_forward_specs = {}
        owners, limit = _default_tile_bounds(backend)
        owners = owners if tile_atoms is None else tile_atoms
        limit = limit if max_tile_atoms is None else max_tile_atoms
        if (any(type(v) is not int or v < 1 for v in (owners, limit)) or limit < owners):
            raise ValueError("Capacity tile bounds must be positive integers with max >= tile")
        xyz = positions.detach().cpu().double().numpy()
        if xyz.shape != (graph.num_atoms, 3) or not np.isfinite(xyz).all():
            raise ValueError("Expected finite positions shaped [atoms,3]")
        cores = _partition_cores(np.arange(graph.num_atoms, dtype=np.int64), xyz, owners)
        layer_prefixes = _layer_prefixes(backend)
        device = torch.device(backend.device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        # A refinement changes only a core's own two-hop closure. Tree keys
        # preserve left-to-right scatter order across unequal split depths.
        accepted = {}
        keys = None
        while True:
            tiles, oversized = build_tiles(source, receiver, lattice,
                                           cores, graph.num_atoms, backend.depth, limit,
                                           layer_prefixes=layer_prefixes, device=device)
            split = set(oversized)
            if page_budget is not None:
                # Check the realized first shell, complete halo and half bonds.
                # A dense local region can exceed the pilot even at fixed N.
                split.update(i for i in range(len(tiles))
                             if i not in split and not page_budget.fits(tiles[i]))
            if not split:
                if accepted:
                    accepted.update(zip(keys, tiles, strict=True))
                    tiles = [accepted[key] for key in sorted(accepted)]
                break
            if page_budget is not None:
                if keys is None:
                    keys = [(index,) for index in range(len(cores))]
                accepted.update((keys[i], tiles[i]) for i in range(len(tiles)) if i not in split)
                keys = [keys[i]+(side,) for i in sorted(split) for side in (0, 1)]
            # Drop rejected payloads before building their replacements.
            del tiles
            refined = []
            for index, core in enumerate(cores):
                if index not in split:
                    if page_budget is None:
                        refined.append(core)
                elif len(core) == 1:
                    raise ValueError("One atom's complete receptive field exceeds max_tile_atoms")
                else:
                    refined.extend(_split(core, xyz))
            cores = refined
        result = cls.__new__(cls)
        result.backend, result.graph = backend, graph
        result.device = device
        result.tile_atoms, result.max_tile_atoms = owners, limit
        result.tiles = tuple(_Tile(*tile) for tile in tiles)
        if page_budget is not None:
            result.native_page_budget = page_budget.finalize(tiles)
            if result.native_page_budget["cache_enabled"]:
                result._page_states = {}
        result.topology_backend = "cuda_streamed_host" if source.device.type == "cpu" else "cuda"
        backend._capacity_bounded = True
        return result

    @torch.no_grad()
    def __call__(self, positions, cell, *, stress=False):
        if torch.is_inference_mode_enabled() or torch.is_autocast_enabled("cuda"):
            raise ValueError("Capacity force inference requires inference_mode and autocast disabled")
        if (positions.shape != (self.graph.num_atoms, 3) or cell.shape != (1, 3, 3)
                or positions.dtype not in (torch.float32, torch.float64) or cell.dtype != positions.dtype
                or cell.device != positions.device):
            raise ValueError("Expected matching FP32/FP64 positions [N,3] and cell [1,3,3]")
        device = self.device
        if positions.device.type != "cpu" and positions.device != device:
            raise ValueError("Inputs must reside on CPU or the target device")
        self.last_explicit = True
        if len(self.tiles) == 1 and self.tiles[0].core == self.graph.num_atoms:
            # One complete tile is exactly the original full-graph evaluation.
            # Avoid force scatter/casts and assembled page-output workspaces.
            tile = self.tiles[0]
            if getattr(self.backend, "_capacity_active_tile", None) is not tile:
                self.backend.set_topology(self.graph._numbers.to(device),
                    tile.source.to(device=device, dtype=torch.long),
                    tile.receiver.to(device=device, dtype=torch.long), tile.lattice.to(device))
                self.backend._capacity_active_tile = tile
            total, values, force, tensor, explicit = self.backend.evaluate(
                positions.to(device), cell.to(device), self.backend.graph._numbers, True, True, stress)
            self.last_explicit = bool(explicit)
            result = dict(energy=torch.tensor([total], device=device, dtype=torch.float64),
                          atomic_energy=values, forces=force)
            if stress:
                result["stress"] = tensor
            return result
        forces = torch.zeros((self.graph.num_atoms, 3), device=device, dtype=torch.float64)
        atomic = torch.empty(self.graph.num_atoms, device=device, dtype=torch.float64)
        energy = torch.zeros(1, device=device, dtype=torch.float64)
        virial = torch.zeros((1, 3, 3), device=device, dtype=torch.float64) if stress else None
        gpu_cell = cell.to(device)
        for index, tile in enumerate(self.tiles):
            state = self._page_states.get(index) if self._page_states is not None else None
            if state is not None:
                state.restore(self.backend)
                self.backend._capacity_active_tile = tile
                self._page_cache_hits += 1
                ids = state.ids
            else:
                ids = tile.nodes.to(device)
            if getattr(self.backend, "_capacity_active_tile", None) is not tile:
                options = dict(capacity_layer_atoms=tile.layer_atoms) if tile.layer_atoms else {}
                self.backend.set_topology(self.graph._numbers[tile.nodes].to(device),
                    tile.source.to(device=device, dtype=torch.long),
                    tile.receiver.to(device=device, dtype=torch.long), tile.lattice.to(device), tile.core,
                    **options)
                self.backend._capacity_active_tile = tile
            if self._page_states is not None and state is None:
                self._page_states[index] = PageTopologyState.capture(self.backend, ids)
            local_positions = (positions.index_select(0, ids) if positions.device == device else
                               positions.index_select(0, tile.nodes).to(device))
            total, values, force, local_stress, explicit = self.backend.evaluate(
                local_positions, gpu_cell, self.backend.graph._numbers, True, True, stress)
            self.last_explicit &= bool(explicit)
            if self._page_states is not None:
                retire_page_geometry(self.backend)
                if not explicit:
                    # A short-bond fallback has a different memory lifetime.
                    self._page_states = None
                    self.native_page_budget.update(cache_enabled=False, route="streamed",
                                                   cache_disabled_reason="exact_fallback")
            energy.add_(total)
            atomic[ids[:tile.core]] = values[:tile.core]
            forces.index_add_(0, ids, force.double())
            if stress:
                virial.add_(local_stress)
            # No tile-sized geometry/force output may survive the next activation.
            del local_positions, values, force, local_stress, ids, state
        if self.native_page_budget is not None and self._page_states is None:
            # A streamed traversal always restarts at page zero. Do not pin
            # the last GPU graph through Kokkos sorting or a neighbor rebuild.
            reuse = self.backend._release_domain_plan(force=True)
            if reuse is not None:
                self.backend._capacity_reuse = reuse
            self.backend._capacity_active_tile = None
        result = dict(energy=energy, atomic_energy=atomic, forces=forces.float())
        if stress:
            result["stress"] = virial
        return result

    def with_graph(self, graph, positions):
        """Rebuild the complete halo after a neighbor, element or batch change."""
        return type(self)(self.backend, graph, positions, tile_atoms=self.tile_atoms,
                          max_tile_atoms=self.max_tile_atoms)


def prepare_capacity_inference(checkpoint, graph, positions, *, device="cuda",
                               tile_atoms=None, max_tile_atoms=None,
                               model_kind="auto", head="omat_pbe", **options):
    """Prepare ordinary ICTC, OMat-0 or MH-1 inference using a frozen checkpoint.

    The graph may be on CPU, avoiding an initial graph-wide GPU upload. Initial
    positions choose spatial tiles only; every call uses the supplied live
    positions and cell. Rebuild with with_graph when candidate topology changes.
    GPU workspace is bounded by max_tile_atoms plus the assembled output fields.
    Host topology and halo metadata scale with the full graph. This API does not
    provide force training or MPI feature exchange.
    """
    from ..interfaces.lammps_periodic_hp import KokkosPeriodicHP

    if not isinstance(graph, PeriodicGraph):
        raise TypeError("Expected a PeriodicGraph")
    options.setdefault("degree_workspace", None)
    backend = KokkosPeriodicHP(checkpoint, device, graph._species,
                              _checkpoint_cutoff(checkpoint), model_kind=model_kind,
                              head=head, execution_profile="speed", **options)
    return CapacityInference(backend, graph, positions, tile_atoms=tile_atoms,
                             max_tile_atoms=max_tile_atoms)


def _checkpoint_cutoff(checkpoint):
    from ..interfaces.foundation_hp import load_foundation_checkpoint

    model = load_foundation_checkpoint(checkpoint)
    if isinstance(model, dict):
        # Match the ordinary checkpoint loader rather than guessing a config key.
        return float(model.get("max_radius", 5.0))
    return float(model.r_max)
