# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Single-rank ordinary D2 scheduling for native streamed host half bonds.

A graph is sampled once, after native inputs and immutable banks are resident.
The mean edge density guides the first spatial cut only. Each realized two-hop
page must independently pass the byte check before neural execution.
"""

from dataclasses import dataclass

from .native_capacity_budget import NativeCapacityBudgetExhausted, cuda_memory_snapshot
from .ordinary_page_cache_budget import _map_temporary, ordinary_d2_shapes


def page_bytes(shape, *, owners, first, nodes, edges):
    """Upper estimates for explicit D2 payloads, including stress-capable steps.

    Unlike the MPI deferred schedule, the first message stays live through
    the second projection and VJP. Only final receivers own the path buffer.
    Include a full projected field and cotangent on both compact and direct
    routes, even when the latter aliases its first circuit output.
    """
    if not 0 < owners <= first <= nodes or edges < 0:
        raise ValueError("Invalid two-hop page dimensions")
    c, h = shape["channels"], (shape["edge_degree"]+1)**2
    f, a, w, b, p = (shape[key] for key in (
        "first_message_width", "first_state_width", "field_width",
        "second_message_width", "path_width"))
    # Endpoint/lattice pairs, two int64 incidences and two int32 sender types.
    # Node allowance includes ids, packed species, masks, offsets and pointers.
    topology = 52*edges + 160*nodes + 16*shape["species_count"] + 256
    # Geometry, two harmonic banks, local FP64 positions/energies, first message.
    common = (52+8*h)*edges + 32*nodes + 4*first*f + 128
    state, field = 4*first*a, 4*nodes*w
    paths, second = 4*owners*p, 4*owners*b
    first_map, second_map = shape["first_map"], shape["second_map"]
    projection = common + state + field + max(
        _map_temporary(first_map, first), 4*first*w if first < nodes else 0)
    # Hold both first and last readout seeds. Small-edge kernels cannot alias
    # their harmonic and radius gradients. No release-scratch credit is needed.
    small = edges < 16384
    dy_dr = (4 + (4*h if small else 0))*edges
    live = common + state + field + paths + second + 4*c*(first+2*owners)
    # The degree workspace projects one group at a time. Its widest group
    # is already charged in paths. Adjacent projection outputs may overlap.
    degree = shape["degree_workspace"]
    if degree is None:
        forward_temp = _map_temporary(second_map, owners)
        reverse_temp = _map_temporary(second_map, owners, True)
    else:
        forward_temp = reverse_temp = 4*owners*degree["temporary_width"]
    forward = live + forward_temp
    reverse = live + field + dy_dr + max(
        reverse_temp,
        12*edges + state + _map_temporary(first_map, first, True))
    # Stress keeps vectors and separate edge gradients. CSR sort/build and
    # final assembly happen outside the neural peak.
    finish = (common + dy_dr + (52 if small else 36)*edges + 12*nodes
              + 72*((edges+511)//512) + 8*((nodes+255)//256) + 64)
    scratch = max(96*edges+80*nodes, projection, forward, reverse, finish, 68*nodes)
    return topology, scratch


@dataclass(frozen=True)
class NativeOrdinaryPages:
    shape: dict
    owners: int
    limit: int
    available: int
    diagnostics: dict

    def costs(self, tile):
        nodes, core, source, _, _, *prefix = tile
        n = nodes.numel()
        first = prefix[0][0] if prefix else n
        return page_bytes(self.shape, owners=core, first=first, nodes=n, edges=source.numel())

    def fits(self, tile):
        required = sum(self.costs(tile))
        if required > self.available and tile[1] == 1:
            raise NativeCapacityBudgetExhausted(dict(self.diagnostics,
                reason="indivisible_page", required_page_bytes=required))
        return required <= self.available

    def finalize(self, tiles):
        """Admit an entire immutable set or stream. Do not charge the active page twice."""
        costs = [self.costs(tile) for tile in tiles]
        peak = max(t+s for t, s in costs)
        retained = sum(t for t, _ in costs)
        cached = retained + max(s for _, s in costs)
        if peak > self.available:
            raise NativeCapacityBudgetExhausted(dict(self.diagnostics,
                reason="page_exceeds_budget", required_page_bytes=peak))
        enabled = (len(tiles) > 1 and all(t[2].numel() for t in tiles)
                   and cached <= self.available)
        return dict(self.diagnostics, tiles=len(tiles), cache_enabled=enabled,
                    topology_bytes=retained, streaming_peak_bytes=peak,
                    planned_peak_bytes=cached if enabled else peak,
                    route="direct" if len(tiles) == 1 else "resident" if enabled else "streamed")


def native_ordinary_pages(backend, *, atoms, edges, nominal_owners, nominal_limit,
                          memory_snapshot=None):
    """Select only verified frozen shapes. Caller gates native CUDA and overrides."""
    shape = ordinary_d2_shapes(backend)
    if (shape is None or atoms < 1 or edges < 1 or shape["edge_degree"] != 3
            or shape["first_map"]["implementation"] == "triton"
            or shape["second_map"]["implementation"] == "triton"):
        return None
    c = shape["channels"]
    width = shape["first_state_width"]
    # The frozen maps determine both the hidden degree and the real path
    # workspace. A wider model can have grouped or ungrouped projections.
    # Require complete hidden degree blocks, not just a matching total width.
    hidden = shape["first_map"]["shapes"]
    if (c < 64 or len(hidden) not in (2, 4) or any(pair != (c, c) for pair in hidden)
            or shape["field_width"] != width or width != len(hidden)**2*c
            or len(shape["second_map"]["shapes"]) != 4 or shape["second_message_width"] != 16*c
            or len(hidden) == 2 and shape["degree_workspace"] is not None):
        return None
    # Tiny graphs can use a launch recorder with different tensor lifetimes.
    if atoms < 4096:
        return None
    memory = cuda_memory_snapshot(backend.device) if memory_snapshot is None else memory_snapshot
    unused = max(0, memory.torch_reserved_bytes-memory.torch_allocated_bytes)
    reusable = min(memory.total_bytes, memory.driver_free_bytes+unused)
    # Retain fragmentation/library slack, plus *incremental* native growth.
    # The previous adjacency is already live. Permit a 25% increase over the
    # two directed int32 entries per half bond, or an atom sorting workspace.
    native = max(64*atoms, 2*edges)
    floor = 512 << 20
    margin = max(floor, reusable//10)
    direct = sum(page_bytes(shape, owners=atoms, first=atoms, nodes=atoms, edges=edges))
    full = direct <= reusable-margin-native
    output = 0 if full else 44*atoms
    available = reusable-margin-native-output
    info = dict(policy="native_ordinary_d2", num_atoms=atoms, half_bonds=edges,
                channels=c, hidden_degree=len(hidden)-1, field_width=width,
                grouped_projection=shape["degree_workspace"] is not None,
                nominal_tile_atoms=nominal_owners, nominal_max_tile_atoms=nominal_limit,
                driver_free_bytes=memory.driver_free_bytes, total_bytes=memory.total_bytes,
                torch_reserved_unused_bytes=unused, available_reusable_bytes=reusable,
                native_growth_bytes=native, headroom_bytes=margin+native,
                native_return_reserve_bytes=floor+native,
                future_output_bytes=output, available_working_bytes=available,
                direct_peak_bytes=direct, direct_block_admitted=full,
                path_width=shape["path_width"])
    if full:
        owners = limit = atoms
    else:
        # Bisection selects discrete page counts. Prefer a moderate page when
        # retaining every topology looks feasible. For very large domains,
        # favor fewer halo repeats. Actual edge counts are checked separately.
        all_topology = 52*edges + 160*atoms
        target = available - min(max(0, available//4), all_topology*3//2) if (
            2*all_topology < available) else available
        owners = (atoms+1)//2
        while owners:
            # Pilot only: 1.2x first receivers, 1.5x nodes, 1.35x edges.
            estimate = sum(page_bytes(shape, owners=owners, first=(6*owners+4)//5,
                nodes=(3*owners+1)//2, edges=(27*edges*owners+20*atoms-1)//(20*atoms)))
            if estimate <= target or owners == 1:
                break
            owners = (owners+1)//2
        if available < sum(page_bytes(shape, owners=1, first=1, nodes=1, edges=0)):
            raise NativeCapacityBudgetExhausted(dict(info, reason="no_page_workspace"))
        limit = min(atoms, 2*owners)
    info.update(effective_tile_atoms=owners, effective_max_tile_atoms=limit)
    return NativeOrdinaryPages(shape, owners, limit, available, info)
