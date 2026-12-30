# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Native ordinary multilayer admission, without a depth-two state estimate.

Host checkpoints use compact CPU boundaries unless every rank admits the
current CUDA window and the existing full-field transport. The rank or owner
rolling window may remain on CUDA when prepared pages and native reserves fit.
Device rolling retains early messages/projections and evaluation-local page
geometry. Complete blocks have their own full-model live-set estimate.
Explicit device callers retain their established, unnegotiated fast path.
"""

import os
from dataclasses import dataclass

from .domain_capacity_budget import domain_capacity_bounds


def multilayer_direct_budget_metadata(backend, *, wide_prefix=False):
    """Describe the qualified complete-model path using shapes alone.

    A complete block does not allocate rolling checkpoints or cached page
    geometry. Keep its admission separate from the paged live-set estimate.
    Unknown schemas retain the existing conservative page policy.
    """
    if (any(name in os.environ for name in ("MFF_CHECK_BOUNDARY_TRANSPORT", "MFF_CHECK_FEATURE_STAGING"))
            or os.environ.get("MFF_CHECK_NATIVE_REVERSE_PACK") == "1"):
        return None
    try:
        from .layer_checkpoint_capacity import _validate_layer_checkpoint_backend

        _validate_layer_checkpoint_backend(backend, wide_prefix=wide_prefix)
        native = backend.native
        maps = (*native.product_maps, *native.message_maps, *native.linear_ups)
        map_width = 0
        for mapping in maps:
            for parts, incoming, outgoing in (
                    (mapping.forward_parts, mapping.input_order, mapping.output_order),
                    (mapping.adjoint_parts, mapping.output_order, mapping.input_order)):
                map_width = max(map_width,
                    (max(part[2]*part[4] for part in parts) if incoming != 2 else 0)
                    + (2*max(part[3]*part[4] for part in parts) if outgoing != 2 else 0))
        skip_width = max((2*ell+1)*int(weight.shape[1])
                         for skip in native.skips for ell, weight in enumerate(skip))
        path_width = max(native._path_width(spec) for spec in native.specs)
        if (native.receiver_workspace not in ("auto", "compact", "full")
                or any(type(value) is not int or value < 1
                       for value in (path_width, native.species))):
            return None
        return dict(schema="ordinary_multilayer_complete_v1",
            message_widths=tuple(c.input_size for c in native.circuits),
            product_widths=tuple(c.output_size for c in native.circuits),
            state_widths=tuple(m.output_size for m in native.product_maps),
            path_width=path_width, map_skip_width=map_width+3*skip_width,
            map_io_width=max(mapping.input_size+mapping.output_size for mapping in maps),
            degree_width=(2*native.degree+1)*native.channels,
            compact_receivers=native.receiver_workspace != "full", species=native.species)
    except (AttributeError, IndexError, TypeError, ValueError):
        return None


def _direct_peak(metadata, *, nodes, owners, edges, angular_size, widths,
                 transport, private, release_scratch):
    if not isinstance(metadata, dict) or metadata.get("schema") != "ordinary_multilayer_complete_v1":
        return None
    messages, products, states = (metadata[name] for name in
                                 ("message_widths", "product_widths", "state_widths"))
    if (any(not isinstance(group, tuple) or len(group) != len(widths)+1
            or any(type(value) is not int or value < 1 for value in group)
            for group in (messages, products, states))
            or any(type(metadata.get(name)) is not int or metadata[name] < 1
                   for name in ("path_width", "map_skip_width", "species"))
            or type(metadata.get("compact_receivers")) is not bool):
        raise ValueError("Invalid qualified complete-model byte metadata")
    receivers = owners if metadata["compact_receivers"] and owners < nodes else nodes
    # Saved first/message/state fields and all imported projections coexist.
    # Include old/new products, adjoints, channel-map degree buffers and skip
    # gathers. U/R adapters may retain old/new full-rank projected fields.
    neural = (4*receivers*(sum(messages)+sum(states)+metadata["path_width"]
              + (2 if release_scratch else 3)*max(products)+2*max(states)
              + metadata["map_skip_width"])
              + 4*nodes*(sum(widths)+3*max(widths)))
    graph = 52*edges+73*nodes+16*metadata["species"]+28
    geometry = ((132+12*angular_size)*edges+72*((edges+511)//512)
                + 8*((nodes+255)//256)+36)
    # Charge the graph even when its device form already exists. This avoids
    # depending on allocator identities when an old rank topology is retired.
    topology = graph+48*edges+56*nodes
    peak = max(topology, graph+geometry+neural+transport+private)
    return dict(neural_bytes=neural, graph_bytes=graph, geometry_bytes=geometry,
                topology_build_bytes=topology, additional_peak_bytes=peak,
                receiver_rows=receivers)


@dataclass(frozen=True)
class NativePrefixPages:
    """One-hop pages with CPU prefix fields and no rank-wide GPU exchange."""

    metadata: dict
    widths: tuple
    release_scratch: bool
    available: int
    diagnostics: dict

    def peak(self, owners, nodes, edges):
        # Every replay is a prefix of the same full adjoint. Bound it by
        # the full local evaluation including halo fields and graph setup.
        return _direct_peak(self.metadata, nodes=nodes, owners=owners, edges=edges,
                            angular_size=16, widths=self.widths, transport=0, private=0,
                            release_scratch=self.release_scratch)["additional_peak_bytes"]

    def fits(self, page):
        from .native_capacity_budget import NativeCapacityBudgetExhausted

        nodes, core, source = page[:3]
        required = self.peak(core, nodes.numel(), source.numel())
        if required > self.available and core == 1:
            raise NativeCapacityBudgetExhausted(dict(self.diagnostics,
                reason="indivisible_page", required_page_bytes=required))
        return required <= self.available


def single_rank_prefix_bounds(backend, *, nodes, edges, owners, limit):
    """Budget a wide native D>=3 graph without changing its prefix schedule."""
    from .native_capacity_budget import NativeCapacityBudgetExhausted, cuda_memory_snapshot

    if nodes <= 0 or edges <= 0:
        return owners, limit, None
    metadata = multilayer_direct_budget_metadata(backend, wide_prefix=True)
    if metadata is None:
        return owners, limit, None
    memory = cuda_memory_snapshot(backend.device)
    idle = max(0, memory.torch_reserved_bytes-memory.torch_allocated_bytes)
    reusable = min(memory.total_bytes, memory.driver_free_bytes+idle)
    reserve = max(512 << 20, reusable//8) + max(64*nodes, 2*edges)
    available = reusable - reserve - 60*nodes
    info = dict(policy="native_ordinary_wide_prefix", channels=backend.native.channels,
                depth=backend.depth, num_atoms=nodes, half_bonds=edges,
                nominal_tile_atoms=owners, nominal_max_tile_atoms=limit,
                available_working_bytes=available, headroom_bytes=reserve,
                future_output_bytes=60*nodes)
    budget = NativePrefixPages(metadata, tuple(backend.exchange_widths),
                               os.environ.get("ICTC_HP_RELEASE_ADJOINT_SCRATCH", "1") == "1",
                               available, info)
    required = budget.peak(nodes, nodes, edges)
    admitted = required <= available
    info.update(direct_peak_bytes=required, direct_block_admitted=admitted,
                route="direct" if admitted else "layer_owner_pages")
    if admitted:
        return nodes, nodes, budget
    if nodes == 1 or budget.peak(1, 1, 0) > available:
        raise NativeCapacityBudgetExhausted(dict(info, reason="no_page_workspace"))
    # Skip impossible bisection levels, then test each actual one-hop graph.
    # Limit by bytes, not a fixed halo ratio which can reject valid dense cores.
    core = (nodes+1)//2
    while core > 1 and budget.peak(core, core, 0) > available:
        core = (core+1)//2
    return core, nodes, budget


def single_rank_rolling_bounds(backend, *, nodes, edges, owners, limit):
    """Admit an oversized native graph only if its full adjoint fits.

    The caller selects automatic single-rank rolling plans after native
    topology upload. No projections cross ranks and no MPI buffers are due.
    A rejection keeps the existing one-hop page schedule and its bounds.
    """
    if nodes <= owners or edges <= 0:
        return owners, limit, None
    metadata = multilayer_direct_budget_metadata(backend)
    if metadata is None:
        return owners, limit, None
    from .native_capacity_budget import cuda_memory_snapshot

    peak = _direct_peak(metadata, nodes=nodes, owners=nodes, edges=edges,
        angular_size=(backend.native.degree+1)**2, widths=tuple(backend.exchange_widths),
        transport=0, private=0,
        release_scratch=os.environ.get("ICTC_HP_RELEASE_ADJOINT_SCRATCH", "1") == "1")
    memory = cuda_memory_snapshot(backend.device)
    idle = max(0, memory.torch_reserved_bytes - memory.torch_allocated_bytes)
    reusable = min(memory.total_bytes, memory.driver_free_bytes + idle)
    reserve = max(512 << 20, reusable//8) + max(64*nodes, 2*edges)
    available = reusable - reserve - 60*nodes
    admitted = peak["additional_peak_bytes"] <= available
    info = dict(policy="native_ordinary_multilayer", direct_block_admitted=admitted,
                nominal_tile_atoms=owners, nominal_max_tile_atoms=limit,
                direct_peak_bytes=peak["additional_peak_bytes"], available_working_bytes=available,
                headroom_bytes=reserve, future_output_bytes=60*nodes,
                route="direct" if admitted else "layer_rolling_owner_pages")
    return (nodes, max(limit, nodes), info) if admitted else (owners, limit, info)


def multilayer_host_workspace_tier(metadata, *, page_nodes, page_owners, page_edges,
                                  chunk_owners, num_atoms, owned_atoms, widths,
                                  angular_size, available_bytes):
    """Choose a local host-checkpoint CUDA window after page construction.

    Every tier uses the same negotiated CPU boundary carrier. The choice
    changes neither page bounds nor collective order. Payload bounds include
    two page topologies, construction overlap, the complete geometry VJP,
    retained SC products/path buffers, and the independently sized U/skip
    chunks. The caller reserves complete outputs and native/runtime headroom.
    """
    if (not isinstance(metadata, dict)
            or metadata.get("schema") != "ordinary_multilayer_complete_v1"):
        return None
    m, q, h = (max(metadata[name]) for name in
               ("message_widths", "product_widths", "state_widths"))
    n, r, e, c = page_nodes, page_owners, page_edges, chunk_owners
    w, p, d = max(widths), metadata["path_width"], metadata["degree_width"]
    if any(type(value) is not int or value < 0 for value in
           (n, r, e, c, num_atoms, owned_atoms, available_bytes)):
        raise ValueError("Host rolling workspace dimensions must be nonnegative integers")
    if not (0 < r <= n <= num_atoms and r <= owned_atoms and 0 < c <= owned_atoms):
        return None

    def map_temporary(rows):
        return max(4*rows*metadata["map_io_width"], 8*rows*d)

    topology = 52*e+128*n+32*metadata["species"]+128
    geometry = (52+4*angular_size)*e
    forward = (4*n*w+4*r*(p+m+q+3*h)+4*e*angular_size
               + map_temporary(r)+12*r*d)
    reverse = (8*n*w+4*r*(m+h+q+p)+12*e*angular_size+40*e+24*n
               + 72*((e+511)//512)+80+map_temporary(r))
    chunks = max(4*c*w+24*c+map_temporary(c),
                 4*c*w+8*c*h+24*c+map_temporary(c)+12*c*d)
    page_peak = (2*topology+48*e+64*n+geometry+24*n
                 + max(forward, reverse, chunks))
    states, messages = metadata["state_widths"], metadata["message_widths"]
    owner_window = 4*owned_atoms*max(
        [states[0], messages[-1]+states[-1]]
        + [previous+current for previous, current in zip(states, states[1:])])
    # Three full-rank fields conservatively cover CPU-B GPU gather/scatter,
    # old/returned projection coexistence and the current cotangent. Owner
    # storage also covers the last h/m alias and forward/reverse transitions.
    rank_window = 12*num_atoms*w+8*owned_atoms*h+4*owned_atoms*m
    tier = ("rank_device" if page_peak+rank_window <= available_bytes else
            "owner_device" if page_peak+owner_window <= available_bytes else "host")
    return dict(tier=tier, page_workspace_peak_bytes=page_peak,
                rank_window_bytes=rank_window, owner_window_bytes=owner_window,
                available_bytes=available_bytes, page_nodes_upper=n,
                page_owners_upper=r, page_half_edges_upper=e, chunk_owners_upper=c,
                scope="qualified host rolling payload plus caller native/runtime reserves; no page resizing")


def multilayer_gpu_carrier_admission(budget, *, num_atoms, owned_atoms, direct,
                                    rank_window, available_bytes):
    """Budget a full CUDA field carrier independently of checkpoints.

    The callback retains its configured native staging. Private Kokkos Device
    Pair and legacy metadata retain compact CPU routing for host checkpoints.
    All ranks must agree the final carrier before entering layer exchanges.
    """
    native = budget.get("native_transport_metadata", ())
    transport = sum(budget[key] for key in (
        "estimated_torch_packet_bytes", "estimated_torch_reverse_partial_bytes",
        "estimated_torch_transport_index_bytes"))
    width = budget["feature_width"]
    known_nonprivate_route = len(native) == 10 and native[5] == 0
    index_fits = bool(native) and native[0]*(width+1)*3//2 <= (1 << 31)-1
    peak = None
    if not owned_atoms:
        peak = 12*num_atoms*width+transport
    elif direct and budget.get("direct_block_estimate") is not None:
        # The complete-model estimate already includes the device transport.
        peak = budget["direct_block_estimate"]["additional_peak_bytes"]
    elif rank_window and budget.get("host_workspace_post_plan") is not None:
        window = budget["host_workspace_post_plan"]
        peak = window["page_workspace_peak_bytes"]+window["rank_window_bytes"]+transport
    fits = (known_nonprivate_route and index_fits and peak is not None
            and peak <= max(0, available_bytes))
    return dict(admitted=bool(fits), required_peak_bytes=peak,
        available_bytes=available_bytes, transport_bytes=transport,
        known_nonprivate_route=known_nonprivate_route, conservative_index_fits=index_fits,
        scope="complete/current rolling workspace and nonprivate device packet allowance; native staging unchanged; caller reserves outputs and native/runtime headroom")


def multilayer_capacity_bounds(tile_atoms, max_tile_atoms, *, num_atoms, owned_atoms,
                               widths, message_widths, state_widths, boundary_rows,
                               packet_rows, send_rows, total_send_rows, total_receive_rows,
                               send_packets, rank_half_edges, angular_size, schedule,
                               state_storage, bounds_explicit, memory_snapshot,
                               cache_geometry=True, private_device_route=False,
                               direct_metadata=None, release_adjoint_scratch=True):
    groups = (widths, message_widths, state_widths)
    if any(not isinstance(values, tuple) or not values
           or any(type(value) is not int or value < 1 for value in values)
           for values in groups):
        raise ValueError("Multilayer widths must be nonempty tuples of positive integers")
    depth = len(message_widths)
    if depth < 3 or len(widths) != depth-1 or len(state_widths) != depth:
        raise ValueError("Multilayer budget requires D message/state and D-1 projection widths")
    if schedule not in ("prefix", "layer_checkpoint", "layer_rolling"):
        raise ValueError("Unknown multilayer schedule")
    if state_storage not in ("host", "auto", "device"):
        raise ValueError("Invalid multilayer state-storage request")
    if any(type(value) is not int or value < 0
           for value in (packet_rows, send_rows, total_send_rows, total_receive_rows,
                         send_packets, rank_half_edges, angular_size)) or angular_size < 1:
        raise ValueError("Invalid multilayer topology dimensions")
    if (send_rows > boundary_rows or total_send_rows < send_rows
            or bool(send_packets) != bool(total_send_rows)
            or send_packets > total_send_rows):
        raise ValueError("Inconsistent multilayer halo-plan dimensions")
    if any(type(flag) is not bool for flag in
           (cache_geometry, private_device_route, release_adjoint_scratch)):
        raise TypeError("Multilayer cache/transport flags must be boolean")
    width = max(widths)
    # In host mode CUDA fields are bounded by a page/chunk, including host
    # rolling h/g. Keep the same native output/scratch allowance as D2.
    owners, maximum, _, receipt = domain_capacity_bounds(
        tile_atoms, max_tile_atoms, num_atoms=num_atoms, owned_atoms=owned_atoms,
        feature_width=width, boundary_rows=boundary_rows, state_storage="host",
        bounds_explicit=bounds_explicit, memory_snapshot=memory_snapshot)
    # LayerCheckpoint's return can additionally hold owner atomic values and
    # their FP64 E0 offsets while assembling the full atomic-energy output.
    # Reserve this explicitly rather than borrowing the later native scratch.
    energy_extra = 16*owned_atoms
    receipt["future_output_bytes"] += energy_extra
    receipt["future_energy_output_extra_bytes"] = energy_extra
    receipt["available_working_bytes"] -= energy_extra
    saved_messages = 4*owned_atoms*sum(message_widths[:-1])
    saved_projections = 4*num_atoms*sum(widths[:-1])
    if schedule == "layer_rolling":
        # Includes outgoing+returned+saved projection coexistence, owner
        # current/next states, final h/m alias and reverse combination. Earlier
        # checkpoints are deliberately counted even in phases that retire one.
        working = (12*num_atoms*width + 8*owned_atoms*max(state_widths)
                   + 4*owned_atoms*max(message_widths))
        neural = saved_messages+saved_projections+working
    else:
        # Prefix stores imported primals and independent cotangents. The
        # checkpoint schedule does not use this device envelope.
        working = 8*num_atoms*width
        neural = 8*num_atoms*sum(widths)+working
    # Each half-edge can occur in at most two one-hop owner pages. The graph
    # and capacity_geometry contain bounded per-edge angular/CSR metadata,
    # without channel-sized per-edge neural checkpoints.
    geometry = ((2*rank_half_edges*(256+4*angular_size)
                 + 128*(owned_atoms+4*rank_half_edges))
                if schedule == "layer_rolling" and cache_geometry else 0)
    def rounded(count, quantum):
        return ((count+quantum-1)//quantum)*quantum if count else 0

    # Torch's packet slab, partial values, row maps, and packet metadata can
    # appear after the snapshot independently of the private Kokkos views.
    # Receive descriptors retain a separate plan for each actual layer width.
    torch_packet = 8*rounded(packet_rows*(width+1), 65536)
    partial = 8*rounded(send_rows*width, 65536)
    indices = (4*rounded(num_atoms,4096)+4*rounded(send_rows,4096)
               + 4*rounded(packet_rows,4096)+12*total_send_rows+16384*send_packets
               + 8*(depth-1)*total_receive_rows)
    transport = torch_packet+partial+indices
    # A multi-boundary device cache can grow at intermediate widths. Do not
    # reuse the native D2 F(maxW)->R(maxW) increment. Three old/new FP64 views
    # with 1.5 growth fit in this width+header envelope, irrespective of the
    # order of layer widths. Existing resident buffers are already reflected
    # in the CUDA snapshot and are conservatively not subtracted here.
    private = 48*packet_rows*(width+1)+16 if private_device_route and packet_rows else 0
    direct = _direct_peak(direct_metadata, nodes=num_atoms, owners=owned_atoms,
        edges=rank_half_edges, angular_size=angular_size, widths=widths,
        transport=transport, private=private, release_scratch=release_adjoint_scratch)
    estimated = neural+geometry+transport+private+8*owned_atoms
    available = receipt["available_working_bytes"]
    selected = state_storage
    if selected == "auto":
        selected = ("device" if schedule == "layer_rolling" and estimated <= max(0, available)*2//3
                    else "host")
    direct_fits = (owned_atoms > 0 and rank_half_edges > 0
                   and owned_atoms <= tile_atoms and num_atoms <= max_tile_atoms
                   and direct is not None and direct["additional_peak_bytes"] <= max(0, available)
                   and (not private_device_route or packet_rows*width*3//2 <= (1 << 31)-1))
    # A qualified complete block uses the original full-model adjoint, not
    # the rolling controller. Its peak replaces the rolling/page-reference
    # estimate; adding both can turn an otherwise fitting block into pages.
    if direct_fits:
        selected = "host" if state_storage == "host" or schedule == "layer_checkpoint" else "device"
    # Host checkpoints need no rank-wide CUDA projection. Where the original
    # page reference still fits unchanged, current/next owner h/g can remain
    # on CUDA without reducing pages to pay for that rolling window.
    adjacent = [state_widths[0],message_widths[-1]+state_widths[-1]]
    adjacent.extend(a+b for a,b in zip(state_widths,state_widths[1:]))
    owner_window = 4*owned_atoms*max(adjacent)
    reference = receipt["working_reference_bytes"]
    rank_window = working
    host_rank_device = (not direct_fits and selected == "host" and schedule == "layer_rolling"
                        and owned_atoms > 0 and available >= reference+rank_window)
    host_owner_device = (not direct_fits and not host_rank_device and selected == "host"
                         and schedule == "layer_rolling" and owned_atoms > 0
                         and available >= reference+owner_window)
    retained = (direct["additional_peak_bytes"] if direct_fits else
                estimated if selected == "device" else rank_window if host_rank_device else
                owner_window if host_owner_device else 0)
    working_available = available-retained
    scale = min(max(0, working_available), reference)
    if direct_fits:
        owners, maximum = tile_atoms, max_tile_atoms
    elif not bounds_explicit:
        owners = max(1, tile_atoms*scale//reference)
        maximum = max(owners, max_tile_atoms*scale//reference)
    receipt.update(
        depth=depth, multilayer_schedule=schedule, exchange_widths=list(widths),
        message_widths=list(message_widths), state_widths=list(state_widths),
        requested_state_storage=state_storage, interlayer_state_storage=selected,
        effective_tile_atoms=owners, effective_max_tile_atoms=maximum,
        estimated_device_state_bytes=estimated, retained_device_state_bytes=retained,
        estimated_saved_message_bytes=saved_messages,
        estimated_saved_projection_bytes=saved_projections,
        estimated_rolling_working_bytes=working,
        estimated_page_geometry_cache_bytes=geometry,
        estimated_torch_packet_bytes=torch_packet,
        estimated_torch_reverse_partial_bytes=partial,
        estimated_torch_transport_index_bytes=indices,
        native_device_private_peak_increment_bytes=private,
        native_device_private_reserved_bytes=private if selected == "device" else 0,
        device_estimate_scope="multilayer live-field and one-hop geometry envelope; not an allocation guarantee",
        host_owner_workspace="device" if host_owner_device else "host",
        host_owner_device_window_bytes=owner_window if host_owner_device else 0,
        host_owner_device_policy="only from spare bytes beyond the unchanged page reference",
        host_rank_workspace="device" if host_rank_device else "host",
        host_rank_device_window_bytes=rank_window if host_rank_device else 0,
        host_full_rank_projection_cuda_bytes=4*num_atoms*width if host_rank_device else 0,
        host_field_scope=("current full-rank p/cotangent on CUDA; early checkpoints and native carrier on CPU"
            if host_rank_device else "paged host projections/cotangents; optional CUDA owner window is separate; direct/exact fallback use full-graph fields"),
        available_working_bytes=working_available, scale_factor=1. if direct_fits else scale/reference,
        direct_block_estimate=direct, direct_block_admitted=direct_fits,
        budget_exhausted=working_available < 0 if direct_fits else working_available <= 0,
        reason=("qualified_complete_block_bytes" if direct_fits else
                "explicit_bounds" if bounds_explicit else "multilayer_available_bytes"))
    return owners, maximum, selected, receipt
