# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Structural byte bounds for the qualified ordinary D2 device-page schedule.

This module reads dimensions, never tensor values or CUDA device properties.
Only the compact, deferred, equal-width explicit schedule is covered. The
caller's existing native/library headroom remains necessary: these payload
bounds do not guarantee that a CUDA allocation succeeds.
"""


_SCHEMA = "ordinary_compact_deferred_v1"
_DOUBLE_QUANTUM = 65536
_INDEX_QUANTUM = 4096


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _round_up(value, quantum):
    return ((value + quantum - 1) // quantum) * quantum


def ordinary_page_budget_metadata(backend, *, rank_half_edges, max_degree,
                                  packet_rows, send_rows, defer_first_readout):
    """Return a plain receipt for a supported backend, otherwise ``None``.

    Topology statistics come from canonical CPU bonds and the completed native
    boundary query. ``send_rows`` bounds unique reverse-partial targets;
    ``packet_rows`` bounds packet cardinality, including repeated sends.
    The caller agrees ``max_degree`` across eligible MPI ranks before selection.
    Reading map shapes and _path_width does not run or prepare an operator.
    """
    if (getattr(backend, "kind", None) != "ordinary"
            or getattr(backend, "depth", None) != 2
            or defer_first_readout is not True):
        return None
    try:
        native = backend.native
        channels, degree = native.channels, native.degree
        if (type(channels) is not int or channels < 1
                or type(degree) is not int or degree < 0
                or native.receiver_workspace not in ("auto", "compact")
                or native._batched_readout_weights is not None
                or len(native.circuits) != 2):
            return None
        width = channels * (degree + 1)**2
        first, second = native.first_map, native.second_map
        if ((first.input_size, first.output_size, second.output_size) != (width, width, width)
                or (first.input_order, first.output_order) != (0, 1)
                or (second.input_order, second.output_order) != (2, 0)
                or (native.circuits[0].input_size, native.circuits[0].output_size,
                    native.circuits[1].input_size, native.circuits[1].output_size)
                   != (width, width, width, channels)
                or len(first.matrices) != degree + 1
                or len(second.matrices) != degree + 1
                or any(tuple(matrix.shape) != (channels, channels) for matrix in first.matrices)
                or any(len(matrix.shape) != 2 or matrix.shape[0] != channels
                       for matrix in second.matrices)):
            return None
        path_width = native._path_width(native.spec)
        if type(path_width) is not int or not 0 < path_width <= second.input_size:
            return None
        species = native.species
        if type(species) is not int or species < 1:
            return None
    except (AttributeError, IndexError, TypeError, ValueError):
        return None
    dimensions = dict(rank_half_edges=rank_half_edges, max_degree=max_degree,
                      packet_rows=packet_rows, send_rows=send_rows)
    for name, value in dimensions.items():
        _integer(value, name)
    if rank_half_edges and not max_degree:
        raise ValueError("Nonempty ordinary bonds require a positive max_degree")
    if send_rows and not packet_rows:
        raise ValueError("Native send rows require a nonempty packet")
    return dict(schema=_SCHEMA, channels=channels, edge_degree=degree,
                field_width=width, path_width=path_width,
                degree_block_width=(2*degree + 1)*channels,
                species_count=species, **dimensions)


def _page_phases(metadata, *, nodes, owners, edges, rank_nodes, rank_owned,
                 native_device_private_bytes=0):
    """Bound explicit payloads, including the last live page at transport."""
    c, h = metadata["channels"], (metadata["edge_degree"] + 1)**2
    w, p, d = (metadata[name] for name in
               ("field_width", "path_width", "degree_block_width"))
    scalar = 4*rank_owned*c
    field = 4*rank_nodes*w
    partial = 8*_round_up(metadata["send_rows"]*w, _DOUBLE_QUANTUM)
    packet = 8*_round_up(metadata["packet_rows"]*(w + 1), _DOUBLE_QUANTUM)
    forward_packet = (8*_round_up(metadata["packet_rows"]*w, _DOUBLE_QUANTUM)
                      + 4*_round_up(metadata["packet_rows"], _INDEX_QUANTUM))
    after = live = projection = last = vjp = assembly = topology = 0
    if owners:
        # Endpoints/lattice/CSR/sender types: 52E. Nine int64/FP64 node
        # fields (including stage.ids), a bool mask and small species fields.
        after = 52*edges + 73*nodes + 16*metadata["species_count"] + 28
        live = after + 24*nodes  # Local FP64 positions are gone before R.
        geometry = (52 + 8*h)*edges
        first_map_temp, degree_temp = 12*owners*d, 8*owners*d
        projection = (live + geometry + 8*nodes + 12*owners*w
                      + max(4*nodes*w, first_map_temp))
        # Include the small-edge implementation's separate dy bank as well;
        # this upper bound therefore needs no edge-count selection bin.
        # A closed page may have n==r, disabling compact temporaries' early
        # deletion. Retain all four scalar readout fields in this envelope.
        last = (live + (56 + 12*h)*edges + 8*nodes + 8*nodes*w
                + 4*owners*(p + w + 4*c) + degree_temp)
        stress_tail = 24*edges + 72*((edges + 511)//512) + 36
        vjp = live + max(
            geometry + 8*nodes + 12*owners*w + first_map_temp + 4*owners*c,
            # Also covers deferred-last's separate d_radius on the small-edge
            # force tail, without selecting a different estimator by E.
            (108 + 12*h)*edges + 4*owners*w + 20*nodes + stress_tail)
        assembly = live + 44*nodes
        # Explicit graph construction intermediates: destinations, sender
        # gather/stack, node input/count/prefix buffers, and the preceding
        # projection page's still-live local positions. Library sort/GEMM
        # scratch and transport index metadata retain the caller's headroom.
        topology = after + 48*edges + 56*nodes
        reduction = 8*((nodes + 255)//256)
        projection += reduction
        last += reduction
        vjp += reduction
    phases = dict(
        projection=field + scalar + projection,
        last=2*field + scalar + last,
        first_vjp=field + scalar + vjp,
        assembly=2*field + scalar + assembly,
        topology=2*field + scalar + topology,
        forward=2*field + scalar + live + forward_packet,
        reverse=2*field + scalar + after + partial + packet)
    # The reverse cache survives the native call and the next projection.
    # A single fixed increment covers every compute/transport phase, including
    # DualView's old/new overlap, without assuming a fresh cache every step.
    phases = {name: value + native_device_private_bytes for name,value in phases.items()}
    return dict(
        phase_peak_bytes=phases, device_peak_bytes=max(phases.values()),
        state_peak_bytes=2*field + scalar + max(partial + packet, forward_packet) + native_device_private_bytes,
        native_device_private_bytes=native_device_private_bytes,
        page_nodes_upper=nodes, page_owners_upper=owners, page_half_edges_upper=edges,
        retained_page_after_bytes=after, page_live_bytes=live,
        reverse_partial_bytes=partial, reverse_packet_bytes=packet,
        forward_packet_bytes=forward_packet)


def ordinary_device_page_bounds(metadata, *, tile_atoms, max_tile_atoms,
                                num_atoms, owned_atoms, feature_width,
                                scalar_width, boundary_rows, available_bytes,
                                bounds_explicit=False, native_device_private_bytes=0,
                                native_device_private_index_fits=True):
    """Find the largest fitting page scale using only integer byte bounds.

    The one-hop page builder retains only half bonds incident to its core:
    E_page <= min(E_rank, n*d_max//2, r*d_max). A single-owner page needs at
    most d_max+1 distinct nodes. No device benchmark or fitted ratio is used.
    Explicit bounds are assessed unchanged. Unsupported direct/empty-graph
    schedules return None so their existing policy remains unchanged.
    """
    if not isinstance(metadata, dict) or metadata.get("schema") != _SCHEMA:
        return None
    _integer(native_device_private_bytes,"native_device_private_bytes")
    if type(native_device_private_index_fits) is not bool:
        raise TypeError("native_device_private_index_fits must be bool")
    for name in ("channels", "field_width", "path_width", "degree_block_width", "species_count"):
        _integer(metadata[name], name, 1)
    for name in ("edge_degree", "rank_half_edges", "max_degree", "packet_rows", "send_rows"):
        _integer(metadata[name], name)
    if feature_width != metadata["field_width"] or scalar_width != metadata["channels"]:
        return None
    if metadata["send_rows"] > boundary_rows:
        raise ValueError("Native send rows exceed the boundary row domain")
    if metadata["rank_half_edges"]*2 > num_atoms*metadata["max_degree"]:
        raise ValueError("Ordinary max_degree does not bound the canonical graph")
    if owned_atoms and (not metadata["rank_half_edges"]
                        or owned_atoms <= tile_atoms and num_atoms <= max_tile_atoms):
        return None

    def estimate(owners, maximum):
        r = min(owned_atoms, owners)
        n = min(num_atoms, maximum) if r else 0
        e = min(metadata["rank_half_edges"], n*metadata["max_degree"]//2,
                r*metadata["max_degree"])
        result = _page_phases(metadata, nodes=n, owners=r, edges=e,
                              rank_nodes=num_atoms, rank_owned=owned_atoms,
                              native_device_private_bytes=native_device_private_bytes)
        result.update(effective_tile_atoms=owners, effective_max_tile_atoms=maximum)
        return result

    nominal = estimate(tile_atoms, max_tile_atoms)
    # The caller agrees d_max across eligible ranks. The common node cap
    # must accommodate that complete neighborhood even on a smaller or empty
    # rank: its bounds participate in the same MIN. Only the actual allocation
    # estimate n is clipped to local rank N (and remains zero for no owners).
    minimum_nodes = metadata["max_degree"] + 1
    feasible_minimum = minimum_nodes <= max_tile_atoms
    nominal_fit = (native_device_private_index_fits and feasible_minimum
                   and nominal["device_peak_bytes"] <= available_bytes)
    chosen = nominal
    fits = nominal_fit
    if not nominal_fit and not bounds_explicit:
        minimum = estimate(1, min(max_tile_atoms, max(1, minimum_nodes)))
        fits = (native_device_private_index_fits and feasible_minimum
                and minimum["device_peak_bytes"] <= available_bytes)
        chosen = minimum
        if fits:
            low, high = 1, max_tile_atoms
            while low < high:
                scale = (low + high + 1)//2
                owners = max(1, tile_atoms*scale//max_tile_atoms)
                maximum = max(scale, owners, minimum_nodes)
                trial = estimate(owners, maximum)
                if trial["device_peak_bytes"] <= available_bytes:
                    low = scale
                    chosen = trial
                else:
                    high = scale - 1
            owners = max(1, tile_atoms*low//max_tile_atoms)
            chosen = estimate(owners, max(low, owners, minimum_nodes))
    chosen.update(schema=_SCHEMA, nominal_device_peak_bytes=nominal["device_peak_bytes"],
                  nominal_device_fits=nominal_fit, device_fits=fits,
                  minimum_complete_page_nodes=minimum_nodes,
                  complete_page_within_nominal_limit=feasible_minimum,
                  available_device_bytes=available_bytes,
                  native_device_private_index_fits=native_device_private_index_fits,
                  model={name: metadata[name] for name in
                         ("channels", "edge_degree", "field_width", "path_width",
                          "degree_block_width", "species_count")},
                  topology=dict(rank_half_edges=metadata["rank_half_edges"],
                                max_degree=metadata["max_degree"],
                                packet_rows=metadata["packet_rows"], send_rows=metadata["send_rows"]),
                  estimate_scope="explicit_tensor_payload_with_existing_native_library_headroom")
    return chosen
