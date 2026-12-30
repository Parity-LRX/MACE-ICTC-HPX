# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Tensor-payload bounds for cached-topology ordinary D2 owner pages.

This is the dynamic, deferred-first-readout ``DomainCapacity`` schedule, not
the equal-width special case in ``ordinary_page_budget``. First messages,
first circuit outputs and exchanged projections have independent widths.
No preparation, tensor operation, CUDA query or allocator action runs here.

The result excludes *all* retained page topology and prepared coefficients.
Add those separately, together with allocator/library headroom. Local FP64
positions, topology-construction intermediates and the last projection's
positions still alive at forward transport are working storage, not retained
topology. Existing rank positions/cells/model/native allocations belong in
the caller's already-live memory snapshot.
"""

import os


_SCHEMA = "ordinary_d2_deferred_page_cache_v1"
_DOUBLE_QUANTUM = 65536
_INDEX_QUANTUM = 4096
_GUARD_CHUNK = 262144


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _parts(shapes):
    result, xi, yi, wi = [], 0, 0, 0
    for degree, (outer, inner) in enumerate(shapes):
        magnetic = 2*degree+1
        result.append((xi, yi, inner, outer, magnetic, wi))
        xi += magnetic*inner
        yi += magnetic*outer
        wi += inner*outer
    return tuple(result), xi, yi


def _gemm_temporary_width(parts, in_order, out_order, bias_width=0):
    """FP32 elements/row allocated by ``_ChannelMap._gemm`` at its peak.

    Python evaluates a new ``value``/``part`` before dropping the previous
    loop iteration's value. Degree-plane inputs and direct degree-plane
    outputs are views. Other multi-component input reshapes may copy; counting
    them even when a particular stride permits a view is conservative.
    """
    previous_input = previous_output = peak = 0
    for degree, (_, _, inner, outer, magnetic, _) in enumerate(parts):
        current_input = inner*magnetic if in_order != 2 and magnetic > 1 else 0
        current_output = outer*magnetic if out_order != 2 else 0
        peak = max(peak, previous_input+previous_output+current_input,
                   current_input+previous_output+current_output)
        if degree == 0 and bias_width:
            peak = max(peak, current_input+current_output+bias_width)
        previous_input, previous_output = current_input, current_output
    return peak


def _map_metadata(mapping, input_order, output_order):
    if ((mapping.input_order, mapping.output_order) != (input_order, output_order)
            or mapping.implementation not in ("auto", "cublas", "triton")
            or type(mapping.metadata_gemm) is not bool):
        return None
    shapes = tuple(tuple(weight.shape) for weight in mapping.matrices)
    if (not shapes or any(len(shape) != 2 or any(type(n) is not int or n < 1 for n in shape)
                          for shape in shapes)):
        return None
    forward, input_size, output_size = _parts(shapes)
    adjoint, _, _ = _parts(tuple((inner, outer) for outer, inner in shapes))
    if (tuple(mapping.forward_parts) != forward or tuple(mapping.adjoint_parts) != adjoint
            or (mapping.input_size, mapping.output_size) != (input_size, output_size)
            or type(mapping.channels) is not int or mapping.channels != shapes[0][0]):
        return None
    bias = mapping.bias
    bias_width = 0 if bias is None else tuple(bias.shape)[-1]
    if bias is not None and (len(tuple(bias.shape)) != 2 or bias_width != shapes[0][0]):
        return None
    return dict(input_size=input_size, output_size=output_size,
                shapes=shapes, implementation=mapping.implementation,
                metadata_gemm=mapping.metadata_gemm, channels=mapping.channels,
                forward_temporary_width=_gemm_temporary_width(
                    forward, input_order, output_order, bias_width),
                adjoint_temporary_width=_gemm_temporary_width(
                    adjoint, output_order, input_order))


def _degree_metadata(workspace, mapping):
    """Inspect already-prepared degree groups without making compact copies."""
    if (workspace.receiver_compact is not False
            or workspace.output_width != mapping.output_size):
        return None
    widths, seen, temporary, previous = [], set(), 0, 0
    for spec, rows, width in workspace.parts:
        if type(width) is not int or width < 1 or not rows or spec["plan"]["odim"] != width:
            return None
        offset = 0
        for start, target, weight, magnetic in rows:
            if (type(magnetic) is not int or magnetic < 1 or magnetic % 2 != 1
                    or start != offset):
                return None
            degree = (magnetic-1)//2
            if degree in seen or degree >= len(mapping.matrices):
                return None
            seen.add(degree)
            if weight is not mapping.matrices[degree] or target != mapping.forward_parts[degree][1]:
                return None
            outer, inner = weight.shape
            offset += inner*magnetic
            # ``mapped`` in project and ``component`` in adjoint both survive
            # until the next RHS allocation, including across group boundaries.
            current = outer*magnetic
            temporary = max(temporary, previous+current)
            previous = current
        if offset != width:
            return None
        widths.append(width)
    if seen != set(range(len(mapping.matrices))) or workspace.width != max(widths, default=0):
        return None
    return dict(group_widths=tuple(widths), temporary_width=temporary)


def ordinary_page_cache_metadata(backend, *, defer_first_readout, release_scratch=None):
    """Return JSON-compatible dimensions for a supported native D2 schedule.

    ``None`` rejects an unsupported structure, including full receiver rows,
    batched FP64 readouts, nondeferred readouts and unknown map/workspace
    layouts. The caller must disable topology retention on rejection. Runtime
    schedule/environment settings must stay fixed for this plan's lifetime.
    Neither ``_compact_specs`` nor any model preparation is called.
    """
    if defer_first_readout is not True:
        return None
    shapes = ordinary_d2_shapes(backend, release_scratch=release_scratch)
    return None if shapes is None else dict(schema=_SCHEMA, **shapes)


def ordinary_d2_shapes(backend, *, release_scratch=None):
    """Inspect the frozen operators only. Callers own schedule-specific lifetimes."""
    if getattr(backend, "kind", None) != "ordinary" or getattr(backend, "depth", None) != 2:
        return None
    if release_scratch is None:
        release_scratch = os.environ.get("ICTC_HP_RELEASE_ADJOINT_SCRATCH", "1") == "1"
    if type(release_scratch) is not bool:
        return None
    try:
        native = backend.native
        c, degree, species = native.channels, native.degree, native.species
        if (type(c) is not int or c < 1 or type(degree) is not int or not 0 <= degree <= 3
                or type(species) is not int or species < 1
                or native.receiver_workspace not in ("auto", "compact")
                or native._batched_readout_weights is not None
                or len(native.circuits) != 2 or len(native.specs) != 1
                or native.spec is not native.specs[0]):
            return None
        first = _map_metadata(native.first_map, 0, 1)
        second = _map_metadata(native.second_map, 2, 0)
        if first is None or second is None:
            return None
        first_circuit, second_circuit = native.circuits
        first_width = c*(degree+1)**2
        if ((first_circuit.channels, second_circuit.channels) != (c, c)
                or first_circuit.input_size != first_width
                or first_circuit.output_size != first["input_size"]
                or first["input_size"] < c
                or second_circuit.input_size != second["output_size"]
                or second_circuit.output_size != c
                or any(shape[0] != c for shape in (*first["shapes"], *second["shapes"]))
                or native.spec["plan"]["odim"] != second["input_size"]
                or tuple(backend.exchange_widths) != (first["output_size"],)):
            return None
        path_width = native._path_width(native.spec)
        if type(path_width) is not int or not 0 < path_width <= second["input_size"]:
            return None
        workspace = native._degree_workspaces.get(id(native.spec))
        degree_metadata = None if workspace is None else _degree_metadata(workspace, native.second_map)
        if (workspace is not None and degree_metadata is None
                or workspace is None and path_width != second["input_size"]
                or workspace is not None and path_width != workspace.width):
            return None
        # A previously prepared compact variant must have the identical tensor
        # layout/degree grouping. Reading it is safe; constructing it is not.
        compact = native._receiver_specs
        if compact is not None:
            if (len(compact) != 1 or compact[0].get("receiver_compact") is not True
                    or compact[0]["plan"]["odim"] != second["input_size"]):
                return None
            compact_workspace = native._degree_workspaces.get(id(compact[0]))
            if workspace is None and compact_workspace is not None:
                return None
            if workspace is not None:
                # Compact specs contain tensors/new extension dictionaries;
                # compare plain group shapes, never tensor equality.
                layout = lambda parts: tuple((part[2], tuple(
                    (row[0], row[1], tuple(row[2].shape), row[3]) for row in part[1]))
                    for part in parts)
                if (compact_workspace is None or compact_workspace.receiver_compact is not True
                        or compact_workspace.width != path_width
                        or layout(compact_workspace.parts) != layout(workspace.parts)):
                    return None
        return dict(channels=c, edge_degree=degree,
                    first_message_width=first_width, first_state_width=first["input_size"],
                    field_width=first["output_size"], second_message_width=second["output_size"],
                    path_width=path_width, first_map=first, second_map=second,
                    degree_workspace=degree_metadata, release_scratch=release_scratch,
                    species_count=species)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None


def _map_temporary(mapping, owners, adjoint=False):
    gemm = (mapping["implementation"] == "cublas" or mapping["implementation"] == "auto"
            and (mapping["metadata_gemm"] or mapping["channels"] >= 192
                 or mapping["channels"] >= 64 and owners >= 4096))
    return (4*owners*mapping["adjoint_temporary_width" if adjoint else "forward_temporary_width"]
            if gemm else 0)


def _page_phases(metadata, nodes, owners, edges, stress):
    """Page-only dynamic payloads; topology and rank fields are separate."""
    c, h = metadata["channels"], (metadata["edge_degree"]+1)**2
    f, a, w, b, p = (metadata[key] for key in
                     ("first_message_width", "first_state_width", "field_width",
                      "second_message_width", "path_width"))
    compact, reduce = owners < nodes, edges >= 16384
    # FP64 vector/radius, FP32 unit/coordinate, int32 interval and two FP32
    # harmonic banks. Unit/radius/vector remain live through force collection.
    # Also permit a 72B contiguous FP64 cell copy; page positions are already
    # contiguous index_select outputs, so no second position copy is needed.
    geometry = (52+8*h)*edges+4+72
    positions, atomic = 24*nodes, 8*nodes
    base = positions+atomic+geometry
    first = 4*owners*f
    projection = (base+first+4*owners*(a+w)
                  + max(_map_temporary(metadata["first_map"], owners),
                        4*nodes*w if compact else 0))
    degree = metadata["degree_workspace"]
    forward_temp = (4*owners*degree["temporary_width"] if degree is not None else
                    _map_temporary(metadata["second_map"], owners))
    adjoint_temp = (4*owners*degree["temporary_width"] if degree is not None else
                    _map_temporary(metadata["second_map"], owners, True))
    x, paths, second = 4*nodes*w, 4*owners*p, 4*owners*b
    dy, dr = (0 if reduce else 4*h*edges), 4*edges
    readout_scalars = 4*owners*c*(1 if compact else 4)
    last_parts = dict(
        message=base+x+paths+second+4*owners*c+forward_temp,
        readout=base+x+paths+second+16*owners*c,
        adjoint=base+2*x+paths+second+readout_scalars+dy+dr+adjoint_temp,
        # This page callback enters no MPI. With release disabled, both path
        # aliases and second survive until the bilayer helper returns.
        return_boundary=(base+x+readout_scalars+dy+dr+(12*edges if reduce else 0)
                         +(0 if metadata["release_scratch"] else paths+second)))
    vjp_parts = dict(
        first_map=base+first+4*owners*(w+a)+_map_temporary(metadata["first_map"], owners, True),
        scalar_seed=base+first+4*owners*(a+c),
        # da and scalar_gradient are locals until after the return expression
        # has allocated dy/dr and (on large pages) its angular gradient.
        return_boundary=base+first+4*owners*(a+c)+(4*h+4+(12 if reduce else 0))*edges)
    partial = 72*((edges+511)//512) if stress else 0
    reduction = 8*((nodes+255)//256) if nodes >= 4096 else 0
    edge_gradient = 24*edges if stress or not reduce else 0
    angular_gradient = (12 if reduce else 24)*edges
    # The final FP32 stress tensor is allocated even when stress=False.
    finish = 12*nodes+8+36+partial+reduction
    last_parts["force_tail"] = (base+dy+dr+(0 if reduce else 4*edges)
                                +angular_gradient+edge_gradient+finish)
    vjp_parts["force_tail"] = (base+first+4*h*edges+dr
                               +angular_gradient+edge_gradient+finish)
    return dict(projection=projection, last=max(last_parts.values()),
                first_vjp=max(vjp_parts.values()),
                # Native E0 addition and the enclosing FP64 force index_add.
                assembly=68*nodes+(36 if stress else 0),
                projection_position_carry=positions, last_subphases=last_parts,
                first_vjp_subphases=vjp_parts,
                topology_scratch=48*edges+56*nodes,
                path_buffer_bytes=paths, first_message_bytes=first,
                last_retained_scalar_bytes=readout_scalars,
                second_forward_temporary_bytes=forward_temp,
                second_adjoint_temporary_bytes=adjoint_temp)


def _qualified_metadata(metadata):
    if not isinstance(metadata, dict) or metadata.get("schema") != _SCHEMA:
        return False
    try:
        for name in ("channels", "first_message_width", "first_state_width", "field_width",
                     "second_message_width", "path_width", "species_count"):
            _integer(metadata[name], name, 1)
        _integer(metadata["edge_degree"], "edge_degree")
        if (metadata["edge_degree"] > 3 or type(metadata["release_scratch"]) is not bool
                or metadata["first_message_width"] != metadata["channels"]*(metadata["edge_degree"]+1)**2):
            return False
        for key in ("first_map", "second_map"):
            mapping = metadata[key]
            for name in ("input_size", "output_size", "channels"):
                _integer(mapping[name], name, 1)
            for name in ("forward_temporary_width", "adjoint_temporary_width"):
                _integer(mapping[name], name)
            if (mapping["implementation"] not in ("auto", "cublas", "triton")
                    or type(mapping["metadata_gemm"]) is not bool):
                return False
        if ((metadata["first_map"]["input_size"], metadata["first_map"]["output_size"],
             metadata["second_map"]["output_size"])
                != (metadata["first_state_width"], metadata["field_width"], metadata["second_message_width"])
                or metadata["path_width"] > metadata["second_map"]["input_size"]):
            return False
        degree = metadata["degree_workspace"]
        if degree is not None:
            _integer(degree["temporary_width"], "degree_temporary_width")
            for width in degree["group_widths"]:
                _integer(width, "degree_group_width", 1)
            if max(degree["group_widths"], default=0) != metadata["path_width"]:
                return False
        elif metadata["path_width"] != metadata["second_map"]["input_size"]:
            return False
    except (KeyError, TypeError, ValueError):
        return False
    return True


def ordinary_page_cache_working(metadata, *, page_nodes, page_owners, page_edges,
                                rank_nodes, rank_owned, packet_rows=0, send_rows=0,
                                native_device_private_bytes=0, first_message_cache=False,
                                stress=True):
    """Bound concurrent working bytes beside the complete retained page set.

    ``packet_rows`` is the maximum packet cardinality, with repeated sends;
    ``send_rows`` bounds unique reverse targets. Unknown transport allocation
    must be bounded by the caller, not passed as a spurious zero. The private
    increment must include any future native Device Pair grow. Existing native
    index plans and library workspaces remain in the snapshot/headroom policy.

    ``first_message_cache=False`` excludes the FP32 bank: callers admitting it
    separately in retained-cache bytes must leave this False. True includes it
    once in every phase. Scalar checkpoints and projected fields are working
    storage in either case. Future native integration scratch reserves 64N.

    An unqualified metadata object or an empty/edge-free schedule returns
    ``None``. Invalid dimension arguments raise ValueError. No whole-rank
    exact fallback is covered: retire the cache before entering that route.
    """
    if not _qualified_metadata(metadata):
        return None
    counts = tuple(page_nodes), tuple(page_owners), tuple(page_edges)
    if len({len(values) for values in counts}) != 1:
        raise ValueError("Page node, owner and edge counts must have equal length")
    for name, value in dict(rank_nodes=rank_nodes, rank_owned=rank_owned,
                            packet_rows=packet_rows, send_rows=send_rows,
                            native_device_private_bytes=native_device_private_bytes).items():
        _integer(value, name)
    if type(first_message_cache) is not bool or type(stress) is not bool:
        raise ValueError("Cache and stress selectors must be booleans")
    if rank_owned > rank_nodes or send_rows > rank_nodes or send_rows and not packet_rows:
        raise ValueError("Invalid rank/transport row dimensions")
    for values in counts:
        for value in values:
            _integer(value, "Page count")
    if (sum(counts[1]) != rank_owned
            or any(not 0 < owners <= nodes <= rank_nodes for nodes, owners in zip(*counts[:2]))):
        raise ValueError("Pages must partition the owned prefix inside the rank domain")
    if not counts[0] or any(not edges for edges in counts[2]):
        return None
    pages = [_page_phases(metadata, *values, stress) for values in zip(*counts)]
    maxima = {name: max(page[name] for page in pages)
              for name in ("projection", "last", "first_vjp", "assembly",
                           "projection_position_carry", "topology_scratch")}
    c, w, f = (metadata[name] for name in ("channels", "field_width", "first_message_width"))
    scalar, field = 4*rank_owned*c, 4*rank_nodes*w
    first_bank = 4*rank_owned*f if first_message_cache else 0
    output = 32*rank_nodes+(72 if stress else 0)
    native_scratch = 64*rank_nodes
    common = output+native_scratch+native_device_private_bytes+first_bank
    reverse_partial = 8*((send_rows*w+_DOUBLE_QUANTUM-1)//_DOUBLE_QUANTUM)*_DOUBLE_QUANTUM
    reverse_packet = 8*((packet_rows*(w+1)+_DOUBLE_QUANTUM-1)//_DOUBLE_QUANTUM)*_DOUBLE_QUANTUM
    forward_packet = (8*((packet_rows*w+_DOUBLE_QUANTUM-1)//_DOUBLE_QUANTUM)*_DOUBLE_QUANTUM
                      +4*((packet_rows+_INDEX_QUANTUM-1)//_INDEX_QUANTUM)*_INDEX_QUANTUM)
    maximum_nodes = max(counts[0])
    phases = dict(
        projection=common+scalar+field+maxima["projection"],
        last=common+scalar+2*field+maxima["last"],
        first_vjp=common+scalar+field+maxima["first_vjp"],
        assembly=common+scalar+2*field+maxima["assembly"],
        # The previous projection's local positions survive activation of the
        # next page, and the final projection survives the native F callback.
        topology=common+scalar+field+maxima["topology_scratch"]+maxima["projection_position_carry"],
        forward=common+scalar+2*field+maxima["projection_position_carry"]+forward_packet,
        reverse=common+scalar+2*field+reverse_partial+reverse_packet,
        # Canonical CPU chunks need endpoint uploads; cached GPU guard pages
        # need gathers. Cover reassignment's old/new overlap in either route.
        # Canonical ghost--ghost bonds need not occur in any owner page, so
        # page edge counts cannot bound the canonical rank's guard chunk.
        guard=common+48*maximum_nodes+104*_GUARD_CHUNK+4,
        final_output=common+12*rank_nodes+field)
    return dict(schema=_SCHEMA, working_peak_bytes=max(phases.values()),
                phase_peak_bytes=phases, page_dynamic_peak_bytes=maxima,
                page_phase_details=tuple(pages), first_message_cache_bytes=first_bank,
                scalar_checkpoint_bytes=scalar, rank_field_bytes=field,
                rank_output_bytes=output, native_integration_scratch_bytes=native_scratch,
                native_device_private_bytes=native_device_private_bytes,
                forward_packet_bytes=forward_packet, reverse_partial_bytes=reverse_partial,
                reverse_packet_bytes=reverse_packet,
                excludes_retained_topology_and_coefficients=True,
                estimate_scope="dynamic_explicit_tensor_payload_plus_native_return_reserve")
