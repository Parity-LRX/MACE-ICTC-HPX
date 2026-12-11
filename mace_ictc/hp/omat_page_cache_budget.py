# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Explicit tensor-payload bounds for OMat D2 bounded TablePlan owner pages.

This module performs metadata reads and Python integer arithmetic only. It
does not prepare circuits/tables, call model code, allocate tensors or query
CUDA. Retained topology, radial/SC coefficients, existing native allocations
and allocator/library headroom are separate charges owned by the caller.
Unsupported or not-yet-prepared schedules return None; there is no guessed
channels-times-harmonics fallback.
"""

_SCHEMA = "omat_d2_bounded_table_page_cache_v1"
_DOUBLE_QUANTUM = 65536
_INDEX_QUANTUM = 4096


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _shape(value, *, dtype="torch.float32", dimensions=None):
    shape = tuple(value.shape)
    if (any(type(size) is not int or size < 0 for size in shape)
            or dimensions is not None and len(shape) != dimensions
            or str(value.dtype) != dtype or value.requires_grad):
        raise ValueError("Unsupported frozen tensor metadata")
    return shape


def _kind(value, name, module):
    return type(value).__name__ == name and type(value).__module__ == module


_CORE = "mace_ictc.models.pure_cartesian_ictd_fix"


def _species_linear(value, channels, degree, species):
    if not _kind(value, "ElementConditionedLinearSO3", _CORE):
        raise ValueError("Unknown species linear operator")
    if value.channels != channels or value.lmax != degree:
        raise ValueError("Incompatible species linear dimensions")
    if tuple(value.weights) != tuple(str(ell) for ell in range(degree+1)):
        raise ValueError("Incomplete species linear degrees")
    bank = 0
    for ell in range(degree+1):
        if _shape(value.weights[str(ell)], dimensions=3) != (species, channels, channels):
            raise ValueError("Incompatible species linear bank")
        bank += channels*channels
        if value.bias is not None:
            if _shape(value.bias[str(ell)], dimensions=2) != (species, channels):
                raise ValueError("Incompatible species linear bias")
            bank += channels
    return bank


def _stage_metadata(stage, core, index, message_width, state_width, model_species):
    layer, product = core.interactions[index], core.products[index]
    c, degree = layer.channels, layer.target_lmax
    if (stage.layer is not layer or stage.product is not product
            or not _kind(layer, "ICTDResidualInteractionBlock", _CORE)
            or not _kind(product, "ICTDBridgeUProductBasisBlockSO3", _CORE)
            or product.channels != c or product.lmax != degree
            or not 0 <= degree <= 3 or not 0 <= product.target_lmax <= 3
            or message_width != c*(degree+1)**2
            or state_width != c*(product.target_lmax+1)**2
            or stage.consume_energy_gradients is not True):
        raise ValueError("Unknown OMat node stage")
    for name in ("message_norm", "sc_norm"):
        if not _kind(getattr(layer, name), "Identity", "torch.nn.modules.linear"):
            raise ValueError("Unbounded node normalization layout")
    for name in ("message_output_scale", "sc_output_scale"):
        value = getattr(layer, name)
        if not (_kind(value, "Identity", "torch.nn.modules.linear")
                or _kind(value, "PerLScaleSO3", _CORE)):
            raise ValueError("Unknown node scale operator")
    banks, skip = 0, 0
    if layer.use_self_connection is not True:
        banks += _species_linear(layer.message_selector, c, degree, model_species)
    if layer.self_connection is not None:
        if layer.sc_lmax not in (0, layer.input_lmax):
            raise ValueError("Unknown residual projection")
        skip = c*(layer.sc_lmax+1)**2
        banks += _species_linear(layer.self_connection, c, layer.sc_lmax, model_species)

    owner = product.symmetric_contractions
    if (not _kind(owner, "ICTDBridgeUSymmetricContractionSO3", _CORE)
            or owner.channels != c or owner.lmax != degree
            or owner.target_lmax != product.target_lmax
            or any(getattr(owner, name, False) is not True for name in
                   ("_factorized_contraction", "_factorized_circuit", "_species_circuit",
                    "_require_factorized_plan"))
            or any(getattr(owner, name, False) is not False for name in
                   ("_partitioned_circuit", "_staged_circuit"))
            or getattr(owner, "_deployment_contraction", None) is not None):
        raise ValueError("Node contraction is not the flat species circuit")
    cached, projected = owner._factorized_u_cache, owner._frozen_projected_bank
    circuit = cached[1]
    if (not isinstance(circuit, dict) or projected[0] is not circuit
            or circuit["input_size"] != (degree+1)**2
            or tuple(circuit["sizes"]) != tuple(2*ell+1 for ell in range(product.target_lmax+1))
            or _shape(circuit["q"], dimensions=2) != ((degree+1)**2,)*2):
        raise ValueError("Flat circuit constants have not been prepared")
    paths, components = circuit["final"]["sizes"][2:]
    if (_shape(projected[3], dimensions=3) != (model_species, c, paths)
            or components*c != state_width or not projected[1]
            or any(weight.requires_grad for weight in projected[1])):
        raise ValueError("Frozen projected SC bank has not been prepared")
    linear = product.linear
    if (type(linear).__name__ != "Linear" or not type(linear).__module__.startswith("e3nn.o3.")
            or len(linear.instructions) != product.target_lmax+1
            or linear.bias is not None and any(_shape(linear.bias))):
        raise ValueError("Unknown product linear map")
    _shape(linear.weight)
    for ell, instruction in enumerate(linear.instructions):
        if (instruction.i_in != ell or instruction.i_out != ell
                or tuple(instruction.path_shape) != (c, c)):
            raise ValueError("Unknown product linear instruction")
    readout = core.layer_energy_readouts[0] if index == 0 else core.last_layer_energy_readout
    if stage.readout is not readout:
        raise ValueError("Unexpected node readout")
    hidden = 0
    if index == 0:
        if (not _kind(readout, "EquivariantScalarReadoutSO3", "mace_ictc.models.pure_cartesian_ictd_layers")
                or _shape(readout.readout.weight, dimensions=2) != (1, c)
                or readout.readout.bias is not None):
            raise ValueError("Unknown first FP64 readout")
    else:
        if not _kind(readout, "MACEStyleScalarReadoutSO3", _CORE):
            raise ValueError("Unknown final FP64 readout")
        hidden = _integer(readout.hidden_channels, "readout hidden width", 1)
        if (_shape(readout.linear_1.weight, dimensions=2) != (hidden, c)
                or _shape(readout.linear_2.weight, dimensions=2) != (1, hidden)
                or readout.linear_1.bias is not None or readout.linear_2.bias is not None
                or not _kind(readout.activation, "_Normalize2MomSiLU", _CORE)):
            raise ValueError("Unknown final FP64 readout layout")
    return dict(channels=c, message_width=message_width, state_width=state_width,
                skip_width=skip, hidden_width=hidden, species_bank_elements=banks)


def omat_page_cache_metadata(backend, *, plan=None):
    """Inspect an already prepared, frozen table plan; return None on rejection.

    First activation may not have prepared both flat SC banks yet; a projection
    sweep only visits the first bank. Probe again after a complete table
    evaluation, without enabling a partially initialized first-message bank.
    Model/options and execution settings must
    remain fixed for this metadata's lifetime. Only ordinary device owner
    pages are covered; standalone/boundary two-hop prefixes are rejected.
    """
    if getattr(backend, "kind", None) != "omat" or getattr(backend, "depth", None) != 2:
        return None
    try:
        inference = backend.plan if plan is None else plan
        model, table = backend.model, inference.table_plan
        core, options = model.core, inference.options
        if (inference.model is not model or table.core is not core
                or inference.selection["selected"] != "table" or options["bounded_workspace"] is not True
                or table.layer_atoms is not None or len(core.interactions) != 2 or len(core.products) != 2
                or model.training or any(parameter.requires_grad for parameter in model.parameters())
                or not _kind(table, "TablePlan", "mace_ictc.interfaces.omat_table")):
            return None
        node_page = _integer(options["node_page"], "node_page", 1)
        page_edges = _integer(options["page_edges"], "page_edges", 1)
        if (table.moment_page != node_page or options["moment_edge_schedule"] not in ("indexed", "scan")
                or table.indexed_moment_edges is not (options["moment_edge_schedule"] == "indexed")):
            return None
        c = _integer(core.channels, "channels", 1)
        h = (_integer(core.ictd_fix_edge_lmax, "edge degree")+1)**2
        if h > 16 or any(layer.channels != c for layer in core.interactions):
            return None
        species = len(table.graph._species)
        model_species = _shape(model.atomic_numbers, dtype="torch.int64", dimensions=1)[0]
        if not 0 < species <= model_species:
            return None
        bank = table.bank
        if (bank.degree not in (3, 5, 7) or _shape(bank.first)[-1] != 64
                or _shape(bank.density)[-1] != 2
                or _shape(bank.pair_ids, dtype="torch.int32", dimensions=2) != (species, species)):
            return None
        first = []
        if len(table.first_specs) != len(table.weights):
            return None
        for ell, ((_, degree, projector), weight) in enumerate(zip(table.first_specs, table.weights)):
            magnetic = 2*ell+1
            if (degree != ell or _shape(projector, dimensions=2) != (magnetic, magnetic)
                    or _shape(weight, dimensions=2) != (c, species*64)):
                return None
            first.append((magnetic, weight.shape[0], weight.shape[1]))
        if sum(m for m, _, _ in first) != h:
            return None
        first_width = sum(m*outer for m, outer, _ in first)
        degree_parts = []
        for ell, (extension, unit, values, weight, magnetic) in enumerate(table.parts):
            outer, inner = _shape(weight, dimensions=2)
            settings = extension._ictc_polynomial_options
            if (magnetic != 2*ell+1 or outer != c or not inner or inner % c
                    or _shape(values)[-1] != inner or settings["degree"] != bank.degree
                    or settings["accumulate_angular"] is not True
                    or any(settings[name] is not False for name in
                           ("native_launch", "directed", "receiver_compact", "interleave_bonds", "pack_channel_tail"))):
                return None
            _shape(unit)
            degree_parts.append((magnetic, outer, inner))
        if not degree_parts:
            return None
        second_width = sum(m*outer for m, outer, _ in degree_parts)
        path_width = max(m*inner for m, _, inner in degree_parts)
        layer = core.interactions[1].linear_up
        state_width = field_width = 0
        linear_parts = []
        for ell, adapter in enumerate(layer.adapters.values()):
            outer, inner = _shape(adapter.weight, dimensions=2)
            if adapter.bias is not None or (outer, inner) != (c, c) or layer.channels != c:
                return None
            magnetic = 2*ell+1
            state_width += magnetic*inner
            field_width += magnetic*outer
            linear_parts.append((magnetic, inner, outer))
        if (not linear_parts or tuple(backend.exchange_widths) != (field_width,)
                or len(table.stages) != 2 or inference.specs[1]["page_edges"] != page_edges):
            return None
        stages = (_stage_metadata(table.stages[0], core, 0, first_width, state_width, model_species),
                  _stage_metadata(table.stages[1], core, 1, second_width, c, model_species))
        potential = model.pair_repulsion
        if (not _kind(potential, "ZBLBasis", "mace.modules.radial")
                or _shape(potential.c, dimensions=1) != (4,)
                or len(_shape(potential.covalent_radii)) != 1):
            return None
        _shape(potential.a_exp)
        _shape(potential.a_prefactor)
        return dict(schema=_SCHEMA, channels=c, harmonics_width=h, species_count=species,
                    model_species_count=model_species, node_page=node_page, page_edges=page_edges,
                    density_width=2, first_message_width=first_width, first_state_width=state_width,
                    field_width=field_width, second_message_width=second_width, path_width=path_width,
                    first_degrees=tuple(first), second_degrees=tuple(degree_parts),
                    linear_parts=tuple(linear_parts), node_stages=stages,
                    indexed_moment_edges=table.indexed_moment_edges, prepared_flat_sc=True,
                    table_degree_workspace_uses_page_edges=False)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None


def _qualified(metadata):
    if not isinstance(metadata, dict) or metadata.get("schema") != _SCHEMA:
        return False
    try:
        for name in ("channels", "harmonics_width", "species_count", "model_species_count",
                     "node_page", "page_edges", "density_width", "first_message_width",
                     "first_state_width", "field_width", "second_message_width", "path_width"):
            _integer(metadata[name], name, 1)
        first, second = metadata["first_degrees"], metadata["second_degrees"]
        if (metadata["prepared_flat_sc"] is not True or metadata["density_width"] != 2
                or metadata["table_degree_workspace_uses_page_edges"] is not False
                or type(metadata["indexed_moment_edges"]) is not bool
                or metadata["harmonics_width"] > 16 or len(metadata["node_stages"]) != 2
                or metadata["species_count"] > metadata["model_species_count"]):
            return False
        for groups in (first, second, metadata["linear_parts"]):
            if not groups:
                return False
            for ell, group in enumerate(groups):
                if len(group) != 3 or group[0] != 2*ell+1:
                    return False
                for size in group:
                    _integer(size, "degree dimension", 1)
        if (sum(m for m, _, _ in first) != metadata["harmonics_width"]
                or any(c != metadata["channels"] or radial != 64*metadata["species_count"]
                       for _, c, radial in first)
                or any(c != metadata["channels"] or inner % c for _, c, inner in second)
                or any((inner, outer) != (metadata["channels"],)*2
                       for _, inner, outer in metadata["linear_parts"])
                or sum(m*c for m, c, _ in first) != metadata["first_message_width"]
                or sum(m*c for m, c, _ in second) != metadata["second_message_width"]
                or max(m*p for m, _, p in second) != metadata["path_width"]
                or sum(m*i for m, i, _ in metadata["linear_parts"]) != metadata["first_state_width"]
                or sum(m*o for m, _, o in metadata["linear_parts"]) != metadata["field_width"]):
            return False
        for stage in metadata["node_stages"]:
            for name in ("channels", "message_width", "state_width"):
                _integer(stage[name], name, 1)
            for name in ("skip_width", "hidden_width", "species_bank_elements"):
                _integer(stage[name], name)
        a, b = metadata["node_stages"]
        if ((a["message_width"], a["state_width"], b["message_width"], b["state_width"])
                != (metadata["first_message_width"], metadata["first_state_width"],
                    metadata["second_message_width"], metadata["channels"])):
            return False
    except (KeyError, IndexError, TypeError, ValueError):
        return False
    return True


def _node_replay(stage, batch, species):
    """Bound one replay chunk, not one whole page of a PyTorch node tape.

    PackedSpeciesRows pads at most 2B rows. Its zero/index-copy/BMM temporaries
    and input/output adjoints need at most eight message blocks. The retained
    tape allowance covers input division, selector output, density-scaled
    message, circuit input/adjoint and residual/output copies. Product linear
    maps have exactly one CxC instruction per degree. Flat SC has no pair/path
    tensor: its intermediate polynomial values live in kernel registers.
    """
    c, m, a, s, hidden = (stage[name] for name in
                        ("channels", "message_width", "state_width", "skip_width", "hidden_width"))
    tape = 4*batch*(5*m+2*s+2*a+2)
    bank = 4*min(species, batch)*stage["species_bank_elements"]
    packing = 4*batch*(8*m+4*s)+bank
    product = 4*batch*(3*m+8*a+4*s)
    # Readout scalar casts/adjoints, two FP64 linears, SiLU input/output and
    # their adjoints. Also include the small first-use FP64 weight copies.
    readout = 8*batch*(3*c+8*hidden+12)+8*(c*max(1, hidden)+hidden)
    carry = 4*batch*a+8*batch
    return dict(tape_bytes=tape, species_packing_bytes=packing, product_bytes=product,
                fp64_readout_bytes=readout, previous_chunk_output_bytes=carry,
                peak_bytes=tape+max(packing, product, readout)+carry)


def _page_phases(meta, nodes, owners, edges, stress):
    h, z, d = (meta[key] for key in ("harmonics_width", "species_count", "density_width"))
    f, a, w, b, p = (meta[key] for key in
                     ("first_message_width", "first_state_width", "field_width", "second_message_width", "path_width"))
    batch = min(nodes, meta["node_page"])
    replay = tuple(_node_replay(stage, min(owners, meta["node_page"]), meta["model_species_count"])
                   for stage in meta["node_stages"])
    positions = 24*nodes
    # FP64 cached cell shifts + geometry (48E); FP32 vectors, radius,
    # clamped radius and direction (32E); generated harmonics (4HE).
    geometry = (80+4*h)*edges+72
    # TablePlan locals u/interval/pair/index/coordinate plus density. The
    # FeatureVJP traceback keeps these locals through its geometry reverse.
    table_locals = 4*edges*(5+d)
    node_density = 4*nodes*d
    base = positions+geometry+node_density
    table_base = base+table_locals
    first, state, field, message, paths = 4*owners*f, 4*owners*a, 4*nodes*w, 4*owners*b, 4*nodes*p
    energy0, density_seed = 8*owners, 4*owners
    degree_output = max(m*c for m, c, _ in meta["first_degrees"])
    first_radial = max(m*radial for m, _, radial in meta["first_degrees"])
    # A split magnetic reshape may copy. Retain the whole moments block,
    # that copy, GEMM/angular outputs, the output list and its final cat.
    moment_forward = 4*batch*(h*z*64+first_radial+2*degree_output+2*f)
    moment_reverse = 4*batch*(h*z*64+first_radial+2*degree_output)
    linear_block = max(m*max(i, o) for m, i, o in meta["linear_parts"])
    first_linear_forward = 4*owners*(2*w+2*linear_block)
    first_linear_reverse = 4*owners*(2*a+w+2*linear_block)
    second_sizes = tuple(m*c for m, c, _ in meta["second_degrees"])
    # _components' previous loop value survives the next yield/reshape.
    component_pair = max((left+right for left, right in zip((0, *second_sizes), second_sizes)), default=0)
    angular_radial_grad = 4*edges*(h+1)
    projection = dict(
        geometry_build=positions+max(144, 80+4*h)*edges+72,
        # _both_endpoints casts the E-by-D density to FP64 and retains its
        # FP64 node reduction until the FP32 node result has been allocated.
        density_forward=table_base+8*d*edges+8*d*nodes,
        first_message=table_base+first+moment_forward,
        # At most 2E incidences enter one node page. bonds/receiver/modulo
        # gathers plus masks need at most 26B per incidence; final selected
        # IDs are retained topology and are charged separately by the caller.
        moment_edge_schedule=table_base+first+(52*edges if meta["indexed_moment_edges"] else 0),
        first_node=table_base+first+state+energy0+replay[0]["peak_bytes"],
        boundary=table_base+first+state+energy0+first_linear_forward+field)
    # Repulsion is evaluated after TablePlan returns. Count its surviving
    # exp/power/product tape regardless of autograd branch execution order.
    zbl_tape = (20*4+1)*edges
    zbl_workspace = (2*8+32*4+2*8)*edges
    backward_base = base+8*edges+zbl_tape
    last = dict(
        geometry_build=projection["geometry_build"],
        density_forward=projection["density_forward"],
        forward_boundary=projection["boundary"]+field,
        degree_forward=table_base+first+state+energy0+field+paths+message+4*owners*max(second_sizes),
        last_node=table_base+first+2*state+2*energy0+field+2*message+density_seed+replay[1]["peak_bytes"],
        repulsion=backward_base+first+field+message+state+density_seed+zbl_workspace+32*nodes,
        degree_reverse=backward_base+first+2*field+message+state+density_seed+paths
                       +angular_radial_grad+4*owners*component_pair,
        first_node_reverse=backward_base+2*first+2*state+energy0+2*density_seed
                           +first_linear_reverse+replay[0]["peak_bytes"],
        # First/second geometry cotangents can coexist with the engine's
        # out-of-place accumulation. Do not assume it reuses either input.
        first_moment_reverse=backward_base+2*first+3*angular_radial_grad+moment_reverse,
        density_reverse=backward_base+first+3*angular_radial_grad+28*d*edges+8*d*nodes)
    # The exception frame preserves the first primal/state/energy and owner
    # projection while their VJP runs. No second-message or ZBL tape exists.
    vjp_base = table_base+first+state+energy0+4*owners*w
    vjp = dict(
        geometry_build=projection["geometry_build"],
        density_forward=projection["density_forward"],
        first_message=projection["first_message"],
        first_node=projection["first_node"],
        first_projection=vjp_base+first_linear_forward,
        first_node_reverse=vjp_base+first+state+density_seed+first_linear_reverse+replay[0]["peak_bytes"],
        first_moment_reverse=vjp_base+first+angular_radial_grad+moment_reverse,
        density_reverse=vjp_base+angular_radial_grad+28*d*edges+8*d*nodes)
    # Norm/division backward can materialize a vector cotangent, a second
    # vector contribution and scalar reductions before accumulating vectors.
    geometry_reverse = 4*edges*(h+16)
    force_scatter = 48*edges+36*nodes
    virial = (64*((edges+255)//256)+256) if stress else 0
    tail = geometry+positions+geometry_reverse+force_scatter+virial+40*nodes
    last["force_tail"] = tail+zbl_tape+first
    vjp["force_tail"] = tail+vjp_base
    return dict(projection=max(projection.values()), last=max(last.values()), first_vjp=max(vjp.values()),
                assembly=68*nodes+24*edges+(72 if stress else 0),
                topology_scratch=48*edges+(56+8*meta["model_species_count"])*nodes,
                projection_position_carry=positions, projection_subphases=projection,
                last_subphases=last, first_vjp_subphases=vjp, node_replay_details=replay,
                geometry_bytes=geometry, table_local_bytes=table_locals,
                moment_forward_scratch_bytes=moment_forward, moment_reverse_scratch_bytes=moment_reverse,
                degree_path_bytes=paths, degree_component_temporary_bytes=4*owners*component_pair,
                first_message_bytes=first, first_state_bytes=state, packed_field_bytes=field,
                second_message_bytes=message, zbl_retained_tape_bytes=zbl_tape,
                zbl_branch_workspace_bytes=zbl_workspace)


def omat_page_cache_working(metadata, *, page_nodes, page_owners, page_edges,
                           rank_nodes, rank_owned, packet_rows=0, send_rows=0,
                           native_device_private_bytes=0, first_message_cache=False, stress=True):
    """Return per-phase working payloads, excluding retained topology/coeffs.

    Native packet/send/private values must come from the negotiated native
    budget; unknown transport metadata must disable cache admission upstream.
    The optional first bank is counted exactly once when True. Leave it False
    if the caller admits that bank separately beside retained page topology.
    Short-bond live evaluation and whole-rank fallbacks are not covered: retire
    retained caches before entering them. Native integration reserves 64N;
    existing native arrays must not be charged again in the private increment.
    """
    if not _qualified(metadata):
        return None
    counts = tuple(page_nodes), tuple(page_owners), tuple(page_edges)
    if len({len(values) for values in counts}) != 1:
        raise ValueError("Page node, owner and edge counts must have equal length")
    for name, value in dict(rank_nodes=rank_nodes, rank_owned=rank_owned, packet_rows=packet_rows,
                            send_rows=send_rows, native_device_private_bytes=native_device_private_bytes).items():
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
    pages = tuple(_page_phases(metadata, *values, stress) for values in zip(*counts))
    maxima = {name: max(page[name] for page in pages) for name in
              ("projection", "last", "first_vjp", "assembly", "topology_scratch", "projection_position_carry")}
    width = metadata["field_width"]
    field = 4*rank_nodes*width
    first_bank = 4*rank_owned*metadata["first_message_width"] if first_message_cache else 0
    output, native_scratch = 32*rank_nodes+(72 if stress else 0), 64*rank_nodes
    common = output+native_scratch+native_device_private_bytes+first_bank
    reverse_partial = 8*((send_rows*width+_DOUBLE_QUANTUM-1)//_DOUBLE_QUANTUM)*_DOUBLE_QUANTUM
    reverse_packet = 8*((packet_rows*(width+1)+_DOUBLE_QUANTUM-1)//_DOUBLE_QUANTUM)*_DOUBLE_QUANTUM
    forward_packet = (8*((packet_rows*width+_DOUBLE_QUANTUM-1)//_DOUBLE_QUANTUM)*_DOUBLE_QUANTUM
                      +4*((packet_rows+_INDEX_QUANTUM-1)//_INDEX_QUANTUM)*_INDEX_QUANTUM)
    phases = dict(
        projection=common+field+maxima["projection"],
        last=common+2*field+maxima["last"],
        first_vjp=common+field+maxima["first_vjp"],
        assembly=common+2*field+maxima["assembly"],
        topology=common+2*field+maxima["topology_scratch"]+maxima["projection_position_carry"],
        forward=common+2*field+maxima["projection_position_carry"]+forward_packet,
        reverse=common+2*field+reverse_partial+reverse_packet,
        final_output=common+12*rank_nodes+field)
    return dict(schema=_SCHEMA, working_peak_bytes=max(phases.values()), phase_peak_bytes=phases,
                page_dynamic_peak_bytes=maxima, page_phase_details=pages,
                first_message_cache_bytes=first_bank, rank_field_bytes=field, rank_output_bytes=output,
                native_integration_scratch_bytes=native_scratch, native_device_private_bytes=native_device_private_bytes,
                forward_packet_bytes=forward_packet, reverse_partial_bytes=reverse_partial, reverse_packet_bytes=reverse_packet,
                excludes_retained_topology_and_coefficients=True,
                estimate_scope="bounded_table_flat_sc_explicit_tensor_payload_plus_native_return_reserve")
