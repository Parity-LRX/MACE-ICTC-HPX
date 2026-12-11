"""Structural byte bounds for ordinary D2 caches, including Lh1/Le3 models.

Fixtures contain shapes only: inspecting a budget must not prepare a model,
make a compact workspace, inspect CUDA memory or run a tensor operation.
"""

import copy
import json
from types import SimpleNamespace

import pytest

from mace_ictc.hp.ordinary_page_cache_budget import (
    ordinary_page_cache_metadata,
    ordinary_page_cache_working,
)


class Shape:
    def __init__(self, *shape):
        self.shape = shape

    def __eq__(self, other):
        raise AssertionError("Metadata must never compare tensor values")


def parts(shapes):
    result = []
    input_offset = output_offset = weight_offset = 0
    for degree, (outer, inner) in enumerate(shapes):
        magnetic = 2*degree+1
        result.append((input_offset, output_offset, inner, outer, magnetic, weight_offset))
        input_offset += inner*magnetic
        output_offset += outer*magnetic
        weight_offset += inner*outer
    return tuple(result), input_offset, output_offset


def channel_map(shapes, *, input_order, output_order, implementation="cublas", bias=False):
    forward, inputs, outputs = parts(shapes)
    adjoint, _, _ = parts([(inner, outer) for outer, inner in shapes])

    def no_dispatch(*args, **kwargs):
        raise AssertionError("A metadata query must not dispatch a model operator")

    return SimpleNamespace(matrices=tuple(Shape(*shape) for shape in shapes),
                           input_size=inputs, output_size=outputs,
                           forward_parts=forward, adjoint_parts=adjoint,
                           input_order=input_order, output_order=output_order,
                           channels=shapes[0][0], implementation=implementation,
                           metadata_gemm=False, bias=Shape(2, shapes[0][0]) if bias else None,
                           uses_gemm=no_dispatch)


def backend(channels=64, *, hidden_degree=1, implementation="cublas", degree_workspace=False,
            path_multipliers=(2, 3, 4, 1)):
    first = channel_map([(channels, channels)]*(hidden_degree+1), input_order=0,
                        output_order=1, implementation=implementation, bias=True)
    second = channel_map([(channels, channels*count) for count in path_multipliers], input_order=2,
                         output_order=0, implementation=implementation)
    spec = {"plan": {"odim": second.input_size}}
    native = SimpleNamespace(channels=channels, degree=3, species=2,
                             receiver_workspace="auto", _batched_readout_weights=None,
                             first_map=first, second_map=second,
                             circuits=(SimpleNamespace(channels=channels, input_size=16*channels,
                                                       output_size=first.input_size),
                                       SimpleNamespace(channels=channels, input_size=second.output_size,
                                                       output_size=channels)),
                             spec=spec, specs=(spec,), _degree_workspaces={}, _receiver_specs=None)

    def no_prepare():
        raise AssertionError("A metadata query must not prepare compact receivers")

    def path_width(selected):
        workspace = native._degree_workspaces.get(id(selected))
        return selected["plan"]["odim"] if workspace is None else workspace.width

    native._compact_specs = no_prepare
    native._path_width = path_width
    if degree_workspace:
        groups = []
        for degrees in ((0, 2), (1, 3)):
            rows, width = [], 0
            for degree in degrees:
                weight = second.matrices[degree]
                rows.append((width, second.forward_parts[degree][1], weight, 2*degree+1))
                width += (2*degree+1)*weight.shape[1]
            groups.append(({"plan": {"odim": width}}, tuple(rows), width))
        native._degree_workspaces[id(spec)] = SimpleNamespace(
            receiver_compact=False, output_width=second.output_size,
            parts=groups, width=max(group[2] for group in groups))
    return SimpleNamespace(kind="ordinary", depth=2, native=native,
                           exchange_widths=[first.output_size])


def metadata(owner=None, **options):
    return ordinary_page_cache_metadata(backend() if owner is None else owner,
                                        defer_first_readout=True, **options)


def working(info=None, **changes):
    values = dict(page_nodes=(12000, 12000), page_owners=(8000, 8000),
                  page_edges=(700000, 700000), rank_nodes=22000, rank_owned=16000,
                  packet_rows=4096, send_rows=2048, stress=True)
    values.update(changes)
    return ordinary_page_cache_working(metadata() if info is None else info, **values)


@pytest.mark.parametrize("channels", [64, 128])
def test_lh1_le3_widths_are_independent_and_metadata_is_plain(channels):
    info = metadata(backend(channels))
    assert info is not None
    assert info["first_message_width"] == 16*channels
    assert info["first_state_width"] == info["field_width"] == 4*channels
    assert info["second_message_width"] == 16*channels
    assert info["path_width"] == 38*channels
    json.dumps(info)
    result = working(info)
    assert result["working_peak_bytes"] == max(result["phase_peak_bytes"].values())
    assert result["excludes_retained_topology_and_coefficients"]


def test_channel_map_counts_previous_and_new_gemm_blocks():
    info = metadata()
    # First-map l=1: copied 3C input, previous C output and new 3C output.
    assert info["first_map"]["forward_temporary_width"] == 7*64
    assert info["first_map"]["adjoint_temporary_width"] == 7*64
    # Second-map l=3: previous 5C and new 7C output (forward), or inputs (VJP).
    assert info["second_map"]["forward_temporary_width"] == 12*64
    assert info["second_map"]["adjoint_temporary_width"] == 12*64


def test_real_path_width_changes_the_last_readout_payload():
    small = working(metadata(backend()))
    large = working(metadata(backend(path_multipliers=(4, 6, 8, 2))))
    owner_rows = 8000
    expected_extra = 4*owner_rows*38*64
    for earlier, later in zip(small["page_phase_details"], large["page_phase_details"]):
        assert later["path_buffer_bytes"]-earlier["path_buffer_bytes"] == expected_extra
        assert later["last_subphases"]["readout"]-earlier["last_subphases"]["readout"] == expected_extra


def test_degree_workspace_uses_actual_group_width_and_gemm_lifetimes():
    native = backend(degree_workspace=True)
    info = metadata(native)
    assert info["path_width"] == 22*64
    assert info["degree_workspace"]["group_widths"] == (22*64, 16*64)
    # The implementation visits degrees 0,2,1,3; its last two buffers are 3C+7C.
    assert info["degree_workspace"]["temporary_width"] == 10*64
    reduced = working(info)["page_phase_details"][0]
    original = working()["page_phase_details"][0]
    assert reduced["path_buffer_bytes"] == 4*8000*22*64
    assert reduced["second_forward_temporary_bytes"] == 4*8000*10*64
    assert reduced["second_adjoint_temporary_bytes"] == 4*8000*10*64
    assert reduced["last_subphases"]["readout"] < original["last_subphases"]["readout"]


def test_prepared_compact_degree_layout_is_read_without_comparing_tensors():
    owner = backend(degree_workspace=True)
    original = owner.native._degree_workspaces[id(owner.native.spec)]
    compact_spec = {"plan": {"odim": owner.native.second_map.input_size}, "receiver_compact": True}
    compact = SimpleNamespace(receiver_compact=True, output_width=original.output_width,
                              width=original.width, parts=[(dict(spec, receiver_compact=True), rows, width)
                                                          for spec, rows, width in original.parts])
    owner.native._receiver_specs = (compact_spec,)
    owner.native._degree_workspaces[id(compact_spec)] = compact
    assert metadata(owner) is not None
    compact.width += 1
    assert metadata(owner) is None


def test_triton_dispatch_avoids_map_temporaries_but_not_degree_gemm_temporaries():
    direct = working(metadata(backend(implementation="triton")))["page_phase_details"][0]
    degree = working(metadata(backend(implementation="triton", degree_workspace=True)))["page_phase_details"][0]
    assert direct["second_forward_temporary_bytes"] == direct["second_adjoint_temporary_bytes"] == 0
    assert degree["second_forward_temporary_bytes"] > 0
    assert degree["second_adjoint_temporary_bytes"] > 0


def test_auto_map_dispatch_uses_the_real_owner_count():
    owner = backend(implementation="auto")
    small = working(metadata(owner), page_nodes=(5000,), page_owners=(4000,), page_edges=(50000,),
                    rank_nodes=5000, rank_owned=4000)["page_phase_details"][0]
    large = working(metadata(owner), page_nodes=(5000,), page_owners=(4096,), page_edges=(50000,),
                    rank_nodes=5000, rank_owned=4096)["page_phase_details"][0]
    assert small["second_forward_temporary_bytes"] == 0
    assert large["second_forward_temporary_bytes"] == 4*4096*12*64
    owner.native.second_map.metadata_gemm = True
    forced = working(metadata(owner), page_nodes=(5000,), page_owners=(4000,), page_edges=(50000,),
                     rank_nodes=5000, rank_owned=4000)["page_phase_details"][0]
    assert forced["second_forward_temporary_bytes"] == 4*4000*12*64


def test_release_setting_changes_only_the_live_boundary_scratch():
    released = working(metadata(release_scratch=True))
    retained = working(metadata(release_scratch=False))
    before = released["page_phase_details"][0]
    after = retained["page_phase_details"][0]
    assert after["last_subphases"]["return_boundary"]-before["last_subphases"]["return_boundary"] == (
        4*8000*(38*64+16*64))
    assert after["last_subphases"]["adjoint"] == before["last_subphases"]["adjoint"]


def test_closed_page_retains_all_four_readout_scalar_fields():
    closed = working(page_nodes=(8000,), page_owners=(8000,), page_edges=(400000,),
                     rank_nodes=8000, rank_owned=8000)["page_phase_details"][0]
    compact = working(page_nodes=(8001,), page_owners=(8000,), page_edges=(400000,),
                      rank_nodes=8001, rank_owned=8000)["page_phase_details"][0]
    assert closed["last_retained_scalar_bytes"] == 16*8000*64
    assert compact["last_retained_scalar_bytes"] == 4*8000*64


@pytest.mark.parametrize("edges", [16383, 16384])
def test_small_and_large_edge_force_tails_include_fp64_stress_payload(edges):
    without = working(page_edges=(edges, edges), stress=False)
    with_stress = working(page_edges=(edges, edges), stress=True)
    earlier = without["page_phase_details"][0]
    later = with_stress["page_phase_details"][0]
    partial = 72*((edges+511)//512)
    # Large non-stress pages alias vector as edge_grad; small pages do not.
    extra = partial+(24*edges if edges >= 16384 else 0)
    assert later["last_subphases"]["force_tail"]-earlier["last_subphases"]["force_tail"] == extra
    assert later["first_vjp_subphases"]["force_tail"]-earlier["first_vjp_subphases"]["force_tail"] == extra


def test_first_message_bank_is_optional_and_never_counted_twice():
    without = working(first_message_cache=False)
    with_bank = working(first_message_cache=True)
    expected = 4*16000*16*64
    assert without["first_message_cache_bytes"] == 0
    assert with_bank["first_message_cache_bytes"] == expected
    for phase, value in without["phase_peak_bytes"].items():
        assert with_bank["phase_peak_bytes"][phase]-value == expected
    assert with_bank["working_peak_bytes"]-without["working_peak_bytes"] == expected


def test_native_private_increment_coexists_with_every_phase():
    without = working()
    additional = (3 << 30)+17
    with_private = working(native_device_private_bytes=additional)
    assert with_private["working_peak_bytes"]-without["working_peak_bytes"] == additional
    for name, value in without["phase_peak_bytes"].items():
        assert with_private["phase_peak_bytes"][name]-value == additional


def test_ordered_transport_rounding_and_last_projection_positions_are_included():
    result = working(packet_rows=1, send_rows=1)
    assert result["reverse_packet_bytes"] == result["reverse_partial_bytes"] == 8*65536
    assert result["forward_packet_bytes"] == 8*65536+4*4096
    assert result["page_dynamic_peak_bytes"]["projection_position_carry"] == 24*12000
    assert result["native_integration_scratch_bytes"] == 64*22000
    assert result["rank_output_bytes"] == 32*22000+72


def test_guard_chunk_does_not_assume_ghost_bonds_are_covered_by_owner_pages():
    result = working(page_nodes=(2,), page_owners=(1,), page_edges=(1,),
                     rank_nodes=1000000, rank_owned=1, packet_rows=0, send_rows=0)
    already_counted = result["rank_output_bytes"]+result["native_integration_scratch_bytes"]
    assert result["phase_peak_bytes"]["guard"]-already_counted >= 104*262144


def test_large_dimensions_do_not_overflow_int32_or_count_topology_as_working():
    result = working(page_nodes=(2000000, 2000000), page_owners=(1000000, 1000000),
                     page_edges=(100000000, 100000000), rank_nodes=3000000, rank_owned=2000000,
                     native_device_private_bytes=5 << 30)
    assert result["working_peak_bytes"] > 1 << 32
    assert all(type(value) is int and value >= 0 for value in result["phase_peak_bytes"].values())
    assert "retained_bytes" not in result


@pytest.mark.parametrize("change", ["depth", "kind", "full", "batched", "edge_degree",
                                   "map_order", "map_shape", "map_parts", "unknown_map",
                                   "circuit", "path_width", "exchange", "degree_rows"])
def test_unknown_model_or_workspace_structures_decline_retention(change):
    owner = backend(degree_workspace=change == "degree_rows")
    native = owner.native
    if change == "depth":
        owner.depth = 3
    elif change == "kind":
        owner.kind = "omat"
    elif change == "full":
        native.receiver_workspace = "full"
    elif change == "batched":
        native._batched_readout_weights = object()
    elif change == "edge_degree":
        native.degree = 4
    elif change == "map_order":
        native.first_map.output_order = 2
    elif change == "map_shape":
        native.first_map.matrices[0].shape = (64, 65)
    elif change == "map_parts":
        native.second_map.forward_parts = ()
    elif change == "unknown_map":
        native.first_map.implementation = "new_library"
    elif change == "circuit":
        native.circuits[0].input_size += 1
    elif change == "path_width":
        native._path_width = lambda spec: spec["plan"]["odim"]+1
    elif change == "exchange":
        owner.exchange_widths = [1]
    else:
        native._degree_workspaces[id(native.spec)].parts[0] = ({"plan": {"odim": 1}}, (), 1)
    assert metadata(owner) is None


def test_non_deferred_and_malformed_metadata_are_not_qualified():
    assert ordinary_page_cache_metadata(backend(), defer_first_readout=False) is None
    assert metadata(release_scratch="1") is None
    dimensions = dict(page_nodes=(2,), page_owners=(1,), page_edges=(1,), rank_nodes=2, rank_owned=1)
    assert ordinary_page_cache_working(None, **dimensions) is None
    info = metadata()
    del info["first_message_width"]
    assert ordinary_page_cache_working(info, **dimensions) is None


@pytest.mark.parametrize("changes", [dict(page_edges=(1,)), dict(rank_owned=1),
                                    dict(rank_nodes=1), dict(send_rows=30000),
                                    dict(packet_rows=0, send_rows=1), dict(page_nodes=(-1, 12000)),
                                    dict(native_device_private_bytes=-1), dict(stress=1),
                                    dict(first_message_cache="1")])
def test_invalid_page_or_transport_dimensions_raise(changes):
    with pytest.raises(ValueError):
        working(**changes)


def test_empty_or_edge_free_schedules_keep_the_exact_fallback_route():
    assert working(page_nodes=(), page_owners=(), page_edges=(), rank_owned=0) is None
    assert working(page_edges=(0, 700000)) is None


def test_metadata_is_an_independent_snapshot_of_runtime_schedule():
    owner = backend()
    original = metadata(owner, release_scratch=True)
    snapshot = copy.deepcopy(original)
    owner.native.first_map.implementation = "triton"
    owner.native._degree_workspaces.clear()
    assert original == snapshot
    assert metadata(owner)["first_map"]["implementation"] == "triton"
