"""Metadata-only OMat cache admission follows bounded-table tensor lifetimes."""
import copy
from types import SimpleNamespace as NS

import pytest

from mace_ictc.hp.omat_page_cache_budget import omat_page_cache_metadata, omat_page_cache_working


class _Tensor:
    def __init__(self, *shape, dtype="torch.float32", requires_grad=False):
        self.shape, self.dtype, self.requires_grad = shape, dtype, requires_grad

    def to(self, *args, **kwargs):
        raise AssertionError("Admission must not prepare tensor payloads")

    cpu = clone = to


_CORE = "mace_ictc.models.pure_cartesian_ictd_fix"


def _object(name, module=_CORE, **attributes):
    value = type(name, (), {"__module__": module})()
    value.__dict__.update(attributes)
    return value


def _identity():
    return _object("Identity", "torch.nn.modules.linear")


def _selector(c, degree, species):
    return _object("ElementConditionedLinearSO3", channels=c, lmax=degree, bias=None,
                   weights={str(ell): _Tensor(species, c, c) for ell in range(degree+1)})


def _product(c, degree, target, species):
    circuit = dict(input_size=(degree+1)**2, sizes=tuple(2*ell+1 for ell in range(target+1)),
                   q=_Tensor((degree+1)**2, (degree+1)**2), final=dict(sizes=(9, 5, 7, (target+1)**2)))
    owner = _object("ICTDBridgeUSymmetricContractionSO3", channels=c, lmax=degree, target_lmax=target,
        _factorized_contraction=True, _factorized_circuit=True, _species_circuit=True,
        _require_factorized_plan=True, _partitioned_circuit=False, _staged_circuit=False,
        _factorized_u_cache=("signature", circuit),
        _frozen_projected_bank=(circuit, (_Tensor(species, 2, c),), "weights", _Tensor(species, c, 7)))
    linear = _object("Linear", "e3nn.o3._linear", bias=_Tensor(0), weight=_Tensor((target+1)*c*c),
                     instructions=tuple(NS(i_in=ell, i_out=ell, path_shape=(c, c)) for ell in range(target+1)))
    return _object("ICTDBridgeUProductBasisBlockSO3", channels=c, lmax=degree, target_lmax=target,
                   symmetric_contractions=owner, linear=linear)


def _backend():
    c, species = 4, 3
    layers = []
    for index in range(2):
        layers.append(_object("ICTDResidualInteractionBlock", channels=c, target_lmax=1, input_lmax=index,
            use_self_connection=bool(index), self_connection=_selector(c, 1, species) if index else None,
            sc_lmax=1 if index else 0, message_selector=_selector(c, 1, species),
            message_norm=_identity(), sc_norm=_identity(), message_output_scale=_identity(), sc_output_scale=_identity(),
            linear_up=NS(channels=c, adapters={str(ell): NS(weight=_Tensor(c, c), bias=None) for ell in range(2)})))
    products = [_product(c, 1, 1, species), _product(c, 1, 0, species)]
    first_readout = _object("EquivariantScalarReadoutSO3", "mace_ictc.models.pure_cartesian_ictd_layers",
                            readout=NS(weight=_Tensor(1, c), bias=None))
    final_readout = _object("MACEStyleScalarReadoutSO3", hidden_channels=6,
                            linear_1=NS(weight=_Tensor(6, c), bias=None),
                            linear_2=NS(weight=_Tensor(1, 6), bias=None), activation=_object("_Normalize2MomSiLU"))
    core = NS(channels=c, ictd_fix_edge_lmax=1, interactions=layers, products=products,
              layer_energy_readouts=(first_readout,), last_layer_energy_readout=final_readout)
    potential = _object("ZBLBasis", "mace.modules.radial", c=_Tensor(4), covalent_radii=_Tensor(120),
                        a_exp=_Tensor(), a_prefactor=_Tensor())
    model = NS(core=core, training=False, parameters=lambda: iter(()),
               atomic_numbers=_Tensor(species, dtype="torch.int64"), pair_repulsion=potential)
    options = dict(bounded_workspace=True, node_page=8, page_edges=64, moment_edge_schedule="indexed")
    settings = dict(degree=3, accumulate_angular=True, native_launch=False, directed=False,
                    receiver_compact=False, interleave_bonds=False, pack_channel_tail=False)
    table = _object("TablePlan", "mace_ictc.interfaces.omat_table", core=core, layer_atoms=None,
                    moment_page=8, indexed_moment_edges=True, graph=NS(_species=(3, 8)),
                    bank=NS(first=_Tensor(2, 7, 4, 64), density=_Tensor(2, 7, 4, 2),
                            pair_ids=_Tensor(2, 2, dtype="torch.int32"), degree=3),
                    first_specs=((0, 0, _Tensor(1, 1)), (1, 1, _Tensor(3, 3))),
                    weights=(_Tensor(c, 128), _Tensor(c, 128)),
                    parts=tuple((NS(_ictc_polynomial_options=dict(settings)), _Tensor(7),
                                 _Tensor(14, 4, inner), _Tensor(c, inner), magnetic)
                                for magnetic, inner in ((1, 8), (3, 12))),
                    stages=tuple(NS(layer=layers[index], product=products[index],
                                    readout=(first_readout, final_readout)[index], consume_energy_gradients=True)
                                 for index in range(2)))
    inference = NS(model=model, core=core, table_plan=table, options=options,
                   selection=dict(selected="table"), specs=({}, dict(page_edges=64)))
    return NS(kind="omat", depth=2, model=model, plan=inference, exchange_widths=(16,))


def _metadata():
    metadata = omat_page_cache_metadata(_backend())
    assert metadata is not None
    return metadata


def _working(metadata=None, **options):
    dimensions = dict(page_nodes=(21, 19), page_owners=(13, 11), page_edges=(61, 55),
                      rank_nodes=40, rank_owned=24, packet_rows=9, send_rows=5,
                      native_device_private_bytes=137)
    dimensions.update(options)
    return omat_page_cache_working(_metadata() if metadata is None else metadata, **dimensions)


def test_reads_actual_first_degree_and_field_widths_without_tensor_operations():
    backend = _backend()
    metadata = omat_page_cache_metadata(backend)
    assert metadata is not None
    assert metadata["first_message_width"] == metadata["first_state_width"] == metadata["field_width"] == 16
    assert metadata["first_message_width"] != metadata["channels"]
    assert metadata["path_width"] == 36
    assert metadata["node_page"] == 8 and metadata["page_edges"] == 64
    assert metadata["table_degree_workspace_uses_page_edges"] is False
    assert metadata["node_stages"][1]["hidden_width"] == 6
    backend.plan = None
    assert omat_page_cache_metadata(backend) is None


def test_first_message_and_exchanged_field_have_independent_actual_widths():
    backend = _backend()
    core, table = backend.model.core, backend.plan.table_plan
    core.ictd_fix_edge_lmax = core.interactions[0].target_lmax = 2
    core.interactions[0].message_selector = _selector(4, 2, 3)
    core.products[0] = _product(4, 2, 1, 3)
    table.stages[0].product = core.products[0]
    table.first_specs += ((2, 2, _Tensor(5, 5)),)
    table.weights += (_Tensor(4, 128),)
    metadata = omat_page_cache_metadata(backend)
    assert metadata is not None
    assert metadata["first_message_width"] == 36
    assert metadata["field_width"] == metadata["first_state_width"] == 16
    result = _working(metadata, first_message_cache=True)
    assert result["first_message_cache_bytes"] == 4*24*36


@pytest.mark.parametrize("unsupported", [
    "hidden", "live", "unbounded", "prefix", "node_page", "moment_mode", "first_width", "first_grad",
    "degree_compact", "unknown_product", "not_flat", "not_prepared", "not_frozen", "unknown_readout", "unknown_zbl",
])
def test_unsupported_metadata_keeps_the_streamed_schedule(unsupported):
    backend = _backend()
    table = backend.plan.table_plan
    if unsupported in ("hidden", "live"):
        backend.plan.selection["selected"] = unsupported
    elif unsupported == "unbounded":
        backend.plan.options["bounded_workspace"] = False
    elif unsupported == "prefix":
        table.layer_atoms = (18, 13)
    elif unsupported == "node_page":
        table.moment_page += 1
    elif unsupported == "moment_mode":
        backend.plan.options["moment_edge_schedule"] = "scan"
    elif unsupported == "first_width":
        table.weights[0].shape = (7, 128)
    elif unsupported == "first_grad":
        table.weights[0].requires_grad = True
    elif unsupported == "degree_compact":
        table.parts[0][0]._ictc_polynomial_options["receiver_compact"] = True
    elif unsupported == "unknown_product":
        backend.model.core.products[0] = NS()
    elif unsupported == "not_flat":
        backend.model.core.products[0].symmetric_contractions._partitioned_circuit = True
    elif unsupported == "not_prepared":
        backend.model.core.products[0].symmetric_contractions._factorized_u_cache = None
    elif unsupported == "not_frozen":
        backend.model.core.products[0].symmetric_contractions._frozen_projected_bank[3].requires_grad = True
    elif unsupported == "unknown_readout":
        backend.model.core.last_layer_energy_readout.activation = NS()
    elif unsupported == "unknown_zbl":
        backend.model.pair_repulsion = NS()
    assert omat_page_cache_metadata(backend) is None


def test_unprepared_probe_can_succeed_after_original_sc_preparation():
    backend = _backend()
    owner = backend.model.core.products[0].symmetric_contractions
    cached, projected = owner._factorized_u_cache, owner._frozen_projected_bank
    owner._factorized_u_cache = owner._frozen_projected_bank = None
    assert omat_page_cache_metadata(backend) is None
    assert owner._factorized_u_cache is owner._frozen_projected_bank is None
    owner._factorized_u_cache, owner._frozen_projected_bank = cached, projected
    assert omat_page_cache_metadata(backend) is not None


def test_first_projection_preparation_alone_cannot_admit_the_last_stage():
    backend = _backend()
    owner = backend.model.core.products[1].symmetric_contractions
    owner._factorized_u_cache = owner._frozen_projected_bank = None
    assert backend.model.core.products[0].symmetric_contractions._factorized_u_cache is not None
    assert omat_page_cache_metadata(backend) is None


def test_lifetime_ledger_includes_density_traceback_degree_seeds_and_moments():
    metadata = _metadata()
    result = _working(metadata)
    page = result["page_phase_details"][0]
    n, o, e = 21, 13, 61
    assert page["table_local_bytes"] == 4*e*(5+2)
    assert page["first_message_bytes"] == 4*o*16
    assert page["degree_path_bytes"] == 4*n*36
    assert page["degree_component_temporary_bytes"] == 4*o*(4+12)
    assert page["moment_forward_scratch_bytes"] > 4*8*4*2*64
    assert page["node_replay_details"][0]["previous_chunk_output_bytes"] > 0
    assert page["last_subphases"]["last_node"] >= 2*page["second_message_bytes"]+2*page["first_state_bytes"]
    assert page["first_vjp_subphases"]["first_moment_reverse"] >= (
        page["geometry_bytes"]+page["table_local_bytes"]+2*page["first_message_bytes"])
    assert result["working_peak_bytes"] == max(result["phase_peak_bytes"].values())
    assert result["excludes_retained_topology_and_coefficients"] is True


def test_native_private_and_first_bank_are_each_added_once_to_every_phase():
    base = _working()
    private = _working(native_device_private_bytes=1137)
    cached = _working(first_message_cache=True)
    first_bytes = 4*24*16
    assert base["first_message_cache_bytes"] == 0 and cached["first_message_cache_bytes"] == first_bytes
    for phase, amount in base["phase_peak_bytes"].items():
        assert private["phase_peak_bytes"][phase]-amount == 1000
        assert cached["phase_peak_bytes"][phase]-amount == first_bytes
    assert private["working_peak_bytes"]-base["working_peak_bytes"] == 1000


def test_packet_metadata_only_changes_transport_phases_and_respects_allocation_quanta():
    base = _working(packet_rows=0, send_rows=0)
    packets = _working(packet_rows=65537, send_rows=5)
    assert packets["reverse_packet_bytes"] % (8*65536) == 0
    assert packets["reverse_partial_bytes"] % (8*65536) == 0
    for phase in ("projection", "last", "first_vjp", "assembly", "topology", "final_output"):
        assert base["phase_peak_bytes"][phase] == packets["phase_peak_bytes"][phase]
    assert packets["phase_peak_bytes"]["forward"]-base["phase_peak_bytes"]["forward"] == packets["forward_packet_bytes"]
    assert packets["phase_peak_bytes"]["reverse"]-base["phase_peak_bytes"]["reverse"] == (
        packets["reverse_packet_bytes"]+packets["reverse_partial_bytes"])


def test_node_replay_is_bounded_by_node_page_and_table_degree_paths_ignore_page_edges():
    metadata = _metadata()
    base = _working(metadata)
    smaller = copy.deepcopy(metadata)
    smaller["node_page"] = 4
    bounded = _working(smaller)
    left, right = base["page_phase_details"][0], bounded["page_phase_details"][0]
    assert right["moment_forward_scratch_bytes"]*2 == left["moment_forward_scratch_bytes"]
    assert right["degree_path_bytes"] == left["degree_path_bytes"]
    assert bounded["working_peak_bytes"] <= base["working_peak_bytes"]
    metadata["page_edges"] = 1
    assert _working(metadata) == base


def test_stress_adds_rank_and_virial_payload_without_reducing_any_phase():
    force, stress = _working(stress=False), _working(stress=True)
    assert stress["rank_output_bytes"]-force["rank_output_bytes"] == 72
    for phase, amount in force["phase_peak_bytes"].items():
        assert stress["phase_peak_bytes"][phase] >= amount


@pytest.mark.parametrize("invalid", ["length", "coverage", "owner", "edge", "packet", "private", "bool"])
def test_invalid_dimensions_are_rejected(invalid):
    changes = {
        "length": dict(page_edges=(61,)), "coverage": dict(rank_owned=25),
        "owner": dict(page_owners=(22, 2)), "edge": dict(page_edges=(-1, 55)),
        "packet": dict(packet_rows=0, send_rows=1), "private": dict(native_device_private_bytes=-1),
        "bool": dict(first_message_cache=1),
    }
    with pytest.raises(ValueError):
        _working(**changes[invalid])


def test_unknown_and_empty_schedules_never_admit_a_guessed_envelope():
    assert omat_page_cache_working(None, page_nodes=(), page_owners=(), page_edges=(), rank_nodes=0, rank_owned=0) is None
    assert _working(page_nodes=(), page_owners=(), page_edges=(), rank_owned=0) is None
    assert _working(page_edges=(0, 55)) is None
    metadata = _metadata()
    metadata["path_width"] += 1
    assert _working(metadata) is None


def test_million_atom_dimensions_need_no_project_arrays_and_leave_cache_headroom():
    metadata = dict(schema="omat_d2_bounded_table_page_cache_v1", channels=128,
        harmonics_width=16, species_count=2, model_species_count=90, node_page=8192, page_edges=131072,
        density_width=2, first_message_width=2048, first_state_width=512, field_width=512,
        second_message_width=2048, path_width=2688,
        first_degrees=((1, 128, 128), (3, 128, 128), (5, 128, 128), (7, 128, 128)),
        second_degrees=((1, 128, 256), (3, 128, 512), (5, 128, 512), (7, 128, 384)),
        linear_parts=((1, 128, 128), (3, 128, 128)), indexed_moment_edges=True,
        node_stages=(dict(channels=128, message_width=2048, state_width=512, skip_width=0,
                          hidden_width=0, species_bank_elements=4*128*128),
                     dict(channels=128, message_width=2048, state_width=128, skip_width=512,
                          hidden_width=16, species_bank_elements=2*128*128)),
        prepared_flat_sc=True, table_degree_workspace_uses_page_edges=False)
    result = omat_page_cache_working(metadata, page_nodes=(396399, 396375), page_owners=(318076, 318077),
        page_edges=(15487751, 15486856), rank_nodes=753652, rank_owned=636153,
        packet_rows=120000, send_rows=117499, native_device_private_bytes=128 << 20)
    assert result is not None
    assert result["rank_field_bytes"] == 4*753652*512
    assert result["working_peak_bytes"] < 26*(1 << 30)
    # Synthetic reusable allowance only: actual admission must use its own
    # live driver/allocator snapshot and retained topology/coefficients.
    assert 40*(1 << 30)-result["working_peak_bytes"]-10*(1 << 30) > 3*(1 << 30)
