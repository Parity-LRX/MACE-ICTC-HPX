"""Decision tests for native OMat and MH-1, independent of GPU model and weights."""
from types import SimpleNamespace as NS

import pytest

from mace_ictc.hp.native_capacity_budget import CudaMemorySnapshot, NativeCapacityBudgetExhausted
from mace_ictc.hp.native_foundation_pages import native_foundation_pages


GIB = 1 << 30


def omat(c=128, hidden=1):
    projection = NS(in_channels_by_l={0: 2*c, 1: 3*c, 2: 3*c, 3: 2*c})
    core = NS(channels=c, ictd_fix_edge_lmax=3, products=[NS(target_lmax=hidden)],
              interactions=[NS(target_lmax=3), NS(target_lmax=3, message_linear=projection)])
    return NS(kind="omat", depth=2, model=NS(core=core), exchange_widths=[c*(hidden+1)**2],
              options=dict(mode="auto", lower=.05), _capacity_elements=3)


def mh1(c=128, hidden=512):
    def layer(counts):
        return NS(channels=c, hidden_width=64, tp=NS(path_counts_by_l=dict(enumerate(counts))),
                  projection=[NS(out_features=c*sum(counts))])
    native = NS(products=[NS(linear=NS(irreps_out=NS(dim=4*hidden)))],
                atomic_numbers=NS(numel=lambda: 89))
    model = NS(edge_lmax=3, native=native, convolutions=[layer([1]*4), layer([2, 3, 3, 2])])
    return NS(kind="mh1", depth=2, model=model, exchange_widths=[4*c],
              radial_bank="auto", _capacity_elements=3)


def plan(model, n=537600, free=23, cached=0, degree=29):
    stats = CudaMemorySnapshot(free*GIB, max(free+cached, 24)*GIB, (cached+1)*GIB, GIB)
    nominal = (317810, 476715) if model.kind == "omat" else (181852, 242469)
    return native_foundation_pages(model, atoms=n, edges=n*degree, nominal_owners=nominal[0],
                                   nominal_limit=nominal[1], memory_snapshot=stats)


@pytest.mark.parametrize("model", [omat(), mh1()])
def test_whole_block_can_cross_nominal_bound_in_either_direction(model):
    small = plan(model, n=150000, free=5)
    assert small.owners < 150000 < small.diagnostics["nominal_tile_atoms"]
    assert small.diagnostics["future_output_bytes"] == 44*150000
    assert plan(model, n=150000).owners == 150000
    full = plan(model, free=77)
    assert full.owners == full.limit == 537600
    assert full.diagnostics["direct_block_admitted"]
    assert full.diagnostics["future_output_bytes"] == 0
    assert plan(model, free=5, cached=18).owners == plan(model).owners
    with pytest.raises(NativeCapacityBudgetExhausted):
        plan(model, free=0)


def test_omat_width_paths_and_edge_density_change_admission():
    assert plan(omat(), n=380000).owners == 380000
    assert plan(omat(192), n=380000).owners < 380000
    assert plan(omat(), n=380000, degree=100).owners < 380000
    assert plan(omat(hidden=3)).workspace.first > plan(omat()).workspace.first
    deeper = omat()
    deeper.depth = 3
    assert plan(deeper) is None
    explicit = omat()
    explicit.options["page_edges"] = 65536
    assert plan(explicit) is None


def test_mh1_rebuild_after_linear_packing_preserves_the_budget():
    model = mh1(c=192, hidden=768)
    first = plan(model)
    product = model.model.native.products[0]
    product.linear = NS(output_width=product.linear.irreps_out.dim)
    assert plan(model) == first


def test_mh1_spline_allowance_depends_on_species_and_selected_tile_edges():
    model = mh1()
    model._capacity_elements = 32
    w = plan(model).workspace
    assert w.full_bank > GIB
    small, large = 100, 10000000
    base = w.fixed+w.owner+w.first+w.node
    assert w.estimate(1, 1, 1, small)-base-w.edge*small == w.compact_bank
    assert w.estimate(1, 1, 1, large)-base-w.edge*large == w.full_bank


def test_mh1_hidden_and_convolution_widths_are_independent():
    base = plan(mh1()).workspace
    hidden = plan(mh1(hidden=768)).workspace
    message = plan(mh1(c=192)).workspace
    assert hidden.first > base.first and hidden.owner == base.owner
    assert message.owner > base.owner and message.node > base.node
    assert plan(mh1(), n=175000).owners == 175000
    assert plan(mh1(192, 768), n=175000).owners < 175000
    compact = mh1()
    compact.radial_bank = "compact"
    assert plan(compact) is None


@pytest.mark.parametrize("model", [omat(), mh1()])
def test_actual_shell_and_bond_counts_checked_before_activation(model):
    p = plan(model)
    def tile(core, first, nodes, edges):
        return (NS(numel=lambda: nodes), core, NS(numel=lambda: edges), None, None, (first, core))
    good = tile(50000, 60000, 78000, 2120000)
    more = tile(50000, 70000, 78000, 2120000)
    assert p.cost(more) > p.cost(good)
    assert p.fits(good) and not p.fits(tile(50000, 60000, 78000, 100000000))
    details = p.finalize([good, more])
    assert details["route"] == "streamed" and not details["cache_enabled"]
    assert details["planned_peak_bytes"] == p.cost(more) <= p.available
    with pytest.raises(NativeCapacityBudgetExhausted):
        p.fits(tile(1, 2, 3, 100000000))


def test_foundation_handoff_uses_live_reserve_only_for_automatic_native_plans(monkeypatch):
    from mace_ictc.hp import native_allocator_handoff as handoff

    monkeypatch.setattr(handoff, "return_native_scratch", lambda device, reserve, **kwargs: reserve)
    info = plan(omat()).diagnostics
    opts = dict(kind="omat", depth=2, execution_profile="capacity",
                native_host_topology=True, distributed=False)
    assert handoff.native_allocator_handoff("cuda", info, **opts) == info["native_return_reserve_bytes"]
    for change in (dict(distributed=True), dict(bounds_explicit=True), dict(kind="mh1"),
                   dict(execution_profile="speed"), dict(native_host_topology=False)):
        assert handoff.native_allocator_handoff("cuda", info, **dict(opts, **change)) is None
