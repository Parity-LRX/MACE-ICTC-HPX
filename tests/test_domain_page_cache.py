from types import SimpleNamespace

import pytest

from mace_ictc.hp.domain_page_cache import PageMessageCache, PageTopologyState, retire_page_geometry, topology_cache_budget


def budget(**changes):
    values = dict(page_nodes=(170000,)*8, page_edges=(6500000,)*8,
                  nodes=1230000, feature_width=256, channels=64, angular_size=16,
                  model_species=2, model_kind='ordinary', total_bytes=40 << 30,
                  reusable_bytes=36 << 30, device_state=True, requested='auto',
                  page_working_bytes=12 << 30)
    values.update(changes)
    return topology_cache_budget(**values)


def test_complete_large_domain_topologies_fit_a_bounded_cache():
    result = budget()
    assert result['enabled']
    assert result['retained_bytes'] <= result['limit_bytes'] <= (40 << 30)//5


@pytest.mark.parametrize('changes', [dict(requested='0'), dict(device_state=False),
                                   dict(model_kind='mh1'), dict(reusable_bytes=4 << 30),
                                   dict(page_nodes=(170000,)*1000, page_edges=(6500000,)*1000)])
def test_capacity_and_overrides_keep_the_existing_streaming_schedule(changes):
    assert not budget(**changes)['enabled']


def test_workspace_pressure_is_checked_before_retaining_any_page():
    assert not budget(page_working_bytes=36 << 30)['enabled']


def test_omat_accounts_for_indexed_transposes_and_cold_coefficients():
    result = budget(model_kind='omat', model_species=89, coefficient_bytes=1 << 30)
    reference = budget(model_kind='ordinary')
    assert result['retained_bytes'] >= reference['retained_bytes'] + 16*(6500000*8)
    assert result['coefficient_preparation_bytes'] == 1 << 30
    assert not budget(coefficient_bytes=40 << 30)['enabled']


def test_only_model_qualified_working_payloads_admit_storage():
    result = budget(page_working_bytes=None)
    assert not result['enabled']
    assert result['reason'] == 'unqualified_page_workspace'
    assert not budget(page_working_bytes=36 << 30)['enabled']
    assert budget(page_working_bytes=1 << 30)['enabled']


def test_topology_snapshot_restores_ownership_and_per_page_plan_without_geometry():
    original = dict(graph=SimpleNamespace(_cell_cache=object()), owned_mask=object(),
                    exchange=object(), atom_offsets=object(), total_offset=1.25, plan=object())
    backend = SimpleNamespace(**original)
    ids = object()
    state = PageTopologyState.capture(backend, ids)
    retire_page_geometry(backend)
    assert state.graph._cell_cache is None
    backend.__dict__.update({name: None for name in original})
    state.restore(backend)
    for name, value in original.items():
        assert getattr(backend, name) is value
    assert state.ids is ids


def test_invalid_cache_mode_rejected():
    with pytest.raises(ValueError, match='HPX_MPI_PAGE_CACHE'):
        budget(requested='yes')


def test_message_cache_skips_an_oversized_page_and_still_admits_a_later_small_page():
    import torch

    cache = PageMessageCache(32)
    a = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    assert cache.capture('a', a, 2)
    assert not cache.capture('large', torch.ones(100, 2), 100)
    assert cache.capture('b', a+10, 2)
    assert cache.used_bytes == cache.limit_bytes == 32
    assert cache.get('large') is None
    torch.testing.assert_close(cache.get('a'), a, rtol=0, atol=0)
    torch.testing.assert_close(cache.get('b'), a+10, rtol=0, atol=0)


def test_message_cache_keeps_each_pages_first_value_and_returns_independent_storage():
    import torch

    source = torch.arange(8, dtype=torch.float32).reshape(4, 2).requires_grad_()
    cache = PageMessageCache(16)
    assert cache.capture('page', source, 2)
    assert cache.capture('page', source+100, 2)
    assert cache.used_bytes == 16 and not cache.pages['page'].requires_grad
    cache.get('page').zero_()
    torch.testing.assert_close(cache.get('page'), source[:2], rtol=0, atol=0)


def test_omat_live_route_retires_optional_storage_but_preserves_active_call_fields():
    from mace_ictc.hp.domain_capacity import _PageExchange

    class Owner:
        pass

    owner = Owner()
    owner.__dict__.update(_page_states={0:object()}, first_message_cache=object(),
                          _first_message_cache_enabled=True, _page_cache_pending=True,
                          _page_cache=dict(enabled=True), projected=object(), backend=object())
    projected, backend = owner.projected, owner.backend
    stage = _PageExchange(owner)
    stage.phase = 'last'
    stage.field = object()
    field = stage.field
    stage.capacity_live_fallback()
    assert not owner._page_states and owner.first_message_cache is None
    assert not owner._first_message_cache_enabled and not owner._page_cache_pending
    assert owner._page_cache['reason'] == 'omat_live_radial'
    assert owner.projected is projected and owner.backend is backend
    assert stage.field is field and stage.phase == 'last'


@pytest.mark.parametrize('name', ['HPX_MPI_PAGE_CACHE', 'HPX_MPI_FIRST_MESSAGE_CACHE',
                                  'HPX_MPI_OMAT_FIRST_NODE_CACHE', 'HPX_CAPACITY_PARTITION'])
def test_distributed_prefix_preflight_rejects_invalid_switch_before_feature_calls(monkeypatch, name):
    from mace_ictc.hp.inference_policy import capacity_options

    monkeypatch.setenv(name, 'invalid')
    with pytest.raises(ValueError, match=name):
        capacity_options(distributed=True, topology='cuda', schedule='prefix', storage='device')
