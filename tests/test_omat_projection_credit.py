"""Only a qualified, independently owned projection avoids double charging."""
import pytest
import torch

from mace_ictc.hp.domain_page_cache import live_projection_credit, topology_cache_budget


@pytest.fixture
def field():
    if not torch.cuda.is_available():
        pytest.skip('CUDA required')
    return torch.zeros(4, 3, device='cuda', dtype=torch.float32)


def credit(reference_field, **changes):
    values = dict(model_kind='omat', storage='device', phase='projection', field=reference_field,
                  nodes=4, width=3, device=reference_field.device, rank_field_bytes=48)
    values.update(changes)
    return live_projection_credit(**values)


def test_exact_qualified_rank_field_receives_only_its_actual_bytes(field):
    assert credit(field) == field.numel()*field.element_size() == 48


@pytest.mark.parametrize('change', ['ordinary', 'host', 'last', 'none', 'dtype', 'shape',
                                  'device', 'gradient', 'view', 'detached_view', 'strides', 'bound'])
def test_unqualified_or_aliased_residents_receive_no_credit(field, change):
    edits = {'ordinary':dict(model_kind='ordinary'), 'host':dict(storage='host'),
             'last':dict(phase='last'), 'none':dict(field=None), 'dtype':dict(field=field.double()),
             'shape':dict(width=4), 'device':dict(device=torch.device('cpu')),
             'gradient':dict(field=field.clone().requires_grad_()), 'view':dict(field=field[:]),
             'detached_view':dict(field=torch.zeros(5, 3, device=field.device)[:4].detach()),
             'strides':dict(field=torch.zeros(3, 4, device=field.device).T),
             'bound':dict(rank_field_bytes=49)}
    assert credit(field, **edits[change]) == 0


def budget(reusable):
    return topology_cache_budget(page_nodes=(4,), page_edges=(1,), nodes=4,
        feature_width=3, channels=1, angular_size=1, model_species=2, model_kind='omat',
        total_bytes=40 << 30, reusable_bytes=reusable, device_state=True, requested='auto',
        page_working_bytes=1 << 30)


def test_credit_corrects_admission_without_reducing_working_or_reserve(field):
    sample = budget(12 << 30)
    available = (1 << 30)+(10 << 30)+sample['retained_bytes']-24
    before, after = budget(available), budget(available+credit(field))
    assert not before['enabled'] and after['enabled']
    assert after['limit_bytes']-before['limit_bytes'] == 48
    assert after['page_working_bytes'] == before['page_working_bytes'] == 1 << 30
    assert after['native_library_reserve_bytes'] == before['native_library_reserve_bytes'] == 10 << 30


def test_credit_cannot_override_the_retained_fraction_cap(field):
    assert budget(36 << 30)['limit_bytes'] == budget((36 << 30)+credit(field))['limit_bytes']
