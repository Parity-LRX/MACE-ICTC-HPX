"""Live OMat knot jets, including trainable radial-basis mixed gradients."""
import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("triton")
pytest.importorskip("e3nn")
from e3nn.nn import FullyConnectedNet

from mace_ictc.interfaces.omat_live_radial import RadialGrid, density_values, tables
from mace_ictc.interfaces.omat_training import OMatTrainingConfig


class _Basis(nn.Module):
    def __init__(self):
        super().__init__()
        self.frequency = nn.Parameter(torch.tensor([.6, 1.1, 1.7], device="cuda"))
        self.transform = nn.Parameter(torch.tensor(.08, device="cuda"))

    def forward(self, radius, attrs, edges, numbers):
        left, right = edges
        scale = 1 + self.transform * (attrs[left, 1:] + attrs[right, 1:])
        x = radius / 4.5
        envelope = (1 - 10*x**3 + 15*x**4 - 6*x**5) * (radius < 4.5)
        return (radius * scale * self.frequency).sin() * envelope, None


def _model():
    torch.manual_seed(812)
    model = nn.Module()
    model.radial_embedding = _Basis()
    model.register_buffer("atomic_numbers", torch.tensor([3, 16], device="cuda"))
    model.core = nn.Module()
    model.core.max_radius = 4.5
    model.core.interactions = nn.ModuleList()
    for _ in range(2):
        layer = nn.Module()
        layer.fc = nn.Sequential(nn.Linear(3, 64, bias=False), nn.SiLU(), nn.Linear(64, 8, bias=False)).cuda()
        layer.tp = nn.Module()
        layer.tp.weight = nn.Parameter(torch.ones(8, device="cuda"), requires_grad=False)
        model.core.interactions.append(layer)
    model.density_functions = nn.ModuleList([FullyConnectedNet([3, 1]), FullyConnectedNet([3, 1])]).cuda()
    return model


def _fixture(model, *, layout="occupied", sharing=True, cache_bytes=64 << 20,
             previous=None, native_radial=None, intervals=384, lower=.5):
    source = torch.tensor([0, 0, 1, 1, 2, 2, 3], device="cuda")
    receiver = torch.tensor([1, 2, 2, 3, 3, 0, 0], device="cuda")
    species = torch.tensor([0, 1, 0, 1], device="cuda")
    graph = SimpleNamespace(_source=source, _receiver=receiver)
    config = OMatTrainingConfig(tabulate_radial=True, min_bond_A=lower, intervals=intervals, radial_table_layout=layout,
                                radial_pair_sharing=sharing, radial_basis_cache_bytes=cache_bytes)
    grid = RadialGrid(model, graph, species, config, previous=previous, native_radial=native_radial)
    radii = torch.tensor([.71, 1.13, 1.77, 2.22, 2.91, 3.64, 4.21], device="cuda")
    return grid, radii, species, graph


def _values(model, grid, radii, species, graph, tabulated):
    if tabulated:
        x, index, gates, _, density = tables(model, grid, radii, linear_schedule="split")
        assert x.dtype == density.dtype == torch.float32
        assert all(gate.dtype == torch.float32 for gate in gates)
        return torch.cat([density_values(gate, x, index) for gate in gates] + [density], -1)
    attrs = torch.nn.functional.one_hot(species, 2).float()
    radial, _ = model.radial_embedding(radii[:, None], attrs,
        torch.stack((graph._source, graph._receiver)), model.atomic_numbers)
    return torch.cat([layer.fc(radial) for layer in model.core.interactions] +
                     [fn(radial).square().tanh() for fn in model.density_functions], -1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_trainable_basis_density_and_hidden_force_loss_gradients():
    model = _model()
    grid, radii, species, graph = _fixture(model)
    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    result = []
    for tabulated in (False, True):
        r = radii.detach().requires_grad_(True)
        values = _values(model, grid, r, species, graph, tabulated)
        energy = values.square().sum()
        force, = torch.autograd.grad(energy, r, create_graph=True)
        gradients = torch.autograd.grad(energy + .2*force.square().sum(), parameters)
        result.append((values.detach(), force.detach(), *gradients))
    for actual, expected in zip(result[1], result[0], strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    assert all(bool(torch.isfinite(value).all()) for value in result[1])
    assert grid.fixed.values is None
    assert grid.basis_cache_info()["bypass_reason"] == "trainable radial parameters"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_hidden_message_tables_keep_live_basis_density_and_projection_gradients():
    from mace_ictc.interfaces.omat_hidden_polynomial import hidden_polynomial

    model = _model()
    grid, radii, species, graph = _fixture(model)
    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    for update in range(2):
        results = []
        for tabulated in (False, True):
            r = radii.detach().requires_grad_(True)
            if tabulated:
                x, index, gates, _, density = tables(model, grid, r,
                    linear_schedule="split", message_schedule="hidden")
                values = []
                for coefficients, weight in gates:
                    assert coefficients.dtype == torch.float64
                    assert weight.dtype == torch.float32 and weight.requires_grad
                    values.append(torch.nn.functional.linear(hidden_polynomial(coefficients, x, index), weight))
                value = torch.cat(values + [density], dim=-1)
            else:
                value = _values(model, grid, r, species, graph, False)
            energy = value.square().double().sum()
            force, = torch.autograd.grad(energy, r, create_graph=True)
            gradients = torch.autograd.grad(energy + .2*force.square().double().sum(), parameters)
            results.append((value.detach(), force.detach(), *gradients))
        for actual, expected in zip(results[1], results[0], strict=True):
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        with torch.no_grad():
            model.radial_embedding.frequency.add_(.03)
            model.core.interactions[1].fc[-1].weight.mul_(.97)
        radii = radii + .011
    assert grid.fixed.values is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_parameter_update_and_changed_intervals_do_not_reuse_learned_values():
    model = _model()
    grid, radii, species, graph = _fixture(model)
    initial = _values(model, grid, radii, species, graph, True).detach()
    for update in range(2):
        with torch.no_grad():
            model.radial_embedding.frequency.add_(.07)
            model.density_functions[0].layer0.weight.mul_(.93)
        radii = radii + .019
        actual = _values(model, grid, radii, species, graph, True)
        direct = _values(model, grid, radii, species, graph, False)
        torch.testing.assert_close(actual, direct, atol=2e-6, rtol=2e-5)
        assert not torch.allclose(actual, initial)
    assert not any(isinstance(value, torch.Tensor) and value.grad_fn is not None for value in vars(grid).values())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_full_and_occupied_share_the_same_interpolant():
    model = _model()
    occupied, radii, species, graph = _fixture(model)
    full, _, _, _ = _fixture(model, layout="full")
    left = _values(model, occupied, radii, species, graph, True)
    right = _values(model, full, radii, species, graph, True)
    torch.testing.assert_close(left, right, atol=2e-7, rtol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_local_coordinate_preserves_the_original_fp32_bond_radius():
    model = _model()
    grid, radii, _, _ = _fixture(model)
    view = grid.for_distances(radii)
    left = view.radii.index_select(0, view.lower).index_select(0, view.index.long())
    right = view.radii.index_select(0, view.upper).index_select(0, view.index.long())
    x = view.coordinate.double()
    reconstructed = .5*((1-x)*left + (1+x)*right)
    # Only the local [-1,1] FP32 coordinate is rounded, rather than a large
    # interval number. The error is bounded by a local half-width times eps.
    tolerance = .5/grid.scale * torch.finfo(torch.float32).eps
    torch.testing.assert_close(reconstructed, radii.double(), atol=tolerance, rtol=0.)


def _agnesi_model(*, learnable=False):
    blocks = pytest.importorskip("mace.modules.blocks")
    model = _model()
    radial = blocks.RadialEmbeddingBlock(r_max=4.5, num_bessel=3, num_polynomial_cutoff=6,
                                         distance_transform="Agnesi").cuda().float()
    with torch.no_grad():
        # Different elements deliberately have exactly equal current radii.
        radial.distance_transform.covalent_radii[model.atomic_numbers] = 1.25
    if learnable:
        radial.distance_transform.covalent_radii = nn.Parameter(radial.distance_transform.covalent_radii.clone())
    model.radial_embedding = radial
    return model


def _force_loss_result(model, grid, radii, species, graph):
    r = radii.detach().requires_grad_(True)
    value = _values(model, grid, r, species, graph, True)
    energy = value.square().sum()
    force, = torch.autograd.grad(energy, r, create_graph=True)
    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    gradients = torch.autograd.grad(energy + .2*force.square().sum(), parameters)
    return value.detach(), force.detach(), *gradients


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_exact_mean_sharing_preserves_values_force_and_parameter_gradients():
    model = _agnesi_model()
    shared, radii, species, graph = _fixture(model)
    ordered, _, _, _ = _fixture(model, sharing=False)
    radii = radii.new_tensor([1.13]*4 + [2.22]*3)
    left = _force_loss_result(model, shared, radii, species, graph)
    right = _force_loss_result(model, ordered, radii, species, graph)
    for actual, expected in zip(left, right, strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    assert shared.pairs.numel() == 1 and ordered.pairs.numel() == 4
    assert shared.last_counts["cells"] < ordered.last_counts["cells"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_learnable_equal_radii_keep_distinct_canonical_pullbacks():
    model = _agnesi_model(learnable=True)
    guarded, radii, species, graph = _fixture(model)
    ordered, _, _, _ = _fixture(model, sharing=False)
    left = _force_loss_result(model, guarded, radii, species, graph)
    right = _force_loss_result(model, ordered, radii, species, graph)
    for actual, expected in zip(left, right, strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    assert guarded.pairs.numel() == guarded.ordered_pairs.numel() == 4
    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    radius_index = next(i for i, p in enumerate(parameters) if p is model.radial_embedding.distance_transform.covalent_radii)
    assert left[2+radius_index][16].abs() > 0
    # The native registration must guard a copied execution buffer as well.
    target = copy.deepcopy(model)
    transform = target.radial_embedding.distance_transform
    parameter = transform._parameters.pop("covalent_radii")
    transform.register_buffer("covalent_radii", parameter.detach().clone())
    config = OMatTrainingConfig(tabulate_radial=True, min_bond_A=.5)
    native_guard = RadialGrid(target, graph, species, config, native_radial=model.radial_embedding)
    assert native_guard.pairs.numel() == native_guard.ordered_pairs.numel() == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fixed_radius_buffer_update_rebuilds_exact_mean_metadata():
    model = _agnesi_model()
    shared, radii, species, graph = _fixture(model)
    ordered, _, _, _ = _fixture(model, sharing=False)
    before = _values(model, shared, radii, species, graph, True).detach()
    rebuilds = shared.pair_layout_rebuilds
    with torch.no_grad():
        model.radial_embedding.distance_transform.covalent_radii[16] = 1.75
    after = _values(model, shared, radii, species, graph, True)
    reference = _values(model, ordered, radii, species, graph, True)
    torch.testing.assert_close(after, reference, atol=2e-7, rtol=2e-6)
    assert shared.pairs.numel() == 3 and shared.pair_layout_rebuilds == rebuilds+1
    assert not torch.allclose(before, after)


def _fixed_model():
    model = _model()
    radial = model.radial_embedding
    for name, parameter in tuple(radial.named_parameters()):
        delattr(radial, name)
        radial.register_buffer(name, parameter.detach().clone())
    return model


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fixed_basis_cache_hits_and_remains_bounded_across_changed_occupancy():
    model = _fixed_model()
    # Three FP64 three-channel jets plus int64 key and age = 88 bytes/row.
    grid, radii, _, _ = _fixture(model, cache_bytes=176)
    reference, _, _, _ = _fixture(model, cache_bytes=0)
    for current in (radii, radii+.019, radii):
        actual = grid.for_distances(current).basis(model)
        expected = reference.for_distances(current).basis(model)
        for left, right in zip(actual, expected, strict=True):
            torch.testing.assert_close(left, right, atol=0, rtol=0)
        info = grid.basis_cache_info()
        assert info["rows"] == 2 and info["retained_bytes"] == 176
        assert all(value.grad_fn is None and not value.requires_grad for value in actual)
    # An ample cache avoids all repeated radial evaluations.
    grid, _, _, _ = _fixture(model)
    grid.for_distances(radii).basis(model)
    knots = grid.last_counts["knots"]
    grid.for_distances(radii).basis(model)
    assert grid.basis_cache_info()["hits"] == knots
    assert grid.basis_cache_info()["misses"] == 0
    assert reference.fixed.values is None
    assert reference.basis_cache_info()["bypass_reason"] == "cache disabled"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fixed_basis_buffer_numbers_and_dtype_updates_invalidate_cached_jets():
    model = _agnesi_model()
    grid, radii, _, _ = _fixture(model)
    grid.for_distances(radii).basis(model)
    changes = (
        lambda: model.radial_embedding.distance_transform.covalent_radii.index_fill_(
            0, model.atomic_numbers[1:], 1.75),
        lambda: model.atomic_numbers.index_fill_(0, model.atomic_numbers.new_tensor([1]), 8),
        lambda: setattr(model, "atomic_numbers", model.atomic_numbers.clone()),
        lambda: model.radial_embedding.double(),
    )
    for change in changes:
        previous = grid.basis_cache_info()["invalidations"]
        with torch.no_grad():
            change()
        grid.refresh_pairs(model)
        actual = grid.for_distances(radii).basis(model)
        reference, _, _, _ = _fixture(model, cache_bytes=0)
        expected = reference.for_distances(radii).basis(model)
        for left, right in zip(actual, expected, strict=True):
            torch.testing.assert_close(left, right, atol=0, rtol=0)
        info = grid.basis_cache_info()
        assert info["invalidations"] == previous+1
        assert info["hits"] == 0 and info["misses"] == grid.last_counts["knots"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fixed_basis_cache_uses_global_pair_knots_across_graphs_and_resets_grid_changes():
    model = _fixed_model()
    first, radii, species, graph = _fixture(model)
    first.for_distances(radii).basis(model)
    config = OMatTrainingConfig(tabulate_radial=True, min_bond_A=.5)
    other = SimpleNamespace(_source=graph._source.flip(0), _receiver=graph._receiver.flip(0))
    second = RadialGrid(model, other, species, config, previous=first)
    actual = second.for_distances(radii.flip(0)).basis(model)
    assert second.fixed is first.fixed
    assert second.basis_cache_info()["hits"] == second.last_counts["knots"]
    assert second.basis_cache_info()["misses"] == 0
    uncached = RadialGrid(model, other, species, config, basis_cache_bytes=0)
    expected = uncached.for_distances(radii.flip(0)).basis(model)
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    for options in ({"intervals": 192}, {"lower": .6}):
        previous = second.basis_cache_info()["invalidations"]
        third, _, _, _ = _fixture(model, previous=second, **options)
        third.for_distances(radii).basis(model)
        assert third.basis_cache_info()["invalidations"] == previous+1
        assert third.basis_cache_info()["hits"] == 0
        second = third
    # Device changes are exercised inside the allocated sbatch job as well.
    previous = second.basis_cache_info()["invalidations"]
    model.cpu()
    cpu_graph = SimpleNamespace(_source=other._source.cpu(), _receiver=other._receiver.cpu())
    cpu = RadialGrid(model, cpu_graph, species.cpu(), config, previous=second)
    actual = cpu.for_distances(radii.flip(0).cpu()).basis(model)
    reference = RadialGrid(model, cpu_graph, species.cpu(), config, basis_cache_bytes=0)
    expected = reference.for_distances(radii.flip(0).cpu()).basis(model)
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    assert cpu.basis_cache_info()["invalidations"] == previous+1
    assert cpu.basis_cache_info()["hits"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_trainability_is_rechecked_even_for_frozen_execution_copy():
    native = _model().radial_embedding
    model = _model()
    model.radial_embedding.requires_grad_(False)
    grid, radii, species, graph = _fixture(model, native_radial=native)
    grid.for_distances(radii).basis(model)
    assert grid.fixed.values is None
    assert grid.basis_cache_info()["bypass_reason"] == "trainable radial parameters"
    native.requires_grad_(False)
    grid.for_distances(radii).basis(model)
    assert grid.fixed.values is not None
    native.requires_grad_(True)
    grid.for_distances(radii).basis(model)
    assert grid.fixed.values is None
    assert grid.basis_cache_info()["bypass_reason"] == "trainable radial parameters"
    model.radial_embedding.requires_grad_(True)
    uncached, _, _, _ = _fixture(model, cache_bytes=0, native_radial=native)
    actual = _force_loss_result(model, grid, radii, species, graph)
    expected = _force_loss_result(model, uncached, radii, species, graph)
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    assert actual[2].abs().max() > 0  # current radial frequency gradient


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cached_fixed_basis_preserves_current_mlp_density_force_loss_gradients_after_updates():
    model = _fixed_model()
    grid, radii, species, graph = _fixture(model)
    uncached, _, _, _ = _fixture(model, cache_bytes=0)
    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(parameters, lr=1e-3, foreach=False, fused=False)
    initial = None
    for update in range(3):
        actual = _force_loss_result(model, grid, radii, species, graph)
        expected = _force_loss_result(model, uncached, radii, species, graph)
        for left, right in zip(actual, expected, strict=True):
            torch.testing.assert_close(left, right, atol=0, rtol=0)
        if update:
            assert grid.basis_cache_info()["misses"] == 0
            assert not torch.equal(actual[0], initial)
        else:
            initial = actual[0]
        optimizer.zero_grad(set_to_none=True)
        for parameter, gradient in zip(parameters, actual[2:], strict=True):
            parameter.grad = gradient.detach()
        if update < 2:
            optimizer.step()
    assert all(value.grad_fn is None for value in (grid.fixed.keys, grid.fixed.ages, grid.fixed.values))


def test_projected_compression_is_default_and_direct_override_is_available():
    assert OMatTrainingConfig().tabulate_radial is True
    assert OMatTrainingConfig().radial_message_schedule == "projected"
    assert OMatTrainingConfig().radial_projection_schedule == "bounded"
    assert OMatTrainingConfig().radial_table_layout == "occupied"
    assert OMatTrainingConfig(tabulate_radial=False).tabulate_radial is False
    assert OMatTrainingConfig().radial_basis_cache_bytes == 64 << 20
    assert OMatTrainingConfig(radial_basis_cache_bytes=0).radial_basis_cache_bytes == 0
    for options in ({"tabulate_radial": 1}, {"min_bond_A": 0.}, {"intervals": 3},
                    {"radial_table_layout": "frozen"}, {"radial_linear_schedule": "cached"},
                    {"radial_pair_sharing": 1}, {"radial_basis_cache_bytes": -1},
                    {"radial_basis_cache_bytes": True}, {"radial_basis_cache_bytes": 1.5}):
        with pytest.raises((ValueError, TypeError)):
            OMatTrainingConfig(**options)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dense_exact_mean_cache_covers_unseen_elements_distances_and_graph(monkeypatch):
    from mace_ictc.interfaces.omat_live_radial import _View

    model = _agnesi_model()
    radial = model.radial_embedding
    with torch.no_grad():
        radial.distance_transform.covalent_radii[16] = 1.75
    config = OMatTrainingConfig(tabulate_radial=True, min_bond_A=.5, intervals=17)
    _, radii, kinds, graph = _fixture(model)
    grid = RadialGrid(model,graph,torch.zeros_like(kinds),config,native_radial=radial)
    grid.for_distances(radii).basis(model)
    info = grid.basis_cache_info()
    assert info["layout"] == "dense" and info["rows"] == 3*18
    assert info["retained_bytes"] == grid.fixed.values.nbytes+grid.fixed.dense_metadata
    assert info["retained_bytes"] <= config.radial_basis_cache_bytes
    assert grid.fixed.keys is None and grid.fixed.ages is None
    assert grid.pairs.numel() == 1
    other = SimpleNamespace(_source=graph._source.flip(0),_receiver=graph._receiver.flip(0))
    second = RadialGrid(model,other,kinds,config,previous=grid,native_radial=radial)
    coords = (radii.flip(0)+.132).contiguous()
    exact = RadialGrid(model,other,kinds,config,basis_cache_bytes=0)
    expected = exact.for_distances(coords).basis(model)
    assert second.pairs.numel() == 3

    def unreachable(*args, **kwargs):
        raise AssertionError("An unseen mean/interval triggered a second fixed-basis evaluation")

    with monkeypatch.context() as mock:
        mock.setattr(_View, "_basis", unreachable)
        result = second.for_distances(coords).basis(model)
    assert second.basis_cache_info()["hits"] == second.last_counts["knots"]
    for a,b in zip(result,expected,strict=True):
        torch.testing.assert_close(a,b,atol=0,rtol=0)
    # Exact-fit admission counts both geometry and the complete address vectors.
    for amount,layout in ((info["retained_bytes"],"dense"),(info["retained_bytes"]-1,"lru")):
        limited = RadialGrid(model,other,kinds,config,basis_cache_bytes=amount,native_radial=radial)
        values = limited.for_distances(coords).basis(model)
        assert limited.basis_cache_info()["layout"] == layout
        assert limited.basis_cache_info()["retained_bytes"] <= amount
        for a,b in zip(values,expected,strict=True):
            torch.testing.assert_close(a,b,atol=0,rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dense_exact_mean_rechecks_bessel_update_and_trainability():
    model = _agnesi_model()
    radial = model.radial_embedding
    grid,radii,_,_ = _fixture(model, native_radial=radial)
    before = grid.for_distances(radii).basis(model)
    assert grid.basis_cache_info()["layout"] == "dense"
    fn = radial.bessel_fn
    with torch.no_grad():
        fn.bessel_weights.mul_(1.1)
    values = grid.for_distances(radii).basis(model)
    exact,_,_,_ = _fixture(model,cache_bytes=0)
    expected = exact.for_distances(radii).basis(model)
    assert grid.basis_cache_info()["invalidations"] == 1
    assert not torch.equal(before[0],values[0])
    for a,b in zip(values,expected,strict=True):
        torch.testing.assert_close(a,b,atol=0,rtol=0)
    frequencies = nn.Parameter(fn.bessel_weights.clone())
    del fn.bessel_weights
    fn.register_parameter("bessel_weights",frequencies)
    value, slope, curve = grid.for_distances(radii).basis(model)
    assert grid.fixed.values is None and grid.fixed.dense_metadata == 0
    assert grid.basis_cache_info()["bypass_reason"] == "trainable radial parameters"
    grad, = torch.autograd.grad((value+slope+curve).sum(), frequencies)
    assert bool(torch.isfinite(grad).all()) and float(grad.abs().max()) > 0


def test_training_execution_requires_explicit_supported_name():
    assert OMatTrainingConfig().training_execution == "auto"
    assert OMatTrainingConfig(training_execution="legacy").training_execution == "legacy"
    for value in ("enabled", True, None):
        with pytest.raises(ValueError, match="training_execution"):
            OMatTrainingConfig(training_execution=value)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_legacy_uses_original_lru_and_stream_changes_bypass_mutable_cache():
    model = _agnesi_model()
    radial = model.radial_embedding
    grid, radii, species, graph = _fixture(model, native_radial=radial)
    config = OMatTrainingConfig(tabulate_radial=True, min_bond_A=.5, intervals=384,
                                training_execution="legacy")
    old = RadialGrid(model, graph, species, config, native_radial=radial)
    expected = old.for_distances(radii).basis(model)
    assert old.basis_cache_info()["layout"] == "lru"
    old.for_distances(radii).basis(model)
    assert old.basis_cache_info()["hits"] == old.last_counts["knots"]

    original = torch.cuda.current_stream(radii.device)
    grid.token = radii.device, original.cuda_stream
    grid.for_distances(radii).basis(model)
    cache = grid.fixed.values
    previous = grid.basis_cache_info()
    stream = torch.cuda.Stream(device=radii.device)
    stream.wait_stream(original)
    with torch.cuda.stream(stream):
        result = grid.for_distances(radii).basis(model)
        assert grid.last_counts["basis_cache"]["bypass_reason"] == "different CUDA stream"
        assert grid.fixed.values is cache and grid.basis_cache_info() == previous
    original.wait_stream(stream)
    for actual, reference in zip(result, expected, strict=True):
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("size", [1, 2305, 7921, 80000])
def test_dense_code_compaction_matches_unique(size):
    from mace_ictc.interfaces.omat_live_radial import _compact_codes

    codes = torch.arange(65536, device="cuda") * 17 % size
    if size == 7921:
        # A few active species in the full 89 x 89 element bank.
        codes = codes.new_tensor([0, 87, 177, 4650, 7920])[codes % 5]
    codes[::3] = 0
    codes[-1] = size - 1
    expected = codes.unique(sorted=True, return_inverse=True)
    ids, inverse = _compact_codes(codes, size)
    assert torch.equal(ids, expected[0])
    assert torch.equal(inverse, expected[1])
    assert torch.equal(ids[inverse], codes)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mask_all", [False, True])
def test_dense_occupied_and_l0_indices_match_small_graph(mask_all):
    from mace_ictc.interfaces import omat_l0
    from mace_ictc.models.packed_species import PackedSpeciesRows

    model = _model()
    _, radii, species, graph = _fixture(model)
    radii[::1 if mask_all else 3] = model.core.max_radius
    # Repeat the same bonds to cross the dense compaction threshold without
    # changing the set of occupied intervals or ordered L0 projection rows.
    species = species.repeat(64)
    rows = PackedSpeciesRows([(z, torch.where(species == z)[0]) for z in range(2)], len(species))
    config = OMatTrainingConfig(tabulate_radial=True, radial_table_layout="occupied", min_bond_A=.5)
    weights = {str(i): torch.eye(128, device="cuda") for i in range(4)}
    selectors = {key: w.repeat(2, 1, 1) for key, w in weights.items()}
    layer = SimpleNamespace(message_linear=SimpleNamespace(weights=weights),
                            message_selector=SimpleNamespace(weights=selectors), avg_num_neighbors=1.)
    x = torch.randn(2, 128, device="cuda")[species]
    bank = torch.randn(len(radii), 6, 512, device="cuda")

    def project(repeats):
        edges = SimpleNamespace(_source=graph._source.repeat(repeats),
                                _receiver=graph._receiver.repeat(repeats))
        grid = RadialGrid(model, edges, species, config)
        view = grid.for_distances(radii.repeat(repeats))
        folded, ordered = omat_l0.project(x, layer, rows, bank[:len(view.lower)], view.index, edges)
        return view, folded, ordered

    repeats = 5000
    ref, table, ids = project(1)
    large, actual, indices = project(repeats)
    assert torch.equal(ref.index < 0, radii >= model.core.max_radius)
    assert torch.equal(large.index, ref.index.repeat(repeats))
    assert torch.equal(large.knots, ref.knots)
    assert torch.equal(indices, ids.repeat(repeats))
    torch.testing.assert_close(actual, table)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_deferred_pairs_use_live_buffers_once():
    model = _agnesi_model()
    reference, radii, species, graph = _fixture(model)
    grid = RadialGrid(copy.deepcopy(model), graph, species,
                      OMatTrainingConfig(tabulate_radial=True, min_bond_A=.5),
                      native_radial=model.radial_embedding, defer_pairs=True)
    assert grid.pair_layout_rebuilds == 0
    expected = _values(model, reference, radii, species, graph, True)
    for _ in range(2):
        actual = _values(model, grid, radii, species, graph, True)
        torch.testing.assert_close(actual, expected)
        assert grid.pair_layout_rebuilds == 1


@pytest.mark.parametrize("channels", [1, 2])
def test_density_mixed_pullback_matches_sliced_polynomial(channels):
    from mace_ictc.interfaces.mh1_training.live_message import _density

    # Include an inactive edge and repeated rows in the coefficient table.
    table = torch.linspace(-1., 1., 3 * 6 * channels, dtype=torch.double).reshape(3, 6, channels)
    table.requires_grad_(True)
    x = torch.linspace(-.95, .92, 7, dtype=torch.double, requires_grad=True)
    idx = torch.tensor([2, 0, 1, -1, 1, 2, 2], dtype=torch.int32)
    coeff = table.index_select(0, idx.clamp_min(0).long())
    reference = coeff[:, -1]
    for k in range(4, -1, -1):
        reference = reference * x[:, None] + coeff[:, k]
    reference = torch.where(idx[:, None] >= 0, reference, 0.)

    def values(y):
        derivative, = torch.autograd.grad(y.square().sum(), x, create_graph=True)
        grad, = torch.autograd.grad(derivative.square().sum() + y.square().sum(), table)
        return y.detach(), derivative.detach(), grad

    expected = values(reference)
    torch.testing.assert_close(values(density_values(table, x, idx)), expected)
    if channels == 1:
        torch.testing.assert_close(values(_density(table, x, idx)), expected)
