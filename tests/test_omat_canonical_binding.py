"""OMat canonical maps must bind current weights without exposing their storage."""
import torch

from mace_ictc.interfaces.canonical_binding import LocalBinding


def _spec(indices, gain=1., offset=0.):
    indices = torch.tensor(indices, dtype=torch.long)
    return dict(indices=indices, shape=indices.shape,
                gain=torch.as_tensor(gain, dtype=torch.float32),
                offset=torch.as_tensor(offset, dtype=torch.float32))


def test_contiguous_binding_is_fresh_and_never_aliases_weights():
    weight = torch.nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(2, 3))
    binding = LocalBinding([("w", weight)], {"target": {
        "whole": _spec([[0, 1], [2, 3], [4, 5]]),
        "part": _spec([2, 3, 4]),
    }})
    assert binding.specs["whole"]["span"] == (0, 6)
    assert binding.specs["part"]["span"] == (2, 3)
    for spec in binding.specs.values():
        assert spec["indices"] is spec["gain"] is spec["offset"] is None
    values = binding()
    with torch.no_grad():
        values["model.whole"].zero_()
        torch.testing.assert_close(values["model.part"], weight.flatten()[2:5])
        values["model.part"].fill_(-1.)
        torch.testing.assert_close(weight.flatten(), torch.arange(6, dtype=torch.float32))
        weight.add_(2.)
    updated = binding()
    torch.testing.assert_close(updated["model.whole"], weight.reshape(3, 2))
    torch.testing.assert_close(updated["model.part"], weight.flatten()[2:5])
    updated["model.part"].sum().backward()
    torch.testing.assert_close(weight.grad.flatten(), weight.new_tensor([0, 0, 1, 1, 1, 0]))


def test_affine_binding_matches_gather_and_gradients():
    a = torch.nn.Parameter(torch.arange(6, dtype=torch.float32).view(3, 2).T)
    b = torch.nn.Parameter(torch.arange(6, 10, dtype=torch.float32))
    gain = torch.ones(2, dtype=torch.float32, requires_grad=True)
    offset = torch.zeros(2, dtype=torch.float32, requires_grad=True)
    specs = {
        "gain": _spec([7, 8], [2., -1.]),
        "shift": _spec([1, 2], offset=3.),
        "permutation": _spec([5, 0, 2, 2]),
        "mixed": _spec([4, 6], [3., -2.], 1.),
        "constant": _spec([0, 1], 0., 4.),
        "live": _spec([0, 1], gain, offset),
    }
    binding = LocalBinding([("a", a), ("b", b)], {"target": specs})
    assert binding.specs["gain"]["span"] == (1, 2)
    assert binding.specs["permutation"]["span"] is None
    assert binding.counts == {"local": 4, "constant": 1, "fallback": 1}
    result = binding()
    vector = torch.cat([a.flatten(), b])
    reference = {"model." + name: vector[spec["indices"]] * spec["gain"] + spec["offset"]
                 for name, spec in specs.items()}
    torch.testing.assert_close(result, reference)

    def gradients(values):
        return torch.autograd.grad(sum(x.square().sum() for x in values.values()), (a, b, gain, offset))

    torch.testing.assert_close(gradients(result), gradients(reference))
