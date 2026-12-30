"""Frozen inference layout maps preserve native FP32 linear transposes."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA inference kernel")


@pytest.mark.parametrize("nodes", [0, 1, 17, 129])
def test_frozen_linear_strides_and_native_reshape(nodes):
    from e3nn import o3
    from mace_ictc.interfaces.mh1_inference.frozen_linear import FrozenLinear
    from mace_ictc.interfaces.mh1_inference.packed_node import PackedLinear, PackedReshape
    from mace_ictc.models.fp32_policy import strict_fp32

    strict_fp32()
    torch.manual_seed(41)
    original = o3.Linear("7x0e + 7x1o + 7x2e", "5x0e + 5x1o + 5x2e").cuda().eval().requires_grad_(False)
    packed = PackedLinear(original, torch.empty(0, device="cuda"))
    fused = FrozenLinear(packed)
    reshape = PackedReshape(original.irreps_out)
    features = torch.randn(nodes, original.irreps_in.dim * 2, device="cuda")[:, ::2]
    expected = packed.apply_linear(features)
    actual = fused.apply_linear(features)
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=4e-6)
    native = fused.apply_native(features, reshape.description)
    torch.testing.assert_close(native, reshape(expected), atol=3e-6, rtol=4e-6)
    # Check both native memory layouts, independently of the forward map.
    cotangent = torch.randn(nodes, 5, 9, device="cuda")
    flat = cotangent.new_empty(nodes, original.irreps_out.dim)
    for off, angular, size in reshape.description[2]:
        flat[:, off:off+5*size].view(nodes, 5, size).copy_(cotangent[:, :, angular:angular+size])
    expected_adjoint = packed.apply_linear(flat, transpose=True)
    for gradient in (cotangent, cotangent.transpose(1,2).contiguous().transpose(1,2)):
        actual_adjoint = fused.apply_native(gradient, reshape.description, transpose=True)
        torch.testing.assert_close(actual_adjoint, expected_adjoint, atol=3e-6, rtol=4e-6)
    torch.testing.assert_close(fused.apply_linear(flat, transpose=True), expected_adjoint,
                               atol=3e-6, rtol=4e-6)
