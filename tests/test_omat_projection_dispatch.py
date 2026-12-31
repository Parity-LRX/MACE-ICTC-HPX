# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Dispatch and paged FP64 fallback for OMat training projections."""
from types import SimpleNamespace

import pytest
import torch

from mace_ictc.interfaces import omat_projection_tiles as tiles


def _weight(rows=512, columns=64):
    shape = (rows, columns)
    return SimpleNamespace(is_cuda=True, device=torch.device("cuda:2"), dtype=torch.float32,
                           ndim=2, shape=shape, size=shape.__getitem__)


@pytest.mark.parametrize("capability,ratio,expected", [
    ((7, 5), 2, False),
    ((8, 0), 2, True),
    ((8, 6), 64, False),
    ((8, 9), 64, False),
    ((9, 0), 2, True),
    ((10, 0), 2, True),
    ((10, 7), 4, True),
    ((12, 0), 64, False),
    ((13, 1), 2, True),
    ((13, 1), 0, False),
    ((13, 1), None, False),
])
def test_fp64_tiles_use_target_device_throughput(monkeypatch, capability, ratio, expected):
    weight = _weight()
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.version, "hip", None)

    def get_capability(device):
        assert device == weight.device
        return capability

    def get_ratio(index):
        assert capability >= (8, 0) and index == weight.device.index
        return ratio

    monkeypatch.setattr(torch.cuda, "get_device_capability", get_capability)
    monkeypatch.setattr(tiles, "_fp32_to_fp64_ratio", get_ratio)
    for rows in (512, 1280):
        assert tiles.supported(_weight(rows), 2048, 1366) is expected


def test_unsupported_workloads_skip_driver_query(monkeypatch):
    def unexpected(*args):
        pytest.fail("Invalid workload should skip the device query")

    monkeypatch.setattr(torch.cuda, "get_device_capability", unexpected)
    monkeypatch.setattr(tiles, "_fp32_to_fp64_ratio", unexpected)
    assert not tiles.supported(torch.empty(512, 64, device="cpu"), 2048, 8192)
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.version, "hip", None)
    assert not tiles.supported(_weight(), 2047, 8192)
    assert not tiles.supported(_weight(), 2048, 1365)
    assert not tiles.supported(_weight(1280), 280000, 8192)
    assert not tiles.supported(_weight(511), 2048, 8192)
    assert not tiles.supported(_weight(512, 63), 2048, 8192)
    weight = _weight()
    weight.dtype = torch.float64
    assert not tiles.supported(weight, 2048, 8192)
    monkeypatch.setattr(torch.version, "hip", "6.0")
    assert not tiles.supported(_weight(), 2048, 8192)


@pytest.mark.parametrize("failure", ["cuInit", "cuDeviceGet", "cuDeviceGetAttribute"])
def test_driver_query_failure_falls_back(monkeypatch, failure):
    import ctypes
    import sys

    driver = SimpleNamespace(cuInit=lambda *_: 0, cuDeviceGet=lambda *_: 0,
                             cuDeviceGetAttribute=lambda *_: 0)
    setattr(driver, failure, lambda *_: 1)
    loader = "WinDLL" if sys.platform == "win32" else "CDLL"
    monkeypatch.setattr(ctypes, loader, lambda *_: driver)
    # Bypass the cache so the mock cannot affect subsequent GPU tests.
    assert tiles._fp32_to_fp64_ratio.__wrapped__(0) is None


def test_cuda_projection_driver_and_paged_pullbacks(monkeypatch):
    if (not torch.cuda.is_available() or torch.version.hip
            or torch.cuda.get_device_capability() < (8, 0)):
        pytest.skip("Requires NVIDIA CUDA SM80+")
    from mace_ictc.interfaces.omat_radial_coefficients import hermite_project

    cells = 2049
    gen = torch.Generator(device="cuda").manual_seed(721)
    weight = torch.randn(512, 64, device="cuda", generator=gen, requires_grad=True)
    ratio = tiles._fp32_to_fp64_ratio(weight.device.index)
    assert tiles.supported(weight, cells, 1366) == (ratio is not None and 0 < ratio <= 4)

    # Exercise the slow-FP64 policy even on devices with fast native MMA.
    monkeypatch.setattr(tiles, "_fp32_to_fp64_ratio", lambda index: 64)
    monkeypatch.setattr(tiles, "extension", lambda: pytest.fail("Unexpected FP64 MMA dispatch"))
    lo = torch.arange(cells, device="cuda")
    jets = tuple(torch.randn(cells + 1, 64, device="cuda", dtype=torch.float64,
                             generator=gen, requires_grad=True) for _ in range(3))
    inv = torch.randn(6, 6, device="cuda", dtype=torch.float64, generator=gen)
    args = jets, weight, lo, lo + 1, inv
    budget = 1366 * 6 * weight.size(0) * 8
    expected = hermite_project(*args, chunk_bytes=budget)
    result = hermite_project(*args, chunk_bytes=budget, accelerated=True)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    gradient = torch.randn(result.shape, device="cuda", generator=gen)
    actual = torch.autograd.grad(result, (*jets, weight), gradient)
    reference = torch.autograd.grad(expected, (*jets, weight), gradient)
    for left, right in zip(actual, reference, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
