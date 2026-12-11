"""Large-address regressions; GPU cases need 18 GiB free and run in batch."""
import gc

import pytest
import torch

from mace_ictc.models.indexing import wide_offsets


def test_offset_policy_uses_view_span_and_padded_rows():
    assert not wide_offsets(torch.empty((23328, 2048), device='meta'))
    assert wide_offsets(torch.empty((2097153, 1024), device='meta'))
    backing = torch.empty((10_000_000, 512), device='meta')
    assert wide_offsets(backing)
    # Kernel pointers start at the view, even if the view starts past 4 GiB.
    assert not wide_offsets(backing[-16:])
    assert wide_offsets(torch.empty((2, 2**30), device='meta')[:, :2])
    assert not wide_offsets(torch.empty((0, 2**40), device='meta'))


def _large_cuda():
    if not torch.cuda.is_available():
        pytest.skip('CUDA required')
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 18*1024**3:
        pytest.skip('18 GiB free GPU memory required')


def test_first_message_writes_beyond_signed_int32_element_offset():
    _large_cuda()
    import triton
    from mace_ictc.models.periodic.frozen_inference import _first_message

    channels, degree = 64, 3
    width = channels*(degree+1)**2
    nodes = 2**31//width+1
    output = torch.empty((nodes, width), device='cuda')
    pointer = torch.zeros(nodes+1, dtype=torch.int64, device='cuda')
    pointer[-1] = 1
    arcs = torch.zeros(1, dtype=torch.int64, device='cuda')
    types = torch.zeros(nodes, dtype=torch.int64, device='cuda')
    interval = torch.zeros(1, dtype=torch.int32, device='cuda')
    coordinate = torch.zeros(1, device='cuda')
    harmonics = torch.ones((1, (degree+1)**2), device='cuda')
    table = torch.ones((degree+1)*channels, device='cuda')
    output[0].fill_(float('nan'))
    output[-1].fill_(float('nan'))
    assert output.numel() > 2**31 and wide_offsets(output)
    _first_message[(nodes, triton.cdiv(channels, 32), degree+1)](
        table, coordinate, interval, harmonics, pointer, arcs, arcs, arcs, types, output,
        channels, (degree+1)**2, 1, 1, 0, degree, 32, True, WIDE=wide_offsets(output), num_warps=4)
    torch.cuda.synchronize()
    assert torch.equal(output[0], torch.zeros_like(output[0]))
    assert torch.equal(output[-2], torch.zeros_like(output[-2]))
    assert torch.equal(output[-1], torch.ones_like(output[-1]))


def test_channel_map_reads_beyond_signed_int32_element_offset():
    _large_cuda()
    from mace_ictc.models.periodic.frozen_inference import _channel_map

    nodes, stride = 2**21+1, 1024
    x = torch.empty((nodes, stride), device='cuda')
    x[:, -1].fill_(3.0)
    y = torch.empty((nodes, 1), device='cuda')
    weights = torch.ones(1, device='cuda')
    index = torch.zeros(1, dtype=torch.int64, device='cuda')
    parts = (stride-1, 0, 1, 1, 1, 0)
    _channel_map[((nodes+15)//16, 1, 1)](x, weights, weights, index, y, nodes, nodes,
        parts, 1, stride, 1, 0, 0, False, 16, 32, 32, WIDE=wide_offsets(x,y), num_warps=4)
    torch.cuda.synchronize()
    assert bool((y==3.0).all())


def test_native_sequence_rebinds_view_beyond_four_gibibytes():
    _large_cuda()
    from mace_ictc.models.periodic.frozen_inference import _zero_bytes
    from mace_ictc.models.periodic.native_launch import Launches, launch, supported

    if not supported():
        pytest.skip('Native launch sequence requires supported Triton')
    offset = 2**32+128
    original = torch.empty(offset+32, dtype=torch.uint8, device='cuda')
    replacement = torch.empty_like(original)
    original[offset:offset+8].fill_(77)
    replacement[offset:offset+8].fill_(123)
    recorder = Launches()
    recorder.bindings = (original,)
    launch(_zero_bytes, (1,), original[offset:offset+8], 8, 64, False, recorder=recorder, num_warps=1)
    sequence = recorder.compile()
    sequence.submit((replacement.data_ptr(),), torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    assert bool((original[offset:offset+8]==77).all())
    assert bool((replacement[offset:offset+8]==0).all())
