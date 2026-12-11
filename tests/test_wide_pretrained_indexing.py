"""Address-boundary checks for the OMat/MH-1 first-layer representations."""
import gc

import pytest
import torch

from mace_ictc.models.indexing import wide_offsets


def _cuda_memory():
    if not torch.cuda.is_available():
        pytest.skip('CUDA required')
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 18*1024**3:
        pytest.skip('18 GiB free GPU memory required')


def test_species_moments_store_past_signed_int32_element_limit():
    _cuda_memory()
    from mace_ictc.models.periodic.moments import _moments

    magnetic, species, radial = 16, 32, 64
    nodes = 2**31//(magnetic*species*radial)+1
    output = torch.empty((nodes, magnetic, species, radial), device='cuda')
    pointer = torch.zeros(nodes+1, dtype=torch.int64, device='cuda')
    arcs = torch.empty(0, dtype=torch.int64, device='cuda')
    types = torch.empty(0, dtype=torch.int32, device='cuda')
    angular = torch.zeros((1, magnetic), device='cuda')
    h = torch.zeros((1, radial), device='cuda')
    output[-1].fill_(float('nan'))
    assert output.numel()>2**31 and wide_offsets(output)
    _moments[(nodes, species)](h, angular, pointer, arcs, types, output,
        species, magnetic, 0, WIDE=wide_offsets(output), num_warps=4)
    torch.cuda.synchronize()
    assert bool((output[-1]==0).all())


def test_mh1_radial_lookup_reads_past_signed_int32_coefficient_limit():
    _cuda_memory()
    from mace_ictc.interfaces.mh1_inference.paged import _lookup

    intervals, width = 512, 128
    pair = 2**31//(intervals*6*width)
    start = (pair*intervals+intervals-1)*6*width
    coefficients = torch.empty(start+6*width, device='cuda')
    coefficients[start:].zero_()
    coefficients[start:start+width].fill_(3.)
    radius = torch.tensor([float(intervals-1)], device='cuda')
    pairs = torch.tensor([pair], dtype=torch.int32, device='cuda')
    output = torch.full((width,),float('nan'),device='cuda')
    derivative = torch.empty_like(output)
    assert start>2**31 and wide_offsets(coefficients)
    _lookup[(1,1)](radius,pairs,coefficients,output,derivative,1,0.,1.,1024.,
        intervals,width,width,True,16,WIDE=wide_offsets(coefficients,output),num_warps=4)
    torch.cuda.synchronize()
    assert bool((output==3.).all())
    assert bool((derivative==0.).all())


def test_live_radial_first_and_second_adjoint_cross_int32_feature_offset():
    _cuda_memory()
    from mace_ictc.models.periodic.live_radial import _LiveValues

    edges=2**31//64+1
    radius=torch.zeros(edges,device='cuda',requires_grad=True)
    interval=torch.zeros(edges,device='cuda',dtype=torch.int32)
    coefficients=torch.zeros((1,6,64),device='cuda')
    coefficients[:,1].fill_(1.)
    values=_LiveValues.apply(radius,interval,coefficients)
    cotangent=torch.zeros_like(values)
    cotangent[-1].fill_(1.)
    assert values.numel()>2**31
    first,=torch.autograd.grad(values,radius,cotangent,create_graph=True)
    second,=torch.autograd.grad(first.sum(),radius)
    torch.cuda.synchronize()
    assert bool((values[-1]==0.).all())
    assert first[0].item()==0. and first[-1].item()==64.
    assert second[0].item()==0. and second[-1].item()==0.
