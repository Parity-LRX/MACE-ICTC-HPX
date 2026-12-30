# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
from types import SimpleNamespace

import pytest
import torch


pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip,
                                 reason="OMat training kernels require CUDA")


@pytest.fixture(autouse=True)
def strict_cuda():
    from mace_ictc.models.fp32_policy import strict_fp32
    precision=torch.get_float32_matmul_precision()
    cudnn=torch.backends.cudnn.allow_tf32
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(2718)
        strict_fp32()
        try:
            yield
        finally:
            torch.set_float32_matmul_precision(precision)
            torch.backends.cudnn.allow_tf32=cudnn


def _rand(*shape, dtype=torch.float32, scale=.05):
    return (torch.randn(shape, device="cuda", dtype=dtype)*scale).requires_grad_()


@pytest.mark.parametrize("out_width", [512,1280])
def test_native_fp64_tiles_and_endpoint_weight_pullbacks(out_width):
    from mace_ictc.interfaces.omat_projection_tiles import supported, extension
    from mace_ictc.interfaces.omat_radial_coefficients import hermite_project

    cells = 2051
    lo = torch.arange(cells, device="cuda")
    hi = lo + 1
    jets = tuple(_rand(cells+1,64,dtype=torch.float64) for _ in range(3))
    weight = _rand(out_width,64)
    inv = _rand(6,6,dtype=torch.float64,scale=1.).detach()
    assert not supported(weight, 699041, 16384)
    assert not supported(weight, cells, 1024)
    assert not supported(weight[:511], cells, 8192)
    if not supported(weight, cells, 8192):
        pytest.skip("No native double-precision tensor-core dispatch on this device")
    expected = hermite_project(jets,weight,lo,hi,inv)
    actual = hermite_project(jets,weight,lo,hi,inv,accelerated=True)
    torch.testing.assert_close(actual,expected,rtol=1.e-6,atol=1.e-7)
    g = torch.randn_like(actual)
    left = torch.autograd.grad(actual, (*jets,weight), g)
    right = torch.autograd.grad(expected, (*jets,weight), g)
    for i,(a,b) in enumerate(zip(left,right,strict=True)):
        tol = 5.e-11 if i<3 else 2.e-6
        torch.testing.assert_close(a,b,rtol=tol,atol=tol)
    with pytest.raises(RuntimeError):
        extension().gemm(jets[0],weight.double(),actual[:1],0)
    with pytest.raises(RuntimeError):
        extension().gemm(jets[0],weight.double(),actual.new_empty(out_width,cells+1),0)
    with pytest.raises(RuntimeError):
        extension().gemm(jets[0].float(),weight.double(),actual.new_empty(cells+1,out_width),0)


@pytest.mark.parametrize("degree",[False,True])
def test_scale_permutation_and_mixed_derivatives(degree):
    from mace_ictc.interfaces.omat_message_scale import scale, unpack

    x,a = _rand(37,2048),_rand(37,1)
    v = _rand(*x.shape)
    actual = scale(x,a,degree)
    expected = (unpack(x) if degree else x)*a
    torch.testing.assert_close(actual,expected)
    left = torch.autograd.grad(actual,(x,a),v,create_graph=True)
    right = torch.autograd.grad(expected,(x,a),v,create_graph=True)
    for l,r in zip(left,right,strict=True):
        torch.testing.assert_close(l,r,rtol=1.e-5,atol=1.e-6)
    for keep in ((0,1),(0,),(1,)):
        tangent = [_rand(*left[i].shape) for i in keep]
        def mixed(values):
            return torch.autograd.grad([values[i] for i in keep],(x,a,v),tangent,
                                         allow_unused=True,retain_graph=True)
        for l,r in zip(mixed(left),mixed(right),strict=True):
            torch.testing.assert_close(l,r,rtol=2.e-5,atol=2.e-6)


def _messages(mask_all):
    from mace_ictc.interfaces import omat_l0
    from mace_ictc.models.packed_species import PackedSpeciesRows
    n, e, c = 211,131,128
    ids = torch.tensor([0,4,6],device="cuda")
    types = ids[torch.arange(n,device="cuda")%3]
    rows = PackedSpeciesRows([(int(z),torch.where(types==z)[0]) for z in ids],n)
    s=torch.randint(n,(e,),device="cuda")
    d=torch.randint(n,(e,),device="cuda")
    d[:4]=s[:4]
    graph=SimpleNamespace(_source=s,_receiver=d)
    destinations=torch.stack((d,s),1).flatten()
    arcs=destinations.argsort(stable=True)
    ptr=torch.cat((s.new_zeros(1),destinations.bincount(minlength=n).cumsum(0)))
    index=torch.randint(0,5,(e,),device="cuda",dtype=torch.int32)
    index[::1 if mask_all else 11]=-1
    h=_rand(e,16,scale=.5).clone()
    r=_rand(e,scale=.3).clone()
    bank=_rand(5,6,4*c)
    embed=_rand(7,c,scale=1.)
    weights={str(i):_rand(c,c) for i in range(4)}
    selectors={str(i):_rand(7,c,c) for i in range(4)}
    layer=SimpleNamespace(message_linear=SimpleNamespace(weights=weights),
                          message_selector=SimpleNamespace(weights=selectors),avg_num_neighbors=3.5)
    x=embed[types]
    folded,ordered=omat_l0.project(x,layer,rows,bank,index,graph)
    assert torch.equal(ordered<0,(index<0).repeat_interleave(2))
    result=omat_l0.Message.apply(h,r,folded,ordered,s,d,ptr,arcs)
    rows=bank[index.long().clamp_min(0)]
    values=rows[:,5]
    for i in reversed(range(5)):
        values=values*r[:,None]+rows[:,i]
    values=values.reshape(e,4,c)*(index>=0)[:,None,None]
    blocks=[]
    for i in range(4):
        a=h[:,i*i:(i+1)**2,None]*values[:,i,None,:]
        y=h.new_zeros(n,2*i+1,c).index_add(0,d,a*x[s,None,:]).index_add(0,s,(-1)**i*a*x[d,None,:])
        weight=(selectors[str(i)] @ weights[str(i)])/layer.avg_num_neighbors
        blocks.append(torch.bmm(y,weight[types].transpose(1,2)))
    ref=torch.cat(blocks,1).flatten(1)
    return result,ref,(h,r),(bank,embed,*weights.values(),*selectors.values()),folded


@pytest.mark.parametrize("mask_all",[False,True])
def test_ordered_projection_asymmetric_pairs_inactive_and_joint_loss(mask_all):
    result,ref,geo,params,_=_messages(mask_all)
    torch.testing.assert_close(result,ref,rtol=1.e-5,atol=2.e-7)
    v=_rand(*result.shape,scale=.5)
    directions=tuple(torch.randn_like(x) for x in geo)
    def evaluate(y):
        energy=(v*torch.sin(y)+.3*y.square()).sum()
        first=torch.autograd.grad(energy,geo,create_graph=True)
        loss=sum((g*t).sum() for g,t in zip(first,directions,strict=True))+.1*energy
        grads=torch.autograd.grad(loss,params,retain_graph=True)
        return *first,*grads
    for a,b in zip(evaluate(result),evaluate(ref),strict=True):
        torch.testing.assert_close(a,b,rtol=3.e-5,atol=2.e-6)


def test_parameter_only_double_backward_and_full_vjp():
    result,ref,geo,params,folded=_messages(False)
    v=_rand(*result.shape,scale=.5)
    def pass_one(y):
        return torch.autograd.grad((y*v).sum(),geo+params,retain_graph=True)
    for a,b in zip(pass_one(result),pass_one(ref),strict=True):
        torch.testing.assert_close(a,b,rtol=3.e-5,atol=2.e-6)
    g = torch.autograd.grad((v*result).sum(),folded,create_graph=True)[0]
    tg = torch.autograd.grad((g*folded.detach()).sum(),v)[0]
    torch.testing.assert_close(tg,result,rtol=1.e-5,atol=2.e-7)


@pytest.mark.parametrize("direct",[False,True])
@pytest.mark.parametrize("nonlinear",[False,True])
def test_replayed_and_joined_geometry_vjps(direct,nonlinear):
    """Two force cotangents can share one direct VJP in the same engine task."""
    result,ref,geo,params,_=_messages(False)
    v,w=_rand(*result.shape),_rand(*result.shape)
    th,tr=(torch.randn_like(x) for x in geo)

    def losses(y):
        term=torch.sin(y) if nonlinear else y
        f=(v*term).sum()
        g=(w*term).sum()
        h=torch.autograd.grad(f,geo,create_graph=True,retain_graph=True)[0]
        r=torch.autograd.grad(g,geo,create_graph=True,retain_graph=True)[1]
        return (h*th).sum(),(r*tr).sum(),.2*f if direct else 0.

    left,right=losses(result),losses(ref)
    for a,b in ((1.,1.),(1.,0.),(-.75,2.),(1.,1.)):
        def evaluate(t):
            return torch.autograd.grad(a*t[0]+b*t[1]+t[2],params,retain_graph=True)
        for x,y in zip(evaluate(left),evaluate(right),strict=True):
            torch.testing.assert_close(x,y,rtol=3.e-5,atol=2.e-6)
        assert not result.grad_fn.state


def test_source_is_canonical_and_scalar():
    from mace_ictc.interfaces.omat_l0 import canonical_source
    assert not canonical_source(SimpleNamespace())
