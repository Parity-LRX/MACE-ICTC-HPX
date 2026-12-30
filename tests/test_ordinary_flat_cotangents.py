# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Two force cotangents and a direct loss may share one SC forward."""
import pytest
import torch

pytest.importorskip("triton")
from mace_ictc.models.flat_species_circuit import flat_species_circuit

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA species circuit")


def _identity(n):
    return tuple(tuple(float(i==j) for i in range(n)) for j in range(n))


def _assert_equal(actual, expected):
    budget = 32 * torch.finfo(torch.float32).eps * max(1., expected.detach().abs().max().item())
    torch.testing.assert_close(actual,expected,rtol=0.,atol=budget)


@pytest.mark.parametrize("nonlinear", [False,True])
@pytest.mark.parametrize("direct", [False,True])
def test_ordinary_flat_replayed_combined_cotangents(nonlinear,direct):
    # A pair prefix, a repeated coordinate, and first/second-order identity paths.
    plan = dict(input_size=4,
                pair=dict(sizes=(4,4,1,2),entries=((0,1,0,0,.75),(1,1,0,1,-.5))),
                final=dict(sizes=(6,5,4,4),entries=((0,2,0,0,1.),(1,0,1,1,1.),
                                                    (2,3,2,2,1.),(5,4,3,3,1.))),
                q=torch.eye(4,device="cuda"),qout=[torch.eye(k,device="cuda") for k in (1,3)],
                basis_input=_identity(4),basis_output=(_identity(1),_identity(3)),sizes=[1,3])
    n,c = 8193,64
    generator=torch.Generator(device="cuda").manual_seed(4512)
    def random(*shape):
        return (torch.randn(shape,device="cuda",generator=generator)*.05).requires_grad_()
    x=random(n,c*4)
    bank=random(5,4,c).transpose(1,2)
    index=torch.arange(n,device="cuda")%3
    y=flat_species_circuit(x,bank,index,plan)
    a=x[:,:c]
    b,d,e=x[:,c:].reshape(n,c,3).unbind(-1)
    weights=bank[index]
    ref=torch.cat((.75*a*b*d*weights[:,:,0],
                   torch.stack((-.5*b*b*a*weights[:,:,1],a*e*weights[:,:,2],e*weights[:,:,3]),-1).flatten(1)),1)
    _assert_equal(y,ref)
    v,w,dx,dz=(random(n,c*4) for _ in range(4))
    def branches(value):
        mapped = value.sin() if nonlinear else value
        f=(v*mapped).sum()
        g=(w*mapped).sum()
        h,=torch.autograd.grad(f,x,create_graph=True,retain_graph=True)
        r,=torch.autograd.grad(g,x,create_graph=True,retain_graph=True)
        return (h*dx).sum(), (r*dz).sum(), .2*f if direct else 0.
    actual, expected = branches(y),branches(ref)
    def run(parts,targets,a,b):
        return torch.autograd.grad(a*parts[0]+b*parts[1]+parts[2],targets,retain_graph=True)
    for targets in ((x,bank),(bank,), (x,)):
        for alpha,beta in ((1.,1.),(0.,1.),(-.5,1.25),(1.,1.)):
            for value,reference in zip(run(actual,targets,alpha,beta),run(expected,targets,alpha,beta),strict=True):
                _assert_equal(value,reference)
