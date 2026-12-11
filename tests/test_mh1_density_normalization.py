"""Mixed derivatives of the live MH-1 density normalization."""
import pytest
import torch

pytest.importorskip('triton')
pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')

from mace_ictc.interfaces.mh1_training.density_normalization import normalize_message


@pytest.mark.parametrize('width',[19,1025])
@pytest.mark.parametrize('selected',[(0,),(1,),(2,),(0,1,2,3,4)])
def test_first_and_mixed_adjoint_with_live_denominator(width,selected):
    torch.manual_seed(2411)
    values=(torch.randn(7,width,device='cuda')*.1,torch.rand(7,1,device='cuda'),
            torch.randn(7,width,device='cuda')*.1,torch.tensor(.6,device='cuda'),
            torch.tensor(.8,device='cuda'))
    directions=tuple(torch.randn_like(x)*.1 for x in values)
    def evaluate(fused):
        inputs=tuple(x.detach().requires_grad_(True) for x in values)
        x,rho,res,beta,alpha=inputs
        d=rho*beta+alpha
        out=normalize_message(x,d,res) if fused else x/d+res
        gradient=torch.autograd.grad(out.sin().square().mean(),inputs,create_graph=True)
        second=torch.autograd.grad(sum((gradient[i]*directions[i]).sum() for i in selected),
                                   inputs,allow_unused=True)
        return (out,*gradient,*(torch.zeros_like(x) if g is None else g for x,g in zip(inputs,second)))
    for actual,expected in zip(evaluate(True),evaluate(False)):
        torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-6)


def test_fp64_gradcheck_and_gradgradcheck():
    torch.manual_seed(2411)
    inputs=(torch.randn(2,3,device='cuda',dtype=torch.float64,requires_grad=True),
            (torch.rand(2,1,device='cuda',dtype=torch.float64)+.7).requires_grad_(),
            torch.randn(2,3,device='cuda',dtype=torch.float64,requires_grad=True))
    assert torch.autograd.gradcheck(normalize_message,inputs)
    assert torch.autograd.gradgradcheck(normalize_message,inputs)
