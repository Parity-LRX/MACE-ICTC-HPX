# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""The training GPU matcher preserves every canonical bond and CSR code."""
import pytest
import torch

from mace_ictc.hp.periodic_graph import PeriodicGraph

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA pairing")


def directed():
    gen = torch.Generator().manual_seed(19004)
    n = 96
    z = torch.arange(n) % 89 + 1
    batch = (torch.arange(n) // (n // 2)) * 2
    i, j = torch.triu_indices(n, n, 1)
    ok = batch[i] == batch[j]
    i,j=i[ok],j[ok]
    # Distinct periodic copies including self images on x, y, z.
    x=torch.tensor([0,0,0,1,1,1])
    y=torch.tensor([0,0,0,2,2,2])
    shifts=torch.tensor([[1,-1,3],[0,1,-1],[0,0,3],[0,0,0],[1,1,3],[-1,-1,3]])
    src,dst=torch.cat((x,i)),torch.cat((y,j))
    unit=torch.randint(-3,4,(len(i),3),generator=gen)
    unit[(i==1)&(j==2)] = torch.tensor([4,4,-1])
    unit=torch.cat((shifts,unit))
    permutation=torch.randperm(2*len(src),generator=gen)
    return [z,batch,torch.cat((src,dst))[permutation],torch.cat((dst,src))[permutation],
            torch.cat((unit,-unit))[permutation].float()]


def check(graph, expected):
    for field in ("_numbers","_batch","_source","_receiver","_lattice","_bond_batch",
                  "_incidences","_pointer","_sender_type","_node_type"):
        actual, ref = getattr(graph,field), getattr(expected,field)
        if ref is None:
            assert actual is None
        else:
            assert actual.dtype == ref.dtype and torch.equal(actual,ref)
    assert graph._species == expected._species and graph._min_cells == expected._min_cells
    assert all(torch.equal(a,b) for a,b in zip(graph._species_rows,expected._species_rows,strict=True))


@pytest.mark.parametrize("place", ["cpu","cuda"])
def test_training_pairing_full(place,monkeypatch):
    data = [v.to(place) for v in directed()]
    ref = PeriodicGraph.from_directed(*data,device="cuda")
    def reject(*args,**kwargs):
        raise AssertionError("unexpected host pairing")
    monkeypatch.setattr(PeriodicGraph,"from_directed",reject)
    graph = PeriodicGraph.from_training_directed(*data,device="cuda")
    for v in data:
        v.zero_()
    check(graph,ref)


@pytest.mark.parametrize("fault", ["duplicate","orphan","odd","fractional","nonfinite","overflow",
                                   "negative","bad_index","cross_batch","self_zero"])
def test_training_pairing_reject(fault):
    z,b,s,d,t=directed()
    if fault=="duplicate":
        s,d,t=(torch.cat((v,v[:1],v[:1])) for v in (s,d,t))
    elif fault=="orphan":t[0,2]+=1
    elif fault=="odd":s,d,t=s[:-1],d[:-1],t[:-1]
    elif fault=="fractional":t[0,0]=.5
    elif fault=="nonfinite":t[0,1]=float("nan")
    elif fault=="overflow":t[0,1]=2**31
    elif fault=="negative":z[0]=-1
    elif fault=="bad_index":d[0]=len(z)
    elif fault=="cross_batch":s[0]=0;d[0]=len(z)-1
    else:s[0]=d[0];t[0].zero_()
    for fn in (PeriodicGraph.from_directed,PeriodicGraph.from_training_directed):
        with pytest.raises(ValueError):
            fn(z,b,s,d,t,device="cuda")


def test_training_pairing_fallback():
    z,b,s,d,t=directed()
    for adjust in (False,True):
        if adjust:
            t[:,0]*=1024.
        args=(z,b,s,d,t) if adjust else (z,b,s[:0],d[:0],t[:0])
        check(PeriodicGraph.from_training_directed(*args,device="cuda"),
              PeriodicGraph.from_directed(*args,device="cuda"))
