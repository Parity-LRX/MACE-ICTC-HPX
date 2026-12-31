# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""The one-frame training order must not change a reusable paired list."""
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")
from mace_ictc.hp.periodic_graph import PeriodicGraph
from mace_ictc.hp.training_frame import Frame, directed, supports


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA training frame")


def _fixture():
    n = 8192
    device = torch.device("cuda", torch.cuda.current_device())
    row = torch.arange(n, device=device)
    order = row * 257 % n
    positions = torch.zeros(n, 3, device=device)
    positions[order, 0] = row.float() * 0.125
    numbers = (row % 89 + 1).long()
    groups = torch.zeros_like(row)
    step = torch.arange(1, 17, device=device)
    dest = row[:, None] + step[None, :]
    src = torch.cat((order.repeat_interleave(16), row, row))
    dst = torch.cat((order[dest.flatten() % n], row, row))
    units = torch.zeros(len(src), 3, device=device, dtype=torch.int32)
    units[:16*n, 0] = dest.flatten() // n
    units[16*n:17*n, 1] = 1
    units[17*n:, 2] = 1
    cell = torch.diag(positions.new_tensor([1024., 6., 12.]))[None]
    model = SimpleNamespace(channels=64, ictd_fix_edge_lmax=3, max_radius=6.,
                            interactions=(None, SimpleNamespace(input_lmax=1)))
    spec = dict(joint_adjoint=True, fp64_training=True, live_gate_degree=5)
    plan = SimpleNamespace(_device=device, model=model, _accelerated_training=True,
                           _species_linear_schedule="batched", _spec=spec,
                           _radial=SimpleNamespace(cutoff=6., lower=.05, intervals=128))
    return plan, positions, cell, (numbers,groups,torch.cat((src,dst)),torch.cat((dst,src)),
                                   torch.cat((units,-units)))


def test_pairing_remains_reusable_and_periodic_images_change_each_frame():
    plan, pos, cell, args = _fixture()
    graph = PeriodicGraph.from_training_directed(*args, device=pos.device)
    n = len(pos)
    assert graph.num_bonds == 18*n
    for length, retained in ((6.,17*n), (6.1,16*n), (5.9,17*n)):
        cell[0,1,1] = length
        frame = directed(plan, pos, cell, *args, device=pos.device)
        assert isinstance(frame, Frame)
        assert frame.graph.num_bonds == retained
        assert torch.equal(frame.graph._numbers[frame.rank], args[0])
        assert torch.equal(frame.positions[frame.rank], pos)
        assert not torch.equal(frame.rank, torch.arange(n,device=pos.device))
        before = graph._vectors(pos,cell,fp64=True).norm(dim=1)
        actual = frame.graph._vectors(frame.positions,cell,fp64=True).norm(dim=1)
        assert torch.equal(before[before<=6.].sort().values,actual.sort().values)
        assert graph.num_bonds == 18*n

        def evaluate(g,p,c,create_graph):
            assert create_graph and g is frame.graph and c is cell
            return dict(energy=p.double().sum(),forces=p*2,atomic_energy=g._numbers.double())

        values=frame.evaluate(SimpleNamespace(energy_and_forces=evaluate),cell)
        assert torch.equal(values["forces"],pos*2)
        assert torch.equal(values["atomic_energy"],args[0].double())


def test_frame_preserves_validation_and_unsupported_fallback():
    plan, pos, cell, args = _fixture()
    for inputs in (args[:-1]+(args[-1][:-1],), tuple(v[:-1] if i>=2 else v for i,v in enumerate(args))):
        with pytest.raises(ValueError):
            directed(plan,pos,cell,*inputs,device=pos.device)
    for p,c in ((pos,cell.repeat(2,1,1)), (pos,cell*0), (pos.clone().requires_grad_(),cell)):
        assert type(directed(plan,p,c,*args,device=p.device)) is PeriodicGraph
    assert supports(plan) == (not torch.version.hip and torch.cuda.get_device_capability(pos.device) >= (8, 0))
    for field, value in (("channels",65),("channels",128),("ictd_fix_edge_lmax",2),
                         ("interactions",(None,None,None)),("max_radius",7.)):
        old=getattr(plan.model,field)
        setattr(plan.model,field,value)
        assert not supports(plan)
        setattr(plan.model,field,old)
    plan.model.interactions[1].input_lmax=3
    assert not supports(plan)
    plan.model.interactions[1].input_lmax=1
    plan._radial.intervals=512
    assert not supports(plan)
