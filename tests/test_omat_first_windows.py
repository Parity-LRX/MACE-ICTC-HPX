# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Bounded OMat first moments against full sender and incidence references."""
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")
from mace_ictc.hp.periodic_graph import PeriodicGraph
from mace_ictc.interfaces import omat_first_bonds as bonds
from mace_ictc.interfaces import omat_first_windows as windows
from mace_ictc.interfaces.layer_prefix import half_prefix
from mace_ictc.interfaces.omat_grouped_moments import _extension
from mace_ictc.interfaces.omat_moments import first_message
from mace_ictc.interfaces.omat_table import _live_first_windows
from mace_ictc.models.fp32_policy import strict_fp32


ODD = 0xfe0e


@pytest.mark.parametrize("species", [4, 9, 89, 120, 100003])
def test_workspace_depends_on_window_not_vocabulary(species):
    size = windows.window_size(100000, 8192, species, 128, 128 << 20)
    assert 0 < size.rows <= 8192 and 0 < size.senders < species
    assert size.workspace_bytes <= size.budget_bytes
    assert size.workspace_bytes == size.rows * (8 + 4*(23*128 + 16*64*size.senders))
    assert windows.window_size(13, 80, 9, 128, 256 << 20).senders == 9


def test_window_budget_and_small_species(monkeypatch):
    with pytest.raises(ValueError, match="too small"):
        windows.window_size(1, 1, 89, 128, 1)
    monkeypatch.delenv("HPX_OMAT_FIRST_WINDOWS", raising=False)
    graph = SimpleNamespace(num_atoms=64, _species=(3,15,16))
    assert not windows.enabled(graph)
    graph._species += (30,)
    assert windows.enabled(graph)
    monkeypatch.setenv("HPX_OMAT_FIRST_WINDOWS", "0")
    assert not windows.enabled(graph)
    monkeypatch.setenv("HPX_OMAT_FIRST_WINDOWS", "2")
    with pytest.raises(ValueError):
        windows.enabled(graph)


@pytest.mark.parametrize("active,page,species", [
    (0, 8192, 4), (1, 8192, 4), (103, 8192, 4), (94080, 8192, 4),
    (94080, 8192, 8), (94080, 32768, 89), (128, 17, 113),
])
def test_table_borrows_only_legacy_moment_page(active, page, species):
    size = windows.bounded_size(active, page, species, 128, 256 << 20)
    assert size.budget_bytes == min(256 << 20, 4*min(active, page)*16*64*species)
    assert size.workspace_bytes <= size.budget_bytes
    if active == 0:
        assert (size.rows, size.senders, size.workspace_bytes) == (0, 0, 0)
    else:
        assert 0 < size.rows <= min(active, page)
        assert 0 < size.senders <= species
        if species == 4:
            assert size.senders == 1


@pytest.mark.parametrize("species", [4, 8, 9, 32, 89])
@pytest.mark.parametrize("gate_bytes", [None, 64 << 20])
def test_local_sender_span_reuses_admitted_loan(monkeypatch, species, gate_bytes):
    from mace_ictc.interfaces import frozen_policy

    n, page, c = 94080, 32768, 128
    graph = SimpleNamespace(num_atoms=n, _species=tuple(range(species)), _frozen_local=True)
    size = windows.bounded_size(n, page, species, c, 256 << 20, gate_bytes=gate_bytes)
    assert size.senders == 1
    monkeypatch.setenv("HPX_OMAT_FIRST_SENDER_SPAN", "8")
    settings = frozen_policy.resolve("omat", eligible=True).snapshot()
    monkeypatch.setenv("HPX_OMAT_FIRST_SENDER_SPAN", "0")
    assert windows._local_window(graph, n, c, size) is size
    with frozen_policy.scope(settings):
        local = windows._local_window(graph, n, c, size)
    assert local.senders == min(species, 8)
    assert 1024 <= local.rows < size.rows <= page
    assert local.budget_bytes == size.budget_bytes
    assert local.workspace_bytes == local.rows * (8 + 4*(23*c + 16*64*local.senders))
    assert local.workspace_bytes <= size.budget_bytes


def test_sender_span_preserves_short_pages_and_dynamic_prefix(monkeypatch):
    monkeypatch.setenv("HPX_OMAT_FIRST_SENDER_SPAN", "8")
    n, species, c = 94080, 8, 128
    graph = SimpleNamespace(num_atoms=n, _species=tuple(range(species)))
    small = windows.bounded_size(n, 997, species, c, 256 << 20)
    assert windows._local_window(graph, n, c, small) is small
    size = windows.bounded_size(n, 32768, species, c, 256 << 20)
    assert windows._local_window(graph, n-1, c, size) is size
    for field in (dict(_frozen_local=False), dict(_owned_nodes=n-1), dict(_capacity_layer_atoms=(n,n))):
        other = SimpleNamespace(**vars(graph), **field)
        assert windows._local_window(other, n, c, size) is size
    local = windows._local_window(graph, n, c, size)
    weights = (SimpleNamespace(size=lambda axis: c),)
    plan = windows.FirstWindows(graph, (), weights, ODD, local, table_loan=True, prefix_size=size)
    assert plan.for_prefix(n) is plan
    assert plan.for_prefix(n-1).size == size
    assert plan.for_prefix(113).size == windows.bounded_size(113, 32768, species, c, 256 << 20)
    assert plan.size == local


def test_sender_span_clamps_to_minimum_rows(monkeypatch):
    monkeypatch.setenv("HPX_OMAT_FIRST_SENDER_SPAN", "89")
    graph = SimpleNamespace(num_atoms=94080, _species=tuple(range(89)))
    budget = 1024 * (windows._fixed_bytes(128) + 3*windows._COLUMN_BYTES)
    size = windows.bounded_size(graph.num_atoms, 32768, 89, 128, budget)
    local = windows._local_window(graph, graph.num_atoms, 128, size)
    assert local == windows.FirstWindow(1024, 3, budget, budget)
    monkeypatch.setenv("HPX_OMAT_FIRST_SENDER_SPAN", "-1")
    with pytest.raises(ValueError, match="FIRST_SENDER_SPAN"):
        windows._local_window(graph, graph.num_atoms, 128, size)


@pytest.mark.parametrize("edges,old_width", [(0, 2048), (100, 2048), (2700000, 2048),
                                             (2700000, 1920), (2700000, 2500)])
def test_net_legacy_gate_loan(edges, old_width):
    spec = dict(page_edges=32768, gate=SimpleNamespace(size=lambda axis: 512),
                plan=dict(odim=old_width))
    loan = windows.gate_workspace(spec, 94080, 89, 128, edges)
    old = 4 * min(32768, edges) * 512
    weights = 4 * (4*128*64*89 + 84)
    extra = 4 * 94080 * max(0, 16*128 - old_width)
    assert loan == max(0, old-weights-extra)
    size = windows.bounded_size(94080, 8192, 89, 128, 256 << 20, gate_bytes=loan)
    if loan == 0:
        assert size is None
    else:
        assert size.workspace_bytes + weights + extra <= old
        assert size.budget_bytes == loan


def test_tiny_gate_chunk_keeps_direct_message_before_weight_construction(monkeypatch):
    monkeypatch.setenv("HPX_OMAT_FIRST_WINDOWS", "1")
    graph = SimpleNamespace(num_atoms=89, num_bonds=3000, _species=tuple(range(8)))
    first = SimpleNamespace(channels=128, fc=[SimpleNamespace(in_features=64)])
    core = SimpleNamespace(interactions=[first], ictd_fix_edge_lmax=3,
                           node_embedding=SimpleNamespace(weight=SimpleNamespace(size=lambda axis: 128)))
    spec = dict(page_edges=32, gate=SimpleNamespace(size=lambda axis: 512), plan=dict(odim=2048))
    owner = SimpleNamespace(graph=graph, model=SimpleNamespace(core=core), specs=[spec],
                            selection=dict(selected="live"))
    # Neither the model nor graph carries the tensors needed to build a bank.
    assert _live_first_windows(owner, 8192) is None


@pytest.mark.parametrize("mode", ["live", "hidden"])
@pytest.mark.parametrize("species,edges,cached,prefix,use_window", [
    (8, 2699340, False, False, True),
    (32, 2699340, False, False, False),
    (89, 2699340, False, False, False),
    (32, 9000000, True, False, False),
    (32, 9000000, False, False, True),
    (32, 2699340, True, True, True),
])
def test_default_live_cost_and_prefix(monkeypatch, mode, species, edges, cached, prefix, use_window):
    from mace_ictc.interfaces import omat_table
    from mace_ictc.interfaces.omat_inference import OMatInference

    monkeypatch.delenv("HPX_OMAT_FIRST_BOND_PAGES", raising=False)
    monkeypatch.delenv("HPX_OMAT_FIRST_WINDOWS", raising=False)
    graph = SimpleNamespace(num_atoms=94080, num_bonds=edges, _species=tuple(range(species)),
                            _model_species=lambda numbers: (None, None))
    first = SimpleNamespace(channels=128, fc=[SimpleNamespace(in_features=64)])
    core = SimpleNamespace(interactions=[first], ictd_fix_edge_lmax=3, atomic_numbers=None,
                           node_embedding=SimpleNamespace(weight=SimpleNamespace(size=lambda axis: 128)))
    spec = dict(page_edges=393216, gate=SimpleNamespace(size=lambda axis: 512),
                plan=dict(odim=2048), cache_gates=cached)
    owner = SimpleNamespace(graph=graph, model=SimpleNamespace(core=core,
        atomic_numbers=SimpleNamespace(numel=lambda: 89)), specs=[spec], selection=dict(selected=mode),
        bank=None, table_plan=None, live_plan=None, options=dict(bounded_workspace=not cached,
            moment_edge_schedule=None, page_edges=393216, node_page=8192))
    active = graph.num_atoms // 4 if prefix else graph.num_atoms
    view = SimpleNamespace(num_bonds=edges) if prefix else None
    monkeypatch.setattr(windows, "prefix_graph", lambda graph, view, active: view)
    def constants(core, elements):
        assert use_window, "legacy should not allocate first weights"
        return None, None, None
    marker = SimpleNamespace(size=windows.FirstWindow(1, 1, 1, 1), species=species)
    monkeypatch.setattr(omat_table, "_first_constants", constants)
    monkeypatch.setattr(windows, "prepare", lambda *args, **kwargs: marker)
    owner.unpaged_first_bonds = bonds.prepare(owner, active=active, view=view)
    assert owner.unpaged_first_bonds is None
    owner.unpaged_first_windows = _live_first_windows(owner, 8192, active=active, view=view)
    assert owner.unpaged_first_windows is (marker if use_window else None)
    diagnostics = OMatInference.diagnostics(owner)
    assert diagnostics["first_message"] == ("window" if use_window else "legacy")
    assert diagnostics["first_bond_page"] is None
    assert not diagnostics["window_fold"] and not diagnostics["receiver_order"]


def test_bond_pages_depend_on_moment_and_half_bond_work():
    def choose(z, edges=2699340, limit=None):
        return bonds.bond_page(94080,94080,edges,z,128,393216,limit)
    assert choose(8) is None
    for z in (32,89,120):
        plan = choose(z)
        assert plan.bond_macs < plan.moment_macs
        assert plan.workspace_bytes <= plan.budget_bytes == 4*393216*512
        assert plan.projection == "original" and plan.rows == 94080
    assert choose(32,edges=12_000_000) is None
    assert choose(32,edges=0) is None
    assert choose(89,limit=1) is None
    assert choose(89,limit=32<<20).workspace_bytes <= 32<<20
    assert choose(89,limit=32<<20).projection == "tiled"


def _fixture(s,degree=3,c=13):
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() < (8,0):
        pytest.skip("NVIDIA CUDA SM80+ required")
    strict_fp32()
    torch.manual_seed(61831)
    d = torch.device("cuda", torch.cuda.current_device())
    # Includes a high-degree receiver, a periodic self image and halo senders.
    n = s + 7
    numbers = (torch.arange(n,device=d) % s).roll(3) + 1
    edge = torch.arange(2*n+67,device=d)
    src, dst = edge%n,(edge*7+3)%n
    dst[:65] = 0
    lattice = torch.zeros(len(edge),3,dtype=torch.int32,device=d)
    lattice[src==dst,0] = 1
    graph = PeriodicGraph._from_single_cell_half_bonds(numbers,src,dst,lattice)
    y = .1*torch.randn(len(edge),16,device=d)
    table = .07*torch.randn(7,degree+1,64,device=d)
    x = torch.linspace(-.91,.91,len(edge),device=d)
    index = (edge%7).int()
    index[::9] = -1
    specs = tuple((l,l,torch.randn(2*l+1,2*l+1,device=d)*.17) for l in range(4))
    weights = tuple(torch.randn(c,s*64,device=d)*.05 for _ in specs)
    return graph, SimpleNamespace(first=table,degree=degree), specs, weights, x, index, y


def _check(actual, reference):
    threshold = 32*torch.finfo(torch.float32).eps*max(1.,float(reference.abs().max()))
    torch.testing.assert_close(actual,reference,rtol=0.,atol=threshold)


@pytest.mark.parametrize("prefix,gate_page", [(False,17), (True,17), (False,193)])
def test_bond_pages_gate_alias_and_strided_transpose(monkeypatch, prefix, gate_page):
    from mace_ictc.models.bond_projection import projection_plan
    from mace_ictc.models.fused_message import _plan
    from mace_ictc.models.ictd_irreps import EdgeWeightedPathPreservingTensorProduct
    from mace_ictc.models.periodic.materialized import message

    graph,_,_,_,_,_,h = _fixture(89)
    monkeypatch.setenv("HPX_OMAT_FIRST_WINDOWS","1")
    monkeypatch.setenv("HPX_OMAT_FIRST_BOND_PAGES","1")
    monkeypatch.delenv("HPX_OMAT_FIRST_WORKSPACE_BYTES",raising=False)
    c,device,n = 128,h.device,graph.num_atoms
    tp = EdgeWeightedPathPreservingTensorProduct(
        channels=c,lmax=3,allowed_paths=[(0,l,l) for l in range(4)],
        internal_compute_dtype=torch.float32)
    projection = projection_plan(tp,tp._get_bond_projectors(device,torch.float32),device,torch.float32)
    plan = dict(_plan(tp,(0,),device,True),inference_degree_layout=True,csr_accumulator_limit=24)
    def rand(*shape):
        return torch.randn(*shape,device=device)*.12
    spec = dict(plan=plan,projection=projection,channel_tile=64,unit=h.new_ones(4,c),
                message_weights=tuple(rand(c,c) for _ in range(4)),gate=rand(4*c,64),
                cache_gates=False,page_edges=gate_page)
    owner = SimpleNamespace(graph=graph,specs=[spec],selection=dict(selected="hidden"))
    active = n//2 if prefix else n
    view = half_prefix(graph,active,n) if prefix else graph
    engine = bonds.prepare(owner,active=active,view=view)
    assert engine is not None and engine.page.edges < view._source.numel()
    if gate_page == 17:
        assert engine.page.projection == "tiled" and engine.page.rows < active
    else:
        assert engine.page.projection == "original" and engine.page.rows == n
    x = rand(n,c)
    h.requires_grad_()
    r = rand(len(h),64).requires_grad_()
    y,hidden = (h[view.edge_ids],r[view.edge_ids]) if prefix else (h,r)
    actual = engine(x,y,hidden)
    reference = message(x,y,hidden,view,spec)
    _check(actual,reference)
    grad = rand(n,32*c)[:,::2]
    if prefix:
        grad[active:].zero_()
    dh,dr = torch.autograd.grad(actual,(h,r),grad,retain_graph=True)
    yh,yr = torch.autograd.grad(reference,(h,r),grad)
    _check(dh,yh)
    _check(dr,yr)
    if prefix:
        assert dr[graph._source>=active].abs().sum() > 0
    monkeypatch.setenv("HPX_OMAT_FIRST_WINDOWS","0")
    assert bonds.prepare(owner,active=active,view=view) is None


@pytest.mark.parametrize("degree,pairs", [(3,True), (5,False), (7,True)])
def test_grouped_abi_partial_rows_and_additive_reverse(degree,pairs):
    graph,bank,_,_,x,index,y = _fixture(9,degree=degree)
    order = torch.tensor([2,0,3,8,1],device=x.device)
    ext = _extension(degree,ODD)
    args = (bank.first,y,graph._pointer,graph._incidences,graph._sender_type,order,x,index)
    full = y.new_empty(len(order),16,9,64)
    ext.grouped_forward(*args,full,1,pairs)
    grad = torch.randn_like(full)*.08
    dr,dy = torch.randn_like(x)*.01,torch.randn_like(y)*.01
    dx,dh = dr.clone(),dy.clone()
    ext.grouped_reverse(*args,grad,1,dr,dy,pairs)
    for start in range(0,9,4):
        out = y.new_empty(len(order),16,min(4,9-start),64)
        ext.grouped_forward_window(*args,out,1,pairs,start)
        torch.testing.assert_close(out,full[:,:,start:start+4],atol=0.,rtol=0.)
        ext.grouped_reverse_window(*args,grad[:,:,start:start+4].contiguous(),1,dx,dh,pairs,start)
    _check(dx,dr)
    _check(dh,dy)


def _folded(graph,c,active,degree_pages):
    # Checkpoint elements are deliberately different from compact sender IDs.
    ids = (len(graph._species)-graph._node_type)*2
    selectors = {str(l):torch.randn(2*len(graph._species)+1,c,c,device=ids.device)*.15 for l in range(4)}
    pages = {}
    for start in range(0,active,11):
        sl = slice(start,min(start+11,active))
        rows = [(z,torch.where(ids[sl]==z)[0]) for z in sorted(set(ids[sl].tolist()))]
        pages[start] = sl,rows
    selector = SimpleNamespace(weights=selectors)
    return SimpleNamespace(degree_pages=degree_pages,
        stage=SimpleNamespace(pages=pages,layer=SimpleNamespace(message_selector=selector)))


def _reference(graph,bank,specs,weights,x,index,y,active,folded):
    if bank is None:
        hidden = x
    else:
        coeff = bank.first[index.clamp_min(0)]
        hidden = coeff[:,bank.degree]
        for d in reversed(range(bank.degree)):
            hidden = hidden*x[:,None] + coeff[:,d]
        hidden = hidden*(index>=0)[:,None]
    n,s = graph.num_atoms,len(graph._species)
    src,dst,z = graph._source,graph._receiver,graph._node_type
    pair = y[:,:,None]*hidden[:,None,:]
    parity = y.new_tensor([-1 if ODD>>m & 1 else 1 for m in range(16)])
    values = y.new_zeros(n*s,16,64)
    values.index_add_(0,dst*s+z[src],pair)
    values.index_add_(0,src*s+z[dst],pair*parity[None,:,None])
    values = values.view(n,s,16,64).transpose(1,2).flatten(2)
    blocks = []
    for ell,(_,_,q) in enumerate(specs):
        block = values[:active,ell*ell:(ell+1)**2] @ weights[ell].T
        if folded is not None:
            selector = folded.stage.layer.message_selector.weights[str(ell)]
            block = torch.bmm(block,selector[(s-z[:active])*2].transpose(1,2))
        blocks.append(block)
    if folded is not None and folded.degree_pages:
        result = []
        for sl,rows in folded.stage.pages.values():
            order = torch.cat([idx for _,idx in rows])
            result.append(torch.cat([b[sl][order].flatten() for b in blocks]))
        return torch.cat(result).view(active,-1)
    return torch.cat([(b.transpose(1,2) @ q).flatten(1)
                      for b,(_,_,q) in zip(blocks,specs,strict=True)],dim=1)


@pytest.mark.parametrize("species,live,fold", [
    (4,False,None), (9,True,None), (89,False,None), (13,False,False), (10,False,True),
])
def test_windows_against_explicit_incidence_and_vjp(monkeypatch,species,live,fold):
    graph,bank,specs,weights,x,index,y = _fixture(species)
    active,c = graph.num_atoms-3,weights[0].size(0)
    if live:
        x = torch.randn(len(x),64,device=x.device)*.05
        index = bank = None
    monkeypatch.setenv("HPX_OMAT_FIRST_WINDOWS","1")
    # Two sender columns per launch, plus partial final receiver and sender tiles.
    monkeypatch.setenv("HPX_OMAT_FIRST_WORKSPACE_BYTES",str(7*(4*(23*c+2*16*64)+8)))
    plan = windows.prepare(graph,7,specs,weights,ODD)
    assert plan.size.rows==7 and plan.size.senders==2
    folded = None if fold is None else _folded(graph,c,active,fold)
    x.requires_grad_()
    y.requires_grad_()
    actual = plan(y,x,index,bank,active=active,folded=folded)
    reference = _reference(graph,bank,specs,weights,x,index,y,active,folded)
    _check(actual,reference)
    grad = torch.randn(active,16*c*2,device=x.device)[:,::2]
    da = torch.autograd.grad(actual,(x,y),grad)
    db = torch.autograd.grad(reference,(x,y),grad)
    for a,b in zip(da,db,strict=True):
        _check(a,b)
    # The live input here is a radial activation. Halo derivatives must
    # reach it even though the corresponding receivers were omitted.
    assert bool((da[0][graph._source>=active].abs()>0).any())


@pytest.mark.parametrize("live", [False, True])
def test_half_prefix_reuses_stable_sender_order_and_full_vjp(monkeypatch, live):
    graph,bank,specs,weights,x,index,y = _fixture(9)
    monkeypatch.setenv("HPX_OMAT_FIRST_WINDOWS","1")
    active = 5
    view = half_prefix(graph,active,graph.num_atoms)
    ids = view.edge_ids
    assert 0 < ids.numel() < graph.num_bonds
    prefix = windows.prefix_graph(graph,view,active)
    assert prefix._sender_type is graph._sender_type
    assert prefix._incidences is view._incidences
    plan = windows.prepare(prefix,7,specs,weights,ODD,active=active,gate_bytes=80000)
    assert plan.size.rows == active and plan.size.budget_bytes <= 80000
    if live:
        x = torch.randn(len(y),64,device=y.device)*.05
        bank = index = None
    x.requires_grad_()
    y.requires_grad_()
    result = plan(y[ids], x[ids], None if live else index[ids], bank,
                  active=active, output_rows=graph.num_atoms)
    ref = _reference(graph,bank,specs,weights,x,index,y,active,None)
    _check(result[:active],ref)
    assert torch.count_nonzero(result[active:]) == 0
    grad = torch.randn_like(result)
    actual = torch.autograd.grad(result,(x,y),grad)
    expected = torch.autograd.grad(ref,(x,y),grad[:active])
    excluded = (graph._source >= active) & (graph._receiver >= active)
    for a,b in zip(actual,expected,strict=True):
        _check(a,b)
        assert torch.count_nonzero(a[excluded]) == 0


def test_dynamic_owner_loan_and_empty_sweep(monkeypatch):
    graph,bank,specs,weights,x,index,y = _fixture(4,c=128)
    monkeypatch.setenv("HPX_OMAT_FIRST_WINDOWS","1")
    monkeypatch.delenv("HPX_OMAT_FIRST_WORKSPACE_BYTES",raising=False)
    plan = windows.prepare(graph,8192,specs,weights,ODD)
    narrow = plan.for_prefix(2)
    assert narrow.size.budget_bytes == 2*4*16*64*4
    assert narrow.size.workspace_bytes <= narrow.size.budget_bytes
    assert plan.size.rows == graph.num_atoms
    def unexpected(*args,**kwargs):
        raise AssertionError("An empty prefix must not allocate a moment page")
    monkeypatch.setattr(plan,"_chunk",unexpected)
    x.requires_grad_()
    y.requires_grad_()
    out = first_message(graph,y,specs,ODD,weights,x,index,bank,8192,
                        owned_nodes=0,windows=plan)
    assert out.shape == (0,16*128)
    for grad in torch.autograd.grad(out.sum(),(x,y)):
        assert torch.count_nonzero(grad) == 0


def test_replay_retains_only_primal_and_uses_new_cotangent(monkeypatch):
    graph,bank,specs,weights,x,index,y = _fixture(9)
    monkeypatch.setenv("HPX_OMAT_FIRST_WINDOWS","1")
    plan = windows.prepare(graph,5,specs,weights,ODD)
    active = graph.num_atoms-2
    x.requires_grad_()
    y.requires_grad_()
    def evaluate(cached):
        return first_message(graph,y,specs,ODD,weights,x,index,bank,5,
                             owned_nodes=active,windows=plan,cached=cached)
    out = evaluate(None)
    grad = torch.randn_like(out)
    expected = torch.autograd.grad(out,(x,y),grad)
    original = plan.apply
    def reverse_only(*args,**kwargs):
        assert len(args)==9, "A cached owner message must skip the primal"
        return original(*args,**kwargs)
    monkeypatch.setattr(plan,"apply",reverse_only)
    repeated = evaluate(out.detach().clone())
    torch.testing.assert_close(repeated,out,atol=0.,rtol=0.)
    for a,b in zip(torch.autograd.grad(repeated,(x,y),grad),expected,strict=True):
        _check(a,b)


@pytest.mark.parametrize("fold,order", [(True, False), (False, True), (True, True)])
def test_frozen_window_constants_debited_from_both_workspaces(fold, order):
    from mace_ictc.interfaces.omat_frozen_windows import schedule

    n, page, species, c = 94080, 32768, 8, 128
    budget = 256 << 20
    result = schedule(n, page, species, c, budget, fold=fold, order=order)
    assert result.resident_bytes == (8 << 20)*fold + n*8*order
    assert result.size.senders == species and 1024 <= result.size.rows <= page
    assert result.size.workspace_bytes <= result.size.budget_bytes == budget
    assert result.size.workspace_bytes >= result.resident_bytes + result.size.rows*species*4096
    assert result.terminal_rows*42*c*4 + result.resident_bytes <= 31360*42*c*4
    assert schedule(n, page, species, c, 1024, fold=fold, order=order) is None
    assert schedule(n, 32, species, c, budget, fold=fold, order=order) is None
    assert schedule(n, page, 89, c, budget, fold=True, order=order) is None
    assert schedule(n, page, species, c, budget, fold=False, order=False) is None


@pytest.mark.parametrize("fold,order,bridge", [
    (True, False, False), (False, True, False), (True, True, True), (False, False, False),
])
def test_diagnostics_follow_installed_window_and_terminal(monkeypatch, fold, order, bridge):
    from mace_ictc.hp.inference import PreparedInference
    from mace_ictc.interfaces import frozen_policy
    from mace_ictc.interfaces.omat_frozen_windows import schedule
    from mace_ictc.interfaces.omat_inference import OMatInference

    graph = SimpleNamespace(num_atoms=94080, _species=tuple(range(8)))
    page, c, budget = 32768, 128, 256 << 20
    # Automatic preferences are enabled even when the layout can install
    # only one operator or must keep the original table window.
    for key in ("HPX_PRETRAINED_FUSION", "HPX_FROZEN_NODE_FUSION", "HPX_OMAT_FIRST_SENDER_SPAN",
                "HPX_OMAT_WINDOW_FOLD", "HPX_OMAT_RECEIVER_ORDER"):
        monkeypatch.delenv(key, raising=False)
    settings = frozen_policy.resolve("omat", eligible=True).snapshot()
    size = windows.bounded_size(graph.num_atoms, page, 8, c, budget)
    with frozen_policy.scope(settings):
        size = windows._local_window(graph, graph.num_atoms, c, size)
    original = SimpleNamespace(size=size, species=8)
    last = SimpleNamespace()
    table = SimpleNamespace(first_windows=original, stages=(SimpleNamespace(), last))
    chosen = schedule(graph.num_atoms, page, 8, c, budget, fold=fold, order=order)
    if chosen is not None:
        assert chosen.size != size
        active = SimpleNamespace(size=chosen.size, species=8)
        if fold:
            active.folded_weights = (object(),)
        last.window_schedule = chosen
        if order:
            last.ordered_joint = object()
        table.folded_first = SimpleNamespace(windows=active)
        if bridge:
            table.bridge = SimpleNamespace(folded=table.folded_first, last=last)
    owner = SimpleNamespace(graph=graph, model=SimpleNamespace(atomic_numbers=SimpleNamespace(numel=lambda: 89)),
        _frozen_settings=settings, table_plan=table, live_plan=None, selection=dict(selected="table"),
        bank=None, options=dict(bounded_workspace=True, moment_edge_schedule="indexed",
                                page_edges=393216, node_page=page))
    prepared = PreparedInference.__new__(PreparedInference)
    prepared.backend = SimpleNamespace(kind="omat", depth=2, requested_execution_profile="speed",
        execution_profile="speed", graph=graph, plan=owner)
    prepared._last_model_route = prepared._last_explicit = None
    low = OMatInference.diagnostics(owner)
    public = prepared.diagnostics()["frozen_fusion"]
    expected = size if chosen is None else chosen.size
    assert low["first_moment_window"] == dict(vars(expected), active_elements=8)
    assert low["first_message"] == "window"
    for info in (low, public):
        assert info["window_fold"] is fold
        assert info["receiver_order"] is order


def test_ordered_receivers_keep_page_local_rows_and_stable_ties():
    from mace_ictc.interfaces.omat_receiver_order import page_order

    species = torch.tensor([79, 6, 6, 33, 1, 1, 16, 58, 15, 8])
    order = page_order(species, 4)
    assert order.tolist() == [1, 2, 3, 0, 0, 1, 2, 3, 1, 0]
    assert page_order(species.flip(0), 4).tolist() != order.tolist()


@pytest.mark.parametrize("strided", [False, True])
def test_folded_degree_windows_match_full_incidence_and_vjp(strided):
    from mace_ictc.interfaces.omat_frozen_windows import _FoldedWindows

    graph, bank, specs, weights, x, index, y = _fixture(8)
    n, c = graph.num_atoms, weights[0].size(0)
    folded = _folded(graph, c, n, True)
    # Receiver groups can span two chunks and can disappear on the tail.
    size = windows.window_size(n, 7, len(graph._species), c, 1 << 20)
    engine = _FoldedWindows(graph, tuple(q for _, _, q in specs), weights, ODD, size, table_loan=True)
    selector = folded.stage.layer.message_selector.weights
    types = {z for _, rows in folded.stage.pages.values() for z, _ in rows}
    engine.folded_weights = tuple({z: selector[str(ell)][z] @ w for z in types}
                                  for ell, w in enumerate(weights))
    x.requires_grad_()
    y.requires_grad_()
    actual = engine(y, x, index, bank, active=n, folded=folded)
    reference = _reference(graph, bank, specs, weights, x, index, y, n, folded)
    _check(actual, reference)
    seed = torch.randn(n, 32*c, device=x.device)[:, ::2] if strided else torch.randn_like(actual)
    actual_grad = torch.autograd.grad(actual, (x,y), seed)
    expected_grad = torch.autograd.grad(reference, (x,y), seed)
    for a, b in zip(actual_grad, expected_grad, strict=True):
        _check(a, b)


@pytest.mark.parametrize("disabled", ["fused_normalization", "fused_readout"])
def test_frozen_window_rejects_disabled_terminal_before_allocating(monkeypatch, disabled):
    from mace_ictc.interfaces.omat_frozen_windows import install
    from mace_ictc.interfaces.omat_node_vjp import FrozenOMatNodeVJP

    for key in ("HPX_OMAT_WINDOW_FOLD", "HPX_OMAT_RECEIVER_ORDER", "HPX_OMAT_TERMINAL_DEGREE"):
        monkeypatch.setenv(key, "1")
    node = FrozenOMatNodeVJP.__new__(FrozenOMatNodeVJP)
    node.fused_normalization = node.fused_readout = True
    setattr(node, disabled, False)
    last = SimpleNamespace(frozen_vjp=node)
    original = SimpleNamespace(table_loan=True, species=8, channels=128, size=SimpleNamespace(senders=8))
    folded = SimpleNamespace(windows=original, degree_pages=True)
    table = SimpleNamespace(frozen_local=True, layer_atoms=None, graph=SimpleNamespace(num_atoms=94080),
                            stages=(None,last))
    install(folded, table, SimpleNamespace(frozen_local=True))
    assert folded.windows is original and not hasattr(last, "window_schedule")
