# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Bounded-workspace symmetric bond virials with differentiable adjoints.

The same bond derivatives produce forces and strain derivatives. Only six
FP64 partial sums per edge tile are retained, rather than an edge-by-3-by-3
outer-product tensor. Topology metadata is prepared once for each graph.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _partials(V, G, ORDER, START, END, OUT, SORTED: tl.constexpr, BLOCK: tl.constexpr):
    block = tl.program_id(0).to(tl.int64)
    row = tl.load(START + block) + tl.arange(0, BLOCK).to(tl.int64)
    valid = row < tl.load(END + block)
    edge = tl.load(ORDER + row, valid, 0) if SORTED else row
    for k in tl.static_range(6):
        if k < 3:
            i, j = k, k
        elif k == 3:
            i, j = 0, 1
        elif k == 4:
            i, j = 0, 2
        else:
            i, j = 1, 2
        vi = tl.load(V + edge * 3 + i, valid, 0.).to(tl.float64)
        gj = tl.load(G + edge * 3 + j, valid, 0.).to(tl.float64)
        value = vi * gj
        if i != j:
            vj = tl.load(V + edge * 3 + j, valid, 0.).to(tl.float64)
            gi = tl.load(G + edge * 3 + i, valid, 0.).to(tl.float64)
            value = .5 * (value + vj * gi)
        tl.store(OUT + block * 6 + k, tl.sum(value, 0))


@triton.jit
def _finish(PARTIAL, PTR, OUT, BLOCK: tl.constexpr):
    graph, k = tl.program_id(0).to(tl.int64), tl.program_id(1)
    begin, end = tl.load(PTR + graph), tl.load(PTR + graph + 1)
    lane = tl.arange(0, BLOCK).to(tl.int64)
    value = tl.full((BLOCK,), 0., tl.float64)
    for start in range(begin, end, BLOCK):
        row = start + lane
        value += tl.load(PARTIAL + row * 6 + k, row < end, 0.)
    i = tl.where(k < 3, k, tl.where(k < 5, 0, 1))
    j = tl.where(k < 3, k, tl.where(k == 3, 1, 2))
    total = tl.sum(value, 0)
    tl.store(OUT + graph * 9 + i * 3 + j, total)
    if k >= 3:
        tl.store(OUT + graph * 9 + j * 3 + i, total)


@triton.jit
def _adjoint(V, G, SEED, BATCH, DV, DG, EDGES, SINGLE: tl.constexpr, BLOCK: tl.constexpr):
    edge = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    valid = edge < EDGES
    graph = tl.full((BLOCK,), 0, tl.int64) if SINGLE else tl.load(BATCH + edge, valid, 0)
    for i in tl.static_range(3):
        dv, dg = tl.full((BLOCK,), 0., tl.float64), tl.full((BLOCK,), 0., tl.float64)
        for j in tl.static_range(3):
            a = tl.load(SEED + graph * 9 + i * 3 + j, valid, 0.).to(tl.float64)
            b = tl.load(SEED + graph * 9 + j * 3 + i, valid, 0.).to(tl.float64)
            s = .5 * (a + b)
            dv += s * tl.load(G + edge * 3 + j, valid, 0.).to(tl.float64)
            dg += s * tl.load(V + edge * 3 + j, valid, 0.).to(tl.float64)
        tl.store(DV + edge * 3 + i, dv, valid)
        tl.store(DG + edge * 3 + i, dg, valid)


class _Virial(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vectors, derivative, plan):
        ctx.save_for_backward(vectors, derivative)
        ctx.plan = plan
        partial = torch.empty((plan.blocks, 6), device=vectors.device, dtype=torch.float64)
        out = torch.empty((plan.graphs, 3, 3), device=vectors.device, dtype=torch.float64)
        with torch.cuda.device(vectors.device):
            if plan.blocks:
                _partials[(plan.blocks,)](vectors, derivative, plan.order, plan.start, plan.end, partial,
                                         plan.graphs > 1, 256, num_warps=4, enable_fp_fusion=False)
            _finish[(plan.graphs, 6)](partial, plan.ptr, out, 64, num_warps=2, enable_fp_fusion=False)
        return out

    @staticmethod
    def backward(ctx, seed):
        vectors, derivative = ctx.saved_tensors
        dv, dg = _Adjoint.apply(vectors, derivative, seed.contiguous(), ctx.plan)
        return dv, dg, None


class _Adjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vectors, derivative, seed, plan):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(vectors, derivative, seed)
        ctx.plan = plan
        dv, dg = torch.empty_like(vectors), torch.empty_like(derivative)
        with torch.cuda.device(vectors.device):
            if plan.edges:
                _adjoint[(triton.cdiv(plan.edges, 256),)](
                    vectors, derivative, seed, plan.batch, dv, dg, plan.edges, plan.graphs == 1, 256,
                    num_warps=4, enable_fp_fusion=False)
        return dv, dg

    @staticmethod
    def backward(ctx, uv, ug):
        vectors, derivative, seed = ctx.saved_tensors
        plan = ctx.plan
        u = torch.zeros_like(vectors) if uv is None else uv.contiguous()
        w = torch.zeros_like(derivative) if ug is None else ug.contiguous()
        dv, dg = _Adjoint.apply(u, w, seed, plan)
        ds = _Virial.apply(u, derivative, plan) + _Virial.apply(vectors, w, plan)
        return dv, dg, ds, None


class BondVirial:
    """Prepare symmetric strain derivatives for a fixed CUDA bond batch.

    ``batch[e]`` identifies the graph containing bond ``e``. Bonds need not be
    sorted, and graphs without bonds receive zero virial. Forward and adjoints
    use native FP32/FP64 arithmetic without reduced-precision matrix products.
    """

    def __init__(self, batch, graphs, *, num_bonds=None):
        if (batch.ndim != 1 or batch.dtype != torch.long or batch.device.type != "cuda"
                or type(graphs) is not int or graphs < 1):
            raise ValueError("Expected CUDA int64 bond batch and a positive graph count")
        if num_bonds is not None and (graphs != 1 or batch.numel() != 0
                or type(num_bonds) is not int or num_bonds < 0):
            raise ValueError("An explicit bond count requires a single graph and empty batch metadata")
        self.batch, self.graphs = batch.detach().contiguous(), graphs
        self.edges = batch.numel() if num_bonds is None else num_bonds
        if graphs == 1:
            self.blocks = triton.cdiv(self.edges, 256)
            self.order = self.batch
            self.start = torch.arange(self.blocks, device=batch.device, dtype=torch.long) * 256
            self.end = torch.full_like(self.start, self.edges)
            self.ptr = torch.tensor([0, self.blocks], device=batch.device, dtype=torch.long)
        else:
            counts = torch.bincount(batch, minlength=graphs)
            if counts.numel() != graphs:
                raise ValueError("Bond batch indices exceed the graph count")
            sizes = (counts + 255) // 256
            self.blocks = int(sizes.sum())
            zero = counts.new_zeros(1)
            self.ptr = torch.cat((zero, sizes.cumsum(0)))
            edge_ptr = torch.cat((zero, counts.cumsum(0)))
            owner = torch.arange(graphs, device=batch.device).repeat_interleave(sizes, output_size=self.blocks)
            local = torch.arange(self.blocks, device=batch.device) - self.ptr[owner]
            self.start = edge_ptr[owner] + local * 256
            self.end = edge_ptr[owner + 1]
            self.order = batch.argsort(stable=True)

    @classmethod
    def single(cls, vectors):
        """Prepare a single graph without allocating one batch index per bond."""
        batch = torch.empty(0, device=vectors.device, dtype=torch.long)
        return cls(batch, 1, num_bonds=vectors.size(0))

    def __call__(self, vectors, derivative):
        if (vectors.shape != (self.edges, 3) or derivative.shape != vectors.shape
                or vectors.device != self.batch.device or derivative.device != vectors.device
                or vectors.dtype not in (torch.float32, torch.float64)
                or derivative.dtype not in (torch.float32, torch.float64)):
            raise ValueError("Expected matching CUDA FP32/FP64 bond vectors and derivatives [E,3]")
        return _Virial.apply(vectors.contiguous(), derivative.contiguous(), self)

    def stress(self, vectors, derivative, cell):
        if cell.shape != (self.graphs, 3, 3) or cell.device != vectors.device:
            raise ValueError("Expected one cell [B,3,3] per prepared graph")
        volume = cell.double().det().abs().clamp_min(1e-10)
        return self(vectors, derivative) / volume[:, None, None]
