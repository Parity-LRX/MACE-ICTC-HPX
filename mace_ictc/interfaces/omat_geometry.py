# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Geometry and FP64 endpoint sums for local, single-cell OMat inference."""

import torch
import triton
import triton.language as tl


@triton.jit
def _vectors(POS, CELL, SRC, DST, LATTICE, OUT, E, B: tl.constexpr):
    e = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    mask = e < E
    src = tl.load(SRC + e, mask, 0).to(tl.int64)
    dst = tl.load(DST + e, mask, 0).to(tl.int64)
    a = tl.load(LATTICE + 3 * e, mask, 0).to(tl.float64)
    b = tl.load(LATTICE + 3 * e + 1, mask, 0).to(tl.float64)
    c = tl.load(LATTICE + 3 * e + 2, mask, 0).to(tl.float64)
    for k in tl.static_range(3):
        shift = a * tl.load(CELL + k)
        shift = tl.fma(b, tl.load(CELL + 3 + k), shift)
        shift = tl.fma(c, tl.load(CELL + 6 + k), shift)
        delta = tl.load(POS + 3 * dst + k, mask, 0.) - tl.load(POS + 3 * src + k, mask, 0.)
        tl.store(OUT + 3 * e + k, (delta + shift).to(tl.float32), mask)


@triton.jit
def _forces(PTR, ARCS, GRAD, OUT, ES, CS, B: tl.constexpr):
    node = tl.program_id(0).to(tl.int64)
    begin = tl.load(PTR + node).to(tl.int64)
    end = tl.load(PTR + node + 1).to(tl.int64)
    x = tl.full((B,), 0., tl.float64)
    y = tl.full((B,), 0., tl.float64)
    z = tl.full((B,), 0., tl.float64)
    for start in range(begin, end, B):
        j = start + tl.arange(0, B)
        code = tl.load(ARCS + j, j < end, 0).to(tl.int64)
        # An odd incidence belongs to the physical source. Its force has
        # positive sign since the displacement is receiver minus source.
        source = code % 2 == 1
        edge = code // 2
        gx = tl.load(GRAD + edge * ES, j < end, 0.).to(tl.float64)
        gy = tl.load(GRAD + edge * ES + CS, j < end, 0.).to(tl.float64)
        gz = tl.load(GRAD + edge * ES + 2 * CS, j < end, 0.).to(tl.float64)
        x += tl.where(source, gx, -gx)
        y += tl.where(source, gy, -gy)
        z += tl.where(source, gz, -gz)
    tl.store(OUT + 3 * node, tl.sum(x, 0))
    tl.store(OUT + 3 * node + 1, tl.sum(y, 0))
    tl.store(OUT + 3 * node + 2, tl.sum(z, 0))


class FrozenGeometry:
    """Keep only topology. Recompute displacements on each dynamic call.

    The caller still uses the original FP32 norm, division and autograd VJP.
    Stress requires the FP64 vectors and stays on the original graph route.
    """

    def __init__(self, graph):
        self.graph = graph

    @classmethod
    def make(cls, graph):
        n, e = graph.num_atoms, graph.num_bonds
        if (graph.device.type != "cuda" or n < 1 or graph._min_cells != 1
                or graph._bond_batch is not None or getattr(graph, "_frozen_local", True) is not True
                or getattr(graph, "_capacity_layer_atoms", None) is not None
                or getattr(graph, "_owned_nodes", n) != n):
            return None
        arrays = ((graph._source, (e,)), (graph._receiver, (e,)), (graph._lattice, (e, 3)),
                  (graph._pointer, (n + 1,)), (graph._incidences, (2 * e,)))
        if any(t is None or t.device != graph.device or t.shape != shape or not t.is_contiguous()
               or t.dtype not in (torch.int32, torch.int64) for t, shape in arrays):
            return None
        return cls(graph)

    def supports(self, positions, cell, *, stress=False, owned_mask=None, feature_exchange=None):
        return (not stress and owned_mask is None and feature_exchange is None
                and positions.device == cell.device == self.graph.device
                and positions.dtype == cell.dtype == torch.float64
                and positions.shape == (self.graph.num_atoms, 3) and cell.shape == (1, 3, 3)
                and positions.is_contiguous() and cell.is_contiguous())

    def vectors(self, positions, cell):
        graph = self.graph
        out = positions.new_empty((graph.num_bonds, 3), dtype=torch.float32)
        if graph.num_bonds:
            _vectors[(triton.cdiv(graph.num_bonds, 256),)](positions, cell, graph._source,
                graph._receiver, graph._lattice, out, graph.num_bonds, 256,
                num_warps=4, enable_fp_fusion=False)
        return out

    def forces(self, gradient):
        graph = self.graph
        out = gradient.new_empty((graph.num_atoms, 3), dtype=torch.float64)
        if graph.num_bonds:
            _forces[(graph.num_atoms,)](graph._pointer, graph._incidences, gradient, out,
                                       *gradient.stride(), 64, num_warps=2)
        else:
            out.zero_()
        return out

    @staticmethod
    def totals(total, selected):
        return (total.sum(dtype=torch.float64).reshape(1),
                selected.sum(dtype=torch.float64).reshape(1))
