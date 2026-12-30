# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Page-local first moments for a frozen ordinary C64 bilayer.

The narrow basis is independent of species. Accumulate its 64 radial values
times the signed harmonics by sender species before applying the folded
receiver projection. The first SC circuit already owns the magnetic basis
change. Its transpose therefore returns gradients in the unrotated basis.

Only for the full-local dynamic path. The caller selects that path and owns
the lifetime of the graph/stream binding. Neither features nor scratch space
are retained between calls.
"""

import weakref

import torch
import triton
import triton.language as tl

from .moments import first_weights


@triton.jit
def _permute(PACKED, ORDER, FLAT, ELL: tl.constexpr, REVERSE: tl.constexpr, B: tl.constexpr):
    """Swap packed [sorted row,m,c] with [local row,degree,c,m] without a second Q."""
    row = tl.program_id(0)
    node = tl.load(ORDER + row)
    m: tl.constexpr = 2*ELL + 1
    i = tl.arange(0, B)
    a = PACKED + row*m*64 + (i % m)*64 + i//m
    b = FLAT + node*1024 + ELL*ELL*64 + i
    if REVERSE:
        tl.store(a, tl.load(b, i < m*64, 0.), i < m*64)
    else:
        tl.store(b, tl.load(a, i < m*64, 0.), i < m*64)


def _receiver_pages(rows, nodes, cap):
    # Sorted species rows allow all page boundaries to be read back at once.
    # Keep the same compact sender vocabulary even when a page omits a species.
    cuts = torch.arange(0, nodes + cap, cap, device=rows[0][1].device)
    bounds = torch.stack([torch.searchsorted(index, cuts) for _, index in rows]).tolist()
    for i, start in enumerate(range(0, nodes, cap)):
        sl = slice(start, min(start + cap, nodes))
        groups = [index[b[i]:b[i+1]] for (_, index), b in zip(rows, bounds, strict=True)]
        order = torch.cat(groups) - start
        if order.numel() != sl.stop - sl.start or order.dtype != torch.int64:
            raise ValueError("Species rows must cover the receiver page")
        yield sl, order, tuple(len(g) for g in groups)


def _buffer(t, device, dtype, shape):
    return (isinstance(t, torch.Tensor) and t.device == device and t.dtype == dtype
            and not t.requires_grad and t.shape == shape and t.is_contiguous())


def _strict():
    return (not torch.version.hip and not torch.is_autocast_enabled("cuda")
            and not torch.backends.cuda.matmul.allow_tf32 and not torch.is_inference_mode_enabled())


def _full_receivers(graph, capacity_complete):
    # Only the caller can prove identity transport and admission of a single
    # complete tile. Never infer this privilege from a local row count.
    local = getattr(graph, "_frozen_local", True)
    if (type(capacity_complete) is not bool
            or local is not True and not (capacity_complete and local is False)
            or getattr(graph, "_capacity_layer_atoms", None) is not None
            or getattr(graph, "_owned_nodes", graph.num_atoms) != graph.num_atoms):
        return False
    if capacity_complete:
        rows = getattr(graph, "_species_rows", None)
        if (rows is None or len(rows) != len(graph._species)
                or any(not isinstance(r, torch.Tensor) or r.ndim != 1 or r.device != graph.device
                       or r.dtype != torch.int64 for r in rows)
                or sum(r.numel() for r in rows) != graph.num_atoms):
            return False
    return True


@torch.no_grad()
def prepare(model, table, first_specs, odd, graph, page=8192, *, capacity_complete=False,
            window_bytes=512 << 20):
    """Return a weak graph binding, or None when the ordinary first message is needed.

    FrozenInference has already validated the selector, the scalar-to-harmonic
    paths and the model state. The caller also requires a folded first basis,
    sufficient graph size, and no stress, recording or nonidentity exchange.
    A capacity caller must separately admit a complete single tile.
    """
    if type(page) is not int or not 1 <= page <= 32768:
        raise ValueError("First-moment page must be an integer in [1, 32768]")
    if (graph is None or graph.device.type != "cuda" or not _strict()
            or not graph.num_atoms or not graph.num_bonds or not graph._species
            or not _full_receivers(graph, capacity_complete)
            or not _buffer(graph._pointer, graph.device, torch.int64, (graph.num_atoms+1,))
            or not _buffer(graph._incidences, graph.device, torch.int64, (2*graph.num_bonds,))
            or not _buffer(graph._sender_type, graph.device, torch.int32, (2*graph.num_bonds,))):
        return None
    if (model.training or model.channels != 64 or model.lmax != 1 or model.ictd_fix_edge_lmax != 3
            or len(model.interactions) != 2 or any(p.requires_grad for p in model.parameters())
            or model.node_embedding.weight.device != graph.device or model.node_embedding.weight.dtype != torch.float32
            or table.degree != 3 or table.intervals < 1 or odd != 0xfe0e
            or not _buffer(table.first, graph.device, torch.float32, (table.intervals, 4, 64))
            or table.first.data_ptr() % 8 or len(first_specs) != 4
            or tuple(ell for _, ell, _ in first_specs) != (0, 1, 2, 3)):
        return None
    layer = model.interactions[0]
    if (layer.use_self_connection or layer.message_selector is None or layer.message_selector.bias is not None
            or layer.tp.num_paths != 4 or layer.fc[-1].weight.shape != (4*64, 64)):
        return None
    if len(graph._species) > 3:
        from .frozen_first_windows import prepare_window

        return prepare_window(model, table, first_specs, odd, graph, graph.num_atoms,
                              page=page, budget=window_bytes)
    elements, rows = graph._model_species(model.atomic_numbers)
    # Match _prepared_radial through the normalized projection. Cast once,
    # after composing all the constants. The per-frame GEMMs are strictly FP32.
    base = first_weights(layer, model.node_embedding, elements, first_specs, fp64=True)
    weights = tuple(tuple(
        ((layer.message_selector.weights[str(ell)][z].double() @ w) /
         max(1.e-8, layer.avg_num_neighbors)).float().contiguous()
        for z, _ in rows) for ell, w in enumerate(base))
    return _Pages(graph, table.first, weights, rows, odd, page)


class _Pages:
    def __init__(self, graph, table, weights, rows, odd, page):
        from ...interfaces.omat_grouped_moments import _extension

        self._graph = weakref.ref(graph)
        self.stream = torch.cuda.current_stream(graph.device)
        self.page = page
        self.cap = min(page, graph.num_atoms)
        self.species = len(rows)
        self.table = table
        self.weights = weights
        self.pages = tuple(_receiver_pages(rows, graph.num_atoms, self.cap))
        self.scratch_bytes = self.cap * (16*self.species + 7) * 64 * 4
        # Use the existing grouped kernels with fixed vector-forward/scalar-VJP
        # choices. OMat policy switches must not change ordinary arithmetic.
        self.extension = _extension(3, odd)

    @property
    def graph(self):
        return self._graph()

    def matches(self, graph, stream):
        return graph is not None and self.graph is graph and self.stream == stream

    def forward(self, coordinate, interval, y, flat):
        """Write first-layer node features into flat."""
        self._apply(coordinate, interval, y, flat, None, None)

    def adjoint(self, coordinate, interval, y, flat, dy, dr):
        """Transpose flat into a fresh dy, accumulating into layer two's dr."""
        if dy is None or dr is None:
            raise ValueError("The first adjoint requires both cotangent buffers")
        self._apply(coordinate, interval, y, flat, dy, dr)

    @torch.no_grad()
    def _apply(self, coordinate, interval, y, flat, dy, dr):
        graph = self.graph
        if graph is None or self.stream != torch.cuda.current_stream(graph.device) or not _strict():
            raise RuntimeError("Rebind frozen first moments on the current graph and FP32 CUDA stream")
        reverse = dy is not None
        device, edges = graph.device, graph.num_bonds
        if (not _buffer(coordinate, device, torch.float32, (edges,))
                or not _buffer(interval, device, torch.int32, (edges,))
                or not _buffer(y, device, torch.float32, (edges, 16)) or y.data_ptr() % 16
                or not _buffer(flat, device, torch.float32, (graph.num_atoms, 1024))
                or (reverse and (not _buffer(dy, device, torch.float32, y.shape)
                                 or not _buffer(dr, device, torch.float32, coordinate.shape)))):
            raise ValueError("Invalid first-moment buffers")
        arrays = (coordinate, interval, y, flat, dy, dr) if reverse else (coordinate, interval, y, flat)
        spans = sorted((x.data_ptr(), x.data_ptr() + x.numel()*4) for x in arrays)
        if any(stop > start for (_, stop), (start, _) in zip(spans, spans[1:])):
            raise ValueError("First-moment buffers must not overlap")
        if reverse:
            # Layer two's angular VJP has consumed this scratch. Its radial
            # contribution is still live in dr; grouped_reverse adds to both.
            dy.zero_()
        work = y.new_empty(self.cap, 16, self.species, 64)
        projected = y.new_empty(self.cap*7, 64)
        for sl, order, counts in self.pages:
            n = order.numel()
            values = work[:n]
            inputs = (self.table, y, graph._pointer, graph._incidences, graph._sender_type,
                      order, coordinate, interval, values, sl.start)
            if not reverse:
                self.extension.grouped_forward(*inputs, True)
            for ell, weights in enumerate(self.weights):
                m = 2*ell + 1
                source = values.view(-1, self.species*64).narrow(0, n*ell*ell, n*m)
                target = projected[:n*m]
                args = target, order, flat[sl], ell, reverse, triton.next_power_of_2(m*64)
                if reverse:
                    _permute[(n,)](*args, num_warps=4)
                begin = 0
                for count, w in zip(counts, weights, strict=True):
                    if not count:
                        continue
                    section = slice(begin, begin + m*count)
                    if reverse:
                        torch.mm(target[section], w, out=source[section])
                    else:
                        torch.mm(source[section], w.T, out=target[section])
                    begin += m*count
                if not reverse:
                    _permute[(n,)](*args, num_warps=4)
            if reverse:
                self.extension.grouped_reverse(*inputs, dr, dy, False)
