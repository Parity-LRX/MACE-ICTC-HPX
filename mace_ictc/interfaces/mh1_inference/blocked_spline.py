# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Stream MH-1 projected spline coefficients over occupied directed element pairs."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate

import torch
from ..frozen_policy import explicit, getenv


def _limit(name, default):
    value = int(getenv(name, default))
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


@dataclass(frozen=True)
class PairBudget:
    host: bool
    block_bytes: int
    cache_bytes: int
    capacities: tuple[int, ...]
    active: tuple[tuple[int, ...] | None, ...]
    local_device: bool = False


def compact_allowance(memory, nodes, working_bytes, *, resident=0):
    """Available bytes after the native non-table estimate and return reserve."""
    unused = max(0, memory.torch_reserved_bytes - memory.torch_allocated_bytes)
    # A reusable bank is already charged in driver_free_bytes. Add it
    # back once, then admit it against this graph's live set as usual.
    reusable = min(memory.total_bytes, memory.driver_free_bytes + unused + resident)
    guard = max(512 << 20, reusable // 8)
    return max(0, reusable - guard - 44 * nodes - working_bytes)


def active_pairs(graph, depth, pairs):
    """Resolve the exact receiver range for each layer before projecting.

    The same directed key index serves all layers. Prefixes may have fewer
    edges and can omit keys entirely. No per-edge selection is needed for a
    complete graph, and the temporary masks die before CSR construction.
    """
    from ..layer_prefix import layer_atoms

    nodes = graph["_mh1_species"].numel()
    limits = layer_atoms(graph, nodes) or (graph.get("owned_nodes", nodes),) * depth
    dst = graph["edge_index"][1]
    inverse = graph["_mh1_pairs"][1]
    counts = {nodes: (None, dst.numel())}
    for receivers in limits:
        if receivers not in counts:
            selected = inverse[dst < receivers]
            occupied = torch.bincount(selected, minlength=pairs).nonzero().flatten()
            counts[receivers] = (tuple(occupied.tolist()), selected.numel())
            del selected
    return tuple(counts[r] for r in limits)


def pair_policy(convolutions, pairs, edges, intervals, page, *, allowance=None,
                activity=None, diagnostics=None, complete_nodes=False, pair_groups=None):
    """Select a full table, streamed projection, or the compact edge path.

    The old compact adjoint simultaneously materializes a gate and a gradient
    of that gate for one directed edge page. Charge the projection window to
    that scratch and any compact coefficients moved off device. Never charge
    the theoretical vocabulary square to justify a larger window.
    """
    if not pairs:
        return False, None
    info = {} if diagnostics is None else diagnostics
    cache = _limit("HPX_MH1_PAIR_CACHE_BYTES", 512 << 20)
    block = _limit("HPX_MH1_PAIR_BLOCK_BYTES", 128 << 20)
    gates = tuple(layer.projection[-1].out_features for layer in convolutions)
    column = 4 * intervals * 6
    full = pairs * column * sum(g + 1 for g in gates)
    if full <= min(cache, edges * max(gates)):
        info.update(route="full", cache_limit_bytes=cache)
        return True, None
    hidden = tuple(layer.hidden_width + 2 for layer in convolutions)
    compact = pairs * column * sum(hidden)
    layers = activity() if activity is not None else ((None, edges),) * len(gates)
    active = tuple(indices for indices, _ in layers)
    p = tuple(pairs if indices is None else len(indices) for indices in active)
    e = tuple(count for _, count in layers)
    weights = tuple(g * (k - 1) for g, k in zip(gates, hidden, strict=True))
    projection = sum(a * intervals * 6 * w for a, w in zip(p, weights, strict=True))
    per_edge = sum(b * w for b, w in zip(e, weights, strict=True))
    # The edge evaluator materializes full projected fields and their
    # transposes. Its safe allowance is smaller than that of the fused
    # block evaluator even though both use the same compact bank.
    edge_fits = True
    if (allowance is not None and not explicit("HPX_MH1_PAIR_CACHE_BYTES")
            and (compact > cache or projection >= per_edge)):
        fused_limit, edge_limit = allowance(compact)
        cache = min(compact, fused_limit)
        edge_fits = compact <= edge_limit
    host = compact > cache
    info.update(cache_limit_bytes=cache, compact_bytes=compact, layer_pairs=p, layer_edges=e,
                projected_macs=2 * projection, compact_macs=3 * per_edge)
    # Two projections over all spline coefficients compete with two gate
    # products and one gate adjoint per edge. Reserve a third of the latter
    # work for repeated CSR scans and block launches. A host-backed bank
    # always uses windows, even when the GPU-only edge route would be cheaper.
    # A qualified complete graph also eliminates full-message repacking and
    # uses the degree-major node/bridge executor. Allow modest extra spline
    # projection work when it replaces those memory-heavy operations. Sparse
    # graphs retain the compact path; owner/halo pages use the original rule.
    complete_projection = complete_nodes and 8*projection <= 15*per_edge
    info["complete_node_projection"] = bool(complete_projection)
    if not host and edge_fits and projection >= per_edge and not complete_projection:
        info["route"] = "compact_cost"
        return False, None
    scratch = 2 * min(edges, page) * max(gates) * 4
    if complete_projection and not explicit("HPX_MH1_PAIR_BLOCK_BYTES"):
        # This is the original compact gate plus gate-adjoint allocation,
        # already reserved by the native estimator. Never enlarge a real
        # capacity page or a caller's explicit projection-byte limit.
        block = max(block, scratch)
    workspace = min(block, scratch + (compact if host else 0))
    capacities = tuple(min(max(1, a), workspace // (column * (g + 1 + k)))
                       for g, k, a in zip(gates, hidden, p, strict=True))
    if (complete_projection and pair_groups is not None
            and not explicit("HPX_MH1_PAIR_BLOCK_BYTES")):
        grouped = max(1, int(pair_groups()))
        # Keep an already sufficient original block. Extra scratch only
        # serves one whole central-species row, not unrelated pair banks.
        original = min(128 << 20, scratch + (compact if host else 0))
        capacities = tuple(min(cap, max(grouped, original // (column*(g+1+k))))
            for cap, g, k in zip(capacities, gates, hidden, strict=True))
    if not min(capacities):
        if host or not edge_fits:
            raise ValueError("MH-1 pair block budget cannot hold one projected pair")
        # A very small graph can need less than one interval table's
        # worth of temporary gates. Preserve its original compact evaluator.
        info["route"] = "compact_scratch"
        return False, None
    info["route"] = "blocked_host" if host else "blocked_device"
    info["host_transfer_bytes"] = (2 * column * sum(a * k for a, k in zip(p, hidden, strict=True))
                                   if host else 0)
    return False, PairBudget(host, workspace, cache, capacities, active,
                             local_device=bool(complete_projection and not host))


@dataclass(frozen=True)
class _Sweep:
    slots: torch.Tensor
    permutation: torch.Tensor
    rows: torch.Tensor
    blocks: tuple[tuple[int, int, int, int], ...]


def _sweep(keys, elements, species, capacity, *, by_sender, host, row_cache, active=None):
    """Build a compact lookup and contiguous central-node slices for each block.

    One element's row may span several blocks. The kernels keep earlier
    partial sums and visit each directed pair exactly once per sweep.
    """
    if capacity < 1 or elements < 1:
        raise ValueError("Invalid pair sweep dimensions")
    if any(k < 0 or k >= elements * elements for k in keys):
        raise ValueError("MH-1 pair outside checkpoint species")
    primary = [(k // elements if by_sender else k % elements) for k in keys]
    indices = sorted(range(len(keys)) if active is None else active, key=primary.__getitem__)
    slots = [-1] * len(keys)
    for rank, key_index in enumerate(indices):
        slots[key_index] = rank
    device = species.device
    n = len(species)
    if n not in row_cache:
        counts = torch.bincount(species, minlength=elements).tolist()
        if len(counts) != elements:
            raise ValueError("MH-1 type outside checkpoint species")
        offsets = tuple(accumulate(counts, initial=0))
        row_cache[n] = (torch.argsort(species, stable=True), offsets)
    rows, offsets = row_cache[n]
    blocks = []
    first = 0
    while first < len(indices):
        stop = min(first + capacity, len(indices))
        # Avoid splitting a central element if the next window can take it
        # whole. A larger row still advances by a full window at a time.
        if stop < len(indices) and primary[indices[first]] != primary[indices[stop]]:
            while primary[indices[stop - 1]] == primary[indices[stop]]:
                stop -= 1
        start_row = offsets[primary[indices[first]]]
        stop_row = offsets[primary[indices[stop - 1]] + 1]
        if stop_row > start_row:
            blocks.append((first, stop, start_row, stop_row))
        first = stop
    return _Sweep(torch.tensor(slots, dtype=torch.int32, device=device),
                  torch.tensor(indices, dtype=torch.long, device="cpu" if host else device),
                  rows, tuple(blocks))


def _project(compact, gate, output):
    """Project all six coefficients, including hidden cutoff, leaving density separate."""
    h = compact.flatten(0, 2)
    y = output.flatten(0, 2)
    torch.mm(h[:, :-1], gate.T, out=y[:, :-1])
    y[:, -1].copy_(h[:, -1])


class BlockedSpline:
    """Fused spline ABI with one transient projection arena per invocation."""

    def __init__(self, layer, kernel, capacity, keys, row_cache, active=None, *, cells=False):
        graph = layer.graph
        self.kernel = kernel
        self.destination = getattr(layer, "destination_reverse", False)
        self.receiver = getattr(layer, "receiver_gradient", False)
        self.cells = cells
        self.geometry = kernel.geometry
        self.gate = layer.gate
        self.capacity = capacity
        self.intervals = layer.radial.intervals
        self.compact_width = layer.radial.width
        self.width = self.gate.size(0) + 1
        if (self.gate.dtype != torch.float32 or self.gate.size(1) + 1 != self.compact_width
                or self.width != layer.plan["p"] * layer.plan["c"] + 1
                or layer.radial.coefficients.dtype != torch.float32
                or tuple(layer.radial.coefficients.shape) != (len(keys), self.intervals, 6, self.compact_width)):
            raise ValueError("Inconsistent MH-1 compact spline dimensions")
        self.workspace_bytes = capacity * self.intervals * 6 * (self.compact_width + self.width) * 4
        self.host = not layer.radial.coefficients.is_cuda
        if cells and (layer.receiver_prefix or self.host or self.intervals != 192):
            raise ValueError("Occupied-cell projection requires a complete 192-interval device bank")
        self.senders = getattr(graph, "input_nodes", graph.species.numel())
        self.receivers = graph.owned_nodes if layer.receiver_prefix else self.senders
        if not 0 <= self.receivers <= self.senders <= graph.species.numel():
            raise ValueError("Invalid MH-1 pair sweep extent")
        elements = len(layer.atomic_numbers)
        self.forward_sweep = _sweep(keys, elements, graph.species[:self.receivers], capacity,
                                    by_sender=False, host=self.host, row_cache=row_cache, active=active)
        self.reverse_sweep = _sweep(keys, elements, graph.species[:self.senders], capacity,
                                    by_sender=True, host=self.host, row_cache=row_cache, active=active)

    def _occupied(self, arena, sweep, operation, prefix, table, suffix):
        from .occupied_cells import occupied

        # Both directions receive the same half, pair, span vectors.
        extent = occupied(arena, sweep, suffix[1], suffix[3], suffix[4],
                          6 * (self.compact_width + self.width))
        if extent is None:
            return False
        lookup, active, offsets, workspace, peak = extent
        if not peak:
            return True
        scale = 6 * self.compact_width
        compact = workspace[:peak*scale].view(peak, 1, 6, self.compact_width)
        projected = workspace[peak*scale:peak*(scale+6*self.width)].view(peak, 1, 6, self.width)
        bank = table.view(-1, 1, 6, self.compact_width)
        for begin, stop, lo, hi in sweep.blocks:
            first, last = offsets[begin], offsets[stop]
            if first == last:
                continue
            source, window = compact[:last-first], projected[:last-first]
            torch.index_select(bank, 0, active[first:last], out=source)
            _project(source, self.gate, window)
            operation(*prefix, window, *suffix, sweep.rows[lo:hi], sweep.slots, begin,
                      lookup, first, stop - begin)
        return True

    @torch.no_grad()
    def _run(self, sweep, operation, prefix, table, suffix):
        if not sweep.blocks:
            return
        # Neither this arena nor a view of it escapes the call. The same
        # stream consumes one projection before the next block overwrites it.
        arena = self.gate.new_empty(self.workspace_bytes // 4)
        if self.cells and self._occupied(arena, sweep, operation, prefix, table, suffix):
            return
        span = self.capacity * self.intervals * 6 * self.compact_width
        compact = arena[:span].view(self.capacity, self.intervals, 6, self.compact_width)
        projected = arena[span:].view(self.capacity, self.intervals, 6, self.width)
        for begin, stop, lo, hi in sweep.blocks:
            indices = sweep.permutation[begin:stop]
            source = compact[:stop - begin]
            if self.host:
                source.copy_(table.index_select(0, indices))
            else:
                torch.index_select(table, 0, indices, out=source)
            window = projected[:stop - begin]
            _project(source, self.gate, window)
            fallback = (sweep.slots, -1, stop - begin) if self.cells else ()
            operation(*prefix, window, *suffix, sweep.rows[lo:hi], sweep.slots, begin, *fallback)

    def forward(self, x, harmonics, table, *args):
        message, density = args[-2:]
        if x.size(0) != self.senders or message.size(0) != self.receivers:
            raise ValueError("MH-1 pair sweep does not match this graph")
        message.zero_()
        # As in _PagedMessage, reduce individual FP32 density values in
        # FP64 across the entire receiver row and round once at its end.
        total = torch.zeros_like(density, dtype=torch.float64)
        self._run(self.forward_sweep, self.kernel.forward, (x, harmonics), table, (*args[:-1], total))
        density.copy_(total)

    def reverse(self, x, harmonics, jacobian, directions, table, *args):
        # The caller owns the FP64 half-bond accumulator. Never erase it.
        message_gradient, dx = args[-5], args[-3]
        if x.size(0) != self.senders or message_gradient.size(0) != self.receivers:
            raise ValueError("MH-1 pair sweep adjoint does not match this graph")
        dx.zero_()
        # Match the CSR selected by _SplineMessage.backward. Clear dX
        # once for all incoming windows, never between atomic scatters.
        use_receiver = self.receiver or (self.destination and dx.numel() == 0)
        sweep = self.forward_sweep if use_receiver else self.reverse_sweep
        self._run(sweep, self.kernel.reverse, (x, harmonics, jacobian, directions),
                  table, args)
