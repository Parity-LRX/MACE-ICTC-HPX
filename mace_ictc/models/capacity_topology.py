# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Construct exact receptive-field tiles with optional temporary CPU incidence."""

import numpy as np
import torch
import triton
import triton.language as tl


# Only endpoints are uploaded when the full half graph lives on the host.
# Lattice rows are copied directly from the canonical host graph after edge
# selection. Neither the staging buffers nor compaction grow with full E.
_HOST_CHUNK_EDGES = 1 << 20
_COMPACT_BYTES = 64 << 20


@triton.jit
def _expand(SOURCE, RECEIVER, BEFORE, AFTER, edges, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)*BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = row < edges
    # Host staging can be int32; widen before indexing the int64 label bank.
    source = tl.load(SOURCE+row, active, 0).to(tl.int64)
    receiver = tl.load(RECEIVER+row, active, 0).to(tl.int64)
    a = tl.load(BEFORE+source, active, 0)
    b = tl.load(BEFORE+receiver, active, 0)
    combined = a | b
    tl.atomic_or(AFTER+source, b, active & (combined != a), sem="relaxed")
    tl.atomic_or(AFTER+receiver, a, active & (combined != b), sem="relaxed")


@triton.jit
def _incident(SOURCE, RECEIVER, LABELS, MASK, edges, bit, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)*BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = row < edges
    source = tl.load(SOURCE+row, active, 0)
    receiver = tl.load(RECEIVER+row, active, 0)
    a = tl.load(LABELS+source, active, 0)
    b = tl.load(LABELS+receiver, active, 0)
    tl.store(MASK+row, ((a | b) & tl.cast(bit, tl.int64)) != 0, active)


@triton.jit(do_not_specialize=["edges", "nodes"])
def _expand_packs(SOURCE, RECEIVER, BEFORE, AFTER, edges, nodes, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)*BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    pack = tl.program_id(1).to(tl.int64)*nodes
    active = row < edges
    source = tl.load(SOURCE+row, active, 0).to(tl.int64)
    receiver = tl.load(RECEIVER+row, active, 0).to(tl.int64)
    a = tl.load(BEFORE+pack+source, active, 0)
    b = tl.load(BEFORE+pack+receiver, active, 0)
    combined = a | b
    tl.atomic_or(AFTER+pack+source, b, active & (combined != a), sem="relaxed")
    tl.atomic_or(AFTER+pack+receiver, a, active & (combined != b), sem="relaxed")


@triton.jit
def _edge_labels(SOURCE, RECEIVER, LABELS, OUTPUT, edges, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)*BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = row < edges
    source = tl.load(SOURCE+row, active, 0).to(tl.int64)
    receiver = tl.load(RECEIVER+row, active, 0).to(tl.int64)
    a = tl.load(LABELS+source, active, 0)
    b = tl.load(LABELS+receiver, active, 0)
    tl.store(OUTPUT+row, a | b, active)


@triton.jit(do_not_specialize=["edges", "nodes"])
def _edge_label_packs(SOURCE, RECEIVER, LABELS, OUTPUT, edges, nodes, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)*BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    pack = tl.program_id(1).to(tl.int64)
    active = row < edges
    source = tl.load(SOURCE+row, active, 0).to(tl.int64)
    receiver = tl.load(RECEIVER+row, active, 0).to(tl.int64)
    a = tl.load(LABELS+pack*nodes+source, active, 0)
    b = tl.load(LABELS+pack*nodes+receiver, active, 0)
    tl.store(OUTPUT+pack*edges+row, a | b, active)


@triton.jit(do_not_specialize=["rows", "blocks"])
def _pack_membership_counts(LABELS, BITS, COUNTS, rows, blocks, BLOCK: tl.constexpr):
    block, tile = tl.program_id(0), tl.program_id(1)
    row = block.to(tl.int64)*BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    encoded = tl.load(BITS+tile).to(tl.int64)
    labels = tl.load(LABELS+(encoded >> 6)*rows+row, row < rows, 0).to(tl.uint64)
    selected = (row < rows) & ((labels & (tl.full((), 1, tl.uint64) << (encoded & 63))) != 0)
    tl.store(COUNTS+tile.to(tl.int64)*blocks+block, tl.sum(selected.to(tl.int32), 0))


@triton.jit(do_not_specialize=["rows", "blocks"])
def _compact_pack_memberships(LABELS, BITS, PREFIX, OFFSETS, OUTPUT,
                              rows, blocks, BLOCK: tl.constexpr):
    block, tile = tl.program_id(0), tl.program_id(1)
    row = block.to(tl.int64)*BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    encoded = tl.load(BITS+tile).to(tl.int64)
    labels = tl.load(LABELS+(encoded >> 6)*rows+row, row < rows, 0).to(tl.uint64)
    selected = (row < rows) & ((labels & (tl.full((), 1, tl.uint64) << (encoded & 63))) != 0)
    preceding = tl.load(PREFIX+tile.to(tl.int64)*blocks+block-1, block > 0, 0)
    offset = tl.load(OFFSETS+tile)
    rank = tl.cumsum(selected.to(tl.int32), 0).to(tl.int64)-1
    tl.store(OUTPUT+offset+preceding+rank, row.to(tl.int32), selected)


@triton.jit
def _membership_counts(LABELS, BITS, COUNTS, rows, blocks, BLOCK: tl.constexpr):
    block, tile = tl.program_id(0), tl.program_id(1)
    row = block.to(tl.int64)*BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    labels = tl.load(LABELS+row, row < rows, 0).to(tl.uint64)
    bit = tl.load(BITS+tile).to(tl.uint64)
    selected = (row < rows) & ((labels & (tl.full((), 1, tl.uint64) << bit)) != 0)
    tl.store(COUNTS+tile.to(tl.int64)*blocks+block, tl.sum(selected.to(tl.int32), 0))


@triton.jit
def _compact_memberships(LABELS, BITS, PREFIX, OFFSETS, OUTPUT,
                         rows, blocks, BLOCK: tl.constexpr):
    block, tile = tl.program_id(0), tl.program_id(1)
    row = block.to(tl.int64)*BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    labels = tl.load(LABELS+row, row < rows, 0).to(tl.uint64)
    bit = tl.load(BITS+tile).to(tl.uint64)
    selected = (row < rows) & ((labels & (tl.full((), 1, tl.uint64) << bit)) != 0)
    preceding = tl.load(PREFIX+tile.to(tl.int64)*blocks+block-1, block > 0, 0)
    offset = tl.load(OFFSETS+tile)
    rank = tl.cumsum(selected.to(tl.int32), 0).to(tl.int64)-1
    # These are local offsets into a bounded chunk, not global atom/bond IDs.
    tl.store(OUTPUT+offset+preceding+rank, row.to(tl.int32), selected)


class _HostEdgeChunks:
    """Reuse bounded pinned endpoints, never pin the complete host graph."""

    def __init__(self, source, receiver, device, chunk_edges, *, index_dtype=torch.int64):
        if index_dtype not in (torch.int32, torch.int64):
            raise ValueError("Endpoint staging requires signed integer indices")
        self.source, self.receiver = source, receiver
        self.device = device
        self.chunk_edges = min(source.numel(), chunk_edges)
        self.host_source = torch.empty(self.chunk_edges, dtype=index_dtype, pin_memory=True)
        self.host_receiver = torch.empty_like(self.host_source, pin_memory=True)
        self.gpu_source = torch.empty(self.chunk_edges, device=device, dtype=index_dtype)
        self.gpu_receiver = torch.empty_like(self.gpu_source)

    def __iter__(self):
        if not self.source.numel():
            return
        stream = torch.cuda.current_stream(self.device)
        for begin in range(0, self.source.numel(), self.chunk_edges):
            # The previous kernels and H2D copies must finish before either
            # pinned input or GPU scratch is overwritten. Every hop replays
            # the whole graph against the same immutable BEFORE labels.
            stream.synchronize()
            count = min(self.chunk_edges, self.source.numel()-begin)
            host_source, host_receiver = self.host_source[:count], self.host_receiver[:count]
            host_source.copy_(self.source[begin:begin+count])
            host_receiver.copy_(self.receiver[begin:begin+count])
            source, receiver = self.gpu_source[:count], self.gpu_receiver[:count]
            source.copy_(host_source, non_blocking=True)
            receiver.copy_(host_receiver, non_blocking=True)
            yield begin, source, receiver


def _stream_endpoint_dtype(nodes):
    # The caller's canonical graph retains int64 IDs and guarantees endpoints
    # in [0,N). Only bounded transfer buffers narrow; kernels promote values
    # back to int64 before any label address arithmetic. Larger N stays wide.
    return torch.int32 if nodes < 1 << 31 else torch.int64


def _host_tile_nodes(initial, interior, labels, core, offset, *, layer_prefixes):
    bit = -(1 << 63) if offset == 63 else 1 << offset
    owners = torch.from_numpy(np.sort(core))
    if layer_prefixes:
        first = (((interior & bit) != 0) & ((initial & bit) == 0)).nonzero().flatten().cpu()
        outer = (((labels & bit) != 0) & ((interior & bit) == 0)).nonzero().flatten().cpu()
        return torch.cat((owners, first, outer)), (len(core)+first.numel(), len(core))
    halo = (((labels & bit) != 0) & ((initial & bit) == 0)).nonzero().flatten().cpu()
    return torch.cat((owners, halo)), ()


def _host_incident_bonds(chunks, labels, offsets):
    """Stable, bounded GPU compaction; return selected host chunk offsets.

    One endpoint upload serves every owner in the current 64-bit label pack.
    Counting first bounds even a chunk whose edges touch every tile.
    Chunk starts retain global int64 indexing; bounded local offsets fit int32.
    Their concatenation retains the exact original half-bond ordering.
    """
    return _host_incident_bond_packs(chunks, labels.unsqueeze(0), [offsets])[0]


def _host_incident_bond_packs(chunks, labels, pack_offsets):
    """Share each endpoint upload; keep the established per-pack edge order."""
    results = [[[] for _ in offsets] for offsets in pack_offsets]
    entries = [(group, index, bit) for group, offsets in enumerate(pack_offsets)
               for index, bit in enumerate(offsets)]
    if not entries or not chunks.source.numel():
        return results
    if len(pack_offsets) == 1:
        offsets = pack_offsets[0]
        bits = torch.tensor(offsets, device=chunks.device, dtype=torch.int32)
        for begin, source, receiver in chunks:
            _host_chunk_incident_bonds(begin, source, receiver, labels[0], offsets, bits, results[0])
        return results
    bits = torch.tensor([64*group+bit for group, _, bit in entries],
                        device=chunks.device, dtype=torch.int32)
    for begin, source, receiver in chunks:
        count = source.numel()
        blocks = triton.cdiv(count, 256)
        edge_labels = torch.empty((len(pack_offsets), count), device=chunks.device, dtype=torch.int64)
        counts = torch.empty((len(entries), blocks), device=chunks.device, dtype=torch.int32)
        _edge_label_packs[(blocks, len(pack_offsets))](
            source, receiver, labels, edge_labels, count, labels.shape[1], 256, num_warps=4)
        _pack_membership_counts[(blocks, len(entries))](
            edge_labels, bits, counts, count, blocks, 256, num_warps=4)
        prefix = counts.cumsum(dim=1, dtype=torch.int64)
        totals = prefix[:, -1].cpu().numpy()
        lower = 0
        while lower < len(entries):
            upper, total = lower, 0
            while upper < len(entries) and (upper == lower or
                    (total+int(totals[upper]))*4 <= _COMPACT_BYTES):
                total += int(totals[upper])
                upper += 1
            if total:
                positions = np.empty(upper-lower+1, dtype=np.int64)
                positions[0] = 0
                np.cumsum(totals[lower:upper], out=positions[1:])
                device_positions = torch.from_numpy(positions[:-1]).to(chunks.device)
                compacted = torch.empty(total, device=chunks.device, dtype=torch.int32)
                _compact_pack_memberships[(blocks, upper-lower)](
                    edge_labels, bits[lower:upper], prefix[lower:upper], device_positions,
                    compacted, count, blocks, 256, num_warps=4)
                host = compacted.cpu().numpy()
                for index in range(lower, upper):
                    start, stop = positions[index-lower:index-lower+2]
                    if start != stop:
                        group, output, _ = entries[index]
                        results[group][output].append((begin, host[start:stop]))
                del compacted, device_positions
            lower = upper
        del edge_labels, counts, prefix
    return results


def _host_chunk_incident_bonds(begin, source, receiver, labels, offsets, bits, result):
    count = source.numel()
    blocks = triton.cdiv(count, 256)
    edge_labels = torch.empty(count, device=source.device, dtype=torch.int64)
    counts = torch.empty((len(offsets), blocks), device=source.device, dtype=torch.int32)
    _edge_labels[(blocks,)](source, receiver, labels, edge_labels, count, 256, num_warps=4)
    _membership_counts[(blocks, len(offsets))](
        edge_labels, bits, counts, count, blocks, 256, num_warps=4)
    prefix = counts.cumsum(dim=1, dtype=torch.int64)
    totals = prefix[:, -1].cpu().numpy()
    lower = 0
    while lower < len(offsets):
        upper, total = lower, 0
        while upper < len(offsets) and (upper == lower or
                (total+int(totals[upper]))*4 <= _COMPACT_BYTES):
            total += int(totals[upper])
            upper += 1
        if total:
            positions = np.empty(upper-lower+1, dtype=np.int64)
            positions[0] = 0
            np.cumsum(totals[lower:upper], out=positions[1:])
            device_positions = torch.from_numpy(positions[:-1]).to(source.device)
            compacted = torch.empty(total, device=source.device, dtype=torch.int32)
            _compact_memberships[(blocks, upper-lower)](
                edge_labels, bits[lower:upper], prefix[lower:upper], device_positions,
                compacted, count, blocks, 256, num_warps=4)
            host = compacted.cpu().numpy()
            for index in range(lower, upper):
                start, stop = positions[index-lower:index-lower+2]
                if start != stop:
                    result[index].append((begin, host[start:stop]))
            del compacted, device_positions
        lower = upper


def _host_tiles_from_bonds(source, receiver, lattice, nodes, tile_nodes, tile_bonds):
    # A single O(N) inverse is reused on the CPU. Filling/gathering it is
    # linear and does not sort the complete E-edge graph into a host CSR.
    if not tile_nodes:
        return []
    # Offsets for different pages are views of the same compacted chunks.
    # Otherwise a few late pages can pin every chunk beside the dense tiles.
    # For large streams give each page its own backing array so pieces.clear()
    # below releases its offsets as soon as the page has been materialized.
    if len(tile_nodes) > 1 and source.numel()*4 >= 1 << 30:
        for pieces in tile_bonds:
            if pieces:
                grouped = np.concatenate([rows for _, rows in pieces])
                start = 0
                for i, (chunk, rows) in enumerate(pieces):
                    pieces[i] = (chunk, grouped[start:start+rows.size])
                    start += rows.size
                del grouped, rows
    index_dtype = np.int32 if nodes < 2**31 else np.int64
    inverse = np.empty(nodes, dtype=index_dtype)
    source, receiver, lattice = source.numpy(), receiver.numpy(), lattice.numpy()
    result = []
    for (ordered, core_count, prefixes), pieces in zip(tile_nodes, tile_bonds, strict=True):
        count = sum(piece.size for _, piece in pieces)
        dtype = np.int32 if ordered.numel() < 2**31 else np.int64
        inverse[ordered.numpy()] = np.arange(ordered.numel(), dtype=index_dtype)
        local_source = np.empty(count, dtype=dtype)
        local_receiver = np.empty(count, dtype=dtype)
        local_lattice = np.empty((count, 3), dtype=np.int32)
        begin = 0
        for chunk_begin, bonds in pieces:
            end = begin+bonds.size
            local_source[begin:end] = inverse[source[chunk_begin:][bonds]]
            local_receiver[begin:end] = inverse[receiver[chunk_begin:][bonds]]
            local_lattice[begin:end] = lattice[chunk_begin:][bonds]
            begin = end
        tile = (ordered, core_count, torch.from_numpy(local_source),
                torch.from_numpy(local_receiver), torch.from_numpy(local_lattice))
        result.append(tile+(prefixes,) if prefixes else tile)
        pieces.clear()
    return result


def _build_host_tiles(source, receiver, lattice, cores, nodes, depth, limit,
                      *, layer_prefixes, device, chunk_edges):
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("Host capacity topology construction requires a CUDA target device")
    if any(value.device.type != "cpu" or not value.is_contiguous()
           for value in (source, receiver, lattice)):
        raise ValueError("Host capacity topology requires contiguous CPU tensors")
    if source.dtype != torch.int64 or receiver.dtype != torch.int64 or lattice.dtype != torch.int32:
        raise ValueError("Host capacity topology requires int64 endpoints and int32 lattice")
    if type(chunk_edges) is not int or not 0 < chunk_edges <= _HOST_CHUNK_EDGES:
        raise ValueError(f"chunk_edges must be an integer in [1, {_HOST_CHUNK_EDGES}]")
    if len(cores) == 1 and len(cores[0]) == nodes:
        dtype = torch.int32 if nodes < 2**31 else torch.int64
        return [(torch.arange(nodes), nodes, source.to(dtype), receiver.to(dtype), lattice)], []
    from ..hp.host_stream_budget import stream_pack_budget

    packs, packing = stream_pack_budget(nodes, len(cores), depth, chunk_edges, device=device)
    endpoint_dtype = _stream_endpoint_dtype(nodes)
    packing.update(endpoint_dtype=str(endpoint_dtype),
                   endpoint_bytes_per_edge=8 if endpoint_dtype == torch.int32 else 16)
    import os
    if os.environ.get("HPX_CAPACITY_BUILD_TRACE") == "1":
        import json
        import sys

        print("[HPX_HOST_STREAM_PAGE_BUILD] " + json.dumps(packing), file=sys.stderr, flush=True)
    if packs > 1:
        return _build_shared_host_tiles(source, receiver, lattice, cores, nodes, depth, limit,
            layer_prefixes=layer_prefixes, device=device, chunk_edges=chunk_edges, packs=packs)
    chunks = _HostEdgeChunks(source, receiver, device, chunk_edges,
                             index_dtype=endpoint_dtype)
    result, oversized = [None]*len(cores), []
    for begin in range(0, len(cores), 64):
        pack = cores[begin:begin+64]
        seed = np.zeros(nodes, dtype=np.uint64)
        for offset, core in enumerate(pack):
            seed[core] = np.uint64(1) << np.uint64(offset)
        initial = torch.from_numpy(seed.view(np.int64)).to(device)
        labels = initial
        for _ in range(depth):
            interior = labels
            following = labels.clone()
            # All chunks read BEFORE and atomically accumulate into AFTER.
            # Swapping only after the complete pass is essential: swapping
            # after each chunk would compose extra hops along chunk order.
            for _, left, right in chunks:
                _expand[(triton.cdiv(left.numel(), 256),)](
                    left, right, labels, following, left.numel(), 256, num_warps=4)
            labels = following
        bits = torch.arange(len(pack), device=device, dtype=torch.int32)
        blocks = triton.cdiv(nodes, 256)
        counts = torch.empty((len(pack), blocks), device=device, dtype=torch.int32)
        if blocks:
            _membership_counts[(blocks, len(pack))](
                labels, bits, counts, nodes, blocks, 256, num_warps=4)
        totals = counts.sum(dim=1, dtype=torch.int64).cpu().tolist()
        offsets, metadata = [], []
        for offset, core in enumerate(pack):
            if totals[offset] > limit:
                oversized.append(begin+offset)
                continue
            ordered, prefixes = _host_tile_nodes(initial, interior, labels, core, offset,
                                                 layer_prefixes=layer_prefixes)
            offsets.append(offset)
            metadata.append((ordered, len(core), prefixes))
        bonds = _host_incident_bonds(chunks, interior, offsets)
        tiles = _host_tiles_from_bonds(source, receiver, lattice, nodes, metadata, bonds)
        for offset, tile in zip(offsets, tiles, strict=True):
            result[begin+offset] = tile
        del initial, interior, labels, following, counts, bits
    return result, oversized


def _build_shared_host_tiles(source, receiver, lattice, cores, nodes, depth, limit,
                             *, layer_prefixes, device, chunk_edges, packs):
    """Replay one canonical edge stream for several independent label packs.

    Every hop reads immutable BEFORE labels across the entire edge stream.
    Edge compaction and node ordering remain the single-pack operations, so
    pages have identical integer payloads and retain their original traversal.
    """
    chunks = _HostEdgeChunks(source, receiver, device, chunk_edges,
                             index_dtype=_stream_endpoint_dtype(nodes))
    result, oversized = [None]*len(cores), []
    for begin in range(0, len(cores), 64*packs):
        batch = cores[begin:begin+64*packs]
        groups = [batch[start:start+64] for start in range(0, len(batch), 64)]
        initial = torch.empty((len(groups), nodes), device=device, dtype=torch.int64)
        for group, pack in enumerate(groups):
            seed = np.zeros(nodes, dtype=np.uint64)
            for offset, core in enumerate(pack):
                seed[core] = np.uint64(1) << np.uint64(offset)
            initial[group].copy_(torch.from_numpy(seed.view(np.int64)))
            del seed
        labels = initial
        for _ in range(depth):
            interior = labels
            following = labels.clone()
            for _, left, right in chunks:
                _expand_packs[(triton.cdiv(left.numel(), 256), len(groups))](
                    left, right, labels, following, left.numel(), nodes, 256, num_warps=4)
            labels = following
        pack_offsets, pack_metadata = [], []
        for group, pack in enumerate(groups):
            bits = torch.arange(64*group, 64*group+len(pack), device=device, dtype=torch.int32)
            blocks = triton.cdiv(nodes, 256)
            counts = torch.empty((len(pack), blocks), device=device, dtype=torch.int32)
            if blocks:
                _pack_membership_counts[(blocks, len(pack))](
                    labels, bits, counts, nodes, blocks, 256, num_warps=4)
            totals = counts.sum(dim=1, dtype=torch.int64).cpu().tolist()
            offsets, metadata = [], []
            for offset, core in enumerate(pack):
                if totals[offset] > limit:
                    oversized.append(begin+64*group+offset)
                    continue
                ordered, prefixes = _host_tile_nodes(initial[group], interior[group], labels[group],
                    core, offset, layer_prefixes=layer_prefixes)
                offsets.append(offset)
                metadata.append((ordered, len(core), prefixes))
            pack_offsets.append(offsets)
            pack_metadata.append(metadata)
            del counts, bits
        bonds = _host_incident_bond_packs(chunks, interior, pack_offsets)
        del initial, interior, labels, following
        for group, (offsets, metadata, pieces) in enumerate(
                zip(pack_offsets, pack_metadata, bonds, strict=True)):
            tiles = _host_tiles_from_bonds(source, receiver, lattice, nodes, metadata, pieces)
            for offset, tile in zip(offsets, tiles, strict=True):
                result[begin+64*group+offset] = tile
    return result, oversized


@torch.no_grad()
def build_tiles(source, receiver, lattice, cores, nodes, depth, limit, *, layer_prefixes=False,
                device=None, chunk_edges=_HOST_CHUNK_EDGES, incident_index=None):
    """Return host tile tuples and oversized core indices for further splitting.

    Each bit independently tracks one owner's complete undirected K-hop halo.
    Edge selection uses the K-1 labels, retaining exactly every incident bond
    needed by the K message layers, rather than an induced boundary subgraph.
    Packs of 64 owners impose no limit on the total number of spatial tiles.
    With layer_prefixes, D2 nodes are ordered owner/one-hop/two-hop and each
    tuple also carries the first-stage and final-stage receiver counts.
    An explicitly supplied HostIncidentIndex uses the same canonical order and
    may be shared across both page stages/retries, then closed by its caller.
    """
    if depth < 1:
        raise ValueError("Expected at least one message layer")
    if layer_prefixes and depth != 2:
        raise ValueError("Layer-prefix tiles require two message layers")
    if source.ndim != 1 or receiver.shape != source.shape or lattice.shape != (source.numel(), 3):
        raise ValueError("Expected half-bond endpoints [E] and lattice [E,3]")
    if incident_index is not None and source.device.type != "cpu":
        raise ValueError("Temporary CPU incidence requires canonical CPU endpoints")
    if source.device.type == "cpu":
        if device is None:
            raise ValueError("Host capacity topology requires an explicit CUDA target device")
        if incident_index is not None:
            from .capacity_incident import HostIncidentIndex

            if not isinstance(incident_index,HostIncidentIndex):
                raise TypeError("Expected a temporary HostIncidentIndex")
            if torch.device(device).type != "cuda":
                raise ValueError("Host capacity topology construction requires a CUDA target device")
            candidate = incident_index.try_build_tiles(source,receiver,lattice,cores,nodes,depth,limit,
                                                       layer_prefixes=layer_prefixes)
            if candidate is not None:
                return candidate
        return _build_host_tiles(source, receiver, lattice, cores, nodes, depth, limit,
                                 layer_prefixes=layer_prefixes, device=device, chunk_edges=chunk_edges)
    if (source.device.type != "cuda" or receiver.device != source.device
            or lattice.device != source.device or device is not None and torch.device(device) != source.device):
        raise ValueError("Capacity topology construction requires matching CUDA tensors")
    source, receiver = source.long().contiguous(), receiver.long().contiguous()
    lattice = lattice.int().contiguous()
    if len(cores) == 1 and len(cores[0]) == nodes:
        dtype = torch.int32 if nodes < 2**31 else torch.int64
        return [(torch.arange(nodes), nodes, source.cpu().to(dtype),
                 receiver.cpu().to(dtype), lattice.cpu())], []
    result = [None]*len(cores)
    oversized = []
    mask = torch.empty(source.numel(), device=source.device, dtype=torch.bool)
    for begin in range(0, len(cores), 64):
        pack = cores[begin:begin+64]
        seed = np.zeros(nodes, dtype=np.uint64)
        for offset, core in enumerate(pack):
            seed[core] = np.uint64(1) << np.uint64(offset)
        initial = torch.from_numpy(seed.view(np.int64)).to(source.device)
        labels = initial
        for _ in range(depth):
            interior = labels
            following = labels.clone()
            if source.numel():
                _expand[(triton.cdiv(source.numel(), 256),)](
                    source, receiver, labels, following, source.numel(), 256, num_warps=4)
            labels = following
        for offset, core in enumerate(pack):
            index = begin+offset
            bit = -(1 << 63) if offset == 63 else 1 << offset
            halo = (((labels & bit) != 0) & (initial != bit)).nonzero().flatten()
            count = len(core)+halo.numel()
            if count > limit:
                oversized.append(index)
                continue
            owners = torch.from_numpy(np.sort(core)).to(source.device)
            if layer_prefixes:
                first_halo = (((interior & bit) != 0) & (initial != bit)).nonzero().flatten()
                outer_halo = (((labels & bit) != 0) & ((interior & bit) == 0)).nonzero().flatten()
                ordered = torch.cat((owners, first_halo, outer_halo))
                prefixes = (len(core)+first_halo.numel(), len(core))
            else:
                ordered, prefixes = torch.cat((owners, halo)), ()
            dtype = torch.int32 if count < 2**31 else torch.int64
            inverse = torch.empty(nodes, device=source.device, dtype=dtype)
            inverse[ordered] = torch.arange(count, device=source.device, dtype=dtype)
            if source.numel():
                _incident[(triton.cdiv(source.numel(), 256),)](
                    source, receiver, interior, mask, source.numel(), bit, 256, num_warps=4)
                bonds = mask.nonzero().flatten()
            else:
                bonds = source.new_empty(0)
            result[index] = (ordered.cpu(), len(core), inverse[source[bonds]].cpu(),
                             inverse[receiver[bonds]].cpu(), lattice[bonds].cpu())
            if layer_prefixes:
                result[index] += (prefixes,)
    return result, oversized
