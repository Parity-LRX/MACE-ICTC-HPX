"""Single-pack host staging narrows transfers, while label addresses stay wide.

Numerical cases run only in the remote CUDA batch suite. Boundary selection
uses metadata alone and never allocates arrays with billions of nodes.
"""

import numpy as np
import pytest
import torch

from mace_ictc.models import capacity_topology


@pytest.mark.parametrize("nodes,expected", [((1 << 31)-1, torch.int32),
                                          (1 << 31, torch.int64),
                                          ((1 << 31)+1, torch.int64)])
def test_endpoint_staging_dtype_at_signed_int32_node_boundary(nodes, expected):
    assert capacity_topology._stream_endpoint_dtype(nodes) == expected


@pytest.fixture
def cuda_device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return torch.device("cuda")


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("depth", [1, 3])
def test_single_pack_expand_and_edge_labels_match_bfs_for_both_endpoint_dtypes(
        cuda_device, index_dtype, depth):
    from test_capacity_topology import _bfs_tile

    nodes = 71
    canonical_source = torch.cat((torch.arange(nodes-1), torch.tensor([17])))
    canonical_receiver = torch.cat((torch.arange(1, nodes), torch.tensor([17])))
    # Encode the canonical edge ordinal in the lattice oracle so its selected
    # rows also check compaction order independently of endpoint values.
    lattice = torch.zeros(canonical_source.numel(), 3, dtype=torch.int32)
    lattice[:, 0] = torch.arange(canonical_source.numel(), dtype=torch.int32)
    source = canonical_source.to(device=cuda_device, dtype=index_dtype)
    receiver = canonical_receiver.to(device=cuda_device, dtype=index_dtype)
    labels = torch.zeros(nodes, device=cuda_device, dtype=torch.int64)
    labels[0], labels[63] = 1, -(1 << 63)
    for _ in range(depth):
        interior = labels
        following = labels.clone()
        capacity_topology._expand[(1,)](source, receiver, labels, following,
                                        source.numel(), 256, num_warps=4)
        labels = following
    edge_labels = torch.empty(source.numel(), device=cuda_device, dtype=torch.int64)
    capacity_topology._edge_labels[(1,)](source, receiver, interior, edge_labels,
                                        source.numel(), 256, num_warps=4)
    for owner, bit in ((0, 1), (63, -(1 << 63))):
        expected = _bfs_tile(canonical_source, canonical_receiver, lattice,
                             np.array([owner], dtype=np.int64), depth, False)
        reached = ((labels & bit) != 0).nonzero().flatten().cpu()
        torch.testing.assert_close(reached, expected[0].sort().values)
        incident = ((edge_labels & bit) != 0).nonzero().flatten().cpu().int()
        torch.testing.assert_close(incident, expected[4][:, 0])
    assert canonical_source.dtype == canonical_receiver.dtype == torch.int64


@pytest.mark.parametrize("depth,prefixes,chunk", [(2, True, 7), (3, False, 37)])
@pytest.mark.parametrize("pack_policy", ["forced", "snapshot_unavailable"])
def test_actual_single_pack_builder_uses_int32_staging_and_preserves_complete_bfs(
        cuda_device, monkeypatch, depth, prefixes, chunk, pack_policy):
    from test_capacity_topology import _bfs_tile
    from mace_ictc.hp import host_stream_budget

    monkeypatch.setenv("HPX_CAPACITY_STREAM_PACKS", "1" if pack_policy == "forced" else "auto")
    if pack_policy == "snapshot_unavailable":
        def unavailable(*args, **options):
            raise RuntimeError("injected CUDA memory snapshot failure")

        monkeypatch.setattr(host_stream_budget, "cuda_memory_snapshot", unavailable)
    original_chunks, staging = capacity_topology._HostEdgeChunks, []

    def inspect_chunks(*arguments, **options):
        chunks = original_chunks(*arguments, **options)
        staging.append((chunks.host_source.dtype, chunks.host_receiver.dtype,
                        chunks.gpu_source.dtype, chunks.gpu_receiver.dtype))
        return chunks

    def shared_path(*args, **options):
        pytest.fail("This policy must use the single-pack builder")

    monkeypatch.setattr(capacity_topology, "_HostEdgeChunks", inspect_chunks)
    monkeypatch.setattr(capacity_topology, "_build_shared_host_tiles", shared_path)
    # Match the existing streamed-host BFS fixture: bit 63 in two packs, a
    # third partial pack, isolated nodes, a periodic self bond and signed shifts.
    ring, nodes = 137, 149
    source = torch.cat((torch.arange(ring), torch.arange(ring), torch.tensor([17, 91])))
    receiver = torch.cat(((torch.arange(ring)+1) % ring,
                          (torch.arange(ring)+3) % ring, torch.tensor([17, 4])))
    lattice = torch.zeros(source.numel(), 3, dtype=torch.int32)
    lattice[ring-1, 0] = 1
    lattice[2*ring-3:2*ring, 0] = 1
    lattice[-2], lattice[-1] = torch.tensor([1, 0, 0]), torch.tensor([0, -1, 0])
    original = source.clone(), receiver.clone(), lattice.clone()
    cores = [np.array([owner], dtype=np.int64) for owner in range(nodes)]
    tiles, oversized = capacity_topology.build_tiles(
        source, receiver, lattice, cores, nodes, depth, nodes,
        layer_prefixes=prefixes, device=cuda_device, chunk_edges=chunk)
    assert not oversized
    assert staging == [(torch.int32,)*4]
    assert source.dtype == receiver.dtype == torch.int64
    assert lattice.dtype == torch.int32
    for actual, saved in zip((source, receiver, lattice), original, strict=True):
        torch.testing.assert_close(actual, saved)
    for core, actual in zip(cores, tiles, strict=True):
        expected = _bfs_tile(source, receiver, lattice, core, depth, prefixes)
        assert actual[1] == expected[1]
        for index in (0, 2, 3, 4):
            torch.testing.assert_close(actual[index], expected[index])
        if prefixes:
            assert actual[5] == expected[5]
    assert tiles[63][0][0].item() == 63
    assert tiles[127][0][0].item() == 127


def test_single_pack_builder_still_requires_canonical_cpu_int64_endpoints():
    source = torch.tensor([0, 1], dtype=torch.int32)
    receiver = torch.tensor([1, 2], dtype=torch.int64)
    lattice = torch.zeros(2, 3, dtype=torch.int32)
    with pytest.raises(ValueError, match="requires int64 endpoints and int32 lattice"):
        capacity_topology.build_tiles(source, receiver, lattice, [np.array([0])],
                                      3, 1, 3, device="cuda", chunk_edges=1)
