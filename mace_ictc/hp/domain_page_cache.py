# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Bound retained immutable MPI page topologies independently of graph size.

Only complete sets of D2 device-page descriptors are admitted. Oversized or
host-state domains retain the streaming schedule, without an eviction cycle.
Topology retention keeps no geometry or autograd tape. Detached message
checkpoints are scoped to one energy-and-force evaluation.
"""
from dataclasses import dataclass


def live_projection_credit(*, model_kind, storage, phase, field, nodes, width, device, rank_field_bytes):
    """Avoid charging the current owner projection twice during admission.

    The OMat first-page probe runs after its independent rank field has been
    allocated. Qualified phase bounds already include that exact field.
    Other residents, views and metadata-only estimates receive no credit.
    """
    import torch

    if (model_kind != 'omat' or storage != 'device' or phase != 'projection'
            or not torch.is_tensor(field) or not field.is_cuda
            or field.device != device or field.dtype != torch.float32
            or field.layout != torch.strided or tuple(field.shape) != (nodes, width)
            or field.requires_grad or field._base is not None
            or not field.is_contiguous() or field.storage_offset() != 0):
        return 0
    size = field.numel()*field.element_size()
    return size if (type(rank_field_bytes) is int and size == rank_field_bytes
                    and field.untyped_storage().nbytes() == size) else 0


def topology_cache_budget(*, page_nodes, page_edges, nodes, feature_width,
                          channels, angular_size, model_species, model_kind,
                          total_bytes, reusable_bytes, device_state, requested,
                          coefficient_bytes=0, page_working_bytes=None):
    if requested not in ('0', '1', 'auto'):
        raise ValueError('HPX_MPI_PAGE_CACHE must be 0, 1 or auto')
    sizes = tuple(page_nodes), tuple(page_edges)
    if len(sizes[0]) != len(sizes[1]):
        raise ValueError('Page node and edge counts must have equal length')
    values = (*sizes[0], *sizes[1], nodes, feature_width, channels,
              angular_size, model_species, total_bytes, reusable_bytes, coefficient_bytes)
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError('Page cache dimensions must be nonnegative integers')
    if not feature_width or not channels or not angular_size:
        raise ValueError('Page cache feature dimensions must be positive')
    # Endpoints/lattice/incidence/sender types: 52E. The node allowance
    # includes IDs, species/masks, offsets, model-type and packed row maps.
    # OMat also retains its original full-element attributes and embedding.
    node_bytes = 160 + (4*(model_species + channels) if model_kind == 'omat' else 0)
    # Indexed OMat moment transposes retain up to two int64 edge IDs per
    # half bond, in addition to the ordinary graph's incidence arrays.
    edge_bytes = 68 if model_kind == 'omat' else 52
    virial_metadata = 16*sum((edges+255)//256 for edges in sizes[1]) + 16*len(sizes[1])
    retained = edge_bytes*sum(sizes[1]) + node_bytes*sum(sizes[0]) + virial_metadata
    # Admission requires a model-qualified bound, including actual path and
    # communication widths. Dimensions alone cannot bound a compute page.
    if page_working_bytes is not None and (type(page_working_bytes) is not int
                                           or page_working_bytes < 0):
        raise ValueError('Page working bytes must be a nonnegative integer')
    working = (page_working_bytes or 0) + coefficient_bytes
    reserve = max(256 << 20, total_bytes//4)
    limit = min(total_bytes//5, max(0, reusable_bytes-working-reserve))
    reason = ('disabled' if requested == '0' else 'host_state' if not device_state
              else 'unsupported_model' if model_kind not in ('ordinary', 'omat')
              else 'no_pages' if not sizes[0]
              else 'unqualified_page_workspace' if page_working_bytes is None
              else 'complete_topologies_fit' if retained <= limit else 'streaming_memory_budget')
    return dict(enabled=reason == 'complete_topologies_fit', reason=reason,
                requested=requested, retained_bytes=retained, limit_bytes=limit,
                page_working_bytes=working, native_library_reserve_bytes=reserve,
                coefficient_preparation_bytes=coefficient_bytes,
                virial_metadata_bytes=virial_metadata,
                page_count=len(sizes[0]), schema='d2_immutable_page_topologies_v1')


@dataclass(frozen=True)
class PageTopologyState:
    """Only graph-dependent fields that ``set_topology`` installs."""
    graph: object
    owned_mask: object
    exchange: object
    atom_offsets: object
    total_offset: float
    plan: object
    ids: object

    @classmethod
    def capture(cls, backend, ids):
        return cls(backend.graph, backend.owned_mask, backend.exchange,
                   backend.atom_offsets, backend.total_offset, backend.plan, ids)

    def restore(self, backend):
        backend.graph = self.graph
        backend.owned_mask = self.owned_mask
        backend.exchange = self.exchange
        backend.atom_offsets = self.atom_offsets
        backend.total_offset = self.total_offset
        backend.plan = self.plan


def retire_page_geometry(backend):
    graph = getattr(backend, 'graph', None)
    if graph is not None:
        # OMat's cell-shift memo is geometry, not part of the topology cache.
        graph._cell_cache = None


class PageMessageCache:
    """Keep whole-page FP32 primals for one evaluation within a byte limit.

    Pages that do not fit keep their original recomputation. Stored values
    are immutable, and every read returns independent writable storage.
    """

    def __init__(self, limit_bytes):
        if type(limit_bytes) is not int or limit_bytes < 0:
            raise ValueError('Message cache limit must be a nonnegative integer')
        self.limit_bytes = limit_bytes
        self.used_bytes = 0
        self.pages = {}

    def capture(self, key, values, owners):
        import torch

        if (values.ndim != 2 or values.dtype != torch.float32
                or type(owners) is not int or not 0 <= owners <= values.size(0)):
            raise ValueError('Expected an FP32 page message with a valid owner prefix')
        if key in self.pages:
            return True
        required = owners*values.size(1)*values.element_size()
        if required > self.limit_bytes-self.used_bytes:
            return False
        # Charge the new payload only after a successful allocation. The
        # original forward value is already part of the working-set bound.
        saved = values[:owners].detach().clone(memory_format=torch.contiguous_format)
        self.pages[key] = saved
        self.used_bytes += required
        return True

    def get(self, key):
        saved = self.pages.get(key)
        return None if saved is None else saved.clone()
