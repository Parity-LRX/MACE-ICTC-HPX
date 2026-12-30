# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Single-rank native paging for frozen two-interaction foundation models.

Estimate the leading live buffers from the converted model. The estimate is
a scheduling heuristic, not an allocation guarantee. No trial inference,
weight reads, device-name dispatch or change to the physical graph is needed.
"""

from dataclasses import dataclass

from .native_capacity_budget import NativeCapacityBudgetExhausted, cuda_memory_snapshot


@dataclass(frozen=True)
class _Workspace:
    # Bytes per final receiver, first receiver, halo-inclusive atom and bond.
    owner: int
    first: int
    node: int
    edge: int
    fixed: int
    full_bank: int = 0
    compact_bank: int = 0
    widest_gate: int = 0

    def estimate(self, owners, first, nodes, edges):
        # MH-1 auto expands gates only when 2*edges*widest_gate covers
        # four times the table value count. Each stored value takes 4 bytes.
        # A tile may contain fewer species than the LAMMPS type map.
        bank = max(self.compact_bank, min(self.full_bank, 2*edges*self.widest_gate))
        return (self.fixed + bank + self.owner*owners + self.first*first
                + self.node*nodes + self.edge*edges)


def _workspace(backend):
    """Read only dimensions available before the first topology is installed."""
    if (getattr(backend, "depth", None) != 2 or backend.kind not in ("omat", "mh1")
            or len(backend.exchange_widths) != 1):
        return None
    field, = backend.exchange_widths
    model, species = backend.model, backend._capacity_elements
    if backend.kind == "omat":
        # Explicit radial/workspace schedules can have different lifetimes.
        if backend.options.get("mode") != "auto" or backend.options.keys() - {"mode", "lower"}:
            return None
        core = model.core
        c = core.channels
        h = (core.ictd_fix_edge_lmax+1)**2
        first, last = core.interactions
        # Bounded OMat projects one magnetic degree at a time. Charge the
        # widest raw path block, both messages, state and field/adjoint.
        paths = last.message_linear.in_channels_by_l
        path = max((2*ell+1)*width for ell, width in paths.items())
        # The degree GEMM output coexists with the raw scratch and the
        # assembled message until it has been copied into the latter.
        block = c*(2*last.target_lmax+1)
        hidden = c*(core.products[0].target_lmax+1)**2
        # Index arrays, FP64 shifts, geometry, radial locals and angular VJP.
        # Allow for the species moments and paged node replay independently of N.
        fixed = (512 << 20) + 4*8192*h*species*64
        return _Workspace(4*(c*(last.target_lmax+1)**2 + path + block + 2*c),
                          4*(c*(first.target_lmax+1)**2 + hidden),
                          8*field + 256, 224 + 8*h, fixed)

    if backend.radial_bank != "auto":
        return None
    h = (model.edge_lmax+1)**2
    # pack_stages replaces the e3nn linear in-place on first activation.
    # Subsequent neighbor rebuilds see PackedLinear with the same output width.
    linear = model.native.products[0].linear
    hidden = linear.output_width if hasattr(linear, "output_width") else linear.irreps_out.dim
    # MH-1 convolution width and hidden width are independent. The second
    # raw message and its cotangent coexist with the first message, hidden
    # states, projected fields and the per-half-bond harmonic Jacobian.
    first, last = (layer.channels * sum((2*ell+1)*count
                   for ell, count in layer.tp.path_counts_by_l.items())
                   for layer in model.convolutions)
    gates = [layer.projection[-1].out_features for layer in model.convolutions]
    # 192 intervals with six FP32 coefficients per gate and density column.
    # The compact table stores radial hidden values and a cutoff column.
    column = 4*species**2*192*6
    full = column*sum(width+1 for width in gates)
    compact = column*sum(layer.hidden_width+2 for layer in model.convolutions)
    return _Workspace(8*last, 4*(first+3*hidden),
                      12*field + 4*model.native.atomic_numbers.numel() + 256,
                      384 + 16*h, 768 << 20, full, compact, max(gates))


@dataclass(frozen=True)
class NativeFoundationPages:
    workspace: _Workspace
    owners: int
    limit: int
    available: int
    diagnostics: dict

    def cost(self, tile):
        nodes, core, source, _, _, *prefix = tile
        n = nodes.numel()
        first = prefix[0][0] if prefix else n
        return self.workspace.estimate(core, first, n, source.numel())

    def fits(self, tile):
        required = self.cost(tile)
        if required > self.available and tile[1] == 1:
            raise NativeCapacityBudgetExhausted(dict(self.diagnostics,
                reason="indivisible_page", required_page_bytes=required))
        return required <= self.available

    def finalize(self, tiles):
        peak = max(map(self.cost, tiles))
        if peak > self.available:
            raise NativeCapacityBudgetExhausted(dict(self.diagnostics,
                reason="page_exceeds_budget", required_page_bytes=peak))
        return dict(self.diagnostics, tiles=len(tiles), cache_enabled=False,
                    planned_peak_bytes=peak, route="direct" if len(tiles) == 1 else "streamed")


def native_foundation_pages(backend, *, atoms, edges, nominal_owners, nominal_limit,
                            memory_snapshot=None):
    """Caller gates native single-rank host topology, CUDA and automatic bounds."""
    work = _workspace(backend)
    if work is None or atoms < 1 or edges < 1:
        return None
    memory = cuda_memory_snapshot(backend.device) if memory_snapshot is None else memory_snapshot
    unused = max(0, memory.torch_reserved_bytes - memory.torch_allocated_bytes)
    reusable = min(memory.total_bytes, memory.driver_free_bytes + unused)
    native = max(64*atoms, 2*edges)
    headroom = native + max(512 << 20, reusable//8)
    direct = work.estimate(atoms, atoms, atoms, edges)
    full = direct <= reusable - headroom
    output = 0 if full else 44*atoms
    available = reusable - headroom - output
    info = dict(policy="native_foundation_d2", kind=backend.kind, depth=2,
                num_atoms=atoms, half_bonds=edges, nominal_tile_atoms=nominal_owners,
                nominal_max_tile_atoms=nominal_limit, driver_free_bytes=memory.driver_free_bytes,
                total_bytes=memory.total_bytes, torch_reserved_unused_bytes=unused,
                available_reusable_bytes=reusable, headroom_bytes=headroom,
                native_return_reserve_bytes=native + (512 << 20), future_output_bytes=output,
                available_working_bytes=available, direct_peak_bytes=direct,
                direct_block_admitted=full, workspace=vars(work).copy())
    if available < work.estimate(1, 1, 1, 0):
        raise NativeCapacityBudgetExhausted(dict(info, reason="no_page_workspace"))
    # Start with the fewest possible spatial cuts. Check the actual two-hop
    # closure of each core before accepting it, including in dense regions.
    owners = atoms
    while owners > 1 and work.estimate(owners, owners, owners,
                                       (edges*owners+atoms-1)//atoms) > available:
        owners = (owners+1)//2
    limit = min(atoms, 2*owners)
    info.update(effective_tile_atoms=owners, effective_max_tile_atoms=limit)
    return NativeFoundationPages(work, owners, limit, available, info)
