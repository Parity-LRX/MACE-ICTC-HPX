# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Validated, reusable topology for the periodic half-bond schedule."""

import numpy as np
import torch


def _host_array(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


class PeriodicGraph:
    """An immutable snapshot of a complete bidirectional neighbor list.

    Prepare again when the neighbor list, element assignments or batch changes.
    Positions and cells can change while the caller's neighbor list stays valid.
    """

    @classmethod
    def from_directed(cls, atomic_numbers, batch, edge_src, edge_dst, edge_shifts, *, device=None):
        """Pair (source, receiver, shift) with (receiver, source, -shift)."""
        if torch.is_inference_mode_enabled():
            with torch.inference_mode(False):
                return cls.from_directed(atomic_numbers, batch, edge_src, edge_dst, edge_shifts, device=device)
        if device is None and torch.is_tensor(atomic_numbers):
            device = atomic_numbers.device
        numbers, batch, source, receiver, lattice = map(
            _host_array, (atomic_numbers, batch, edge_src, edge_dst, edge_shifts)
        )
        if (numbers.ndim != 1 or not numbers.size or batch.shape != numbers.shape
                or source.ndim != 1 or receiver.shape != source.shape or lattice.shape != (source.size, 3)):
            raise ValueError("Expected nonempty atomic numbers and batch [N], edges [E], lattice shifts [E,3]")
        if any(a.dtype.kind not in "iu" for a in (numbers, batch, source, receiver)):
            raise ValueError("Atomic numbers, batch and edge indices must be integers")
        if (numbers.min() < 0 or numbers.max() > np.iinfo(np.int64).max or batch.min() < 0
                or batch.max() > np.iinfo(np.int64).max):
            raise ValueError("Atomic numbers or batch indices out of range")
        n = numbers.size
        if (np.any(source < 0) or np.any(source >= n) or np.any(receiver < 0) or np.any(receiver >= n)
                or np.any(batch[source] != batch[receiver])):
            raise ValueError("Bond endpoints must belong to the same graph")
        if (lattice.dtype.kind not in "iuf" or not np.isfinite(lattice).all()
                or not np.equal(lattice, np.rint(lattice)).all()
                or np.any(np.abs(lattice.astype(np.float64)) >= 2**31)):
            raise ValueError("Lattice shifts must be integers with magnitude below 2**31")
        lattice = lattice.astype(np.int32, copy=False)

        reverse = source > receiver
        same_atom = source == receiver
        leading = same_atom
        for shift in lattice.T:
            reverse |= leading & (shift < 0)
            leading &= shift == 0
        if leading.any():
            raise ValueError("A self bond requires a nonzero periodic shift")
        start, end = np.minimum(source, receiver), np.maximum(source, receiver)
        shift = np.where(reverse[:, None], -lattice, lattice)
        order = np.lexsort((reverse, shift[:, 2], shift[:, 1], shift[:, 0], end, start))
        forward, backward = order[::2], order[1::2]
        if (not np.array_equal(start[forward], start[backward])
                or not np.array_equal(end[forward], end[backward])
                or not np.array_equal(shift[forward], shift[backward])
                or reverse[forward].any() or not reverse[backward].all()):
            raise ValueError("Every periodic edge requires a matching reverse edge")
        previous, current = forward[:-1], forward[1:]
        if np.any((start[previous] == start[current]) & (end[previous] == end[current])
                  & (shift[previous] == shift[current]).all(axis=1)):
            raise ValueError("Duplicate periodic bond")

        source, receiver, lattice = source[forward], receiver[forward], lattice[forward]
        destinations = np.concatenate((receiver, source)).astype(np.int64, copy=False)
        senders = np.concatenate((source, receiver)).astype(np.int64, copy=False)
        bond_count = len(source)
        ids = np.arange(bond_count, dtype=np.int64)
        codes = np.concatenate((2 * ids, 2 * ids + 1))
        csr_order = np.lexsort((codes, destinations))
        ptr = np.concatenate(([0], np.bincount(destinations, minlength=n).cumsum()))
        species, node_type = np.unique(numbers, return_inverse=True)

        graph = cls.__new__(cls)
        graph._numbers = torch.tensor(numbers.astype(np.int64, copy=False), device=device)
        graph._batch = torch.tensor(batch.astype(np.int64, copy=False), device=device)
        graph._min_cells = int(batch.max()) + 1
        graph._source = torch.as_tensor(source, dtype=torch.long, device=device)
        graph._receiver = torch.as_tensor(receiver, dtype=torch.long, device=device)
        graph._lattice = torch.as_tensor(lattice, device=device)
        graph._bond_batch = None if graph._min_cells == 1 else graph._batch[graph._source]
        graph._pointer = torch.as_tensor(ptr, dtype=torch.long, device=device)
        graph._incidences = torch.as_tensor(codes[csr_order], device=device)
        graph._node_type = torch.as_tensor(node_type, dtype=torch.long, device=device)
        graph._sender_type = torch.as_tensor(node_type[senders[csr_order]], dtype=torch.int32, device=device)
        graph._species = tuple(map(int, species))
        graph._species_rows = tuple(
            torch.as_tensor(np.flatnonzero(node_type == i), device=device) for i in range(len(species))
        )
        graph._cell_cache = None
        graph._species_cache = None
        graph._native_types_cache = None
        return graph

    @classmethod
    @torch.no_grad()
    def from_training_directed(cls, atomic_numbers, batch, edge_src, edge_dst, edge_shifts, *, device):
        """Validate and pair ordinary training edges on CUDA when the key fits.

        Pairs are sorted exactly as in from_directed. Rebuild this immutable
        snapshot whenever connectivity, species, batch or shifts change.
        """
        return cls._pair_training_directed(atomic_numbers, batch, edge_src, edge_dst, edge_shifts,
                                           device=device)

    @classmethod
    @torch.no_grad()
    def _pair_training_directed(cls, atomic_numbers, batch, edge_src, edge_dst, edge_shifts, *, device,
                                frame_builder=None):
        """Offer validated single-cell half bonds to the current training frame only."""
        args = atomic_numbers, batch, edge_src, edge_dst, edge_shifts

        def host():
            return cls.from_directed(*args, device=device)

        integers = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
        if (device is None or torch.device(device).type != "cuda" or torch.is_inference_mode_enabled()
                or not all(torch.is_tensor(v) and v.layout == torch.strided for v in args)
                or not all(v.dtype in integers for v in args[:4])
                or edge_shifts.dtype not in integers + (torch.float16, torch.float32, torch.float64)
                or atomic_numbers.ndim != 1 or not atomic_numbers.numel() or batch.shape != atomic_numbers.shape
                or edge_src.ndim != 1 or edge_src.numel() < 4096 or edge_src.numel() % 2
                or edge_dst.shape != edge_src.shape or edge_shifts.shape != (edge_src.numel(), 3)):
            return host()

        n = atomic_numbers.numel()
        # Pair ID, three biased signed shifts and one orientation bit fit
        # a non-negative int64. Out-of-range shifts use the reference path.
        bits = min(10, (62 - 2*(n-1).bit_length()) // 3)
        if bits < 2:
            return host()
        bias = 1 << (bits - 1)
        numbers, groups, src, dst = (v.detach().to(device=device, dtype=torch.long, non_blocking=True)
                                     for v in args[:4])
        groups = groups.clone()
        raw = edge_shifts.detach().to(device=device, non_blocking=True)
        shift = raw.long()
        invalid = (numbers.amin() < 0) | (groups.amin() < 0)
        invalid |= (src.amin() < 0) | (src.amax() >= n) | (dst.amin() < 0) | (dst.amax() >= n)
        invalid |= (shift.amin() <= -bias) | (shift.amax() >= bias)
        if raw.is_floating_point():
            invalid |= (raw != shift).any()
        invalid, largest = torch.stack((invalid.long(), groups.amax())).tolist()
        if invalid:
            return host()
        if largest and bool((groups[src] != groups[dst]).any()):
            raise ValueError("Bond endpoints must belong to the same graph")

        sx, sy, sz = shift.unbind(1)
        self_loop = src == dst
        negative = (sx < 0) | ((sx == 0) & ((sy < 0) | ((sy == 0) & (sz < 0))))
        reverse = (src > dst) | (self_loop & negative)
        # A zero-shift loop has no reverse orientation and fails pairing.
        key = torch.minimum(src, dst) * n + torch.maximum(src, dst)
        for column in (sx, sy, sz):
            key = (key << bits) + (torch.where(reverse, -column, column) + bias)
        ordered = torch.sort((key << 1) + reverse).values
        forward, backward = ordered[::2], ordered[1::2]
        bad_pair = ((forward & 1) != 0).any() | (backward != forward + 1).any()
        duplicate = (forward[1:] == forward[:-1]).any()
        if bool(bad_pair | duplicate):
            # Preserve the public validation messages for malformed inputs.
            return host()
        pair = forward >> (3*bits + 1)
        source, receiver = pair // n, pair % n
        mask = (1 << bits) - 1
        lattice = torch.stack([((forward >> (i*bits + 1)) & mask).int() - bias
                               for i in (2, 1, 0)], dim=1)
        if frame_builder is not None and largest == 0:
            frame = frame_builder(numbers, groups, source, receiver, lattice)
            if frame is not None:
                return frame
        return cls._from_validated_half_bonds(numbers, groups, source, receiver, lattice,
                                               num_graphs=largest+1, split_species=True)

    @classmethod
    def _from_single_cell_half_bonds(cls, numbers, source, receiver, lattice, *, incidence_backend="torch",
                                     with_incidence=True):
        """Build a single-cell half graph, including generic CSR by default."""
        return cls._from_validated_half_bonds(numbers, torch.zeros_like(numbers), source,
                                              receiver, lattice, num_graphs=1,
                                              incidence_backend=incidence_backend,
                                              with_incidence=with_incidence)

    @classmethod
    def _from_validated_half_bonds(cls, numbers, batch, source, receiver, lattice, *, num_graphs,
                                   incidence_backend="torch", with_incidence=True, split_species=False):
        """Build geometry/species and optional CSR from a validated half list."""
        if type(with_incidence) is not bool:
            raise ValueError("with_incidence must be a boolean")
        if incidence_backend not in ("torch", "stable"):
            raise ValueError("Half-bond incidence backend must be torch or stable")
        graph = cls.__new__(cls)
        graph._numbers = numbers.clone()
        graph._batch = batch
        graph._min_cells = num_graphs
        graph._source, graph._receiver, graph._lattice = source, receiver, lattice
        graph._bond_batch = None if num_graphs == 1 else batch[source]

        # The interleaved input index is the incidence code, including direction.
        if not with_incidence:
            # Only callers owning a separate, complete message CSR may omit
            # these generic arrays. Public/default graphs always keep them.
            graph._pointer = graph._incidences = None
            graph._incidence_preparation = dict(backend="species_only",
                fallback_reason=None,reason="caller_owns_incidence")
        elif incidence_backend == "stable":
            from ..models.stable_page_incidence import stable_half_incidence

            graph._pointer,graph._incidences,graph._incidence_preparation = stable_half_incidence(
                source,receiver,numbers.numel())
        elif incidence_backend == "torch":
            destinations = torch.stack((receiver, source), dim=1).view(-1)
            graph._incidences = torch.argsort(destinations, stable=True)
            counts = torch.bincount(destinations, minlength=numbers.numel())
            graph._pointer = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
            graph._incidence_preparation = dict(backend="torch_stable",fallback_reason=None)
        if split_species:
            species, node_type, sizes = torch.unique(numbers, sorted=True, return_inverse=True, return_counts=True)
        else:
            species, node_type = torch.unique(numbers, sorted=True, return_inverse=True)
        graph._node_type = node_type
        graph._species = tuple(species.tolist())
        graph._sender_type = (torch.stack((node_type[source], node_type[receiver]), dim=1).view(-1)[
            graph._incidences].int() if with_incidence else None)
        if split_species:
            graph._species_rows = torch.argsort(node_type, stable=True).split(sizes.tolist())
        else:
            graph._species_rows = tuple((node_type == i).nonzero().flatten() for i in range(len(graph._species)))
        graph._cell_cache = None
        graph._species_cache = None
        graph._native_types_cache = None
        return graph

    def _model_species(self, atomic_numbers):
        cached = self._species_cache
        stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        key = atomic_numbers, stream
        if cached is None or cached[0] != key:
            lookup = {number: i for i, number in enumerate(atomic_numbers)}
            try:
                elements = tuple(lookup[number] for number in self._species)
            except KeyError as exc:
                raise ValueError(f"Graph contains an atomic number outside the model: {exc.args[0]}") from exc
            cached = (key, torch.tensor(elements, dtype=torch.long, device=self.device),
                      tuple(zip(elements, self._species_rows)))
            self._species_cache = cached
        return cached[1:]

    def _native_model_types(self, elements):
        cached = self._native_types_cache
        if cached is None or cached[0] is not elements:
            cached = elements, elements.index_select(0, self._node_type)
            self._native_types_cache = cached
        return cached[1]

    def _vectors(self, positions, cell, *, fp64=False):
        cached = self._cell_cache
        # Training through cells needs a new differentiable shift on every call.
        use_cache = not cell.requires_grad and not cell.is_inference() and not torch.is_inference_mode_enabled()
        stream = torch.cuda.current_stream(cell.device) if cell.is_cuda and use_cache else None
        signature = (cell._version, cell.data_ptr(), stream, fp64) if use_cache else None
        if (use_cache and cached is not None and cached[0] is cell
                and cached[1] == signature):
            shifts = cached[2]
        else:
            working_cell = cell.double() if fp64 else cell
            lattice = self._lattice.to(working_cell)
            shifts = (lattice @ working_cell[0] if self._bond_batch is None else
                      torch.bmm(lattice.unsqueeze(1), working_cell[self._bond_batch]).squeeze(1))
            if use_cache:
                self._cell_cache = (cell, signature, shifts)
        working_pos = positions.double() if fp64 else positions
        return working_pos[self._receiver] - working_pos[self._source] + shifts

    def _directed(self):
        source, receiver, shift = self._source, self._receiver, self._lattice
        return torch.cat((source, receiver)), torch.cat((receiver, source)), torch.cat((shift, -shift))

    @property
    def device(self):
        return self._numbers.device

    @property
    def num_atoms(self):
        return self._numbers.numel()

    @property
    def num_bonds(self):
        return self._source.numel()
