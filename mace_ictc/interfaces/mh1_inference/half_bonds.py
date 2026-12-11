"""Exact two-direction geometry for reciprocal periodic MH-1 neighbor graphs."""

from math import isfinite

import numpy as np
import torch

from mace_ictc.hp import direction_harmonics


class HalfBonds:
    def __init__(self, graph, *, device="cuda", shift_atol_A=0.0):
        if (isinstance(shift_atol_A, bool) or not isinstance(shift_atol_A, (int, float))
                or not isfinite(shift_atol_A) or shift_atol_A < 0):
            raise ValueError("shift_atol_A must be finite and nonnegative")
        self.shift_atol_A = float(shift_atol_A)
        edges = graph["edge_index"].detach().cpu()
        src, dst = edges.numpy()
        raw_shifts = graph["unit_shifts"].detach().cpu().numpy()
        lattice = np.rint(raw_shifts).astype(np.int32)
        if not np.array_equal(lattice, raw_shifts):
            raise ValueError("Expected integer unit shifts for the periodic graph")
        x, y, z = lattice.T
        order = np.lexsort((z, y, x, dst, src))
        reverse_order = np.lexsort((-z, -y, -x, src, dst))
        if not (np.array_equal(src[order], dst[reverse_order])
                and np.array_equal(dst[order], src[reverse_order])
                and np.array_equal(lattice[order], -lattice[reverse_order])):
            raise ValueError("Each periodic directed edge requires a reciprocal edge")
        same_edge = ((src[order[1:]] == src[order[:-1]])
                     & (dst[order[1:]] == dst[order[:-1]])
                     & np.all(lattice[order[1:]] == lattice[order[:-1]], axis=1))
        if np.any(same_edge):
            raise ValueError("Duplicate periodic directed edges")
        edge = np.arange(src.size)
        reverse = np.empty_like(edge)
        reverse[order] = reverse_order
        if not np.array_equal(reverse[reverse], edge) or np.any(reverse == edge):
            raise ValueError("Each half bond requires two distinct directed edges")
        representatives = edge[edge < reverse]
        gather = np.empty_like(edge)
        gather[representatives] = np.arange(representatives.size)
        gather[reverse[representatives]] = gather[representatives]
        shifts = graph["shifts"].detach().cpu()
        if not bool(((shifts + shifts[torch.from_numpy(reverse)]).abs() <= shift_atol_A).all()):
            raise ValueError("Reciprocal Cartesian shifts exceed shift_atol_A")
        self.representatives = torch.as_tensor(representatives, device=device)
        self.edges = edges[:, torch.from_numpy(representatives)].to(device)
        self.gather = torch.as_tensor(gather, device=device)
        self.parity = torch.as_tensor(np.where(edge < reverse, 1., -1.), device=device,
                                      dtype=torch.float32)[:, None]

    def features(self, model, vectors, attrs, src, dst):
        radial_net = model.native.radial_embedding
        assert type(radial_net.distance_transform).__name__ == "AgnesiTransform"
        # Agnesi uses the symmetric mean of endpoint covalent radii. Keep
        # the subsequent density and gate MLPs directional.
        lengths = vectors.norm(dim=-1, keepdim=True)
        radial, cutoff = radial_net(lengths, attrs, self.edges, model.native.atomic_numbers)
        if cutoff is None:
            cutoff = torch.ones_like(lengths)
        basis = direction_harmonics(vectors / lengths.clamp_min(1e-12),
            model.edge_lmax, policy="generated")
        harmonics = tuple(value.index_select(0, self.gather) if degree % 2 == 0 else
                          value.index_select(0, self.gather) * self.parity
                          for degree, value in enumerate(basis))
        return (lengths.index_select(0, self.gather),
                radial.index_select(0, self.gather), cutoff.index_select(0, self.gather), harmonics)
