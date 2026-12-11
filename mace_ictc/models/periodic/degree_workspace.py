# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Bound the path workspace of a frozen half-bond polynomial message."""

from os import getenv

import torch
import triton

from .polynomial import prepare as prepare_polynomial
from .message_projection import _store_projected


def _degree_groups(plan, count):
    degrees = sorted(plan["counts"], key=lambda l: -(2 * l + 1) * plan["counts"][l])
    groups = [[] for _ in range(min(count, len(degrees)))]
    widths = [0] * len(groups)
    for degree in degrees:
        group = min(range(len(groups)), key=widths.__getitem__)
        groups[group].append(degree)
        widths[group] += (2 * degree + 1) * plan["counts"][degree]
    return tuple(tuple(sorted(group)) for group in groups)


class DegreeWorkspace:
    def __init__(self, spec, projection, radial_degree, groups):
        layout = spec["plan"]
        channels, tile = layout["c"], spec["channel_tile"]
        if set(layout["counts"]) != set(range(len(projection.matrices))):
            raise ValueError("Degree workspaces require one projection for each output degree")
        table = spec["radial_table"].view(-1, radial_degree + 1, layout["p"], channels)
        self.output_width = projection.output_size
        self.receiver_compact = False
        self.parts = []
        for group in _degree_groups(layout, groups):
            offsets, counts, paths, rows = {}, {}, [], []
            width = 0
            for degree in group:
                magnetic = 2 * degree + 1
                base = layout["ooffset"][degree]
                matching = [row for row in layout["path_specs"] if row[-1] == magnetic]
                offsets[degree], counts[degree] = width, len(matching)
                paths.extend((idx, *row[1:5], width + row[5] - base, magnetic)
                             for idx, row in enumerate(matching, start=len(paths)))
                weight = projection.matrices[degree]
                rows.append((width, projection.forward_parts[degree][1], weight, magnetic))
                width += magnetic * len(matching) * channels
            indices = spec["unit"].new_tensor(
                [row[0] for degree in group for row in layout["path_specs"] if row[-1] == 2 * degree + 1],
                dtype=torch.long)
            local = dict(spec, plan=dict(layout, odim=width, p=len(paths), path_specs=tuple(paths),
                                         ooffset=offsets, counts=counts),
                         unit=spec["unit"].index_select(0, indices),
                         radial_table=table.index_select(2, indices).flatten(2).contiguous())
            local["polynomial_extension"] = prepare_polynomial(
                local, 1, tile, radial_degree, interleave_bonds=spec["fused_interpolation"] and tile == 64,
                accumulate_angular=True,
                pack_channel_tail=(channels > 32 and channels % 32 == 1 and
                                   getenv("ICTC_HP_PACK_ADJOINT_TAIL") == "1"))
            self.parts.append((local, tuple(rows), width))
        self.width = max(width for _, _, width in self.parts)

    def compact_receivers(self):
        from .polynomial import compact_receivers

        result = type(self).__new__(type(self))
        result.__dict__ = dict(self.__dict__)
        result.receiver_compact = True
        result.parts = [(compact_receivers(spec), rows, width) for spec, rows, width in self.parts]
        return result

    def project(self, message, graph, x, y, coordinate, interval, storage, *, owned_nodes=None):
        nodes = owned_nodes if self.receiver_compact and owned_nodes is not None else x.size(0)
        output = x.new_empty(nodes, self.output_width)
        for spec, rows, width in self.parts:
            paths = storage[:nodes * width].view(nodes, width)
            message(graph, spec, x, y, coordinate, interval, paths)
            for offset, target, weight, magnetic in rows:
                inner, outer = weight.size(1), weight.size(0)
                part = paths.view(-1).narrow(0, nodes * offset, nodes * magnetic * inner).view(-1, inner)
                mapped = part @ weight.T
                _store_projected[(triton.cdiv(nodes * magnetic * outer, 512),)](
                    mapped, output, nodes, self.output_width, outer, magnetic, target, 512, num_warps=4)
        return output

    def adjoint(self, message_adjoint, graph, x, y, coordinate, interval, gradient, storage, dx, dy, dr):
        nodes = gradient.size(0) if self.receiver_compact else x.size(0)
        for spec, rows, width in self.parts:
            paths = storage[:nodes * width].view(nodes, width)
            for offset, source, weight, magnetic in rows:
                inner, outer = weight.size(1), weight.size(0)
                block = gradient[:, source:source + magnetic * outer].view(nodes, outer, magnetic)
                component = block.transpose(1, 2).reshape(-1, outer)
                target = paths.view(-1).narrow(0, nodes * offset, nodes * magnetic * inner).view(-1, inner)
                torch.mm(component, weight, out=target)
            message_adjoint(graph, spec, x, y, coordinate, interval, paths, dx, dy, dr)
