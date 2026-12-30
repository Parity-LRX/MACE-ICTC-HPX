# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Bounded node replay and degree workspaces for frozen OMat radial tables."""

import torch
import triton
from .frozen_policy import automatic, explicit, getenv, install_nodes

from .mh1_inference.paged import _LastEnergy, _NodeUpdate
from .omat_inference import _both_endpoints
from .ghost_features import project_owned
from .layer_prefix import layer_atoms, atomic_terms, half_prefix
from ..models.packed_species import PackedSpeciesRows
from ..models.indexing import wide_offsets
from ..models.periodic import moments, polynomial
from ..models.periodic.message_projection import _components, _store_projected, linear_up_packed


class _Values(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coordinate, index, table, degree):
        ctx.save_for_backward(coordinate, index, table)
        ctx.degree = degree
        width, edges = table.size(-1), coordinate.numel()
        output = coordinate.new_empty(edges, width)
        block = 16 if width >= 32 else 128
        if edges:
            polynomial._values[(triton.cdiv(edges, block),)](table, coordinate, index, output, output,
                edges, width, degree, False, block, WIDE=wide_offsets(output), num_warps=4)
        return output

    @staticmethod
    def backward(ctx, cotangent):
        coordinate, index, table = ctx.saved_tensors
        width, edges = table.size(-1), coordinate.numel()
        gradient = torch.empty_like(coordinate)
        block = 16 if width >= 32 else 128
        if edges:
            polynomial._values[(triton.cdiv(edges, block),)](table, coordinate, index, cotangent.contiguous(), gradient,
                edges, width, ctx.degree, True, block, WIDE=wide_offsets(cotangent), num_warps=4)
        return gradient, None, None, None


class _Stage:
    def __init__(self, owner, index, size):
        self.consume_energy_gradients = owner.options.get("bounded_workspace", False)
        core, graph = owner.model.core, owner.graph
        self.layer, self.product = core.interactions[index], core.products[index]
        self.readout = core.last_layer_energy_readout if index else core.layer_energy_readouts[0]
        self.readout_scale = core._readout_head_scale(index, core.node_embedding.weight.double())
        self.sc0 = None if index else core.mace_first_layer_sc0
        self.attrs, self.species = owner.attrs, owner.species
        elements = tuple(z for z, _ in owner.rows)
        counts = layer_atoms(graph, graph.num_atoms)
        self.owned_nodes = counts[index] if counts is not None else getattr(graph, "_owned_nodes", graph.num_atoms)
        self.energy_nodes = counts[-1] if counts is not None else self.owned_nodes
        self.pages = {}
        for start in range(0, self.owned_nodes, size):
            sl = slice(start, min(start+size, self.owned_nodes))
            rows = [(z, torch.where(self.species[sl] == z)[0]) for z in elements]
            rows = [(z, index) for z, index in rows if index.numel()]
            self.pages[start] = sl, PackedSpeciesRows(rows, sl.stop-sl.start)

    def slices(self):
        return (sl for sl, _ in self.pages.values())

    def evaluate(self, message, rho, previous, projected, sl):
        species, attrs = self.species[sl], self.attrs[sl]
        average = self.layer.avg_num_neighbors
        message, skip = self.layer._finish_message(message/average, previous, attrs, species,
                                                   species_rows=self.pages[sl.start][1])
        message = message * (average/(rho+1))
        output = self.product(message, skip, attrs, node_type_idx=species, _flat_circuit=True)
        if self.sc0 is not None:
            width = self.layer.channels
            output = torch.cat((output[:, :width] + self.sc0[species].to(output), output[:, width:]), dim=1)
        count = max(0, min(sl.stop, self.energy_nodes)-sl.start)
        if count == 0:
            energy = output[:, 0].double() * 0.
        else:
            energy = self.readout(output[:count], accumulate_fp64=True).reshape(-1) * self.readout_scale
            if count < output.size(0):
                energy = torch.nn.functional.pad(energy, (0, output.size(0)-count))
        return output, energy


def _degree_parts(spec, bank, *, receiver_compact=False, packed_parts=None, frozen_local=True):

    plan, channels = spec["plan"], spec["plan"]["c"]
    table = None if packed_parts is not None else bank.second.view(-1, bank.degree+1, plan["p"], channels)
    joint = None
    if packed_parts is not None:
        if hasattr(packed_parts[0][0], "forward_joint"):
            joint = packed_parts[0][0].with_receivers(receiver_compact)
    elif frozen_local and getenv("HPX_OMAT_FUSED_MESSAGE", "0") == "1":
        from .omat_joint_message import JointMessage, supported

        if supported(spec, bank):
            joint = JointMessage(spec, bank, receiver_compact)
    parts = []
    for degree, weight in enumerate(spec["message_weights"]):
        magnetic, offset = 2*degree+1, plan["ooffset"][degree]
        paths = tuple(path for path in plan["path_specs"] if path[-1] == magnetic)
        indices = spec["unit"].new_tensor([path[0] for path in paths], dtype=torch.long)
        if not paths or weight.size(1) != len(paths)*channels:
            raise ValueError("Each degree requires its complete frozen projection")
        local = dict(plan, odim=magnetic*len(paths)*channels, p=len(paths),
                     counts={degree: len(paths)}, ooffset={degree: 0}, path_specs=tuple(
                         (i, *path[1:5], path[5]-offset, magnetic) for i, path in enumerate(paths)))
        extension = joint or polynomial.prepare(dict(spec, plan=local), 1, spec["channel_tile"], bank.degree,
                                                 accumulate_angular=True, receiver_compact=receiver_compact)
        if packed_parts is None:
            values = (joint.pack(table, indices, degree) if joint is not None else
                      table.index_select(2, indices).flatten(2).contiguous())
            parts.append((extension, spec["unit"].index_select(0, indices), values, weight, magnetic))
        else:
            _, unit, values, matrix, old_magnetic = packed_parts[degree]
            if old_magnetic != magnetic:
                raise ValueError("Reused OMat degree metadata does not match the model")
            parts.append((extension, unit, values, matrix, magnetic))
    return tuple(parts)


class _DegreeMessage(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, coordinate, interval, source, receiver, pointer, arcs, parts, owned_nodes,
                receiver_compact):
        n = x.size(0)
        active=n if owned_nodes is None else owned_nodes
        ctx.parts = parts
        ctx.receiver_compact = receiver_compact
        joint = getattr(parts[0][0], "forward_joint", None)
        if joint is not None:
            ctx.save_for_backward(x, y, coordinate, interval, source, receiver, pointer, arcs)
            return joint(x, y, coordinate, interval, source, receiver, pointer, arcs, parts, active)
        ctx.save_for_backward(x, y, coordinate, interval, source, receiver)
        width = sum(w.size(0)*m for _, _, _, w, m in parts)
        rows = active if receiver_compact else n
        scratch = x.new_empty(rows*max(w.size(1)*m for _, _, _, w, m in parts))
        output = x.new_empty(active, width)
        empty, hint = x.new_empty(0), source.new_empty(0)
        offset = 0
        for extension, unit, table, weight, magnetic in parts:
            paths = scratch[:rows*magnetic*weight.size(1)].view(rows, -1)
            paths.zero_()
            extension.polynomial_forward(x, y, unit, table, coordinate, interval, source, receiver,
                                         empty, pointer, arcs, hint, paths, 0, True)
            block = paths.view(rows*magnetic, weight.size(1))[:active*magnetic] @ weight.T
            size = weight.size(0)*magnetic
            if active:
                _store_projected[(triton.cdiv(active*size, 512),)](
                    block, output, active, width, weight.size(0), magnetic, offset, 512, num_warps=4)
            del block
            offset += size
        return output

    @staticmethod
    def backward(ctx, gradient):
        if torch.is_grad_enabled():
            raise RuntimeError("Frozen OMat tables support first derivatives")
        x, y, coordinate, interval, source, receiver, *csr = ctx.saved_tensors
        parts, n, active = ctx.parts, x.size(0), gradient.size(0)
        joint = getattr(parts[0][0], "backward_joint", None)
        if joint is not None:
            return *joint(x, y, coordinate, interval, source, receiver, parts, gradient, *csr), *(None,) * 8
        dx, dy, dr = torch.zeros_like(x), torch.zeros_like(y), torch.zeros_like(coordinate)
        rows = active if ctx.receiver_compact else n
        scratch = x.new_empty(rows*max(w.size(1)*m for _, _, _, w, m in parts))
        weights = tuple(p[3] for p in parts)
        for (extension, _, table, weight, magnetic), value in zip(parts, _components(gradient, weights)):
            cotangent = scratch[:rows*magnetic*weight.size(1)].view(rows*magnetic, weight.size(1))
            torch.mm(value, weight, out=cotangent[:active*magnetic])
            if active<rows:
                cotangent[active*magnetic:].zero_()
            extension.polynomial_adjoint(x, y, table, coordinate, interval, source, receiver,
                                         cotangent.view(rows, -1), dx, dy, dr)
        return dx, dy, dr, *(None,) * 8


@torch.no_grad()
def _first_constants(core, elements):
    first = core.interactions[0]
    specs, odd = [], 0
    for group, projector in zip(first.tp._groups, first.tp._get_bond_projectors(elements.device, torch.float32)):
        if len(group["segments"]) != 1:
            raise ValueError("Expected a single scalar-to-harmonic path per degree")
        path, degree, start, stop = group["segments"][0]
        if group["l1"] != 0 or group["l2"] != degree or degree != len(specs):
            raise ValueError("Expected contiguous scalar-to-harmonic paths")
        specs.append((path, degree, projector))
        if degree % 2:
            odd |= ((1 << stop)-1) << (degree*degree)
    return specs, odd, moments.first_weights(first, core.node_embedding, elements, specs)


def _live_first_windows(owner, node_page, *, active=None, view=None):
    from .omat_first_bonds import first_macs
    from .omat_first_windows import enabled, gate_workspace, prefix_graph, prepare

    graph, core = owner.graph, owner.model.core
    first, spec = core.interactions[0], owner.specs[0]
    if (not enabled(graph) or owner.selection["selected"] == "table"
            or first.fc[-1].in_features != 64 or spec.get("degree_workspace", False)
            or core.ictd_fix_edge_lmax != 3):
        return None
    if active is None:
        active = graph.num_atoms
    receiver_graph = graph if view is None else prefix_graph(graph, view, active)
    species, c = len(graph._species), first.channels
    # A disabled or ineligible alias page must not force an expensive
    # sender contraction. Fall through to the original materialized TP.
    moments, bonds = first_macs(graph.num_atoms, active, receiver_graph.num_bonds,
                                species, c, cache_gates=spec.get("cache_gates", True))
    if moments >= bonds:
        return None
    loan = gate_workspace(spec, graph.num_atoms, species, c, receiver_graph.num_bonds)
    # At setup one additional [C,S*64] gate, selected embeddings,
    # linear-up outputs and path scales may coexist with the weights.
    setup = 4 * species * (64*c + core.node_embedding.weight.size(0) + 3*c)
    if active == 0 or loan < setup:
        return None
    elements, _ = graph._model_species(core.atomic_numbers)
    specs, odd, weights = _first_constants(core, elements)
    return prepare(receiver_graph, node_page, specs, weights, odd, active=active, gate_bytes=loan)


class TablePlan:
    def __init__(self, owner, elements, node_page, *, packed_parts=None, frozen_first=None):
        from dataclasses import replace

        self.graph = owner.graph
        self.frozen_local = owner.frozen_local
        self.layer_atoms = layer_atoms(self.graph, self.graph.num_atoms)
        self.indexed_moment_edges = owner.options["moment_edge_schedule"] == "indexed"
        core = owner.model.core
        self.core = core
        if frozen_first is not None:
            # OMatInference admits only the same frozen model/radial signature.
            # These model/element constants retain no owner, rows or geometry.
            self.first_specs, self.odd, self.weights = frozen_first
        else:
            self.first_specs, self.odd, self.weights = _first_constants(core, elements)
        from .omat_first_windows import prepare

        active = (self.layer_atoms[0] if self.layer_atoms is not None else
                  getattr(self.graph, "_owned_nodes", self.graph.num_atoms))
        self.first_windows = prepare(self.graph, node_page, self.first_specs, self.weights, self.odd,
                                     active=active)
        self.parts = (_degree_parts(owner.specs[1], owner.bank, receiver_compact=True,
                                   packed_parts=packed_parts, frozen_local=self.frozen_local)
                      if self.layer_atoms is not None else
                      _degree_parts(owner.specs[1], owner.bank, frozen_local=self.frozen_local)
                      if packed_parts is None else packed_parts)
        self.bank = replace(owner.bank, second=owner.bank.second.new_empty(0))
        self.stages = tuple(_Stage(owner, i, node_page) for i in range(2))
        if self.frozen_local and getenv("HPX_FROZEN_NODE_FUSION", "0") == "1":
            from .omat_node_vjp import FrozenOMatNodeVJP

            if not install_nodes(self.stages, FrozenOMatNodeVJP):
                owner.selection["node_fusion_fallback"] = "unsupported frozen node layout"
        self.initial = core.node_embedding.weight.T.index_select(0, owner.species).contiguous()
        self.placeholder = owner.attrs.new_empty(owner.graph.num_atoms, 0)
        if self.layer_atoms is not None:
            self.moment_page = node_page
            self.last_graph = half_prefix(self.graph, self.layer_atoms[1], self.layer_atoms[0])
        first_requested = self.frozen_local and getenv("HPX_OMAT_FIRST_FUSION", "0") == "1"
        first_ready = all(hasattr(stage, "frozen_vjp") for stage in self.stages)
        if first_requested and not first_ready:
            if not automatic() or explicit("HPX_OMAT_FIRST_FUSION"):
                raise ValueError("First-message fusion requires frozen node fusion")
        if first_requested and first_ready:
            if getenv("HPX_OMAT_DEGREE_NODES", "0") == "1":
                from .omat_degree_nodes import DegreeFirstMessage as FoldedFirstMessage
            else:
                from .omat_first_fused import FoldedFirstMessage

            self.folded_first = FoldedFirstMessage(self, owner)
        if self.frozen_local and getenv("HPX_OMAT_BRIDGE", "0") == "1":
            from .omat_frozen_bridge import make_bridge

            self.bridge = make_bridge(self)

    def _first_message(self, harmonics, coordinate, index, feature_exchange):
        graph, bank = self.graph, self.bank
        if not getattr(self,"moment_page",0) and self.first_windows is None:
            return moments.first_message(graph, harmonics, self.first_specs, self.odd, self.weights, None,
                                         polynomial=(coordinate, index, bank)), graph.num_atoms
        from .omat_moments import first_message

        active = (self.layer_atoms[0] if self.layer_atoms is not None else
                  getattr(feature_exchange,"owned_nodes",graph.num_atoms))
        checkpoint = getattr(feature_exchange, "capacity_first_message", None)
        cached = None if checkpoint is None else checkpoint()
        projected = first_message(graph,harmonics,self.first_specs,self.odd,self.weights,
                                  coordinate,index,bank,getattr(self,"moment_page",active),owned_nodes=active,
                                  indexed_edges=self.indexed_moment_edges,
                                  receiver_prefix=self.layer_atoms is not None,cached=cached,
                                  windows=getattr(self,"first_windows",None))
        if checkpoint is not None and cached is None:
            checkpoint(projected.detach())
        return projected, active

    def __call__(self, radius, harmonics, *, feature_exchange=None):

        graph, bank, core = self.graph, self.bank, self.core
        if (self.layer_atoms is not None and feature_exchange is not None
                and not getattr(feature_exchange, "capacity_boundary_prefix", False)):
            raise ValueError("Standalone layer prefixes cannot be combined with MPI feature exchange")
        source, receiver = graph._source, graph._receiver
        u = (radius.flatten()-bank.lower)*bank.scale
        interval = u.detach().to(torch.int32).clamp_(0, bank.intervals-1)
        pair = bank.pair_ids[graph._node_type[source], graph._node_type[receiver]]
        index = torch.where(radius.flatten().detach() < bank.cutoff, pair*bank.intervals+interval, -1)
        coordinate = ((u-interval)*2-1).contiguous()
        if hasattr(self, "frozen_endpoints"):
            node_density = self.frozen_endpoints.density(coordinate, index, bank)
        else:
            density = _Values.apply(coordinate, index, bank.density, bank.degree)
            node_density = _both_endpoints(density, graph)
        checkpoint = getattr(feature_exchange, "capacity_first_node", None)
        first_node = None if checkpoint is None else checkpoint()
        bridge = (getattr(self, "bridge", None)
                  if feature_exchange is None and self.layer_atoms is None else None)
        folded = (bridge.folded if bridge is not None else
                  getattr(self, "folded_first", None) if feature_exchange is None else None)
        if first_node is not None and not getattr(feature_exchange, "capacity_vjp", False):
            features, energy0 = first_node.replay(harmonics)
            active = features.size(0)
        else:
            projected, active = (folded(harmonics, coordinate, index) if folded is not None else
                                self._first_message(harmonics,coordinate,index,feature_exchange))
            if first_node is not None:
                from .omat_deferred_node import first_node_vjp

                if first_node.phase != "seeded":
                    raise RuntimeError("First-node VJP requires the saved last-sweep seeds")
                # These outputs only enter the linear projection before its
                # FeatureVJP boundary. Its Jacobian needs no node primal.
                features, energy0 = first_node_vjp(projected, node_density[:active, :1], self.initial[:active],
                    self.placeholder[:active], self.stages[0], first_node.state_width)
                features, energy0 = first_node.inject(features, energy0)
            else:
                first = None
                if (bridge is not None and self.frozen_local
                        and getenv("HPX_OMAT_DIRECT_FIRST_OUTPUT", "0") == "1"):
                    from .omat_first_output import first_update

                    first = first_update(projected, node_density[:active, :1], self.initial[:active],
                                         self.placeholder[:active], bridge)
                if first is None:
                    first = _NodeUpdate.apply(projected, node_density[:active, :1], self.initial[:active],
                                              self.placeholder[:active],
                                              folded.stage if folded is not None else self.stages[0])
                features, energy0 = first
                if checkpoint is not None:
                    checkpoint(features, energy0)
        # The second message CSR spans the first-needed prefix. Native ghost
        # substitution acts on that same field, not the unused outer two-hop
        # input rows retained only by the first-layer geometry transpose.
        projected_nodes = self.layer_atoms[0] if self.layer_atoms is not None else graph.num_atoms
        packed = (bridge.project(features) if bridge is not None else
                  project_owned(lambda values: linear_up_packed(values, core.interactions[1].linear_up),
                                features, feature_exchange,total_nodes=projected_nodes))
        last_stage = self.stages[1] if bridge is None else bridge.last
        if self.layer_atoms is not None:
            last, count = self.last_graph, self.layer_atoms[1]
            ids = last.edge_ids
            message = _DegreeMessage.apply(packed, harmonics[ids], coordinate[ids], index[ids],
                last._source, last._receiver, last._message_pointer, last._incidences, self.parts, count, True)
            energy1 = _LastEnergy.apply(message, node_density[:count, 1:], features,
                                        self.placeholder[:active], last_stage)
            atomic = sum(atomic_terms((energy0, energy1), self.layer_atoms, graph.num_atoms))
        else:
            pointer = getattr(graph, "_message_pointer", graph._pointer)
            energy1 = None
            if (self.frozen_local and feature_exchange is None and active == graph.num_atoms
                    and getenv("HPX_OMAT_TERMINAL_DEGREE", "0") == "1"):
                from .omat_terminal import terminal_energy

                energy1 = terminal_energy(packed, harmonics, coordinate, index, source, receiver, pointer,
                    graph._incidences, node_density[:active, 1:], features, self.parts, last_stage)
            if energy1 is None:
                message = _DegreeMessage.apply(packed, harmonics, coordinate, index, source, receiver,
                    pointer, graph._incidences, self.parts, active, False)
                energy1 = _LastEnergy.apply(message, node_density[:active, 1:], features,
                                            self.placeholder[:active], last_stage)
            atomic = energy0 + energy1
            if active<graph.num_atoms:
                atomic=torch.nn.functional.pad(atomic,(0,graph.num_atoms-active))
        if core.energy_output_scale is not None:
            atomic = atomic * core.energy_output_scale.to(atomic)
        if core.energy_output_shift is not None:
            atomic = atomic + core.energy_output_shift.to(atomic)
        return atomic


class LivePlan:
    """Replay frozen node stages while keeping original radial networks live."""

    def __init__(self, owner, node_page):
        self.model, self.graph, self.core = owner.model, owner.graph, owner.model.core
        self.attrs, self.specs = owner.attrs, owner.specs
        self.stages = tuple(_Stage(owner, i, node_page) for i in range(2))
        if owner.frozen_local and getenv("HPX_FROZEN_NODE_FUSION", "0") == "1":
            from .omat_node_vjp import FrozenOMatNodeVJP

            if not install_nodes(self.stages, FrozenOMatNodeVJP):
                owner.selection["node_fusion_fallback"] = "unsupported frozen node layout"
        self.initial = self.core.node_embedding.weight.T.index_select(0, owner.species).contiguous()
        self.initial_packed = linear_up_packed(self.initial, self.core.interactions[0].linear_up)
        self.placeholder = owner.attrs.new_empty(owner.graph.num_atoms, 0)
        self.layer_atoms = layer_atoms(self.graph, self.graph.num_atoms)
        if self.layer_atoms is not None:
            first, last = self.layer_atoms
            self.layer_graphs = (half_prefix(self.graph, first, self.graph.num_atoms),
                                 half_prefix(self.graph, last, first))
        # An unpaged plan can acquire a replay stage for feature exchange.
        # Share its frozen constants instead of retaining a second copy.
        from .omat_first_bonds import prepare

        self.first_windows = getattr(owner, "unpaged_first_windows", None)
        self.first_bonds = getattr(owner, "unpaged_first_bonds", None)
        if self.first_windows is None and self.first_bonds is None:
            view = None if self.layer_atoms is None else self.layer_graphs[0]
            active = self.stages[0].owned_nodes
            self.first_bonds = prepare(owner, active=active, view=view)
            if self.first_bonds is None:
                self.first_windows = _live_first_windows(owner, node_page, active=active, view=view)

    def radial(self, radius):
        graph = self.graph
        radial, cutoff = self.model.radial_embedding(radius, self.attrs,
            torch.stack((graph._source, graph._receiver)), self.model.atomic_numbers)
        if cutoff is not None:
            raise ValueError("OMat inference requires cutoff inside the radial input")
        density = tuple(_both_endpoints(fn(radial).square().tanh(), graph)
                        for fn in self.model.density_functions)
        return radial,density

    def hidden(self,index,radial):
        for module in self.core.interactions[index].fc[:-1]:
            radial=module(radial)
        return radial

    def evaluate(self, radius, harmonics, *, direct=False, feature_exchange=None):
        from ..models.periodic.materialized import message

        graph, core = self.graph, self.core
        if (self.layer_atoms is not None and feature_exchange is not None
                and not getattr(feature_exchange, "capacity_boundary_prefix", False)):
            raise ValueError("Standalone layer prefixes cannot be combined with MPI feature exchange")
        radial,density = LivePlan.radial(self,radius) if direct else self.radial(radius)

        def layer_message(index, features):
            layer, spec = core.interactions[index], self.specs[index]
            view = graph if self.layer_atoms is None else self.layer_graphs[index]
            ids = None if self.layer_atoms is None else view.edge_ids
            local_radial = (radial if ids is None else tuple(value[ids] for value in radial)
                            if isinstance(radial, tuple) else radial[ids])
            hidden = LivePlan.hidden(self,index,local_radial) if direct else self.hidden(index,local_radial)
            packed = self.initial_packed if index==0 else project_owned(
                lambda values: linear_up_packed(values,layer.linear_up), features, feature_exchange)
            if index == 0 and not direct and self.first_bonds is not None:
                return self.first_bonds(packed, harmonics if ids is None else harmonics[ids], hidden)
            return message(packed, harmonics if ids is None else harmonics[ids], hidden, view, spec)

        if self.first_windows is None or direct:
            first = layer_message(0, self.initial)
        else:
            # Use exactly the same half-bond view as layer_message. Its
            # gather transpose returns derivatives to the full graph.
            ids = None if self.layer_atoms is None else self.layer_graphs[0].edge_ids
            if isinstance(radial, tuple):
                coordinate, index = radial if ids is None else (v[ids] for v in radial)
                bank = self.bank
            else:
                coordinate = self.hidden(0, radial if ids is None else radial[ids]).contiguous()
                index, bank = None, None
            first = self.first_windows(harmonics if ids is None else harmonics[ids], coordinate, index, bank,
                active=self.stages[0].owned_nodes, output_rows=graph.num_atoms)
            del coordinate, index
        features, energy0 = _NodeUpdate.apply(first, density[0], self.initial, self.placeholder, self.stages[0])
        if self.layer_atoms is not None:
            features = features[:self.layer_atoms[0]]
        second = layer_message(1, features)
        if self.layer_atoms is not None:
            inputs = self.layer_atoms[0]
            energy1 = _LastEnergy.apply(second, density[1][:inputs], features, self.placeholder[:inputs], self.stages[1])
            atomic = sum(atomic_terms((energy0, energy1), self.layer_atoms, graph.num_atoms))
        else:
            energy1 = _LastEnergy.apply(second, density[1], features, self.placeholder, self.stages[1])
            atomic = energy0 + energy1
        if core.energy_output_scale is not None:
            atomic = atomic * core.energy_output_scale.to(atomic)
        if core.energy_output_shift is not None:
            atomic = atomic + core.energy_output_shift.to(atomic)
        return atomic

    def __call__(self,radius,harmonics, *, feature_exchange=None):
        return self.evaluate(radius,harmonics, feature_exchange=feature_exchange)


class HiddenTablePlan(LivePlan):
    """Interpolate narrow radial hidden states rather than expanded TP gates."""

    def __init__(self, owner, bank, node_page):
        super().__init__(owner,node_page)
        self.bank=bank

    def radial(self,radius):
        bank,graph=self.bank,self.graph
        u=(radius.flatten()-bank.lower)*bank.scale
        interval=u.detach().to(torch.int32).clamp_(0,bank.intervals-1)
        pair=bank.pair_ids[graph._node_type[graph._source],graph._node_type[graph._receiver]]
        index=torch.where(radius.flatten().detach()<bank.cutoff,pair*bank.intervals+interval,-1)
        coordinate=((u-interval)*2-1).contiguous()
        density=_Values.apply(coordinate,index,bank.density,bank.degree)
        density=_both_endpoints(density,graph)
        return (coordinate,index),(density[:,:1],density[:,1:])

    def hidden(self,index,radial):
        coordinate,interval=radial
        table=self.bank.first if index==0 else self.bank.second
        return _Values.apply(coordinate,interval,table,self.bank.degree)

    def __call__(self,radius,harmonics, *, feature_exchange=None):
        return self.evaluate(radius,harmonics,direct=bool((radius.detach()<self.bank.lower).any()),
                             feature_exchange=feature_exchange)
