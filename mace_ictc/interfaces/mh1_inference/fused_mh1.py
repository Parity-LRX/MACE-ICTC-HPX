"""Dynamic MH-1 inference with a full pair bank and fused half-bond forces."""

import torch

from mace_ictc.hp import direction_harmonics
from mace_ictc.interfaces.foundation_hp import _blocks
from mace_ictc.models.fused_message import _channel_node, _normal_feature_gradient
from mace_ictc.models.generated_csr_forward import topology

from .paged import PagedMH1, _LastEnergy, _NodeUpdate, _PagedMessage
from .spline_message import extension
from .node_projection import NodeProjection, ProjectedLastEnergy, ProjectedNodeUpdate
from ..ghost_features import project_owned
from ..layer_prefix import atomic_terms


class _SplineGeometry:
    def __init__(self, vectors, radii, first_layer):
        bonds = vectors.size(0)
        dimension = first_layer.projection["hdim"]
        self.harmonics = vectors.new_empty((bonds, dimension), dtype=torch.float32)
        self.jacobian = vectors.new_empty((bonds, 3, dimension), dtype=torch.float32)
        self.directions = vectors.new_empty((bonds, 3), dtype=torch.float32)
        self.span = vectors.new_empty(bonds, dtype=torch.int32)
        self.t = vectors.new_empty(bonds, dtype=torch.float32)
        radial = first_layer.radial
        first_layer.edge_kernel.geometry(vectors, radii, self.harmonics, self.jacobian,
            self.directions, self.span, self.t, radial.lower, radial.scale, radial.r_max)


class _SplineMessage(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, vectors, geometry, layer):
        graph = layer.graph
        x = _channel_node(features, layer.plan)
        active = graph.owned_nodes if layer.receiver_prefix else x.size(0)
        message = x.new_empty((active, layer.plan["odim"]))
        density = x.new_empty((active, 1))
        layer.edge_kernel.forward(x, geometry.harmonics, layer.radial.coefficients,
            graph.src, graph.half.gather, graph.half.parity, graph.pair_index,
            geometry.span, geometry.t, *graph.csr[:2], message, density)
        ctx.save_for_backward(x)
        ctx.geometry = geometry
        ctx.layer = layer
        return message, density

    @staticmethod
    def backward(ctx, message_adjoint, density_adjoint):
        layer = ctx.layer
        graph = layer.graph
        geometry = ctx.geometry
        x, = ctx.saved_tensors
        dx = torch.empty_like(x) if ctx.needs_input_grad[0] else x.new_empty(0)
        dv = x.new_zeros((geometry.harmonics.size(0), 3), dtype=torch.float64)
        layer.edge_kernel.reverse(x, geometry.harmonics, geometry.jacobian, geometry.directions,
            layer.radial.coefficients, graph.dst, graph.half.gather, graph.half.parity, graph.pair_index,
            geometry.span, geometry.t, *graph.source_csr, message_adjoint, density_adjoint.contiguous(),
            dx, dv, layer.radial.scale)
        return _normal_feature_gradient(dx, layer.plan) if ctx.needs_input_grad[0] else None, dv, None, None


class FusedMH1(PagedMH1):
    def __init__(self, model, graph, half, *, chunk, intervals, node_page, lower, fuse_repulsion=False, reuse=None):
        super().__init__(model, graph, half, chunk=chunk, intervals=intervals, node_page=node_page,
                         full=True, lower=lower, reuse=reuse)
        if self.graph.layer_atoms is None:
            self.graph.source_csr = topology(self.graph.src, self.species.numel())
        self.repulsion = None
        if fuse_repulsion:
            from .half_repulsion import HalfRepulsion
            self.repulsion = HalfRepulsion(model, self.graph)
        for layer, stage in zip(self.layers, self.node_stages, strict=True):
            stage.path_projection = NodeProjection(layer)
            layer.receiver_prefix = (self.graph.layer_atoms is not None or
                                     layer.graph.owned_nodes < self.species.numel())
            layer.edge_kernel = extension(layer, limit=24, receiver_prefix=layer.receiver_prefix)

    def __call__(self, positions=None, *, owned_mask=None, stress=False, return_details=False,
                 feature_exchange=None):
        graph = self.graph
        if (graph.layer_atoms is not None and feature_exchange is not None
                and not getattr(feature_exchange, "capacity_boundary_prefix", False)):
            raise ValueError("Standalone layer prefixes cannot be combined with MPI feature exchange")
        native = self.model.native
        left, right = graph.half.edges
        positions = self.positions if positions is None else positions
        vectors = (positions[right].double() - positions[left].double()
                   + graph.half_shifts).detach().requires_grad_(True)
        radii = vectors.norm(dim=-1)
        short = bool((radii < self.r_min).any())
        if short and self.repulsion is None:
            return super().__call__(positions, owned_mask=owned_mask, stress=stress, return_details=return_details,
                                    feature_exchange=feature_exchange)
        if short:
            layers = self.exact_layers
            harmonics = torch.cat(direction_harmonics(
                (vectors / radii[:, None].clamp_min(1e-12)).float(), self.model.edge_lmax, policy="generated"), dim=1)
        else:
            layers = self.layers
            geometry = _SplineGeometry(vectors, radii, layers[0])
        if owned_mask is not None or return_details:
            pair_total = None
        elif self.repulsion is None:
            pair = native.pair_repulsion_fn(radii[:, None], self.attrs, graph.half.edges, native.atomic_numbers)
            pair_total = 2 * pair.double().sum()
        else:
            pair_total = self.repulsion(radii)
        features = self.model.embedding_table[self.species]
        energies = []
        update = _NodeUpdate if short else ProjectedNodeUpdate
        last = _LastEnergy if short else ProjectedLastEnergy
        for index, (layer, stage) in enumerate(zip(layers, self.node_stages, strict=True)):
            conv = layer.convolution
            from ..ghost_features import FeatureVJP

            try:
                if graph.layer_atoms is not None and index:
                    features = features[:graph.layer_atoms[index-1]]
                projected_nodes = (graph.layer_atoms[index-1]
                    if graph.layer_atoms is not None and index else self.species.numel())
                projected = project_owned(stage.interaction.linear_up, features, feature_exchange if index else None,
                                          total_nodes=projected_nodes)
            except FeatureVJP as boundary:
                from .ownership import projection_vjp

                return projection_vjp(self,boundary,vectors,stress,return_details)
            parts = _blocks(projected, conv.input_degrees)
            cartesian = [parts[degree] @ getattr(conv, f"q_{degree}").T for degree in sorted(parts)]
            packed = torch.cat([block.flatten(1) for block in cartesian], dim=1)
            if short:
                message, density = _PagedMessage.apply(packed, harmonics, radii, layer)
            else:
                message, density = _SplineMessage.apply(packed, vectors, geometry, layer)
            if stage is self.node_stages[-1]:
                energy = last.apply(message, density, features, projected, stage)
            else:
                features, energy = update.apply(message, density, features, projected, stage)
            energies.append(energy)
            del packed, cartesian, message, density, projected
        if graph.layer_atoms is not None:
            energies = atomic_terms(energies, graph.layer_atoms, self.species.numel())
        elif graph.owned_nodes < self.species.numel():
            energies = [torch.nn.functional.pad(value, (0, self.species.numel()-value.size(0)))
                        for value in energies]
        node_interaction = native.scale_shift(torch.stack(energies).sum(0), self.heads)
        atomic = None
        if owned_mask is None and not return_details:
            energy = node_interaction.sum() + native.scale_shift.scale[self.model.head_index].double() * pair_total
        else:
            from .ownership import local_energy

            energy, atomic = local_energy(self, radii, node_interaction, owned_mask)
        dv, = torch.autograd.grad(energy, vectors)
        forces = vectors.new_zeros((self.species.numel(), 3))
        forces.index_add_(0, left, dv)
        forces.index_add_(0, right, -dv)
        if return_details:
            from .ownership import outputs

            return outputs(energy, forces, atomic, vectors, dv, stress, plan=self)
        return energy, forces.float()
