"""Dynamic MH-1 inference with resident or streamed gates and fused half-bond forces."""


import torch

from ..frozen_policy import automatic, getenv, plan_call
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
    def forward(ctx, features, vectors, geometry, layer, rotate=None):
        graph = layer.graph
        ctx.rotate = rotate
        x = _channel_node(features, layer.plan) if rotate is None else rotate(features)
        active = graph.owned_nodes if layer.receiver_prefix else x.size(0)
        message = x.new_empty((active, layer.plan["odim"]))
        density = x.new_empty((active, 1))
        layer.edge_kernel.forward(x, geometry.harmonics, layer.edge_coefficients,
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
        if getattr(layer, "receiver_gradient", False) or (
                layer.destination_reverse and not ctx.needs_input_grad[0]):
            neighbors, adjacency = graph.src, graph.csr[:2]
        else:
            neighbors, adjacency = graph.dst, graph.source_csr
        layer.edge_kernel.reverse(x, geometry.harmonics, geometry.jacobian, geometry.directions,
            layer.edge_coefficients, neighbors, graph.half.gather, graph.half.parity, graph.pair_index,
            geometry.span, geometry.t, *adjacency, message_adjoint, density_adjoint.contiguous(),
            dx, dv, layer.radial.scale)
        gradient = None
        if ctx.needs_input_grad[0]:
            gradient = (_normal_feature_gradient(dx, layer.plan) if ctx.rotate is None
                        else ctx.rotate(dx, transpose=True))
        result = gradient, dv, None, None
        return (*result, None) if len(ctx.needs_input_grad) == 5 else result


class FusedMH1(PagedMH1):
    def __init__(self, model, graph, half, *, chunk, intervals, node_page, lower,
                 fuse_repulsion=False, reuse=None, budget=None):
        super().__init__(model, graph, half, chunk=chunk, intervals=intervals, node_page=node_page,
                         full=budget is None, lower=lower, reuse=reuse, host=bool(budget and budget.host))
        self.blocked_spline = budget is not None
        if budget is not None:
            from .blocked_spline import BlockedSpline

            keys = self.graph.pairs.tolist()
            row_cache = {}
        if self.graph.layer_atoms is None:
            self.graph.source_csr = topology(self.graph.src, self.species.numel())
        self.repulsion = None
        if fuse_repulsion:
            from .half_repulsion import HalfRepulsion
            self.repulsion = HalfRepulsion(model, self.graph)
        self._frozen_local = graph.get("_frozen_local", True)
        self.vector_spline = False
        if (self._frozen_local and getenv("HPX_MH1_VECTOR_SPLINE", "0") == "1"
                and self.graph.layer_atoms is None and self.graph.owned_nodes == self.species.numel()):
            from .frozen_spline import eligible, vector_extension

            limit = int(getenv("HPX_MH1_SPLINE_PACK_BYTES", str(128 << 20)))
            if limit < 0:
                raise ValueError("HPX_MH1_SPLINE_PACK_BYTES must be nonnegative")
            if automatic():
                from .frozen_budget import extra_allowance

                limit = min(limit, extra_allowance(self))
            self.vector_spline = eligible(self.layers, max_extra_bytes=limit)
        for index, (layer, stage) in enumerate(zip(self.layers, self.node_stages, strict=True)):
            stage.path_projection = NodeProjection(layer)
            layer.receiver_prefix = (self.graph.layer_atoms is not None or
                                     layer.graph.owned_nodes < self.species.numel())
            layer.destination_reverse = False
            if budget is not None:
                direct = (budget.local_device and self._frozen_local and not budget.host
                          and not layer.receiver_prefix and layer.radial.intervals == 192
                          and layer.plan["c"] == 128)
                paths = layer.plan["path_specs"]
                cells_mode = getenv("HPX_MH1_OCCUPIED_CELLS", "0")
                if cells_mode not in ("0", "1"):
                    raise ValueError("HPX_MH1_OCCUPIED_CELLS must be 0 or 1")
                cells = (direct and cells_mode == "1" and 128 <= len(keys) <= 8192
                         and layer.radial.coefficients.is_contiguous())
                layer.destination_reverse = (
                    direct and layer.plan["xdim"] == 128 and layer.plan["odim"] == 2048
                    and all(path[1:3] == (1, 0) for path in paths)
                    and getenv("HPX_MH1_DESTINATION_REVERSE", "0") == "1")
                second = (direct and layer.plan["xdim"] == 512 and layer.plan["odim"] == 5120
                          and {(path[2], path[1]) for path in paths} == {(0, 1), (128, 3)})
                layer.receiver_gradient = second and getenv("HPX_MH1_RECEIVER_DX", "0") == "1"
                layer.receiver_contract = (
                    layer.receiver_gradient and getenv("HPX_MH1_PRECONTRACT", "0") == "1")
                layer.blocked_limit = 24
                kernel = extension(layer, limit=layer.blocked_limit, receiver_prefix=layer.receiver_prefix,
                                   blocked=True, cells=cells, destination=layer.destination_reverse,
                                   receiver=layer.receiver_gradient, contract=layer.receiver_contract)
                layer.edge_kernel = BlockedSpline(layer, kernel, budget.capacities[index], keys, row_cache,
                                                  active=budget.active[index], cells=cells)
                layer.edge_coefficients = layer.radial.coefficients
            elif self.vector_spline:
                layer.edge_kernel, layer.edge_coefficients = vector_extension(layer, limit=24)
                if getenv("HPX_MH1_PACK_CARTESIAN", "0") == "1":
                    from .frozen_cartesian import CartesianPack

                    layer.cartesian_pack = CartesianPack.make(layer)
            else:
                layer.edge_kernel = extension(layer, limit=24, receiver_prefix=layer.receiver_prefix)
                layer.edge_coefficients = layer.radial.coefficients
        if budget is not None:
            self.radial_storage.update(
                reverse_modes=tuple("precontract" if layer.receiver_contract else
                    "receiver" if layer.receiver_gradient else
                    "destination" if layer.destination_reverse else "source" for layer in self.layers),
                forward_limits=tuple(layer.blocked_limit for layer in self.layers),
                occupied_projection_eligible=all(layer.edge_kernel.cells for layer in self.layers),
                workspace_bytes=max(layer.edge_kernel.workspace_bytes for layer in self.layers),
                density_reduction_bytes=8*max(layer.edge_kernel.receivers for layer in self.layers),
                workspace_limit_bytes=budget.block_bytes, cache_limit_bytes=budget.cache_bytes,
                block_pairs=budget.capacities,
                forward_blocks=tuple(len(layer.edge_kernel.forward_sweep.blocks) for layer in self.layers),
                reverse_blocks=tuple(len((layer.edge_kernel.forward_sweep if
                    layer.destination_reverse or layer.receiver_gradient else
                    layer.edge_kernel.reverse_sweep).blocks) for layer in self.layers))
        self.radial_storage["vector_pack_bytes"] = (sum(layer.edge_coefficients.nbytes for layer in self.layers)
                                                     if self.vector_spline else 0)

    @plan_call
    def __call__(self, positions=None, *, owned_mask=None, stress=False, return_details=False,
                 feature_exchange=None):
        from . import _require_autocast_disabled
        from ...models.fp32_policy import strict_fp32

        _require_autocast_disabled()
        strict_fp32()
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
        direct = (self._frozen_local and not short and owned_mask is None and feature_exchange is None
                  and graph.layer_atoms is None and graph.owned_nodes == self.species.numel())
        bridge = getattr(self, "bridge_stages", None) if direct else None
        stages = bridge or self.node_stages
        for index, (layer, stage) in enumerate(zip(layers, stages, strict=True)):
            conv = layer.convolution
            from ..ghost_features import FeatureVJP

            try:
                if graph.layer_atoms is not None and index:
                    features = features[:graph.layer_atoms[index-1]]
                projected_nodes = (graph.layer_atoms[index-1]
                    if graph.layer_atoms is not None and index else self.species.numel())
                if bridge and index == 1:
                    projected = features[:, :stage.interaction.linear_up.output_width]
                else:
                    projected = project_owned(stage.interaction.linear_up, features,
                                              feature_exchange if index else None,
                                              total_nodes=projected_nodes)
            except FeatureVJP as boundary:
                from .ownership import projection_vjp

                return projection_vjp(self,boundary,vectors,stress,return_details)
            rotate = getattr(layer, "cartesian_pack", None) if direct else None
            if (bridge and index == 1 and rotate is not None
                    and getenv("HPX_MH1_JOINT_LAST", "0") in ("1", "seed")):
                from .frozen_last import joint_last

                energy = joint_last(features, vectors, geometry, layer, stage)
                if energy is not None:
                    energies.append(energy)
                    del projected
                    continue
            if rotate is None:
                parts = _blocks(projected, conv.input_degrees)
                cartesian = [parts[degree] @ getattr(conv, f"q_{degree}").T for degree in sorted(parts)]
                packed = torch.cat([block.flatten(1) for block in cartesian], dim=1)
            else:
                packed, cartesian = projected, None
            if short:
                message, density = _PagedMessage.apply(packed, harmonics, radii, layer)
            else:
                message, density = _SplineMessage.apply(packed, vectors, geometry, layer, rotate)
            if stage is stages[-1]:
                energy = last.apply(message, density, features, projected, stage)
            elif index == 0 and direct and hasattr(stage, "frozen_vjp"):
                from .frozen_degree import retained_update

                features, energy = retained_update(message, density, features, projected, stage)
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
