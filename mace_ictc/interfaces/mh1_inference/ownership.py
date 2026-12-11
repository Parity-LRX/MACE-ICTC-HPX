"""Local-energy ownership for overlapping spatial domains, including ZBL."""

import torch

from .half_repulsion import HalfRepulsion


def local_energy(plan, radii, node_interaction, owned_mask):
    if owned_mask is not None and (owned_mask.shape != plan.species.shape or owned_mask.requires_grad
            or owned_mask.dtype != torch.bool or owned_mask.device != plan.species.device):
        raise ValueError("owned_mask must be a fixed boolean [N] tensor on the model device")
    repulsion = getattr(plan, "repulsion", None)
    if repulsion is None:
        repulsion = getattr(plan, "_ownership_repulsion", None)
        if repulsion is None:
            repulsion = HalfRepulsion(plan.model, plan.graph)
            plan._ownership_repulsion = repulsion
    pair = repulsion.atomic_energy(radii)
    scale = plan.model.native.scale_shift.scale[plan.model.head_index].double()
    atomic = node_interaction.double() + scale * pair
    selected = atomic if owned_mask is None else atomic * owned_mask.to(atomic)
    return selected.sum(dtype=torch.float64), atomic


def outputs(energy, forces, atomic, vectors, derivative, stress, *, plan):
    result = dict(energy=energy, forces=forces.float(), atomic_energy=atomic)
    if stress:
        # Unnormalized symmetric virial. The deployment adapter divides by
        # the complete cell volume; MPI later sums each rank's contribution.
        from ...models.bond_virial import BondVirial

        if getattr(plan, "_virial", None) is None:
            plan._virial = BondVirial.single(vectors)
        result["virial_derivative"] = plan._virial(vectors.detach(), derivative.detach())[0]
    return result


def projection_vjp(plan, boundary, vectors, stress, return_details):
    """Recompute the first-interaction VJP after rank-wide adjoint return."""
    with torch.enable_grad():
        derivative, = torch.autograd.grad(boundary.values,vectors,grad_outputs=boundary.gradient)
    forces = vectors.new_zeros(plan.species.numel(),3)
    left,right = plan.graph.half.edges
    forces.index_add_(0,left,derivative)
    forces.index_add_(0,right,-derivative)
    atomic = vectors.new_zeros(plan.species.numel())
    objective = vectors.new_zeros(())
    if return_details:
        return outputs(objective.detach(),forces,atomic,vectors,derivative,stress,plan=plan)
    return objective.detach(),forces.float()
