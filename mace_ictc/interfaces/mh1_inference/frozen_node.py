"""Reuse the polynomial coefficient bank for a frozen checkpoint."""

import torch

from mace_ictc.models.factorized_contraction import _plan
from mace_ictc.models.species_circuit import species_circuit


class FrozenProduct:
    def __init__(self, product, species, sample):
        if any(parameter.requires_grad for parameter in product.parameters()):
            raise ValueError("FrozenProduct requires fixed checkpoint weights")
        self.plan = _plan(product.sc, sample)
        if self.plan is None or not product.generated_native_basis:
            raise ValueError("FrozenProduct requires a qualified native-basis contraction")
        if product.agnostic:
            active = species.new_zeros(1)
            self.index = torch.zeros_like(species)
        else:
            active, self.index = species.unique(sorted=True, return_inverse=True)
        banks = []
        for module, order, projection in self.plan["projections"]:
            weights = (module.weights_max, *module.weights)
            active_weights = weights[module.correlation - order].index_select(0, active)
            banks.append(torch.einsum("rp,zpc->zcr", projection, active_weights))
        self.bank = torch.cat(banks, -1)

    def __call__(self, features, attrs, species):
        output = species_circuit(features, self.bank, species, self.plan)
        return torch.cat([part.flatten(1) for part in output.split(self.plan["sizes"], -1)], -1)


def freeze_products(plan):
    for stage, layer in zip(plan.node_stages, plan.layers, strict=True):
        product = FrozenProduct(stage.contraction, stage.species, layer.gate)
        stage.contraction = product
        stage.species = product.index
