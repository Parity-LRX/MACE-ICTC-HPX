"""Dynamic periodic FP64-energy inference and force-loss training on initialized weights."""
import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--channels', type=int, default=65)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--lmax', type=int, choices=(0, 1, 2, 3), default=1)
    parser.add_argument('--steps', type=int, default=2)
    args = parser.parse_args()
    if args.channels < 1 or args.layers < 2 or args.steps < 1:
        parser.error('Use positive channels, layers>=2 and steps>=1')
    import numpy as np
    import torch
    from ase.build import bulk
    from ase.neighborlist import neighbor_list
    from mace_ictc.hp import PeriodicGraph, create_model, configure_model, prepare_periodic
    from mace_ictc.models.fp32_policy import strict_fp32

    strict_fp32()
    torch.manual_seed(1701)
    atoms = bulk('MgO', 'rocksalt', a=4.22, cubic=True).repeat((2, 2, 2))
    atoms.positions += np.random.default_rng(1701).normal(0., .01, atoms.positions.shape)
    def graph_for(current):
        source, receiver, shift = neighbor_list('ijS', current, 6., self_interaction=False)
        return PeriodicGraph.from_directed(current.numbers, np.zeros(len(current), dtype=np.int64),
                                          source, receiver, shift, device='cuda')
    graph = graph_for(atoms)
    position = torch.tensor(atoms.positions, dtype=torch.float64, device='cuda')
    cell = torch.tensor(atoms.cell.array[None], dtype=torch.float64, device='cuda')
    model = create_model(channels=args.channels, lmax=args.lmax, edge_lmax=3,
        num_interactions=args.layers, correlation=3, atomic_numbers=(8, 12), cutoff=6.)
    configure_model(model, training=True, policy='generated', layout='fused_pack')
    train = prepare_periodic(model, training=True)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=1e-4)
    for _ in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        prediction = train.energy_and_forces(graph, position.float(), cell.float())
        assert prediction['energy'].dtype == torch.float64
        loss = prediction['energy'].square().mean()+prediction['forces'].square().mean()
        loss.backward(inputs=parameters)
        gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
        assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
        optimizer.step()
    model.eval().requires_grad_(False)
    configure_model(model, policy='generated', layout='fused_pack', species_schedule='indexed')
    infer = prepare_periodic(model, lower=0.05, intervals=768, degree=3, native_inference='auto')
    first = infer.energy_and_forces(graph, position, cell, stress=True)
    moved = atoms.copy()
    moved.positions[0] += [.06, -.02, .01]
    new_graph = graph_for(moved)
    second = infer.energy_and_forces(new_graph,
        torch.tensor(moved.positions, dtype=torch.float64, device='cuda'), cell, stress=True)
    assert first['energy'].dtype == second['energy'].dtype == torch.float64
    assert all(torch.isfinite(result[key]).all() for result in (first, second)
               for key in ('energy', 'forces', 'stress'))
    print(json.dumps(dict(channels=args.channels, layers=args.layers, lmax=args.lmax,
        force_loss=float(loss.detach()), energy_dtype=str(first['energy'].dtype),
        force_shape=list(first['forces'].shape), stress_shape=list(first['stress'].shape),
        initial_bonds=graph.num_bonds, replacement_bonds=new_graph.num_bonds,
        trained_model=False, purpose='API demonstration only; initialize real training with data and targets')))


if __name__ == '__main__':
    main()
