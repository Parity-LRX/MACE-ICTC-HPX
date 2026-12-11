"""Create untrained demo weights and a MgO cell for interface checks only."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--channels', type=int, default=65)
    parser.add_argument('--lmax', type=int, choices=(0, 1, 2, 3), default=1)
    parser.add_argument('--edge-lmax', type=int, choices=(0, 1, 2, 3), default=3)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=1701)
    args = parser.parse_args()
    if args.channels < 1 or args.layers < 2 or args.edge_lmax < args.lmax:
        parser.error('Use positive channels, layers>=2 and edge-lmax>=lmax')
    out = args.out_dir.expanduser().resolve()
    names = ('demo-native-state.pt', 'demo-ictc.pth', 'system.data', 'manifest.json')
    if any((out/name).exists() for name in names):
        parser.error('Demo outputs already exist; choose a new --out-dir')
    out.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import torch
    from ase.build import bulk
    from ase.io import write
    from e3nn import o3
    from mace.modules import ScaleShiftMACE, RealAgnosticInteractionBlock, RealAgnosticResidualInteractionBlock, gate_dict
    from mace_ictc.cli.convert_mace import convert_model
    from mace_ictc.models.fp32_policy import strict_fp32

    strict_fp32()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    hidden = ' + '.join(f'{args.channels}x{degree}{"e" if degree % 2 == 0 else "o"}'
                        for degree in range(args.lmax+1))
    native = ScaleShiftMACE(r_max=6., num_bessel=8, num_polynomial_cutoff=6,
        max_ell=args.edge_lmax, interaction_cls=RealAgnosticResidualInteractionBlock,
        interaction_cls_first=RealAgnosticInteractionBlock, num_interactions=args.layers,
        num_elements=2, hidden_irreps=o3.Irreps(hidden), MLP_irreps=o3.Irreps('16x0e'),
        atomic_energies=np.zeros(2), avg_num_neighbors=50., atomic_numbers=[8, 12],
        correlation=3, gate=gate_dict['silu'], radial_type='bessel', radial_MLP=[64, 64, 64],
        atomic_inter_scale=1., atomic_inter_shift=0., use_reduced_cg=False).cpu().eval()
    torch.save(dict(state_dict=native.state_dict(), channels=args.channels, lmax=args.lmax,
                    edge_lmax=args.edge_lmax, layers=args.layers, seed=args.seed),
               out/'demo-native-state.pt')
    conversion = convert_model(native, str(out/'demo-ictc.pth'), dtype=torch.float32)
    atoms = bulk('MgO', 'rocksalt', a=4.22, cubic=True).repeat((2, 2, 2))
    atoms.positions += np.random.default_rng(args.seed).normal(0., .01, atoms.positions.shape)
    write(out/'system.data', atoms, format='lammps-data', atom_style='atomic',
          specorder=['O', 'Mg'], masses=True)
    record = dict(trained=False, purpose='Interface checks only; use trained weights for physical MD',
        channels=args.channels, lmax=args.lmax, edge_lmax=args.edge_lmax, layers=args.layers,
        correlation=3, cutoff_A=6., elements=['O', 'Mg'], atoms=len(atoms), seed=args.seed,
        checkpoint=str(out/'demo-ictc.pth'), data=str(out/'system.data'), conversion=conversion)
    (out/'manifest.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
