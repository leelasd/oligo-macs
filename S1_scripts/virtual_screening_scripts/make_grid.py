import tqdm
import argparse

import numpy as np
import getpy as gp

import rdkit
import rdkit.Chem
import rdkit.Chem.rdPartialCharges
import rdkit.Chem.rdMolAlign


r0_dict = {
    1 : 1.00,
    6 : 1.85,
    7 : 1.75,
    8 : 1.60,
    9 : 1.40,
    16 : 2.00,
    17 : 1.70,
    35 : 1.85,
    53 : 1.98,
}


def make_grid(pdb, grid_origin, grid_radius, grid_resolution):
    print(pdb)
    print(grid_origin)
    print(grid_radius)
    print(grid_resolution)
    
    pdb_mol = rdkit.Chem.MolFromPDBFile(pdb, removeHs=False)
    pdb_xyzs = pdb_mol.GetConformer(0).GetPositions()
    pdb_r0 = np.array([r0_dict[atom.GetAtomicNum()] for atom in pdb_mol.GetAtoms()])
    rdkit.Chem.rdPartialCharges.ComputeGasteigerCharges(pdb_mol)
    pdb_q = np.array([float(atom.GetProp('_GasteigerCharge')) for atom in pdb_mol.GetAtoms()])

    pdb_sele = np.where(np.linalg.norm(pdb_xyzs - grid_origin, axis=-1) <= grid_radius + 5.0, True, False)

    print('total number of pdb atoms:', len(pdb_xyzs))
    pdb_xyzs = pdb_xyzs[pdb_sele]
    print('total number of pdb atoms after sele', len(pdb_xyzs))
    pdb_r0 = pdb_r0[pdb_sele]
    pdb_q = pdb_q[pdb_sele]

    grid_origin = np.around(grid_origin)

    x_ = np.arange(grid_origin[0] - grid_radius, grid_origin[0] + grid_radius, grid_resolution)
    y_ = np.arange(grid_origin[1] - grid_radius, grid_origin[1] + grid_radius, grid_resolution)
    z_ = np.arange(grid_origin[2] - grid_radius, grid_origin[2] + grid_radius, grid_resolution)
    x, y, z = np.meshgrid(x_, y_, z_)

    xyzs = np.array(np.meshgrid(x_, y_, z_)).T.reshape(-1, 3)
    xyzs = xyzs[np.where(np.linalg.norm(xyzs - grid_origin, axis=-1) <= grid_radius, True, False)]

    print('total number of filtered grid points:', len(xyzs))

    grid = gp.Dict(np.dtype('i8'), np.dtype('f8'))

    lj_count = 0
    for xyz in tqdm.tqdm(xyzs):
        inv_grid_resolution = 1.0 / grid_resolution

        r = np.maximum(np.linalg.norm(pdb_xyzs - xyz, axis=-1), 0.5)

        for an, r0 in r0_dict.items():

            lj_value = np.clip(np.sum(4*(((r0+pdb_r0)/r)**12 - ((r0+pdb_r0)/r)**6)), -100.0, 100.0)

            for q in np.linspace(-1.0, 1.0, num=21):
                key = np.array([*np.array([an, np.around(q*10)], dtype=np.int8).view(np.int16), *np.around(xyz * inv_grid_resolution)], dtype=np.int16).view(np.int64)

                es_value = np.clip(np.sum(10 * q * pdb_q / r), -100.0, 100.0)

                sol_value = np.clip(-2.5 + 5.0 * np.exp(-(2*q)**2) + 2.5 * np.sum((np.abs(q) + np.abs(pdb_q) - 0.6) * np.exp(-(r-(r0+pdb_r0))**2)), -100.0, 100.0)

                grid[key] = lj_value + es_value + sol_value

                # print(f'an: {round(an, 2)}, r0: {round(r0, 2)}, q: {round(q, 2)}, lj value: {round(lj_value, 2)}, es value: {round(es_value, 2)}, sol value: {round(sol_value, 2)}')

    print('total number of grid points:', len(grid))

    return grid


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--target', type=str, help='input target file')
    parser.add_argument('-o', type=str, help='name of output grid')
    parser.add_argument('--grid_rad', type=float, default=15.0, help='radius around grid origin to calculate grid')
    parser.add_argument('--grid_resl', type=float, default=0.25, help='angstom resolution for binning XYZ for grid calculation')
    parser.add_argument('--grid_origin', type=str, help='space seperated list of integers for XYZ origin for grid calculation (e.g. "1 10 30")')

    args = parser.parse_args()
    
    ORIGIN = [int(i) for i in args.grid_origin.split(' ')]
    assert len(ORIGIN) == 3
    assert '_' not in args.o
    

    grid = make_grid(args.target, grid_origin=np.array(ORIGIN), grid_radius=args.grid_rad, grid_resolution=args.grid_resl)
    
    out_name = f'{args.o}_{args.grid_resl}_{ORIGIN[0]}_{ORIGIN[1]}_{ORIGIN[2]}.grid'
    grid.dump(out_name)
