import argparse

import os
import sys
import itertools
import tqdm
from timeit import default_timer

from multiprocessing import Pool

from rdkit.Chem.rdmolfiles import SDMolSupplier
from rdkit.Chem.rdMolTransforms import SetDihedralDeg

from ase import Atoms
from ase.units import kcal, mol
from ase.optimize import BFGS, GPMin, FIRE
from ase.constraints import FixInternals

import torch
from aimnet import load_AIMNetSMD, load_AIMNetSMD_ens, AIMNetCalculator
from dftd4 import D4_model

if torch.cuda.is_available():
    model = load_AIMNetSMD_ens().cuda()
else:
    model = load_AIMNetSMD_ens()

calculator = D4_model(xc='wB97x', calc=AIMNetCalculator(model))

import numpy as np
import scipy as sp
import h5py

from sampler import BoltzmannAdaptiveSampler
from params import residue_params

parser = argparse.ArgumentParser()
parser.add_argument('--residue', type=str)
parser.add_argument('--rotamer', type=int)
parser.add_argument('--number_of_threads', type=int)

args = parser.parse_args()

RESIDUE = args.residue
ROTAMER = args.rotamer
NUMBER_OF_THREADS = args.number_of_threads

name = f'{RESIDUE}_{ROTAMER}'
molecule = SDMolSupplier(f'_rotamers/{RESIDUE}.sdf', True, False, False)[ROTAMER]
numbers = np.array(residue_params[RESIDUE]['atoms'])
bonds = residue_params[RESIDUE]['bonds']
dofs = residue_params[RESIDUE]['dofs']
frozen_dofs = residue_params[RESIDUE]['frozen_dofs']
dims = len(dofs)

limit_dict = {
    2 : 1000,
    3 : 10000,
    4 : 100000,
    5 : 100000,
    6 : 100000,
}

limit = limit_dict[dims]
print(limit)


def build(dihedrals):
    if os.path.exists(f'_residue/{name}.hdf5'):
        with h5py.File(f'_residue/{name}.hdf5', 'r') as hdf5_file:
            xyzs = hdf5_file['xyzs'][np.argmin(np.linalg.norm(hdf5_file['points'][:] - dihedrals, axis=-1))]

        for i, xyz in enumerate(xyzs):
            molecule.GetConformer().SetAtomPosition(i, xyz)

    for dof, dihedral in zip(dofs, dihedrals):
        SetDihedralDeg(molecule.GetConformer(), *dof, float(dihedral))

    positions = molecule.GetConformer().GetPositions()

    atoms = Atoms(numbers=numbers, positions=positions, calculator=calculator)

    atoms.set_constraint(FixInternals(
        bonds=[[atoms.get_distance(*bond), bond] for bond in bonds],
        dihedrals=[[np.radians(atoms.get_dihedral(*dof)), dof] for dof in dofs + frozen_dofs],
        epsilon=0.03
    ))

    return atoms


def score(dihedrals):
    atoms = build(dihedrals)

    try:
        opt = BFGS(atoms, logfile='/dev/null')
        opt.run(steps=99, fmax=0.005)
    except:
        print(f'FAILED MINIMIZE: {dihedrals}')

    results = {
        'point' : dihedrals,
        'value' : atoms.get_total_energy()[0] / (kcal/mol),
        'xyz' : atoms.positions
    }

    return results


def scores(points):
    with Pool(NUMBER_OF_THREADS) as pool:
        results = list(tqdm.tqdm(pool.imap(score, points), total=len(points)))

    points = np.array([r['point'] for r in results])
    values = np.array([r['value'] for r in results])
    xyzs = np.array([r['xyz'] for r in results])

    if os.path.exists(f'_residue/{name}.hdf5'):
        with h5py.File(f'_residue/{name}.hdf5', 'r') as hdf5_file:
            points = np.concatenate([hdf5_file['points'][:], points])
            values = np.concatenate([hdf5_file['values'][:], values])
            xyzs = np.concatenate([hdf5_file['xyzs'][:], xyzs])

    with h5py.File(f'_residue/{name}.hdf5', 'w') as hdf5_file:
        hdf5_file.create_dataset('points', data=points)
        hdf5_file.create_dataset('values', data=values)
        hdf5_file.create_dataset('xyzs', data=xyzs)

    return np.array([r['value'] for r in results])


if os.path.exists(f'_residue/{name}.hdf5'):
    with h5py.File(f'_residue/{name}.hdf5', 'r') as hdf5_file:
        points = hdf5_file['points'][:]
        values = hdf5_file['values'][:]
        xyzs = hdf5_file['xyzs'][:]
else:
    points = np.array(list(itertools.product(np.linspace(*(-180, 180), 7, endpoint=True), repeat=dims)))
    values = scores(points)

sampler = BoltzmannAdaptiveSampler(scores, points, values, kt=2.0, clip=24.0, nthreads=NUMBER_OF_THREADS)

while len(sampler.points) < limit:
    sampler.run()
