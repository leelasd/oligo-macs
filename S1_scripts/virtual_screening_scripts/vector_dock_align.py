import itertools
import tqdm
import os
import time
import sys
import math
from collections import defaultdict
import glob
import json
import random
import argparse

from time import perf_counter

class timer:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.time = perf_counter()
        return self

    def __exit__(self, type, value, traceback):
        self.time = perf_counter() - self.time
        tqdm.tqdm.write(f'{self.name}: {self.time:.3f} s')

import numpy as np
np.set_printoptions(threshold=sys.maxsize)
import scipy as sp
import getpy as gp
import numba

import seaborn as sns
import matplotlib.pyplot as plt

import rdkit
import rdkit.Chem
import rdkit.Chem.rdPartialCharges
import rdkit.Chem.rdMolAlign

from nerf import NeRF, iNeRF, perturb_dofs, perturb_abcs, build_deps


VERBOSE = False

GRID_RESOLUTION = 0.25

INCLUDE_CURRENT = False
INCLUDE_CURRENT_SHAKE = 0.0
PERTURB_SHAKE = 30.0
MAX_ROTAMERS = 10000
HYDROGEN_MODE = True
ROUNDS = 20


rotamer_dict = {
    (rdkit.Chem.rdchem.HybridizationType.SP3, rdkit.Chem.rdchem.HybridizationType.SP3) : [40.0, 50.0, 60.0, 70.0, 80.0, 160.0, 170.0, 180.0, 190.0, 200.0, 280.0, 290.0, 300.0, 310.0, 320.0],
    (rdkit.Chem.rdchem.HybridizationType.SP3, rdkit.Chem.rdchem.HybridizationType.SP2) : [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0, 330.0],
    (rdkit.Chem.rdchem.HybridizationType.SP2, rdkit.Chem.rdchem.HybridizationType.SP3) : [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0, 330.0],
    (rdkit.Chem.rdchem.HybridizationType.SP2, rdkit.Chem.rdchem.HybridizationType.SP2) : [0.0, 180.0],
    (rdkit.Chem.rdchem.HybridizationType.SP3D, rdkit.Chem.rdchem.HybridizationType.SP3D) : [40.0, 50.0, 60.0, 70.0, 80.0, 160.0, 170.0, 180.0, 190.0, 200.0, 280.0, 290.0, 300.0, 310.0, 320.0],
    (rdkit.Chem.rdchem.HybridizationType.SP3D, rdkit.Chem.rdchem.HybridizationType.SP3) : [40.0, 50.0, 60.0, 70.0, 80.0, 160.0, 170.0, 180.0, 190.0, 200.0, 280.0, 290.0, 300.0, 310.0, 320.0],
    (rdkit.Chem.rdchem.HybridizationType.SP3, rdkit.Chem.rdchem.HybridizationType.SP3D) : [40.0, 50.0, 60.0, 70.0, 80.0, 160.0, 170.0, 180.0, 190.0, 200.0, 280.0, 290.0, 300.0, 310.0, 320.0],
    (rdkit.Chem.rdchem.HybridizationType.SP3D, rdkit.Chem.rdchem.HybridizationType.SP2) : [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0, 330.0],
    (rdkit.Chem.rdchem.HybridizationType.SP2, rdkit.Chem.rdchem.HybridizationType.SP3D) : [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0, 330.0],
    (rdkit.Chem.rdchem.HybridizationType.UNSPECIFIED, rdkit.Chem.rdchem.HybridizationType.UNSPECIFIED) : [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0, 330.0],
    (rdkit.Chem.rdchem.HybridizationType.UNSPECIFIED, rdkit.Chem.rdchem.HybridizationType.SP3) : [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0, 330.0],
    (rdkit.Chem.rdchem.HybridizationType.UNSPECIFIED, rdkit.Chem.rdchem.HybridizationType.SP2) : [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0, 330.0],
    (rdkit.Chem.rdchem.HybridizationType.UNSPECIFIED, rdkit.Chem.rdchem.HybridizationType.SP3D) : [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0, 330.0],
}


torsion_dict = {
    (rdkit.Chem.rdchem.HybridizationType.SP3, rdkit.Chem.rdchem.HybridizationType.SP3) : lambda x : 25.0 * (1 + np.cos(3 * np.radians(x)))**1.0,
    (rdkit.Chem.rdchem.HybridizationType.SP3, rdkit.Chem.rdchem.HybridizationType.SP2) : lambda x : 5.0 * (1 - np.cos(12 * np.radians(x)))**2.0,
    (rdkit.Chem.rdchem.HybridizationType.SP2, rdkit.Chem.rdchem.HybridizationType.SP3) : lambda x : 5.0 * (1 - np.cos(12 * np.radians(x)))**2.0,
    (rdkit.Chem.rdchem.HybridizationType.SP2, rdkit.Chem.rdchem.HybridizationType.SP2) : lambda x : 25.0 * (1 - np.cos(2 * np.radians(x)))**0.75,
    (rdkit.Chem.rdchem.HybridizationType.SP3D, rdkit.Chem.rdchem.HybridizationType.SP3D) : lambda x : 25.0 * (1 + np.cos(3 * np.radians(x)))**1.0,
    (rdkit.Chem.rdchem.HybridizationType.SP3D, rdkit.Chem.rdchem.HybridizationType.SP3) : lambda x : 25.0 * (1 + np.cos(3 * np.radians(x)))**1.0,
    (rdkit.Chem.rdchem.HybridizationType.SP3, rdkit.Chem.rdchem.HybridizationType.SP3D) : lambda x : 25.0 * (1 + np.cos(3 * np.radians(x)))**1.0,
    (rdkit.Chem.rdchem.HybridizationType.SP3D, rdkit.Chem.rdchem.HybridizationType.SP2) : lambda x : 5.0 * (1 - np.cos(12 * np.radians(x)))**2.0,
    (rdkit.Chem.rdchem.HybridizationType.SP2, rdkit.Chem.rdchem.HybridizationType.SP3D) : lambda x : 5.0 * (1 - np.cos(12 * np.radians(x)))**2.0,
    (rdkit.Chem.rdchem.HybridizationType.UNSPECIFIED, rdkit.Chem.rdchem.HybridizationType.UNSPECIFIED) : lambda x : 5.0 * (1 - np.cos(12 * np.radians(x)))**2.0,
    (rdkit.Chem.rdchem.HybridizationType.UNSPECIFIED, rdkit.Chem.rdchem.HybridizationType.SP3) : lambda x : 5.0 * (1 - np.cos(12 * np.radians(x)))**2.0,
    (rdkit.Chem.rdchem.HybridizationType.UNSPECIFIED, rdkit.Chem.rdchem.HybridizationType.SP2) : lambda x : 5.0 * (1 - np.cos(12 * np.radians(x)))**2.0,
    (rdkit.Chem.rdchem.HybridizationType.UNSPECIFIED, rdkit.Chem.rdchem.HybridizationType.SP3D) : lambda x : 5.0 * (1 - np.cos(12 * np.radians(x)))**2.0,
}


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


@numba.njit
def distance_matrix2(input):
    C, B, A = input.shape
    output = np.zeros(C * B * B).reshape(C, B, B)

    for i in range(C):
        for j in range(B):
            for k in range(B):
                if j < k:
                    for l in range(A):
                        output[i,j,k] += (input[i,j,l] - input[i,k,l])**2
                elif j > k:
                    output[i,j,k] = output[i,k,j]
                else:
                    pass

    return output


def normalize(a):
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    a /= n

    return n


def dot(a, b):
    return np.einsum('...ij,...ij->...i', a, b)


def hbond_inter(donor_xyzs, acceptor_xyzs):
    print(donor_xyzs.shape, acceptor_xyzs.shape)
    ray_HO = acceptor_xyzs[...,None,:,1,:] - donor_xyzs[...,:,None,1,:]

    dist = normalize(ray_HO) - 2.00
    dist[np.where(dist < 0)] *= 1.5

    dist_score = np.squeeze(np.clip(1 - (dist/0.8)**2, 0.0, None), axis=-1)

    ray_CO = acceptor_xyzs[...,None,:,1,:] - acceptor_xyzs[...,None,:,0,:]
    normalize(ray_CO)

    ray_NH = donor_xyzs[...,None,:,1,:] - donor_xyzs[...,None,:,0,:]
    normalize(ray_NH)

    a_dirscore = np.clip(dot(ray_CO, ray_HO) * -1, 0.0, None)
    h_dirscore = np.clip(dot(np.swapaxes(ray_NH, -2, -3), ray_HO), 0.0, None)

    return -1 * dist_score * dist_score * a_dirscore * h_dirscore * h_dirscore


@numba.njit
def lennard_jones_intra(xyzs, r0, mask):
    C, B, A = xyzs.shape

    total_energy = np.zeros(C)

    for i in range(C):
        for j in range(B):
            for k in range(B):
                if mask[j,k] or j >= k:
                    pass
                else:
                    r = 0
                    for l in range(A):
                        r += (xyzs[i,j,l] - xyzs[i,k,l])**2
                    r6 = ((r0[j]+r0[k])/math.sqrt(r))**6

                    e = r6**2 - r6

                    if e > 100.0:
                        total_energy[i] += 100.0
                    else:
                        total_energy[i] += e

    return total_energy


def reorder_molecule(molecule, root_smiles):
    rdkit.Chem.MolToSmiles(mol, rootedAtAtom=mol.GetSubstructMatches(rdkit.Chem.MolFromSmarts(root_smiles))[0][0])
    order1 = mol.GetPropsAsDict(includePrivate=True, includeComputed=True)['_smilesAtomOutputOrder']

    mol_ordered_temp = rdkit.Chem.RenumberAtoms(mol, list(order1))
    mol_heavy_light_order = [atom.GetIdx() for atom in mol_ordered_temp.GetAtoms() if atom.GetAtomicNum() != 1] + [atom.GetIdx() for atom in mol_ordered_temp.GetAtoms() if atom.GetAtomicNum() == 1]

    mol_ordered = rdkit.Chem.RenumberAtoms(mol_ordered_temp, mol_heavy_light_order)
    mol_stub = mol_ordered.GetSubstructMatches(rdkit.Chem.MolFromSmarts(root_smiles))[0]

    return mol_ordered, mol_stub


def rotatable_deps(molecule, deps):
    mol_smarts = rdkit.Chem.MolFromSmarts('[!$(*#*)&!D1&$(*(-[!#1])~[!#1])]-&!@[!$(*#*)&!D1&$(*(-[!#1])~[!#1])]')

    mol_smarts.UpdatePropertyCache(strict=False)
    rdkit.Chem.GetSSSR(mol_smarts)

    rotatable_bonds = molecule.GetSubstructMatches(mol_smarts)

    sele = np.squeeze([np.argwhere(np.all(np.sort(rotatable_bond) == np.sort(deps[:,:2], axis=1), axis=1))[0] for rotatable_bond in rotatable_bonds])

    return sele


def rotamer_distances(rotamer1, rotamer2):
    return np.sqrt(np.mean(np.power((rotamer1 - rotamer2 - 180.0) % 360.0 - 180.0, 2), axis=-1))


def rmsd(reference_xyzs, xyzs, mapping=None):
    if mapping is None:
        reference_xyzs = reference_xyzs[...,:,:]
        xyzs = xyzs[...,:,:]
    else:
        reference_xyzs = reference_xyzs[...,mapping[0],:]
        xyzs = xyzs[...,mapping[1],:]

    return np.sqrt(np.mean(np.sum(np.power(reference_xyzs - xyzs, 2), axis=-1), axis=-1))


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, help='input sdf file')
    parser.add_argument('--output', type=str, help='output folder')
    parser.add_argument('--stub', type=str, help='input stub file')
    parser.add_argument('--target', type=str, help='input target file')
    parser.add_argument('--smiles', type=str, help='smiles for stub, atom 0 is root atom')
    parser.add_argument('--align', type=str, help='smiles for alignment')
    parser.add_argument('--grid', type=str, help='grid file')
    args = parser.parse_args()

    input_basename = os.path.basename(args.input)[:-4]

    if os.path.exists(args.grid):
        print('loading hash table')
        grid = gp.Dict(np.dtype('i8'), np.dtype('f8'))
        grid.load(args.grid)
    else:
        raise ValueError

    total_confs = 0
    t0 = time.time()

    if os.path.exists(f'{args.output}/{input_basename}_report.json'):
        print('loading report')
        report = json.load(open(f'{args.output}/{input_basename}_report.json', 'r'))
    else:
        report = {
            'iter' : [],
            'rotamers' : [],
            'unfiltered_rotamers' : [],
            'number_atoms' : [],
            'init_rotamer' : [],
            'final_rotamer' : [],
            'init_grid_energy' : [],
            'init_hbond_energy' : [],
            'init_tor_energy' : [],
            'init_lj_energy' : [],
            'final_grid_energy' : [],
            'final_hbond_energy' : [],
            'final_tor_energy' : [],
            'final_lj_energy' : [],
            'rotamer_error' : [],
            'rmsd_error' : [],
            'stub_rmsd_error' : [],
            'input' : args.input,
            'include_current' : INCLUDE_CURRENT,
            'include_current_shake' : INCLUDE_CURRENT_SHAKE,
            'perturb_shake' : PERTURB_SHAKE,
            'max_rotamers' : MAX_ROTAMERS,
            'hydrogen_mode' : HYDROGEN_MODE,
            'rounds' : ROUNDS,
        }

    def insert_null_report(report):
        report['rotamers'] += [0]
        report['unfiltered_rotamers'] += [0]
        report['number_atoms'] += [0]
        report['init_rotamer'] += [[0,]]
        report['final_rotamer'] += [[0,]]
        report['init_grid_energy'] += [0]
        report['init_hbond_energy'] += [0]
        report['init_tor_energy'] += [0]
        report['init_lj_energy'] += [0]
        report['final_grid_energy'] += [0]
        report['final_hbond_energy'] += [0]
        report['final_tor_energy'] += [0]
        report['final_lj_energy'] += [0]
        report['rotamer_error'] += [0]
        report['rmsd_error'] += [0]
        report['stub_rmsd_error'] += [0]


    mol_align = rdkit.Chem.SDMolSupplier(args.stub, removeHs=False)[0]

    pdb = rdkit.Chem.MolFromPDBFile(args.target, removeHs=False)
    pdb_pos = pdb.GetConformer().GetPositions()
    pdb_donors = pdb.GetSubstructMatches(rdkit.Chem.MolFromSmarts('[#7,#8][#1]'))
    pdb_acceptors = pdb.GetSubstructMatches(rdkit.Chem.MolFromSmarts('[#6]=[#8]'))
    pdb_donors_xyzs = np.array([pdb_pos[pdb_donor,:] for pdb_donor in pdb_donors])
    pdb_acceptors_xyzs = np.array([pdb_pos[pdb_acceptor,:] for pdb_acceptor in pdb_acceptors])

    print(pdb_donors_xyzs.shape)
    print(pdb_acceptors_xyzs.shape)

    for iter, mol in tqdm.tqdm(enumerate(rdkit.Chem.SDMolSupplier(args.input, removeHs=False))):
        with timer('Init'):
            report['iter'] += [iter]

            mol, mol_stub = reorder_molecule(mol, args.smiles)

            print(mol_stub)

            match1 = [match for match in mol.GetSubstructMatches(rdkit.Chem.MolFromSmarts(args.align)) if np.all([atom in mol_stub for atom in match])][0]
            match2 = mol_align.GetSubstructMatches(rdkit.Chem.MolFromSmarts(args.align))[0]
            rdkit.Chem.rdMolAlign.AlignMol(mol, mol_align, atomMap=list(zip(match1, match2)))

            if not HYDROGEN_MODE:
                mol = rdkit.Chem.RemoveHs(mol)

            mol_plm = np.array([[len(rdkit.Chem.rdmolops.GetShortestPath(mol, i, j)) - 1 if i != j else 0 for j in range(len(mol.GetAtoms()))] for i in range(len(mol.GetAtoms()))])
            mol_mask = np.where(mol_plm <= 4, True, False)
            mol_an = np.array([atom.GetAtomicNum() for atom in mol.GetAtoms()])
            mol_r0 = np.array([r0_dict[atom.GetAtomicNum()] for atom in mol.GetAtoms()])
            rdkit.Chem.rdPartialCharges.ComputeGasteigerCharges(mol)
            mol_q = np.array([float(atom.GetProp('_GasteigerCharge')) for atom in mol.GetAtoms()])
            mol_heavy = np.array([atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() != 1])
            mol_light = np.array([atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() == 1])
            mol_donors = mol.GetSubstructMatches(rdkit.Chem.MolFromSmarts('[#7,#8][#1]'))
            mol_acceptors = mol.GetSubstructMatches(rdkit.Chem.MolFromSmarts('[#6]=[#8]'))

            mol_backbone = {atom for ring in mol.GetRingInfo().AtomRings() if len(ring) >= 12 for atom in ring}
            for i in range(len(mol.GetRingInfo().AtomRings())):
                for ring in mol.GetRingInfo().AtomRings():
                    if np.any([atom in mol_backbone for atom in ring]):
                        for atom in ring:
                            mol_backbone.add(atom)
            for atom in [j for i in mol_backbone for j in mol.GetAtomWithIdx(i).GetNeighbors()]:
                mol_backbone.add(atom.GetIdx())
            mol_backbone = list(mol_backbone)

            deps = build_deps(rdkit.Chem.rdmolops.GetAdjacencyMatrix(mol))
            r_deps = rotatable_deps(mol, deps)

            if len(r_deps) == 0:
                insert_null_report(report)

                tqdm.tqdm.write(f'{args.output}/{input_basename}.sdf, {iter}')
                with open(f'{args.output}/{input_basename}.sdf', 'a') as f:
                    w = rdkit.Chem.SDWriter(f)
                    w.write(mol)
                    w.close()

                if iter % 10 == 9:
                    with open(f'{args.output}/{input_basename}_report.json', 'w') as f:
                        f.write(json.dumps(report))

                continue

            r_deps_atoms = [[int(r_dep), int(dep[0]), int(dep[1]), int(dep[2])] for r_dep, dep in zip(r_deps, deps[r_deps])]

            r_deps_sele = np.zeros(len(deps), dtype=np.bool)
            r_deps_sele[r_deps] = True

            mol_hyb = [(mol.GetAtomWithIdx(int(r_dep[1])).GetHybridization(), mol.GetAtomWithIdx(int(r_dep[2])).GetHybridization()) for r_dep in r_deps_atoms]
            mol_rot = [rotamer_dict[hyb] for hyb in mol_hyb]
            mol_tor = [torsion_dict[hyb] for hyb in mol_hyb]

            xyz = mol.GetConformer(0).GetPositions()

            abc = xyz[:3]
            dof = iNeRF(xyz, deps=deps)

            len_xyz = len(xyz)
            report['number_atoms'] += [len_xyz]
            tqdm.tqdm.write(f'# of atoms: {len_xyz}')

            lj_energy = lennard_jones_intra(xyz[np.newaxis], mol_r0, mol_mask)[0]
            tor_energy = np.sum(np.array([tor_func(tor) for tor, tor_func in zip(dof[r_deps,2], mol_tor)]))
            tqdm.tqdm.write(f'initial tor energy: {tor_energy} {np.array([tor_func(tor) for tor, tor_func in zip(dof[r_deps,2], mol_tor)])}')
            report['init_lj_energy'] += [float(lj_energy)]
            report['init_tor_energy'] += [float(tor_energy)]

            mol_donors_xyzs = xyz[mol_donors,:]
            mol_acceptors_xyzs = xyz[mol_acceptors,:]

            pdb_donors_sele = np.where(np.linalg.norm(pdb_donors_xyzs[:,0,:] - np.mean(xyz[mol_backbone], axis=0), axis=-1) < 10.0)
            pdb_acceptors_sele = np.where(np.linalg.norm(pdb_acceptors_xyzs[:,0,:] - np.mean(xyz[mol_backbone], axis=0), axis=-1) < 10.0)

            hbond_score = 100 * (
                np.sum(hbond_inter(mol_donors_xyzs, pdb_acceptors_xyzs[pdb_acceptors_sele]), axis=(-1,-2)) +
                np.sum(hbond_inter(pdb_donors_xyzs[pdb_donors_sele], mol_acceptors_xyzs), axis=(-1,-2))
            )

            an_q = np.concatenate([
                mol_an[:,np.newaxis],
                np.around(10.0 * mol_q[:,np.newaxis]),
            ], axis=-1).astype(np.int8).view(np.int16)

            grid_xyz = np.squeeze(np.concatenate([
                an_q, np.around(xyz * (1/GRID_RESOLUTION))
            ], axis=-1).astype(np.int16).view(np.int64))

            grid_score = np.sum(grid[grid_xyz], axis=-1)
            report['init_grid_energy'] += [float(grid_score)]
            report['init_hbond_energy'] += [float(hbond_score)]
            report['init_rotamer'] += [dof[r_deps,2].tolist()]

            init_rotamer = dof[r_deps,2]

            tqdm.tqdm.write(f'initial dofs: {dof[r_deps,2]}')
            tqdm.tqdm.write(f'initial lj energy: {round((lj_energy + tor_energy)/len_xyz, 2)}')
            tqdm.tqdm.write(f'initial grid energy: {round(grid_score/len_xyz, 2)}')

        with timer('Stub Rotamers'):
            stub_r_deps = [r_dep_atoms[0] for r_dep_atoms in r_deps_atoms if np.any([r_dep_atom in mol_stub for r_dep_atom in r_dep_atoms])]
            print([(mol.GetAtomWithIdx(int(r_dep[0])).GetHybridization(), mol.GetAtomWithIdx(int(r_dep[1])).GetHybridization()) for r_dep in deps[stub_r_deps]])
            stub_chis = np.array(list(itertools.product(*[rotamer_dict[(mol.GetAtomWithIdx(int(r_dep[0])).GetHybridization(), mol.GetAtomWithIdx(int(r_dep[1])).GetHybridization())] for r_dep in deps[stub_r_deps]])))

            tqdm.tqdm.write(f'# stub chis (pre): {len(stub_chis)}')

            if len(stub_chis) > 50000:
                stub_chis = stub_chis[np.random.choice(range(len(stub_chis)), size=50000, replace=False)]

            dofs = np.repeat(dof[np.newaxis], len(stub_chis), axis=0)
            dofs[:,stub_r_deps,2] = stub_chis
            abcs = np.repeat(abc[np.newaxis], len(stub_chis), axis=0)
            xyzs = NeRF(dofs, abcs=abcs, deps=deps)

            an_q = np.concatenate([
                np.repeat(mol_an[np.newaxis,:,np.newaxis], len(xyzs), axis=0),
                np.repeat(np.around(10.0 * mol_q[np.newaxis,:,np.newaxis]), len(xyzs), axis=0),
            ], axis=-1).astype(np.int8).view(np.int16)
            grid_xyzs = np.squeeze(np.concatenate([an_q, np.around(xyzs * (1/GRID_RESOLUTION))], axis=-1).astype(np.int16).view(np.int64))

            grid_scores = np.sum(grid[grid_xyzs][:,mol_backbone], axis=-1)

            for i in range(5):
                tqdm.tqdm.write(f'stub grid energy {i*20}%: {round(np.percentile(grid_scores, i*20)/len(mol_backbone), 2)}')

            stub_chis_sele = np.where(grid_scores/len(mol_backbone) <= 20.0, True, False)

            if np.sum(stub_chis_sele) == 0:
                stub_chis = stub_chis[np.where(grid_scores <= np.percentile(grid_scores, 10.0), True, False)]
            else:
                stub_chis = stub_chis[stub_chis_sele]

            tqdm.tqdm.write(f'# stub chis (post1): {len(stub_chis)}')

            dofs = np.repeat(dof[np.newaxis], len(stub_chis), axis=0)
            dofs[:,stub_r_deps,2] = stub_chis

            abcs = np.repeat(abc[np.newaxis], len(stub_chis), axis=0)

            xyzs = NeRF(dofs, abcs=abcs, deps=deps)

            lj_energies = lennard_jones_intra(xyzs, mol_r0, mol_mask)

            for i in range(5):
                tqdm.tqdm.write(f'stub lj energy {i*20}%: {round(np.percentile(lj_energies/len_xyz, i*20), 2)}')

            stub_chis_sele = np.where(lj_energies <= 10.0, True, False)

            if np.sum(stub_chis_sele) == 0:
                stub_chis = stub_chis[np.where(lj_energies <= np.percentile(lj_energies, 10.0), True, False)]
            else:
                stub_chis = stub_chis[stub_chis_sele]

            tqdm.tqdm.write(f'# stub chis (post2): {len(stub_chis)}')
            tqdm.tqdm.write(f'stub_r_deps: {stub_r_deps}')

        with timer('Island Rotamers'):

            _islands_r_deps_atoms = [r_dep_atoms for r_dep_atoms in r_deps_atoms if r_dep_atoms[0] not in stub_r_deps]

            adj = np.zeros((len(_islands_r_deps_atoms), len(_islands_r_deps_atoms)), dtype=np.bool)
            for x, island_x in enumerate(_islands_r_deps_atoms):
                for y, island_y in enumerate(_islands_r_deps_atoms):
                    if np.any([z in island_y for z in island_x]):
                        adj[x,y] = True

            lll_size, labels = sp.sparse.csgraph.connected_components(adj)

            islands_r_deps_atoms = []
            islands_r_deps = []
            for x in range(lll_size):
                this1 = []
                this2 = []
                for y in range(len(_islands_r_deps_atoms)):
                    if (labels[y] == x):
                        this1.append(_islands_r_deps_atoms[y])
                        this2.append(_islands_r_deps_atoms[y][0])

                islands_r_deps_atoms.append(this1)
                islands_r_deps.append(this2)

            tqdm.tqdm.write(f'islands_r_deps: {islands_r_deps}')

            islands_chis = []
            for island_r_deps in islands_r_deps:
                island_chis = np.array(list(itertools.product(*[rotamer_dict[(mol.GetAtomWithIdx(int(island_r_dep[0])).GetHybridization(), mol.GetAtomWithIdx(int(island_r_dep[1])).GetHybridization())] for island_r_dep in deps[island_r_deps]])))

                if len(island_chis) > 50000:
                    island_chis = island_chis[np.random.choice(range(len(island_chis)), size=50000, replace=False)]

                dofs = np.repeat(dof[np.newaxis], len(island_chis), axis=0)
                dofs[:,island_r_deps,2] = island_chis

                abcs = np.repeat(abc[np.newaxis], len(island_chis), axis=0)

                xyzs = NeRF(dofs, abcs=abcs, deps=deps)

                lj_energies = lennard_jones_intra(xyzs, mol_r0, mol_mask)

                for i in range(5):
                    tqdm.tqdm.write(f'island {island_r_deps} lj energy {i*20}%: {round(np.percentile(lj_energies, i*20)/len_xyz, 2)}')

                tqdm.tqdm.write(f'# island chis (pre): {len(island_chis)}')

                island_chis_sele = np.where(lj_energies <= 10.0, True, False)

                if np.sum(island_chis_sele) == 0:
                    island_chis = island_chis[np.where(lj_energies <= np.percentile(lj_energies, 10.0), True, False)]
                else:
                    island_chis = island_chis[island_chis_sele]

                tqdm.tqdm.write(f'# island chis (post): {len(island_chis)}')
                islands_chis.append(island_chis)

        tqdm.tqdm.write(f'# of unfiltered rotamers: {int(np.prod([len(rotamer_dict[(mol.GetAtomWithIdx(int(r_dep[0])).GetHybridization(), mol.GetAtomWithIdx(int(r_dep[1])).GetHybridization())]) for r_dep in deps[r_deps]]))}')
        tqdm.tqdm.write(f'# of rotamers: {int(np.prod([len(island_chis) for island_chis in islands_chis]) * len(stub_chis))}')
        report['rotamers'] += [int(np.prod([len(island_chis) for island_chis in islands_chis]) * len(stub_chis))]
        report['unfiltered_rotamers'] += [int(np.prod([len(rotamer_dict[(mol.GetAtomWithIdx(int(r_dep[0])).GetHybridization(), mol.GetAtomWithIdx(int(r_dep[1])).GetHybridization())]) for r_dep in deps[r_deps]]))]

        if INCLUDE_CURRENT:
            dof = perturb_dofs(
                dof,
                bond_length_factor=None,
                bond_angle_factor=None,
                bond_torsion_factor=INCLUDE_CURRENT_SHAKE * r_deps_sele
            )

            dofs = np.repeat(dof[np.newaxis], MAX_ROTAMERS+1, axis=0)

            stub_rotamers = np.array([random.choice(stub_chis) for i in range(MAX_ROTAMERS)])
            dofs[1:,stub_r_deps,2] = stub_rotamers

            islands_rotamers = [np.array([random.choice(island_chis) for i in range(MAX_ROTAMERS)]) for island_chis in islands_chis]
            for island_r_deps, island_rotamers in zip(islands_r_deps, islands_rotamers):
                dofs[1:,island_r_deps,2] = island_rotamers

            dofs[1:] = perturb_dofs(
                dofs[1:],
                bond_length_factor=None,
                bond_angle_factor=None,
                bond_torsion_factor=PERTURB_SHAKE * r_deps_sele
            )
        else:
            dofs = np.repeat(dof[np.newaxis], MAX_ROTAMERS, axis=0)

            stub_rotamers = np.array([random.choice(stub_chis) for i in range(MAX_ROTAMERS)])
            dofs[:,stub_r_deps,2] = stub_rotamers

            islands_rotamers = [np.array([random.choice(island_chis) for i in range(MAX_ROTAMERS)]) for island_chis in islands_chis]
            for island_r_deps, island_rotamers in zip(islands_r_deps, islands_rotamers):
                dofs[:,island_r_deps,2] = island_rotamers

            dofs = perturb_dofs(
                dofs,
                bond_length_factor=None,
                bond_angle_factor=None,
                bond_torsion_factor=PERTURB_SHAKE * r_deps_sele
            )

        r_dist = rotamer_distances(init_rotamer, dofs[:,r_deps,2])
        tqdm.tqdm.write(f'min rotamer distance: {np.min(r_dist)}, min rotamer: {dofs[np.argmin(r_dist),r_deps,2]}')

        abcs = np.repeat(abc[np.newaxis], len(dofs), axis=0)

        for j in tqdm.tqdm(range(ROUNDS)):
            with timer('Perturbing'):
                if j != 0:
                    repeats = int(j/(ROUNDS/10))
                    fill = max([MAX_ROTAMERS - len(dofs)*(repeats+1), 1])
                    tqdm.tqdm.write(f'fill: {fill}')

                    new_dofs = np.repeat(dof[np.newaxis], fill, axis=0)

                    stub_rotamers = np.array([random.choice(stub_chis) for i in range(fill)])
                    new_dofs[:,stub_r_deps,2] = stub_rotamers

                    islands_rotamers = [np.array([random.choice(island_chis) for i in range(fill)]) for island_chis in islands_chis]
                    for island_r_deps, island_rotamers in zip(islands_r_deps, islands_rotamers):
                        new_dofs[:,island_r_deps,2] = island_rotamers

                    dofs = np.concatenate([
                        dofs,
                        perturb_dofs(
                            np.repeat(dofs, repeats, axis=0),
                            bond_length_factor=None,
                            bond_angle_factor=None,
                            bond_torsion_factor=PERTURB_SHAKE * (1/j) * r_deps_sele
                        ),
                        perturb_dofs(
                            new_dofs,
                            bond_length_factor=None,
                            bond_angle_factor=None,
                            bond_torsion_factor=PERTURB_SHAKE * (1/j) * r_deps_sele
                        )
                    ], axis=0)
                    tqdm.tqdm.write(f'perturb strength: {PERTURB_SHAKE * (1/j)}')

                    abcs = np.concatenate([
                        abcs,
                        perturb_abcs(np.repeat(abcs, repeats, axis=0)),
                        perturb_abcs(np.repeat(abc[np.newaxis], fill, axis=0))
                    ], axis=0)
                else:
                    pass

                total_confs += len(dofs)

            with timer('Building'):
                xyzs = NeRF(dofs, abcs=abcs, deps=deps)


            with timer('Scoring'):
                hbond_scores = 100 * (
                    np.sum(hbond_inter(xyzs[:,mol_donors,:], pdb_acceptors_xyzs[pdb_acceptors_sele]), axis=(-1,-2)) +
                    np.sum(hbond_inter(pdb_donors_xyzs[pdb_donors_sele], xyzs[:,mol_acceptors,:]), axis=(-1,-2))
                )

                an_q = np.concatenate([
                    np.repeat(mol_an[np.newaxis,:,np.newaxis], len(xyzs), axis=0),
                    np.repeat(np.around(10.0 * mol_q[np.newaxis,:,np.newaxis]), len(xyzs), axis=0),
                ], axis=-1).astype(np.int8).view(np.int16)
                grid_xyzs = np.squeeze(np.concatenate([an_q, np.around(xyzs * (1/GRID_RESOLUTION))], axis=-1).astype(np.int16).view(np.int64))
                grid_scores = np.sum(grid[grid_xyzs], axis=-1)

                sele1 = np.where(grid_scores + hbond_scores <= np.percentile(grid_scores + hbond_scores, 10.0), True, False)

                hbond_scores = hbond_scores[sele1]
                grid_scores = grid_scores[sele1]

                xyzs = xyzs[sele1]
                dofs = dofs[sele1]
                abcs = abcs[sele1]


            with timer('Checking'):
                lj_energies = lennard_jones_intra(xyzs, mol_r0, mol_mask)
                tor_energies = np.sum(np.array([tor_func(tors) for tors, tor_func in zip(np.rollaxis(dofs[:,r_deps,2], 1), mol_tor)]), axis=0)

                if np.sum(np.where(lj_energies + tor_energies <= 0.0, True, False)) <= 500:
                    sele2 = np.where(lj_energies + tor_energies <= np.percentile(lj_energies + tor_energies, 50.0), True, False)
                else:
                    sele2 = np.where(lj_energies + tor_energies <= 0.0, True, False)

                hbond_scores = hbond_scores[sele2]
                grid_scores = grid_scores[sele2]

                lj_energies = lj_energies[sele2]
                tor_energies = tor_energies[sele2]

                xyzs = xyzs[sele2]
                dofs = dofs[sele2]
                abcs = abcs[sele2]

            tqdm.tqdm.write(f'rmsd to native: {np.around(rmsd(xyz[mol_heavy], xyzs[np.argmin(grid_scores),mol_heavy]), 2)}')
            tqdm.tqdm.write(f'min tor energy: {round(np.min(tor_energies), 2)}')
            tqdm.tqdm.write(f'min lj energy: {round(np.min(lj_energies), 2)}')
            tqdm.tqdm.write(f'min hbond energy: {round(np.min(hbond_scores), 2)}')
            tqdm.tqdm.write(f'min grid energy: {round(np.min(grid_scores), 2)}')
            tqdm.tqdm.write(f'total_confs: {total_confs}, total_confs/second:{round(total_confs/(time.time() - t0), 2)}')

        min_sele = np.argmin(grid_scores)
        report['final_lj_energy'] += [float(lj_energies[min_sele])]
        report['final_tor_energy'] += [float(tor_energies[min_sele])]
        report['final_grid_energy'] += [float(grid_scores[min_sele])]
        report['final_hbond_energy'] += [float(hbond_scores[min_sele])]
        report['final_rotamer'] += [dofs[min_sele,r_deps,2].tolist()]
        min_xyz = xyzs[min_sele]

        min_r_dist = rotamer_distances(init_rotamer, dofs[min_sele,r_deps,2])
        report['rotamer_error'] += [float(min_r_dist)]
        tqdm.tqdm.write(f'min rotamer distance: {min_r_dist}, min rotamer: {dofs[min_sele,r_deps,2]}')

        report['rmsd_error'] += [float(rmsd(xyz[mol_heavy], min_xyz[mol_heavy]))]
        tqdm.tqdm.write(f'rmsd to native: {np.around(rmsd(xyz[mol_heavy], min_xyz[mol_heavy]), 2)}')

        report['stub_rmsd_error'] += [float(rmsd(abc, min_xyz[:3]))]
        tqdm.tqdm.write(f'stub rmsd to native: {np.around(rmsd(abc, min_xyz[:3]), 2)}')

        for k, pos in enumerate(min_xyz):
            mol.GetConformer(0).SetAtomPosition(k, rdkit.Geometry.Point3D(*pos))

        tqdm.tqdm.write(f'{args.output}/{input_basename}.sdf, {iter}')
        with open(f'{args.output}/{input_basename}.sdf', 'a') as f:
            w = rdkit.Chem.SDWriter(f)
            w.write(mol)
            w.close()

        if iter % 10 == 9:
            with open(f'{args.output}/{input_basename}_report.json', 'w') as f:
                f.write(json.dumps(report))
