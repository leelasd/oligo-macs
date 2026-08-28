from rdkit import Chem
from rdkit.Chem import Descriptors
import rdkit.Chem.Draw as Draw
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.Draw import DrawingOptions

DrawingOptions.atomLabelFontSize = 55
DrawingOptions.dotsPerAngstrom = 100
DrawingOptions.bondLineWidth = 3.0

import h5py
import homog
#import getpy as gp
import numpy as np

from numba import njit

import ase
from ase.io import write, iread, read
from ase import Atoms

import params
import re
from collections import deque, Counter

#broken_residues = ['SUGA', 'SUGA_pp', 'mSUGA', 'mSUGA_pp']
broken_residues = []

all_residues = [resi for resi in params.residue_params.keys() if resi not in broken_residues]

proline_like_residues = [
    resi for resi, paramaters in params.residue_params.items() if paramaters['proline_like']
]

preproline_like_residues = [
    resi for resi in params.residue_params.keys() if (resi.endswith('_pp'))
]

for resi in params.residue_params.keys():
    if params.residue_params[resi]['chiral'] and resi not in broken_residues:
        all_residues.append(f'm{resi}')

        if resi in proline_like_residues:
            proline_like_residues.append(f'm{resi}')

        if resi in preproline_like_residues:
            preproline_like_residues.append(f'm{resi}')

@njit(cache=True)
def numba_product(a, b):
    """
    given two numpy arrays a and b that whose shape is Nx1 and Mx1, respectively
    returns:
        a numpy array that is (N*M)x2 and is the cartesian product of a and b

    This is a far faster implementation of cartesian product
    than itertools.product or np.meshgrid
    """
    product_array = np.empty((len(a)*len(b),2), dtype=np.int32)

    for i in range(len(a)):
        for j in range(len(b)):
            product_array[i*len(b)+j, 0] = a[i]
            product_array[i*len(b)+j, 1] = b[j]

    return product_array

@njit(cache=True)
def numba_product_uint32(a, b):
    """
    given two numpy arrays a and b that whose shape is Nx1 and Mx1, respectively
    returns:
        a numpy array that is (N*M)x2 and is the cartesian product of a and b

    This is a far faster implementation of cartesian product
    than itertools.product or np.meshgrid
    """
    product_array = np.empty((len(a)*len(b),2), dtype=np.uint32)

    for i in range(len(a)):
        for j in range(len(b)):
            product_array[i*len(b)+j, 0] = a[i]
            product_array[i*len(b)+j, 1] = b[j]

    return product_array

@njit(cache=True)
def numba_product_dimer(a, b):
    """
    given two numpy arrays a and b that whose shape is Nx2 and Mx2, respectively
    returns:
        a numpy array that is (N*M)x4 and is the cartesian product of a and b

    This is a far faster implementation of cartesian product
    than itertools.product or np.meshgrid
    """
    product_array = np.empty((len(a)*len(b),4), dtype=np.int32)

    for i in range(len(a)):
        for j in range(len(b)):
            product_array[i*len(b)+j, :2] = a[i, :]
            product_array[i*len(b)+j, 2:] = b[j, :]

    return product_array

@njit(cache=True)
def numba_product_motif(a, b):
    """
    given two numpy arrays a and b that whose shape is Nx1 and Mx2, respectively
    returns:
        a numpy array that is (N*M)x3 and is the cartesian product of a and b

    This is a far faster implementation of cartesian product
    than itertools.product or np.meshgrid
    """
    product_array = np.empty((len(a)*len(b),3), dtype=np.int32)

    for i in range(len(a)):
        for j in range(len(b)):
            product_array[i*len(b)+j, :1] = a[i]
            product_array[i*len(b)+j, 1:] = b[j, :]

    return product_array

def load_xyzs_from_HDF5(
    HDF5,
    kT_threshold=6.0,
):
    '''
    Given full path to a HDF5 on disk
    Returns the Mconformers x Natoms x 3 numpy matrix of XYZs

    Corrected for formatting per GChat whit Adam on 4/12/2020

    4/20/20
    also need to return the index in the unmasked HDF5, if a KT is given
    '''

    if kT_threshold is None:
        with h5py.File(f'{HDF5}', 'r') as f:
            xyzs = f['xyzs'][:]
        return xyzs

    else:
        with h5py.File(f'{HDF5}', 'r') as f:
            conformer_idx_mask = f['values'] - np.min(f['values']) <= kT_threshold
            xyzs = f['xyzs'][:][conformer_idx_mask]
        return xyzs, np.arange(conformer_idx_mask.shape[0])[conformer_idx_mask]


def load_xyzs_UPPER_LOWER_from_HDF5(
    monomer_base_name,
    HDF5,
    kT_threshold=6.0,
):
    '''
    Given full path to a HDF5 on disk
    Returns the Mconformers x 6atoms x 3 numpy matrix of XYZs
    for the LOWERS and UPPERS of the residue

    This should be less memory intensive than the above method

    :,:3,: will be the LOWER
    :,3:,: will be the UPPER

    Will also return a (Mconforers, ) np array of the indexes from the HDF5
    file. This is needed to build the KV such that it points into the HDF5
    '''

    LOWERS = params.residue_params[monomer_base_name]['lower_connect_indices']
    UPPERS = params.residue_params[monomer_base_name]['upper_connect_indices']

    atom_mask = np.concatenate(
        (LOWERS, UPPERS)
    )

    if kT_threshold is None:
        with h5py.File(f'{HDF5}', 'r') as f:
            xyzs = f['xyzs'][:].copy()
        return xyzs[:,atom_mask,:], np.arange(xyzs.shape[0])#  every index....

    else:
        with h5py.File(f'{HDF5}', 'r') as f:
            conformer_idx_mask = f['values'] - np.min(f['values']) <= kT_threshold
            xyzs = f['xyzs'][:][conformer_idx_mask].copy()
        return xyzs[:,atom_mask,:], np.arange(conformer_idx_mask.shape[0])[conformer_idx_mask]

def load_xyzs_UPPER_LOWER_from_HDF5_including_term_NH(
    monomer_base_name,
    monomer_1_or_monomer_2,
    HDF5,
    kT_threshold=6.0,
    filter_out_cis=False,
):
    '''
    Given full path to a HDF5 on disk
    Returns the Mconformers x 6atoms x 3 numpy matrix of XYZs
    for the LOWERS and UPPERS of the residue

    OR MConf x 7atoms x 3 numpy matrix


    :,:3,: will be the LOWER
    :,3:6,: will be the UPPER
    :,-1,: will be the NH. This NH will EITHER be the LOWER NH or the UPPER NH,
    pending on the monomer we are loading for the hashing

    Will also return a (Mconforers, ) np array of the indexes from the HDF5
    file. This is needed to build the KV such that it points into the HDF5
    '''

    def get_H_index_from_N_neighbors(INDEX):
        HN_ATOMS = []
        atom = m.GetAtomWithIdx(INDEX)
        neighbors = [(x.GetAtomicNum(), x.GetIdx()) for x in atom.GetNeighbors()]
        for neighbor in neighbors:
            if neighbor[0] == 1: HN_ATOMS.append(neighbor[-1])
        return HN_ATOMS


    LOWERS = params.residue_params[monomer_base_name]['lower_connect_indices']
    UPPERS = params.residue_params[monomer_base_name]['upper_connect_indices']
    LOWERS_CA = params.residue_params[monomer_base_name]['residue_indices'][1]
    SMILES = params.residue_params[monomer_base_name]['smiles']
    m = Chem.AddHs(Chem.MolFromSmiles(SMILES))
    HN_ATOM_INDEX = []

    # first figure out if we need the NH, this is detemrined by if the residue
    # is m1 or m2, and its proline-like or perpoline membership
    if monomer_1_or_monomer_2 == 1:
        if not params.residue_params[monomer_base_name]['proline_like']:
            # NEED THE NH OF THIS RESIDUE LOWER
             HN_ATOM_INDEX = get_H_index_from_N_neighbors(int(LOWERS[2]))
    elif monomer_1_or_monomer_2 == 2:
        if monomer_base_name not in preproline_like_residues:
            # NEED THE NH of THIS RESIDUE UPPER
             HN_ATOM_INDEX = get_H_index_from_N_neighbors(int(UPPERS[2]))

    atom_mask = np.concatenate(
        (LOWERS, UPPERS, HN_ATOM_INDEX),
    ).astype(np.int64)

    amide_mask = np.array(
        [0, 1, 3, 4]
    )


    with h5py.File(f'{HDF5}', 'r') as f:
        xyzs = f['xyzs'][:].copy()

        # filter confomers by energy
        if kT_threshold is not None:
            energy_mask = f['values'] - np.min(f['values']) <= kT_threshold
        else:
            energy_mask = np.ones(xyzs.shape[0], dtype=bool)

        # filter confomers by Nterm torsion
        if filter_out_cis:
            amide_xyzs = xyzs[:, amide_mask, :]
            dihedrals = np.degrees(
                homog.dihedral(
                    amide_xyzs[:, 0, :],
                    amide_xyzs[:, 1, :],
                    amide_xyzs[:, 2, :],
                    amide_xyzs[:, 3, :],
                ),
            )
            assert dihedrals.shape[0] == xyzs.shape[0]

            cis_mask = np.logical_and(
                dihedrals < 90,
                dihedrals > -90,
            )
            trans_mask = np.logical_not(cis_mask)

        else:
            trans_mask = np.ones(xyzs.shape[0], dtype=bool)


        # union trans_mask and confoer
        conformer_idx_mask = np.logical_and(
            energy_mask,
            trans_mask,
        )

        #print(f'num_confomers: {conformer_idx_mask.shape}')
        #print(f'num passing  : {np.sum(conformer_idx_mask)}')
        #print(dihedrals[conformer_idx_mask])
    assert conformer_idx_mask.shape[0] == trans_mask.shape[0] == energy_mask.shape[0] == xyzs.shape[0]


    return xyzs[:,atom_mask,:][conformer_idx_mask], np.arange(conformer_idx_mask.shape[0])[conformer_idx_mask]
    ################################################
    #if kT_threshold is None:
    #    with h5py.File(f'{HDF5}', 'r') as f:
    #        xyzs = f['xyzs'][:].copy()
    #    return xyzs[:,atom_mask,:], np.arange(xyzs.shape[0])#  every index....
    #else:
    #    with h5py.File(f'{HDF5}', 'r') as f:
    #        conformer_idx_mask = f['values'] - np.min(f['values']) <= kT_threshold
    #        xyzs = f['xyzs'][:][conformer_idx_mask].copy()
    #    return xyzs[:,atom_mask,:], np.arange(conformer_idx_mask.shape[0])[conformer_idx_mask]


def calculate_takeoff_landing_angle(
    monomer_base_name=None,
    mirror=False,
    HDF5=None,
    degrees=False,
    alt=False,
):
    '''
    returns the angel beween vectors for ht take off and landing angles of the monomer

    and the leading omega torsion angle
    '''

    # i need the COpatch->Cpatch of N term indecies
    # and the CO->Npatch of Cterm indecies
    LOWER_IDXS = params.residue_params[monomer_base_name]['lower_indices'][:2]

    UPPER_IDXS = params.residue_params[monomer_base_name]['upper_indices'][0]
    residue_idx = np.array(params.residue_params[monomer_base_name]['residue_indices'])
    bb_idx = np.array(params.residue_params[monomer_base_name]['backbone_indices'])
    residue_bb_mask = np.isin(residue_idx, bb_idx)
    residue_bb_idx = residue_idx[residue_bb_mask]
    UPPER_VEC_IDX = [residue_bb_idx[-1], UPPER_IDXS]

    if alt:
        UPPER_VEC_IDX = params.residue_params[monomer_base_name]['upper_indices'][:2]

    # load XYZS
    with h5py.File(f'{HDF5}', 'r') as f:
        xyzs = f['xyzs'][:].copy()
    if mirror: xyzs = np.negative(xyzs)

    # slice the vectors we need
    LOWER_xyzs = xyzs[:,LOWER_IDXS, :]
    UPPER_xyzs = xyzs[:,UPPER_VEC_IDX, :]

    # now get the dsiplacemtn vecotrs
    LOWER_displacemt = LOWER_xyzs[:,0,:] - LOWER_xyzs[:,-1,:]
    UPPER_displacemt = UPPER_xyzs[:,0,:] - UPPER_xyzs[:,-1,:]

    # now norm them
    LOWER_norm = np.linalg.norm(LOWER_displacemt, axis=-1, keepdims=True)
    UPPER_norm = np.linalg.norm(UPPER_displacemt, axis=-1, keepdims=True)

    # now unit vecotrs
    LOWER_displacemt = LOWER_displacemt / LOWER_norm
    UPPER_displacemt = UPPER_displacemt / UPPER_norm

    # now dot product
    dots = np.sum(LOWER_displacemt*UPPER_displacemt, axis=-1)
    # now get the angels:
    #### np.arccos
    angles = np.arccos(dots)

    # now do omegas
    amide_mask = np.array(
        [0, 1, 3, 4]
    )
    amide_xyzs = xyzs[:, amide_mask, :]
    omegas = homog.dihedral(
            amide_xyzs[:, 0, :],
            amide_xyzs[:, 1, :],
            amide_xyzs[:, 2, :],
            amide_xyzs[:, 3, :],
    )

    if degrees:
        angles = np.degrees(angles)
        omegas = np.degrees(omegas)

    return angles, omegas

def calculate_omega_phi_psi(
    monomer_base_name=None,
    mirror=False,
    HDF5=None,
    degrees=False,
    alt=False,
):
    '''
    returns the angel beween vectors for ht take off and landing angles of the monomer

    and the leading omega torsion angle
    '''

    bb_idx = params.residue_params[monomer_base_name]['backbone_indices']

    omega_idx = bb_idx[:4]
    phi_idx   = bb_idx[1:5]
    psi_idx   = bb_idx[2:6]

    if alt:
        UPPER_VEC_IDX = params.residue_params[monomer_base_name]['upper_indices'][:2]

    # load XYZS
    with h5py.File(f'{HDF5}', 'r') as f:
        xyzs = f['xyzs'][:].copy()
    if mirror: xyzs = np.negative(xyzs)


    omegas = homog.dihedral(
        xyzs[:,omega_idx,:][:,0,:],
        xyzs[:,omega_idx,:][:,1,:],
        xyzs[:,omega_idx,:][:,2,:],
        xyzs[:,omega_idx,:][:,3,:],
    )

    phis = homog.dihedral(
        xyzs[:,phi_idx,:][:,0,:],
        xyzs[:,phi_idx,:][:,1,:],
        xyzs[:,phi_idx,:][:,2,:],
        xyzs[:,phi_idx,:][:,3,:],
    )

    psis = homog.dihedral(
        xyzs[:,psi_idx,:][:,0,:],
        xyzs[:,psi_idx,:][:,1,:],
        xyzs[:,psi_idx,:][:,2,:],
        xyzs[:,psi_idx,:][:,3,:],
    )

    if degrees:
        omegas = np.degrees(omegas)
        phis = np.degrees(phis)
        psis = np.degrees(psis)


    return omegas, phis, psis

def load_and_mirror_xyzs_UPPER_LOWER_from_HDF5(
    monomer_base_name,
    mirror,
    HDF5,
    kT_threshold=None,
    filter_out_cis=False,
):
    '''
    Given full path to a HDF5 on disk
    Returns the Mconformers x 6atoms x 3 numpy matrix of XYZs
    for the LOWERS and UPPERS of the residue

    This should be less memory intensive than the above method

    :,:3,: will be the LOWER
    :,3:,: will be the UPPER

    Will also return a (Mconforers, ) np array of the indexes from the HDF5
    file. This is needed to build the KV such that it points into the HDF5

    This will also mirror the XYZs pending on the suplied boolean
    '''


    LOWERS = params.residue_params[monomer_base_name]['lower_connect_indices']
    UPPERS = params.residue_params[monomer_base_name]['upper_connect_indices']
    LOWERS_CA = [params.residue_params[monomer_base_name]['residue_indices'][0]]

    amide_mask = np.concatenate(
        (LOWERS, LOWERS_CA)
    )

    atom_mask = np.concatenate(
        (LOWERS, UPPERS)
    )


    with h5py.File(f'{HDF5}', 'r') as f:
        xyzs = f['xyzs'][:].copy()

        if mirror:
            xyzs = np.negative(xyzs)

        if kT_threshold is not None:
            energy_mask = f['values'] - np.min(f['values']) <= kT_threshold
        else:
            energy_mask = np.ones(xyzs.shape[0], dtype=bool)

        if filter_out_cis:
            #### measure cis trans here,

            dihedrals = homog.dihedrals(
                xyzs[:, amide_mask[0], :],
                xyzs[:, amide_mask[1], :],
                xyzs[:, amide_mask[2], :],
                xyzs[:, amide_mask[3], :],
            )

            assert dihedrals.shape[0] == xyzs.shape[0]

        else:
            trans_mask = np.ones(xyzs.shape[0], dtype=bool)


        # union trans_mask and confoer
        conformer_idx_mask = np.logical_and(
            energy_mask,
            trans_mask,
        )

    return xyzs[:,atom_mask,:], np.arange(conformer_idx_mask.shape[0])[conformer_idx_mask]

def get_kT_masked_idx(
    monomer_base_name,
    HDF5,
    kT_threshold=6.0,
):
    '''
    Given full path to a HDF5 on disk
    Returns (Mconforers, ) np array of the indexes from the HDF5
    file.
    '''

    LOWERS = params.residue_params[monomer_base_name]['lower_connect_indices']
    UPPERS = params.residue_params[monomer_base_name]['upper_connect_indices']


    with h5py.File(f'{HDF5}', 'r') as f:
        conformer_idx_mask = f['values'] - np.min(f['values']) <= kT_threshold

    return np.arange(conformer_idx_mask.shape[0])[conformer_idx_mask]


def load_xyzs_from_HDF5_with_indecies(
    HDF5,
    idx,
):
    '''
    Given full path to a HDF5 on disk
    Returns the Natoms x 3 numpy matrix of XYZ for the index
    '''
    with h5py.File(f'{HDF5}', 'r') as f:
        xyzs = f['xyzs'][idx,:,:].copy()
    return xyzs

def load_xyzs_UPPER_LOWER_from_HDF5_with_indecies(
    HDF5,
    idx,
    monomer_base_name,
):
    '''
    Given full path to a HDF5 on disk, and confomre to load
    Returns the 6 x 3 numpy matrix of XYZ for the index
    '''

    LOWERS = params.residue_params[monomer_base_name]['lower_connect_indices']
    UPPERS = params.residue_params[monomer_base_name]['upper_connect_indices']

    atom_mask = np.concatenate(
        (LOWERS, UPPERS)
    )

    with h5py.File(f'{HDF5}', 'r') as f:
        xyzs = f['xyzs'][idx,atom_mask,:].copy()

    return xyzs[np.newaxis,:,:]


def test_build_molecule(
    xyz,
    atomic_numbers,
    name='test',
    append=False,
):
    '''
    Given a Natoms x 3 numpy array of XYZ
    and a Natoms numpy array of atomic Numbers

    builds the moeulce to inspect
    '''
    molecule = Atoms(
        positions=xyz,
        numbers=atomic_numbers,
    )
    write(f'{name}.pdb', molecule, append=append)

def get_base_name(residue_name):
    if residue_name[0] == 'm':
        return residue_name[1:], True
    else:
        return residue_name, False

def check_monomer_compatability_with_peptide(
    peptide,# an array of strings
    monomer,# a string
):
    '''
    makes sure the preproline/proline-like properties match between
    the first/last residues of the peptide and the monomer
    '''
    if (peptide[0] in proline_like_residues) and (monomer not in preproline_like_residues): return False
    if (peptide[-1] in preproline_like_residues) and (monomer not in proline_like_residues): return False
    if (monomer in preproline_like_residues) and (peptide[0] not in proline_like_residues): return False
    if (monomer in proline_like_residues) and (peptide[-1] not in preproline_like_residues): return False
    return True

def check_monomers_compatability_with_eachother(
    dimer,# an array of strings
    long_range_hbonds=False,
):
    '''
    makes sure the preproline/proline-like properties match between the monomers
    further check is asking for long-rang hbonds
    '''
    if long_range_hbonds and (dimer[0] in proline_like_residues) and (dimer[-1] in preproline_like_residues): return False
    if (dimer[-1] in proline_like_residues) and (dimer[0] not in preproline_like_residues): return False
    if (dimer[0] in preproline_like_residues) and (dimer[-1] not in proline_like_residues): return False
    return True


def multireplace(string, replacements, ignore_case=False):
    '''
    Given a string and a replacement map, it returns the replaced string.
    :param str string: string to execute replacements on
    :param dict replacements: replacement dictionary {value to find: value to replace}
    :param bool ignore_case: whether the match should be case insensitive
    :rtype: str

    from Adams old utils
    '''
    if ignore_case:
        def normalize_old(s):
            return s.lower()

        re_mode = re.IGNORECASE

    else:
        def normalize_old(s):
            return s

        re_mode = 0

    replacements = {normalize_old(key): val for key, val in replacements.items()}

    rep_sorted = sorted(replacements, key=len, reverse=True)
    rep_escaped = map(re.escape, rep_sorted)

    pattern = re.compile("|".join(rep_escaped), re_mode)

    return pattern.sub(lambda match: replacements[normalize_old(match.group(0))], string)

def join_np_array(
    np_array,
    char='',
):
    '''
    Given a numpy array [ a b c d] and a character to join them (-)
    returns a-b-c-d
    '''
    return char.join([i for i in np_array])

def name_molecule(
    macrocycle_bin_array,
    macrocycle_full_residue_name_array,
    char='-',
):
    '''
    formates the string for the name
    '''
    return f'{join_np_array(macrocycle_bin_array)}-{join_np_array(macrocycle_full_residue_name_array, char)}'


def get_SMILES_from_base_residue_array(
    macrocycle_base_residue_name_array,
    macrocycle_mirror_array,
):
    '''
    constructs the SMILES string
    '''

    SMILES = 'N9'
    mirror_map = {'@@':'@', '@':'@@'}

    for i, monomer in enumerate(macrocycle_base_residue_name_array):

        if i == 0:
            if macrocycle_mirror_array[i]:
                SMILES += multireplace(params.residue_params[monomer]['residue_smiles'][1:], mirror_map)
            else:
                SMILES += params.residue_params[monomer]['residue_smiles'][1:]
        elif i == len(macrocycle_base_residue_name_array) - 1:
            if macrocycle_mirror_array[i]:
                multireplace(params.residue_params[monomer]['residue_smiles'][:-5], mirror_map)
                SMILES += multireplace(params.residue_params[monomer]['residue_smiles'][:-5], mirror_map) + 'C9' + multireplace(params.residue_params[monomer]['residue_smiles'][-4:], mirror_map)
            else:
                SMILES += params.residue_params[monomer]['residue_smiles'][:-5] + 'C9' + params.residue_params[monomer]['residue_smiles'][-4:]
        else:
            if macrocycle_mirror_array[i]:
                SMILES += multireplace(params.residue_params[monomer]['residue_smiles'], mirror_map)
            else:
                SMILES += params.residue_params[monomer]['residue_smiles']

    return SMILES


def get_SMARTS_for_macrocycle(
    macrocycle_base_residue_name_array,
    macrocycle_mirror_array,
    add_Hs=True,
):
    '''
    Given the base residue name array and mirror array,

    returns the SMARTS string of the molecule
    '''


    SMILES = get_SMILES_from_base_residue_array(
        macrocycle_base_residue_name_array,
        macrocycle_mirror_array,
    )

    if add_Hs:
        molecule = Chem.AddHs(Chem.MolFromSmiles(SMILES))
    else:
        molecule = Chem.MolFromSmiles(SMILES)

    return Chem.MolToSmarts(molecule, isomericSmiles=False)


def get_bonds_for_macrocycle(
    macrocycle_base_residue_name_array,
    macrocycle_mirror_array,
):
    '''
    returns list of tuples for bonds
    '''
    SMILES = get_SMILES_from_base_residue_array(
        macrocycle_base_residue_name_array,
        macrocycle_mirror_array,
    )

    molecule = Chem.AddHs(Chem.MolFromSmiles(SMILES))
    bonds = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in molecule.GetBonds()]

    return bonds

def draw_macrocycle(
    macrocycle_base_residue_name_array,
    macrocycle_mirror_array,
    macrocycle_bin_array,
    macrocycle_full_residue_name_array,
    name,
):
    '''
    Given an array of base residue names (already alphabetized)
    and a corresponding array of mirroring

    draws a PNGs of the molecule
    '''


    SMILES = get_SMILES_from_base_residue_array(
        macrocycle_base_residue_name_array,
        macrocycle_mirror_array,
    )

    #print(SMILES)

    monomer = Chem.MolFromSmiles(SMILES)
    monomer.GetAtomWithIdx(0).GetExplicitValence()
    rdDepictor.Compute2DCoords(monomer)
    draw_this = rdMolDraw2D.PrepareMolForDrawing(monomer, kekulize=True)
    rdDepictor.Compute2DCoords(monomer)
    draw_this = rdMolDraw2D.PrepareMolForDrawing(monomer, kekulize=True)
    drawer = rdMolDraw2D.MolDraw2DCairo(400, 400)

    drawer.drawOptions().addStereoAnnotation=True

    drawer.DrawMolecule(
        draw_this,
    )
    drawer.FinishDrawing()
    drawer.WriteDrawingText(f'{name}.png')


def lipinskis_from_full_name(
    macrocycle_full_name,
):
    '''
    Given full name of chemical (from dataset)
    builds an RDKit Mol form the smiles string

    calculates lipinski's rules of the moeluce

    return True if the chemical obeys rule-of-5

    I am also including rotatable bonds <= 10.
    It appears that all fo the chi's in the macrocycle are not counted towards
    this. So rotatoable bonds shoudl just capture side chains. I suspect everything
    will pass this. I think Leu Leu Leu Leu

    '''
    macrocycle_base_residue_name_array, macrocycle_mirror_array, macrocycle_full_residue_name_array = get_base_residue_name_array_from_full_path(macrocycle_full_name)

    SMILES = get_SMILES_from_base_residue_array(
        macrocycle_base_residue_name_array,
        macrocycle_mirror_array,
    )

    chemical = Chem.MolFromSmiles(SMILES)

    mol_weight = Descriptors.ExactMolWt(chemical)
    logp = Descriptors.MolLogP(chemical)
    h_bond_donor = Chem.Lipinski.NumHDonors(chemical)
    h_bond_acceptors = Chem.Lipinski.NumHAcceptors(chemical)
    rotatable_bonds = Chem.Lipinski.NumRotatableBonds(chemical)

    if mol_weight <= 500 and logp <=5 and h_bond_donor <=5 and h_bond_acceptors <= 10 and rotatable_bonds <= 10:
        return True

    return False



def fragments_to_macrocycles(
    base_residue_name_array,
    xyzs_array,
):
    '''
    Given a numpy array of base residue names (Strings in params.py)
    and a python array of numpy xyzs

    returns the concantenated xyz array corresponding to the macrocycles
    '''
    #print(f'\n\n\n{base_residue_name_array}')
    # first need to construct the masks for each residue
    mask_array = []# -> [ (heavy, light), ... ()]
    stride_array = []
    heavy_atom_number_array = []
    number_of_atoms = 0
    for residue in base_residue_name_array:

        residue_indicies = np.array(params.residue_params[residue]['residue_indices'])
        atoms = np.array(params.residue_params[residue]['atoms'])

        all_hydrogens_mask = np.isin(atoms, np.array([1]))
        all_hydrogens_idx = np.where(all_hydrogens_mask)[0]#    these are indecies that map into the xyzs
        all_heavy_atoms_idx = np.where(np.invert(all_hydrogens_mask))[0]#   these are indicies that map into the xyzs
        residue_heavy_mask = np.isin(residue_indicies, all_heavy_atoms_idx)
        residue_hydrogen_mask = np.isin(residue_indicies, all_hydrogens_idx)
        residue_heavy_atoms_idx = residue_indicies[residue_heavy_mask]
        residue_hydrogens_atoms_idx = residue_indicies[residue_hydrogen_mask]
        residue_heavy_atom_numbers = atoms[residue_heavy_atoms_idx]

        #print(f'all hydrogens\n{all_hydrogens_idx}')
        #print(f'all heavy\n{all_heavy_atoms_idx}')
        #print('\n')
        #print(f'residue indecies\n{residue_indicies}')
        #print(f'heavy_atoms\n{residue_heavy_atoms_idx}')
        #print(f'hydrogens\n{residue_hydrogens_atoms_idx}')
        #print(residue_heavy_atom_numbers)
        #print('\n')
        #print('\n')
        #print('\n')

        mask_array.append(
            (residue_heavy_atoms_idx, residue_hydrogens_atoms_idx)
        )
        stride_array.append(
            (residue_heavy_atoms_idx.shape[0], residue_hydrogens_atoms_idx.shape[0])
        )
        heavy_atom_number_array.append(
            residue_heavy_atom_numbers
        )

        number_of_atoms += residue_heavy_atoms_idx.shape[0] + residue_hydrogens_atoms_idx.shape[0]

    # now I need to preallocate the numpy array for XYZs
    # xyzs_array[0].shape[0] = number of conformers of macrocycle
    macrocycle_xyzs = np.zeros(
        (xyzs_array[0].shape[0], number_of_atoms, 3),# shape
    )
    macrocycle_atom_numbers = np.ones(
        (number_of_atoms,),
        dtype=np.int64,
    )

    #print(macrocycle_xyzs.shape)
    #print(macrocycle_atom_numbers.shape)

    # now i need to set the xyzs here
    current = 0
    for residue_xyzs, mask, stride, atomic_numbers in zip(xyzs_array, mask_array, stride_array, heavy_atom_number_array):
        #print(mask[0])
        #print(stride[0])
        #print(residue_xyzs[:,mask[0],:])
        #print(f'{current}:{current+stride[0]}')

        # put heavy
        macrocycle_xyzs[:,current:current+stride[0],:] = residue_xyzs[:,mask[0],:]
        macrocycle_atom_numbers[current:current+stride[0]] = atomic_numbers
        current += stride[0]


    for residue_xyzs, mask, stride in zip(xyzs_array, mask_array, stride_array):
        #print(mask[-1])
        #print(stride[-1])
        #print(residue_xyzs[:,mask[-1],:])
        #print(f'{current}:{current+stride[-1]}')

        ## put light
        macrocycle_xyzs[:,current:current+stride[-1],:] = residue_xyzs[:,mask[-1],:]
        current += stride[-1]


    #print(macrocycle_xyzs[0, :, :])
    #print(macrocycle_atom_numbers)
    return macrocycle_xyzs, macrocycle_atom_numbers

def fragments_to_macrocycle_backbone_indecies(
    base_residue_name_array,
):
    '''
    Given a numpy array of base residue names (Strings in params.py)

    returns the indecies of where the backbone atoms are
    '''
    #print(f'\n\n\n{base_residue_name_array}')
    # first need to construct the masks for each residue
    mask_array = []
    stride_array = [0]
    residue_array = []
    number_of_atoms = 0
    number_of_backbone_atoms = 0
    for residue in base_residue_name_array:

        residue_indicies = np.array(params.residue_params[residue]['residue_indices'])
        atoms = np.array(params.residue_params[residue]['atoms'])
        backbone_indices = np.array(params.residue_params[residue]['backbone_indices'])
        all_hydrogens_mask = np.isin(atoms, np.array([1]))
        all_hydrogens_idx = np.where(all_hydrogens_mask)[0]#    these are indecies that map into the xyzs
        all_heavy_atoms_idx = np.where(np.invert(all_hydrogens_mask))[0]#   these are indicies that map into the xyzs
        residue_heavy_mask = np.isin(residue_indicies, all_heavy_atoms_idx)
        residue_hydrogen_mask = np.isin(residue_indicies, all_hydrogens_idx)
        residue_heavy_atoms_idx = residue_indicies[residue_heavy_mask]
        residue_backbone_mask = np.isin(backbone_indices, residue_indicies)
        residue_backbone_indices = backbone_indices[residue_backbone_mask]

        #print(f'{residue}  : {residue_indicies}')
        #print(f'backbone   : {backbone_indices}')
        #print(f'fragment   : {residue_backbone_indices}')

        mask_array.append(residue_backbone_indices)
        stride_array.append(residue_heavy_atoms_idx.shape[0])
        residue_array.append(residue_heavy_atoms_idx)

        number_of_atoms += residue_heavy_atoms_idx.shape[0]
        number_of_backbone_atoms += residue_backbone_indices.shape[0]

    #macrocycle_heavy_atoms_idx = np.arange(number_of_atoms)

    macrocycle_backbone_indecies = np.zeros(
        (number_of_backbone_atoms,),
        dtype=int,
    )

    current = 0
    current_backbone = 0
    for idx, stride, residue in zip(mask_array, stride_array, residue_array):
        #print(number_of_atoms)
        #print(stride, idx, residue)

        # now i need to get the index in residue, for the items in mask
        mask = np.isin(residue, idx)
        residue_idx = np.arange(residue.shape[0]) + stride + current
        macrocylce_residue_backbone_idx = residue_idx[mask]
        macrocycle_backbone_indecies[current_backbone:current_backbone+macrocylce_residue_backbone_idx.shape[0]] = macrocylce_residue_backbone_idx

        #print(mask)
        #print(residue_idx)
        #print(residue_idx[mask])
        #print('\n')

        # then permute them by the stride
        current += stride
        current_backbone += macrocylce_residue_backbone_idx.shape[0]

    #print(macrocycle_backbone_indecies)

    return macrocycle_backbone_indecies


def get_backbone_atomic_numbers_from_residue_array(
    base_residue_name_array,
):
    '''
    Given the array of residues names in params

    returns the python list of atomic numbers for the backbone atoms only
    '''

    backbone_atoms = []

    for i, residue in enumerate(base_residue_name_array):
        residue_idx = np.array(params.residue_params[residue]['residue_indices'])
        backbone_idx = np.array(params.residue_params[residue]['backbone_indices'])


        residue_backbone_mask = np.isin(
            backbone_idx,
            residue_idx,
        )

        atomic_numbers = np.array(params.residue_params[residue]['atoms'])

        backbone_atoms.append(
            atomic_numbers[backbone_idx[residue_backbone_mask]]
        )

    return list(np.concatenate(backbone_atoms))


def get_backbone_hbond_index_from_residue_array(
    base_residue_name_array,
    mirror_array,
    verbose=False,
):
    '''
    returns
        the location of all N atoms that can be Hbond donors
        the location of all H_N atoms that can be Hbond donors
        the location of all the CO_Os that can be Hbond acceptors
        the location of all CO_Cs that can be Hbond acceptors


    This will be the first atom of backbone_idx, unless that residue is proline_like
    '''
    N_atoms = []
    HN_atoms = []
    CO_O_atoms = []
    CO_C_atoms = []

    mask_array = []
    residue_array = []
    stride_array = [0]
    proline_like = []
    residue_array = []
    number_of_atoms = 0
    number_of_backbone_atoms = 0

    for i, residue in enumerate(base_residue_name_array):
        proline_like.append(params.residue_params[residue]['proline_like'])
        residue_idx = np.array(params.residue_params[residue]['residue_indices'])
        backbone_idx = np.array(params.residue_params[residue]['backbone_indices'])
        atoms = np.array(params.residue_params[residue]['atoms'])

        residue_backbone_mask = np.isin(
            backbone_idx,
            residue_idx,
        )

        residue_backbone_idx = backbone_idx[residue_backbone_mask]
        if verbose:
            print(f'{residue}  : {residue_idx}')
            print(f'proline    : {proline_like[-1]}')
            print(f'backbone   : {backbone_idx}')
            print(f'fragment   : {residue_backbone_idx}')
            print(f'atoms      : {atoms[residue_backbone_idx]}')


        all_hydrogens_mask = np.isin(atoms, np.array([1]))
        all_hydrogens_idx = np.where(all_hydrogens_mask)[0]#    these are indecies that map into the xyzs
        all_heavy_atoms_idx = np.where(np.invert(all_hydrogens_mask))[0]#   these are indicies that map into the xyzs
        residue_heavy_mask = np.isin(residue_idx, all_heavy_atoms_idx)
        residue_hydrogen_mask = np.isin(residue_idx, all_hydrogens_idx)
        residue_heavy_atoms_idx = residue_idx[residue_heavy_mask]

        #mask_array.append(residue_backbone_indices)
        stride_array.append(residue_heavy_atoms_idx.shape[0])
        residue_array.append(residue_heavy_atoms_idx.shape[0])

        #number_of_atoms += residue_heavy_atoms_idx.shape[0]
        number_of_backbone_atoms += residue_backbone_idx.shape[0]

    current = 0
    for stride, proline, residue in zip(stride_array, proline_like, residue_array):

        if verbose: print(f'current: {current}, stride: {stride}')

        # CO oxygens:
        CO_O_atoms.append(current + stride + residue - 1)

        # CO carbons:
        CO_C_atoms.append(current + stride + residue - 2)

        #N atoms
        if not proline:
            N_atoms.append(current + stride)

        current += stride


    # now try to get NHs
    SMILES = get_SMILES_from_base_residue_array(
        base_residue_name_array,
        mirror_array,
    )
    m = Chem.AddHs(Chem.MolFromSmiles(SMILES))

    for N_atom in N_atoms:
        atom = m.GetAtomWithIdx(N_atom)
        neighbors = [(x.GetAtomicNum(), x.GetIdx()) for x in atom.GetNeighbors()]
        for neighbor in neighbors:
            if neighbor[0] == 1: HN_atoms.append(neighbor[-1])

    if verbose:
        print(f'N    : {N_atoms}')
        print(f'HN   : {HN_atoms}')
        print(f'CO_C : {CO_C_atoms}')
        print(f'CO_O : {CO_O_atoms}')

    return N_atoms, HN_atoms, CO_C_atoms, CO_O_atoms


def get_backbone_hbond_index_from_residue_array_1(
    base_residue_name_array,
    mirror_array,
    verbose=False,
):
    '''
    returns
        the location of all N atoms that can be Hbond donors
        the location of all H_N atoms that can be Hbond donors
        the location of all the CO_Os that can be Hbond acceptors
        the location of all CO_Cs that can be Hbond acceptors


    This will be the first atom of backbone_idx, unless that residue is proline_like
    This returns lsit of list, to tyr to handle residue indecies
    '''
    N_atoms = []
    HN_atoms = []
    CO_O_atoms = []
    CO_C_atoms = []

    mask_array = []
    residue_array = []
    stride_array = [0]
    proline_like = []
    residue_array = []
    number_of_atoms = 0
    number_of_backbone_atoms = 0

    for i, residue in enumerate(base_residue_name_array):
        proline_like.append(params.residue_params[residue]['proline_like'])
        residue_idx = np.array(params.residue_params[residue]['residue_indices'])
        backbone_idx = np.array(params.residue_params[residue]['backbone_indices'])
        atoms = np.array(params.residue_params[residue]['atoms'])

        residue_backbone_mask = np.isin(
            backbone_idx,
            residue_idx,
        )

        residue_backbone_idx = backbone_idx[residue_backbone_mask]
        if verbose:
            print(f'{residue}  : {residue_idx}')
            print(f'proline    : {proline_like[-1]}')
            print(f'backbone   : {backbone_idx}')
            print(f'fragment   : {residue_backbone_idx}')
            print(f'atoms      : {atoms[residue_backbone_idx]}')


        all_hydrogens_mask = np.isin(atoms, np.array([1]))
        all_hydrogens_idx = np.where(all_hydrogens_mask)[0]#    these are indecies that map into the xyzs
        all_heavy_atoms_idx = np.where(np.invert(all_hydrogens_mask))[0]#   these are indicies that map into the xyzs
        residue_heavy_mask = np.isin(residue_idx, all_heavy_atoms_idx)
        residue_hydrogen_mask = np.isin(residue_idx, all_hydrogens_idx)
        residue_heavy_atoms_idx = residue_idx[residue_heavy_mask]

        #mask_array.append(residue_backbone_indices)
        stride_array.append(residue_heavy_atoms_idx.shape[0])
        residue_array.append(residue_heavy_atoms_idx.shape[0])

        #number_of_atoms += residue_heavy_atoms_idx.shape[0]
        number_of_backbone_atoms += residue_backbone_idx.shape[0]

    current = 0
    for stride, proline, residue in zip(stride_array, proline_like, residue_array):

        if verbose: print(f'current: {current}, stride: {stride}')

        # CO oxygens:
        CO_O_atoms.append([current + stride + residue - 1])

        # CO carbons:
        CO_C_atoms.append([current + stride + residue - 2])

        #N atoms
        if not proline:
            N_atoms.append([current + stride])
        else:
            N_atoms.append([None])

        current += stride


    # now try to get NHs
    SMILES = get_SMILES_from_base_residue_array(
        base_residue_name_array,
        mirror_array,
    )
    m = Chem.AddHs(Chem.MolFromSmiles(SMILES))

    for N_atom_list in N_atoms:
        for N_atom in N_atom_list:
            if N_atom is None:
                HN_atoms.append([None])
                continue
            atom = m.GetAtomWithIdx(N_atom)
            neighbors = [(x.GetAtomicNum(), x.GetIdx()) for x in atom.GetNeighbors()]
            for neighbor in neighbors:
                if neighbor[0] == 1: HN_atoms.append([neighbor[-1]])


    return N_atoms, HN_atoms, CO_C_atoms, CO_O_atoms


def get_base_residue_name_array_from_full_path(
    full_path,
):
    '''
    Given the full path to the macrocycle.pdb,

    returns
        base residue name as np array of strings
        mirror array as booleans
        full residue name as np array of strings
    '''


    macrocycle_pdb = full_path.split('/')[-1]
    macrocycle = macrocycle_pdb.split('.')[0]

    full_macrocycle_array = macrocycle.split('-')
    macrocycle_array = []
    mirror_array = []
    fullname_macrocycle_array = []

    for i, res in enumerate(full_macrocycle_array):
        if i == 0:
            continue
        else:
            base_name, bool = get_base_name(res)
            macrocycle_array.append(base_name)
            mirror_array.append(bool)
            fullname_macrocycle_array.append(res)


    return np.array(macrocycle_array), np.array(mirror_array), np.array(fullname_macrocycle_array)


def get_chemotype_from_full_path(
    full_path,
):
    '''
    Given the full path to the macrocycle.pdb, returns the chemotype (e.g. aab)
    as a string
    '''
    macrocycle_pdb = full_path.split('/')[-1]
    macrocycle = macrocycle_pdb.split('.')[0]
    return macrocycle.split('-')[0]


def get_full_name_from_full_path(
    full_path,
):
    '''
    strings the path and .pdb from path/macrocyle.pdb
    '''
    macrocycle_pdb = full_path.split('/')[-1]
    macrocycle = macrocycle_pdb.split('.')[0]
    return macrocycle


def rmsd(xyz1, xyz2):
    """
    returns RMSD of the two matricies
    from https://en.wikipedia.org/wiki/Root-mean-square_deviation_of_atomic_positions
    """
    return np.sqrt(np.mean(np.sum(np.power(xyz1 - xyz2, 2), axis=-1), axis=-1))


def determine_cyclic_symmetry(
    monomer_list,
    monomer_priority_list
):
    """
    Given a numpy array of monomer characters, and the residue priority

    Returns False if the chemotype is not symmetric

    Return True and residue permutes needed to test for RMSD

    This is basically a method in coarse clustering

    """
    native_monomers = deque(monomer_list)
    native_priority = deque(monomer_priority_list)
    permute = []
    priority = []
    for _ in native_monomers.copy():
        sort_list = []
        sort_list = native_monomers.copy()
        permute.append(sort_list)
        native_monomers.rotate(-1)

        priority_list = []
        priority_list = native_priority.copy()
        priority.append(priority_list)
        native_priority.rotate(-1)


    # now make the copy of the permute, and then sort permute
    ori = permute.copy()
    permute.sort()

    ## at this point permute is [ [], [], ..., [] ]
    # i need to count how many times the permute[0] is in the sorted permute:

    # make an array that will hold the offsets
    index_holder = []# holds index of permute what are the same chemotype
    count = 0
    for i, a in enumerate(permute):
        if a == permute[0]:
            count += 1
            index_holder.append(i)

    if count == 1:
        return (False, None)
    elif count == 0:
        return (False, None)

    # if we get into this else statment, there are more than one copy of chemotype
    # now we need to check if the sequnece is repeated...
    # i need to test if the permuted sequcnes in index_holder are idential
    else:
        #print(f'{count} need to permute on residue name too')
        ori1 = priority.copy()
        priority.sort()

        # first i need to get the indicies of all instance of a in unsorted permute
        permute_indexPosList = [ i for i in range(0, len(ori)) if ori[i] == permute[0] ]


        possible_identical_sequneces = []
        for i in permute_indexPosList:
            possible_identical_sequneces.append(ori1[i])

        for seq_a in possible_identical_sequneces:
            for seq_b in possible_identical_sequneces:
                if seq_a != seq_b:
                    return (False, None)


        # at this point, we have verified that there are cylcially symmetric
        # sequcnes in the monomers.
        # i need to return (True, [how many times to roll the monomers...])
        return (True, permute_indexPosList)

def get_xyzs_and_anums_from_pdb(
    INFILE=None,
):
    '''
    given a path to a pdb
    returns the xyz numpy array and atomic number numpy array
    '''

    assert INFILE is not None

    ATOMS = iread(INFILE, format='proteindatabank')
    atoms = [a for a in ATOMS]


    ANUMS = atoms[0].get_atomic_numbers()
    XYZS = np.empty(
        (len(atoms), atoms[0].get_positions().shape[0], atoms[0].get_positions().shape[1])
    )

    for i, atom in enumerate(atoms):
        XYZS[i,:,:] = atom.get_positions()


    return XYZS, ANUMS


def get_all_backbone_dofs_stride_from_base_residue(
    BASE_RES,
):
    '''
    Counts number of backbone atoms in just the residue. This SHOULD be the
    number of torsion angles in this residue's backbone.
    '''
    residue_idx = np.array(params.residue_params[BASE_RES]['residue_indices'])
    backbone_idx = np.array(params.residue_params[BASE_RES]['backbone_indices'])

    # union of backbone_idx and residue_idx:
    residue_bb_idx_mask = np.isin(
        residue_idx,
        backbone_idx,
    )

    #print(f'residue_bb_idx: {residue_idx[residue_bb_idx_mask]}')
    #print(f'{np.sum(residue_bb_idx_mask)}')

    return np.sum(residue_bb_idx_mask)

def get_query_torsion_mask_from_base_residue(
    BASE_RES,
):
    '''
    Figure out which torsions actually exist in the potential energy surfaces
    '''

    mask = np.ones(
        (get_all_backbone_dofs_stride_from_base_residue(BASE_RES), ),
        dtype=bool,
    )

    # if BASE is proline_like, I need wN, if not, I do not need wN
    if not params.residue_params[BASE_RES]['proline_like']: mask[0] = False

    # now I need to figure out is there are any bb torsions that are not in dofs
    residue_idx = np.array(params.residue_params[BASE_RES]['residue_indices'])
    backbone_idx = np.array(params.residue_params[BASE_RES]['backbone_indices'])
    residue_bb_idx_mask = np.isin(residue_idx, backbone_idx)
    np_dofs = np.array(params.residue_params[BASE_RES]['dofs'])

    for i, bb_atom in enumerate(residue_idx[residue_bb_idx_mask]):

        if bb_atom not in np_dofs[:, 2]:
            #print(f'{bb_atom} not a thrid atom in a DOF, mask {i} torsion')
            mask[i] = False

    return mask

if __name__ == '__main__':

    # test of cyclic sym
    output = determine_cyclic_symmetry(
        np.array(['a', 'b', 'a', 'b']),
        np.array(['AGLY', 'BGLY', 'AGLY', 'BGLY']),
    )
    print(output)


    output = determine_cyclic_symmetry(
        np.array(['a', 'b', 'a', 'b']),
        np.array(['AGLY', 'BGLY', 'AGLY', 'B3VAL']),
    )
    print(output)

    output = determine_cyclic_symmetry(
        np.array(['a', 'a', 'a', 'a']),
        np.array(['AGLY', 'AGLY', 'AGLY', 'AGLY']),
    )
    print(output)

    output = determine_cyclic_symmetry(
        np.array(['a', 'a', 'a']),
        np.array(['SAR_pp', 'SAR_pp', 'SAR_pp']),
    )
    print(output)
