import sys
import argparse
from itertools import product
import glob
import getpy as gp
import numpy as np
import pandas as pd
import nerf
from tqdm import tqdm
import hdbscan
import h5py
from collections import deque
import homog

from rdkit import Chem

import ase
from ase import Atoms
from ase.io import write, read, iread
from ase.units import kcal,mol
from ase.optimize import BFGS

# from this directory
import coarse_cluster
import params
import base_residues
import utils
import utils_build

# ploting
from matplotlib import pyplot as plt
import seaborn as sns
sns.set_context('talk', font_scale=1.0)
sns.set_style('ticks')


def get_arguments(
    *argv,
):
    '''
    Returns the argument parser, given all of the command line stuff
    '''


    parser = argparse.ArgumentParser(
        description="Given a torsion Exemplars, calculates torsions , returns allowed residues at those positons",
        fromfile_prefix_chars='@',
    )

    parser.add_argument(
        '-i',
        action='store',
        required=True,
        type=str,
        help="full path to input torsion exemplars",
    )

    parser.add_argument(
        '--verbose',
        action='store_true',
        dest='verbose',
        help="debugging output into terminal",
    )

    parser.add_argument(
        '--filter_out_pruned_monomers',
        action='store_true',
        dest='filter_pruned',
        help="does not consider pruned monomers at each positon (see base_residues.py)",
    )

    parser.add_argument(
        '--restricted',
        action='store_true',
        dest='use_restricted_child',
        help="yses the more restricted child residue dictionary",
    )

    parser.add_argument(
        '-hdf5_dir',
        action='store',
        required=False,
        type=str,
        default='/projects/ncaa_fragments/monomers/combined_ensembles/gen3/',
        help="Path to the all of the HDF5s in which monomers are located. Must contain points and values datasets",
    )

    parser.add_argument(
        '-out_dir',
        action='store',
        required=False,
        type=str,
        default='/net/scratch/psalveso/ncaa_hash_output/4mer_xyz_hash_pre_min_HBOND_2/BEST_SEQS/',
        help="Path to where unique sequence files will be saved",
    )

    parser.add_argument(
        '-max_monomers',
        action='store',
        required=False,
        type=int,
        default=1,
        help="max number of monomers that will be allowed at each positon (default 1)",
    )

    parser.set_defaults(verbose=False, filter_pruned=False,)
    return parser.parse_args()

def populate_searchable_residues(
    macrocycle_name,
    chemotype,
    verbose=False,
    filter_pruned=False,
    use_restricted_child=False,
):
    '''
    given the string of the macrocyle name,
    use the chemotype and the BASE residues (i.e. sequece in name) to return an list of lists
    of the residues to try at each position
    '''

    bin_res_dict = coarse_cluster.construct_bin_dict()
    allowed_residues = []

    BASE_RESIDUES = macrocycle_name.split('-')[1:]

    if verbose: print(BASE_RESIDUES)

    for bin, BASE_RES in zip(chemotype, BASE_RESIDUES):

        res_to_at_this_position = []

        if verbose: print(bin, BASE_RES)
        if BASE_RES[-2:] == 'pp':
            PREPRO = True
        else:
            PREPRO = False
        if BASE_RES[0] == 'm':
            BASE_POS = BASE_RES[1:]
        else:
            BASE_POS = BASE_RES


        ###### grab the list of POSSIBLE monomers to try here
        if BASE_POS[-2:] == 'pp':
            if args.use_restricted_child:
                child_residues = base_residues.restircted_child_residues[BASE_POS[:-3]]
            else:
                child_residues = base_residues.child_residues[BASE_POS[:-3]]
        else:
            if args.use_restricted_child:
                child_residues = base_residues.restircted_child_residues[BASE_POS]
            else:
                child_residues = base_residues.child_residues[BASE_POS]

        # need to grab EVERY chemical that belongs to the bin
        for res_to_try in bin_res_dict[bin]:

            if filter_pruned:
                if res_to_try in base_residues.pruned_monomers: continue

            if res_to_try not in child_residues: continue

            if res_to_try[0] == 'm':
                base_res_to_try = res_to_try[1:]
            else:
                base_res_to_try = res_to_try

            # only look at _pp or not
            if PREPRO and res_to_try[-2:] != 'pp': continue
            if not PREPRO and res_to_try[-2:] == 'pp': continue

            # match chirality if needed
            if BASE_RES[0] == 'm':
                if res_to_try[0] != 'm':
                    if params.residue_params[res_to_try]['chiral']: continue
            else:
                if res_to_try[0] == 'm':
                    if params.residue_params[BASE_RES]['chiral']: continue


            # match proline_like
            # positon proline like, but trial is NOT
            if params.residue_params[BASE_POS]['proline_like']:
                if not params.residue_params[base_res_to_try]['proline_like']: continue
            # positon is NOT proline like, but trial IS
            if not params.residue_params[BASE_POS]['proline_like']:
                    if params.residue_params[base_res_to_try]['proline_like']: continue


            ##### check on # dofs in the positon vs residue
            if len(
                params.residue_params[BASE_POS]['dofs']
            ) > len(
                params.residue_params[base_res_to_try]['dofs']
            ): continue



            #### use RDKit to check if there are rings....
            BASE_POS_mol = Chem.MolFromSmiles(
                params.residue_params[BASE_POS]['smiles']
            )
            BASE_try_mol = Chem.MolFromSmiles(
                params.residue_params[base_res_to_try]['smiles']
            )
            if BASE_POS_mol.GetAtomWithIdx(3).IsInRing() and not BASE_try_mol.GetAtomWithIdx(3).IsInRing():
                continue
            if not BASE_POS_mol.GetAtomWithIdx(3).IsInRing() and BASE_try_mol.GetAtomWithIdx(3).IsInRing():
                continue

            ## if we pass all of the filtering, add it to res_to_try_at this position
            res_to_at_this_position.append(res_to_try)


        # now that weve looped over all options, append res_to_at_this_position to allowed_residues
        if not res_to_at_this_position: res_to_at_this_position.append(BASE_RES)
        allowed_residues.append(res_to_at_this_position)

    return allowed_residues

def test_monomers_at_postions(
    macrocycle_bb_torsions,
    searchable_monomers_per_res,
    ANGLE_CUT=10.0,
    deltaE_CUT=2.0,
    base_residue_name_array=None,
    max_monomers=1,
    hdf5_dir=None,
    verbose=False,
):
    '''
    give the resides testable in searchable_monomers_per_res, loads up the HDF5
    does the math to figure out which is closest
    '''

    def load_points(
        residue,
        num_bb_dofs=None,
        invert=False,
    ):
        if invert: residue = residue[1:]
        with h5py.File(f'{hdf5_dir}{residue}.hdf5', 'r') as f:
            points = f['points'][:][:, :num_bb_dofs]
            values = f['values'][:]
        if invert: points = np.negative(points)
        return points, values


    def get_energies(
        points, values,
        test_points,
    ):

        assert points.shape[-1] == test_points.shape[-1]
        best_energies = np.empty(
            (test_points.shape[0])
        )
        for conf in range(test_points.shape[0]):
            normed_bb_dofs = np.linalg.norm(
                points - test_points[conf,:],
                axis=-1,
            )
            # normed_bb_dofs holds the
            mask = normed_bb_dofs < ANGLE_CUT

            ### this is catch incase no points are close enough...
            if np.sum(mask) == 0:
                best_energies[:] = 10000
                return best_energies

            best_energies[conf] = np.amin(
                values[mask] - np.min(values),
            )
        return best_energies


    sequences =[[] for i in range(macrocycle_bb_torsions.shape[0])]

    start = 0
    for i, BASE, position in zip(
        np.arange(len(base_residue_name_array)),
        base_residue_name_array,
        searchable_monomers_per_res,
    ):
        if verbose:
            print('current position #, base, array')
            print(f'{i}, {BASE}, {position}')
            print('\n')

        #### here there is the chanve to use the wrong DOFs to querey
        #### this is complicated
        #### need to test proline-like vs not, to check if i need the Nterm omega torsion
        #### need to test if there are atoms in the backbone that are not dofs, to skip those

        BASE_stride = utils.get_all_backbone_dofs_stride_from_base_residue(BASE)

        num_bb_dofs = len(
            params.residue_params[BASE]['dofs']
        )

        ### fix for SUGA....
        if 'SUGA' in BASE: num_bb_dofs += -1

        ##### need to figure out which macrocycle_bb_torsions to slide out for the test....
        position_torsions = macrocycle_bb_torsions[:,start:start+BASE_stride]

        # here position_torsions is Mconf x wN, phiN, ... psiN  for residue at positon N
        # need to mask out the torsion that I do not need
        query_torsion_mask = utils.get_query_torsion_mask_from_base_residue(BASE)

        if verbose: print(f'shape of position_torsions pre mask : {position_torsions.shape}')
        position_torsions = position_torsions[:, query_torsion_mask]
        if verbose: print(f'shape of position_torsions post mask: {position_torsions.shape}')
        if verbose: print(f'bb torsion mask                     : {query_torsion_mask}')


        ######

        ## make a matrix that is len(position) x num_confs
        all_energies = np.empty(
            (len(position), macrocycle_bb_torsions.shape[0])
        )

        for pos, res in enumerate(position):
            if res[0] == 'm':
                invert = True
            else:
                invert = False

            points, values = load_points(res, num_bb_dofs=num_bb_dofs, invert=invert)
            all_energies[pos, :] = get_energies(points, values, position_torsions)

        #print(all_energies)

        # 3/1/21, i dont think this mask is used for anything?
        best_residue_mask = all_energies < deltaE_CUT

        if verbose:
            print(f'shape of all_energies {all_energies.shape}')
            print(f'length of monomers    {len(position)}')

        # get the max_monomers lowest energy indecies

        BEST_residue_indecies = np.argsort(all_energies, axis=0)[0:max_monomers, :]

        if verbose:
            print(f'ALL ENERGIES:\n{all_energies}')
            print(f'BEST_residue_indecies:\n{BEST_residue_indecies}')
            print(f'shape of best residue: {BEST_residue_indecies.shape}')



        for k in range(BEST_residue_indecies.shape[-1]):
            position_sequence_list = []

            for res_idx in BEST_residue_indecies[:,k]:
                position_sequence_list.append(position[res_idx])


            if verbose:
                print(f'best residue: {position_sequence_list}')
            sequences[k].append(position_sequence_list)

        # after finishing the loop over all possible options at this positin
        # increment start
        start += BASE_stride

    formated_seqs = []
    for x in sequences:
        formated_seqs.extend(
            ['-'.join(seq) for seq in list(product(*x))]
        )

    if verbose:
        print(f'num torsions             : {macrocycle_bb_torsions.shape[-1]}')
        print(f'current value for start  : {start}')

    # this assert makes sure we looked at the righ torsions in the surfaces
    assert macrocycle_bb_torsions.shape[-1] == start

    return formated_seqs

def save_sequences(
    unique_sequences=None,
    out_path=None,
    chemotype=None,
    macrocycle_name=None,
):
    '''
    saves the unique sequences to a text file named chemotype.txt
    '''

    if out_path[-1] != '/': out_path = out_path + '/'

    with open(f'{out_path}{macrocycle_name}.txt', 'w') as out:
        for seq in unique_sequences:
            out.write(f'{chemotype}-{seq}\n')

if __name__ == '__main__':

    # testing command
    # python analyze_macrocycle.py -i /projects/ncaa_fragments/macrocycles/3mer_xyz_hash/PDB/are-TBG-OZR-mACHA14C.pdb


    #### this is from analyze_macrycle_no_min
    #### changing work flow to take advantage of the IJK storage method now
    args = get_arguments(sys.argv)
    assert args.max_monomers > 0
    # MACRO 1, get base info needed to load all the required confomres
    # get full name of macrocycle:
    macrocycle_name = utils.get_full_name_from_full_path(args.i)
    # get the np array of base reisdue names:
    base_residue_name_array, residue_mirror_array, full_residue_name_array = utils.get_base_residue_name_array_from_full_path(args.i)
    # get the backbone indcies for the macrocyle, for RMSD alignments
    backbone_indices = utils.fragments_to_macrocycle_backbone_indecies(
        base_residue_name_array,
    )
    chemotype = macrocycle_name.split('-')[0]


    # construct alloaw able resiesd at each positon
    searchable_monomers_per_res = populate_searchable_residues(
        macrocycle_name,
        chemotype,
        verbose=args.verbose,
        filter_pruned=args.filter_pruned
    )
    if args.verbose:
        for position in searchable_monomers_per_res:
            print(position)
            print('\n')


    #1 get teh XYZs, and atomic numbers from the input file
    macrocycle_XYZs, macrocycle_atoms = utils.get_xyzs_and_anums_from_pdb(args.i)

    if args.verbose:
        print(f'number of conformers {macrocycle_XYZs.shape[0]}')

    #2 get the backbone torsions:
    macrocycle_bb_torsions = utils_build.get_backbone_torsions(
        macrocycle_XYZs,
        backbone_indices,
    )

    # test teh the torsions are the same, based on what I understand
    if args.verbose:
        dihedrals = np.degrees(
            homog.dihedral(
                macrocycle_XYZs[:, backbone_indices[-2], :],
                macrocycle_XYZs[:, backbone_indices[-1], :],
                macrocycle_XYZs[:, backbone_indices[0], :],
                macrocycle_XYZs[:, backbone_indices[1], :],
            )
        )
        #print(backbone_indices)
        #print(macrocycle_atoms[backbone_indices])
        print(f'homog calc    :   {dihedrals[:5]}')
        print(f'nerf calc     :   {macrocycle_bb_torsions[:5,0]}')


    #3  now loop over each positon, load up allowed resodie surface, test the torsions...
    possible_sequences = test_monomers_at_postions(
        macrocycle_bb_torsions,
        searchable_monomers_per_res,
        base_residue_name_array=base_residue_name_array,
        hdf5_dir=args.hdf5_dir,
        max_monomers=args.max_monomers,
        verbose=args.verbose,
    )

    unique_sequences = set(possible_sequences)

    if args.verbose:
        for seq in unique_sequences: print(seq)
        print(f'{len(unique_sequences)} from {len(possible_sequences)} total sequences from {macrocycle_XYZs.shape[0]} conformers')
        quit()


    save_sequences(
        unique_sequences=unique_sequences,
        out_path=args.out_dir,
        macrocycle_name=macrocycle_name,
        chemotype=chemotype,
    )
