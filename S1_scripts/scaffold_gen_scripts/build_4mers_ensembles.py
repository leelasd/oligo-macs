import sys
from pathlib import Path
import os
from os import path
import argparse
import glob
import getpy as gp
import numpy as np
import h5py
import tqdm
from numba import njit
import multiprocessing as mp
import nerf
import xbin
import homog

import ase
from ase import Atoms
from ase.io import write
from ase.units import kcal,mol
from ase.optimize import BFGS

# from this directory
import utils
import params
import base_residues
import coarse_cluster
import base_residues
import setup_minimization

def populate_compatible_dimers(
    m1=None,
    m2=None,
    chemotype=None,
    lipinski=True,
    hbonding=False,
    hash_dir=None,
    cart_resl=None,
    ori_resl=None,
    cart_bound=None,
    only_base_residues=False,
):
    '''
    given m1 and m2 of the input dimer,
    returns a list of tuples that are compatible
    '''
    compatible = []

    base_monomers = []
    for bin, res in base_residues.base_residues.items():
        for R in res:
            base_monomers.append(R)
            base_monomers.append(f'{R}_pp')
            if params.residue_params[R]['chiral']:
                base_monomers.append(f'm{R}')
                base_monomers.append(f'm{R}_pp')

    for m3 in utils.all_residues:
        if m3 in base_residues.pruned_monomers: continue
        if only_base_residues:
            if m3 not in base_monomers: continue

        if not utils.check_monomers_compatability_with_eachother([m2, m3]): continue

        for m4 in utils.all_residues:
            if m4 in base_residues.pruned_monomers: continue
            if only_base_residues:
                if m4 not in base_monomers: continue

            if not utils.check_monomers_compatability_with_eachother([m3, m4], long_range_hbonds=hbonding): continue
            if not utils.check_monomer_compatability_with_peptide([m1, m2, m3], m4): continue

            if lipinski:
                if not utils.lipinskis_from_full_name(f'PLACEHOLDER/xxxx-{m1}-{m2}-{m3}-{m4}.pdb'): continue

            # need to ensure the M3_M4 exisits if hbonding is true
            if hbonding:
                test_path = Path(f'{hash_dir}_hashtables/CN-{int(10*cart_resl)}-{int(10*ori_resl)}-{int(cart_bound)}-{m3}-{m4}-dict.bin')
                if not test_path.is_file(): continue

            if chemotype is None:
                compatible.append((m3, m4))
            else:
                monomer_1_base_name, monomer_1_mirror = utils.get_base_name(m1)
                monomer_2_base_name, monomer_2_mirror = utils.get_base_name(m2)
                monomer_3_base_name, monomer_3_mirror = utils.get_base_name(m3)
                monomer_4_base_name, monomer_4_mirror = utils.get_base_name(m4)

                macrocycle_base_residue_name_array = np.array(
                    [monomer_1_base_name, monomer_2_base_name, monomer_3_base_name, monomer_4_base_name],
                )

                binned_array, monomer_priorities = coarse_cluster.build_monomer_bin_array(
                    macrocycle_base_residue_name_array,
                )

                # sort the arrays...
                alphabetized_binned_array, offset = coarse_cluster.alphabetize_monomer_array(
                    binned_array,
                    monomer_priorities,
                )

                match = True

                for i, bin in enumerate(alphabetized_binned_array):
                    if bin != chemotype[i]:
                        match = False

                if not match: continue

                compatible.append((m3, m4))


    return compatible

def preload_all_tables(
    COMPATIBLE_DIMERS,
    cart_resl=1.0,
    ori_resl=15.0,
    cart_bound=512.0,
    _table_location='./'
):
    '''
    returns two diuctionary of M1M2 : TABLE or KV_array
    '''
    HASHES = {}
    KVS = {}

    for M1, M2 in COMPATIBLE_DIMERS:
        # first load the CN_dict
        CN_dict_name = f'{_table_location}_hashtables/CN-{int(cart_resl*10)}-{int(ori_resl*10)}-{int(cart_bound)}-{M1}-{M2}'
        CN_arr_name = f'{_table_location}_KV_arrays/CN-{int(cart_resl*10)}-{int(ori_resl*10)}-{int(cart_bound)}-{M1}-{M2}'

        CN_dict_fname = f'{CN_dict_name}-dict.bin'
        CN_hash_fname = f'{CN_arr_name}.npy'

        if not path.exists(CN_dict_fname): continue
        if not path.exists(CN_hash_fname): continue

        # create and load the hash table
        CN_dict = gp.Dict(
            np.dtype('i8'),
            gp.types['byte8array1'],
            default_value=np.zeros(1, np.dtype(gp.types['byte8array1']))
        )
        CN_dict.load(f'{CN_dict_name}-dict.bin')
        CN_sorted_values_array = np.load(f'{CN_arr_name}.npy')


        HASHES[f'{M1}{M2}'] = CN_dict
        KVS[f'{M1}{M2}'] = CN_sorted_values_array

    return HASHES, KVS


def get_m1_m2_NChash_KVs(
    monomer_1,# full name
    monomer_2,# full name
    HDF5_directory='/home/apmoyer/Projects/NCAA-Fragment-Library/_ensembles/',
    kT_threshold=None,
    cart_resl=1.0,
    ori_resl=15.0,
    cart_bound=512.0,
    _table_location=None,
):
    '''
    returns XYZs for monomer 1 and monomer 2
    '''

    # load the hash table and KV_array
    NC_dict_name = f'{_table_location}_hashtables/NC-{int(cart_resl*10)}-{int(ori_resl*10)}-{int(cart_bound)}-{monomer_1}-{monomer_2}'
    NC_arr_name = f'{_table_location}_KV_arrays/NC-{int(cart_resl*10)}-{int(ori_resl*10)}-{int(cart_bound)}-{monomer_1}-{monomer_2}'

    # create and load the hash table
    NC_dict = gp.Dict(
        np.dtype('i8'),
        gp.types['byte8array1'],
        default_value=np.zeros(1, np.dtype(gp.types['byte8array1']))
    )
    NC_dict.load(f'{NC_dict_name}-dict.bin')

    # load the KV_array
    NC_sorted_values_array = np.load(f'{NC_arr_name}.npy')

    return NC_dict, NC_sorted_values_array


def get_closing_indecies(
    m3,# monomer 3
    m4,# monomer 4
    NC_dict,
    NC_sorted_values_array,
    cart_resl=1.0,
    ori_resl=15.0,
    cart_bound=512.0,
    _table_location=None,
):
    '''
    given the name of m3 and m4...

    handles loading the CN table for m3_m4. chekcing for matches, then loading the
    CN KV_array for m3_m4, and ultimately returns the IJKLs

    Currently:

        confomrer indicies for closures:

        [NC_conformer_i, NC_conformer_j, CN_conformer_k, CN_conformer_l]
    '''

    if (not isinstance(m3, str)) and (not isinstance(m4, str)):
        CN_dict = m3
    else:
        # first load the CN_dict
        CN_dict_name = f'{_table_location}_hashtables/CN-{int(cart_resl*10)}-{int(ori_resl*10)}-{int(cart_bound)}-{m3}-{m4}'
        CN_arr_name = f'{_table_location}_KV_arrays/CN-{int(cart_resl*10)}-{int(ori_resl*10)}-{int(cart_bound)}-{m3}-{m4}'

        # create and load the hash table
        CN_dict = gp.Dict(
            np.dtype('i8'),
            gp.types['byte8array1'],
            default_value=np.zeros(1, np.dtype(gp.types['byte8array1']))
        )
        CN_dict.load(f'{CN_dict_name}-dict.bin')

    # get the Keys
    CN_keys = CN_dict.keys()


    NC_keys = NC_dict.keys()

    # get the matches
    matches = CN_keys[np.isin(CN_keys, NC_keys)]

    # quit prematurly if no closures were found
    if matches.shape[0] == 0: return None

    CN_start_end_index_array = CN_dict[matches].view(
        {
            'names':['start', 'end'],
            'formats':['u4', 'u4'],
        }
    )
    NC_start_end_index_array = NC_dict[matches].view(
        {
            'names':['start', 'end'],
            'formats':['u4', 'u4'],
        }
    )

    # create the slices needed for each range
    CN_slices = np.array(
        [np.arange(*start_end_index) for start_end_index in CN_start_end_index_array]
    )
    NC_slices = np.array(
        [np.arange(*start_end_index) for start_end_index in NC_start_end_index_array]
    )

    # here i need to load the KVs...
    if (not isinstance(m3, str)) and (not isinstance(m4, str)):
        CN_sorted_values_array = m4
    else:
        CN_sorted_values_array = np.load(f'{CN_arr_name}.npy')

    # get the actual arrays of the fragment indesices from the slices
    CN_slices_array = [CN_sorted_values_array[slice_] for slice_ in CN_slices]
    NC_slices_array = [NC_sorted_values_array[slice_] for slice_ in NC_slices]


    # here i can free memory...
    del CN_dict
    del matches
    del CN_slices
    del NC_slices
    del CN_sorted_values_array

    # get the indecies for the conformers
    macrocycle_set = gp.Set(gp.types['byte8array2'])
    for i in range(len(NC_slices_array)):

        #print(f'NC slices i:\n{NC_slices_array[i]}')
        #print(f'CN_slices i:\n{CN_slices_array[i]}')

        macrocycles = utils.numba_product_dimer(NC_slices_array[i], CN_slices_array[i])
        macrocycles = macrocycles.flatten().view(gp.types['byte8array2'])
        macrocycle_set.add(macrocycles)

    #print(macrocycle_set.items().view(np.int32).reshape(-1, 4))
    #print(macrocycle_set.items().view(np.int32).reshape(-1, 4).shape)

    return macrocycle_set.items().view(np.int32).reshape(-1, 4)

def write_IJKL_HDF5s(
    monomer_1,#           string -> full name of residue
    monomer_2,#           string -> full name of residue
    monomer_3,#           string -> full name of residue
    monomer_4,#           string -> full name of residue
    macrocycle_ijkls,#    i is index on m2, j is indec on m3
    CSV_directory='/net/scratch/psalveso/ncaa_hash_output/3mer_xyz_hash/CSV/',
    SUB_directory='0',
    SUB_file='1',
    verbose=False,
):
    '''
    This will save the IJKLs into an hdf5 named:
        chemotype-m1-m2-m3-m4

    the order of m# will be permuted into the lowest priority
    '''

    ### first need to build the XYZs of everything....
    #print(macrocycle_ijs.shape)
    #print(macrocycle_ijs)
    #print(f'all i: {macrocycle_ijs[:,0]}')
    #print(f'all j: {macrocycle_ijs[:,-1]}')
    #print('\n')
    #print(f'all m1: {monomer_1_idx}')
    #print(f'all m2: {macrocycle_ijs[:,0]}')
    #print(f'all m3: {macrocycle_ijs[:,-1]}')
    #print('\n')

    monomer_1_base_name, monomer_1_mirror = utils.get_base_name(monomer_1)
    monomer_2_base_name, monomer_2_mirror = utils.get_base_name(monomer_2)
    monomer_3_base_name, monomer_3_mirror = utils.get_base_name(monomer_3)
    monomer_4_base_name, monomer_4_mirror = utils.get_base_name(monomer_4)

    # i need to also alphabetize the indecies, and save those to a different file
    # monomer_1_idx will be a number
    # m2 and m3 will be an array of numbers1
    #print(f'all m1: {monomer_1_idx}')
    #print(f'all m2: {macrocycle_ijs[:,0]}')
    #print(f'all m3: {macrocycle_ijs[:,-1]}')

    m1_idx = np.empty_like(macrocycle_ijkls[:,0])
    m2_idx = np.empty_like(m1_idx)
    m3_idx = np.empty_like(m1_idx)
    m4_idx = np.empty_like(m1_idx)

    #print(m1_idx.shape)
    for i, ijkl in enumerate(macrocycle_ijkls):
        #print(f'monomer 1 idx {monomer_1_idx}')
        #print(f'monomer 2 idx {macrocycle_ijs[i,0]}')
        #print(f'monomer 3 idx {macrocycle_ijs[i,-1]}')
        m1_idx[i] = ijkl[0]
        m2_idx[i] = ijkl[1]
        m3_idx[i] = ijkl[2]
        m4_idx[i] = ijkl[3]

    macrocycle_full_residue_name_array = np.array(
        [monomer_1, monomer_2, monomer_3, monomer_4],
    )
    macrocycle_base_residue_name_array = np.array(
        [monomer_1_base_name, monomer_2_base_name, monomer_3_base_name, monomer_4_base_name],
    )
    macrocyle_mirror_array = np.array(
        [monomer_1_mirror, monomer_2_mirror, monomer_3_mirror, monomer_4_mirror]
    )
    binned_array, monomer_priorities = coarse_cluster.build_monomer_bin_array(
        macrocycle_base_residue_name_array,
    )

    # sort the arrays...
    alphabetized_binned_array, offset = coarse_cluster.alphabetize_monomer_array(
        binned_array,
        monomer_priorities,
    )
    alphabetized_full_monomer_array = coarse_cluster.build_sorted_array(
        macrocycle_full_residue_name_array,
        alphabetized_binned_array,
        offset,
    )
    alphabetized_base_monomer_array = coarse_cluster.build_sorted_array(
        macrocycle_base_residue_name_array,
        alphabetized_binned_array,
        offset,
    )
    alphabetized_mirror_array = coarse_cluster.build_sorted_array(
        macrocyle_mirror_array,
        alphabetized_binned_array,
        offset,
    )

    # name and draw the molecule
    name = utils.name_molecule(
        alphabetized_binned_array,
        alphabetized_full_monomer_array,
        char='-',
    )

    chemotype_dir_name = ''
    for bin in alphabetized_binned_array:
        chemotype_dir_name = chemotype_dir_name + bin

    ################### This handles saving the indecies ###########
    unsorted_index_array = [m1_idx, m2_idx, m3_idx, m4_idx]

    sorted_index_array = coarse_cluster.sort_xyzs_array(
        unsorted_index_array,
        offset,
    )
    #print(sorted_index_array)
    del unsorted_index_array
    # prealocate the numpy array to hold everything
    sorted_IJKLs = np.empty(
        (sorted_index_array[0].shape[0], 4),
        dtype=np.uint32,
    )

    for i, idxs in enumerate(sorted_index_array):
        sorted_IJKLs[:, i] = idxs


    del sorted_index_array
    #print(sorted_IJKs)
    #for IJK in sorted_IJKs:
    #    print(IJK)


    # sorted_IJKs could be added to a HDF5 down the line....

    # ADD NUMBER TO NAME HERE.....
    # ADD SUB DIRECTORY NAME HERE

    # test if directories exist
    # if they do not, make them
    if not os.path.isdir(f'{CSV_directory}{chemotype_dir_name}'):
        os.mkdir(f'{CSV_directory}{chemotype_dir_name}')

    if not os.path.isdir(f'{CSV_directory}{chemotype_dir_name}/{SUB_directory}'):
        os.mkdir(f'{CSV_directory}{chemotype_dir_name}/{SUB_directory}')


    #for tetramers, there is the possibility that a given task will overwrite
    #if the HDF5 doest not exist, create it and save the IJKLs to it
    # if the HDF5 does exist, open it, grab the exisitn points,
    # concatenate them together, and save the unique IJKLs
    if os.path.isfile(f'{CSV_directory}{chemotype_dir_name}/{SUB_directory}/{name}_{SUB_file}.hdf5'):
        if verbose: print(f'{name} HDF5 already exists...\n')
        # HDF5 already made, resize and add to it
        with h5py.File(f'{CSV_directory}{chemotype_dir_name}/{SUB_directory}/{name}_{SUB_file}.hdf5', 'r') as f:
            sorted_IJKLs = np.concatenate([f['ijkl'][:], sorted_IJKLs])
            sorted_IJKLs = np.unique(
                sorted_IJKLs,
                axis=0,
            )
    else:
        if verbose: print(f'creating {name}...\n')
        pass

    with h5py.File(f'{CSV_directory}{chemotype_dir_name}/{SUB_directory}/{name}_{SUB_file}.hdf5', 'w') as f:
        IJKLs_dataset = f.create_dataset('ijkl', data=sorted_IJKLs)

def get_arguments(
    *argv,
):
    '''
    Returns the argument parser, given all of the command line stuff
    '''

    parser = argparse.ArgumentParser(
        description="Builds heteropolymeric 4mers using hash tables",
        fromfile_prefix_chars='@',
    )

    parser.add_argument(
        '-m1',
        action='store',
        required=True,
        type=str,
        help="monomer_1 full name",
    )

    parser.add_argument(
        '-m2',
        action='store',
        required=True,
        type=str,
        help="monomer_2 full name",
    )

    parser.add_argument(
        '-m3',
        action='store',
        required=False,
        type=str,
        default=None,
        help="monomer_3 full name",
    )

    parser.add_argument(
        '-m4',
        action='store',
        required=False,
        type=str,
        default=None,
        help="monomer_4 full name",
    )

    parser.add_argument(
        '-hash_dir',
        action='store',
        required=False,
        type=str,
        default='/net/scratch/psalveso/ncaa_hash_output/dimer_hashtables/1_kcal/',
        help="Path to the hashtables. This is the parent directory which contains _hashtables/ and _KV_arrays/ ",
    )

    parser.add_argument(
        '-cart_resl',
        action='store',
        required=False,
        type=float,
        default=0.5,
        help="cartesian resolution used to make original hash table, will be used to make dimer hash table",
    )

    parser.add_argument(
        '-ori_resl',
        action='store',
        required=False,
        type=float,
        default=10.0,
        help="origin resolution used to make original hash table, will be used to make dimer hash table",
    )

    parser.add_argument(
        '-cart_bound',
        action='store',
        required=False,
        type=float,
        default=512.0,
        help="cartesian bound used to make original hash table, will be used to make dimer hash table",
    )

    parser.add_argument(
        '-chemotype',
        action='store',
        required=None,
        type=str,
        default=None,
        help="alphabatized chemotype form which solutions will be looked for. None (default) means find all solutions",
    )

    parser.add_argument(
        '--verbose',
        action='store_true',
        dest='verbose',
        help="tells program to combine all of the sub HDF5s into one and then cluster",
    )
    parser.add_argument(
        '--no_verbose',
        action='store_false',
        dest='verbose',
        help="tells program to be louder in the terminal",
    )
    parser.add_argument(
        '--lr_hbonds',
        action='store_true',
        dest='lr_hbonds',
        help="tells program to require that long rang hbonds be possible between m3 and m4",
    )
    parser.add_argument(
        '--no_lr_hbonds',
        action='store_false',
        dest='lr_hbonds',
        help="turns off requiremnt that m3 and m4 can form long range hbond (defualt)",
    )

    parser.add_argument(
        '--lipinski',
        action='store_true',
        dest='lipinski',
        help="tells program to filter closures on lipinski's rule of 5",
    )
    parser.add_argument(
        '--no_lipinski',
        action='store_false',
        dest='lipinski',
        help="tells program to filter closures on lipinski's rule of 5",
    )

    parser.add_argument(
        '-csv_dir',
        action='store',
        required=False,
        type=str,
        default='/net/scratch/psalveso/ncaa_hash_output/4mer_xyz_hash_pre_min_1/CSV/',
        help="location where csv files of monomer indecies will be saved",
    )

    parser.add_argument(
        '-sub_dir',
        action='store',
        required=False,
        type=str,
        default='0',
        help="sub directory within civ_dir where this tasks outputs will be saved",
    )

    parser.add_argument(
        '-sub_file',
        action='store',
        required=False,
        type=str,
        default='0',
        help="slurm TASKID, that will be added to the output file, to avoid write collisons",
    )
    parser.add_argument(
        '--only_base_residues',
        action='store_true',
        dest='only_base_residues',
        help="tells program to only allow closures from m3 and m4 to belong to base residues (defualt False)",
    )
    parser.add_argument(
        '--preload_tables',
        action='store_true',
        dest='preload_tables',
        help="tells program to load all of the KV and hashtables into memeory (defualts to off)",
    )

    parser.set_defaults(verbose=False, lipinski=True, lr_hbonds=False, only_base_residues=False, preload_tables=False)
    return parser.parse_args()


if __name__ == '__main__':

    # test will produce two outputs
    #onomer_1 = 'PRO_pp'
    #monomer_2 = 'PRO'
    #kT_threshold=10

    args = get_arguments(sys.argv)

    # MACRO 1:
    #   figure out if monoemrs are OK, if so grab their XYZs
    if not utils.check_monomers_compatability_with_eachother([args.m1, args.m2]):
        print(f'{args.m1}_{args.m2} not valid dimer')
        quit()# in monomer compat


    monomer_1_base_name, monomer_1_mirror = utils.get_base_name(args.m1)
    monomer_2_base_name, monomer_2_mirror = utils.get_base_name(args.m2)


    # MACRO 3
    # start looping over the the dimer hash tables...
    # passing over things that are not chemically compatible
    # passing over things that are in the pruned/undesribale monomers
    # passing over tetramers that disobey lipinski's
    if args.verbose: print('generating list of compatible dimers...')
    compatible_dimers = populate_compatible_dimers(
        m1=args.m1,
        m2=args.m2,
        chemotype=args.chemotype,
        only_base_residues=args.only_base_residues,
        lipinski=args.lipinski,
        hbonding=args.lr_hbonds,
        hash_dir=args.hash_dir,
        cart_resl=args.cart_resl,
        ori_resl=args.ori_resl,
        cart_bound=args.cart_bound,
    )
    if args.verbose:
        print(f'compatible dimers : {len(compatible_dimers)}')
    # test that compatible dimers has things in it
    # if it does not, quit the task
    if not compatible_dimers:quit()

    if args.verbose: print(f'loading N-to-C tables and KV_arrays for {args.m1}-{args.m2}...')

    # MACRO 2
    # load the hash table and KV array for m1_m2 in N-to-C direction

    # test that m1_m2 exist in hash tables
    NC_dict_filename = f'{args.hash_dir}_hashtables/NC-{int(args.cart_resl*10)}-{int(args.ori_resl*10)}-{int(args.cart_bound)}-{args.m1}-{args.m2}-dict.bin'

    if not path.exists(NC_dict_filename):
        print(f'{args.m1}_{args.m2} NC dict doesnt exist, exitting')
        quit()

    m1_m2_NC_dict, m1_m2_NC_KV = get_m1_m2_NChash_KVs(
        args.m1,# name is full name
        args.m2,# name is full name
        kT_threshold=None,
        cart_resl=args.cart_resl,
        ori_resl=args.ori_resl,
        cart_bound=args.cart_bound,
        _table_location=args.hash_dir,
    )


    #### check if user suplied m3 and m4
    if args.m3 is not None and args.m4 is not None:
        if not utils.check_monomers_compatability_with_eachother([args.m3, args.m4]):
            print(f'{args.m3}_{args.m4} not valid dimer')
            quit()# in monomer compat
        if not utils.check_monomer_compatability_with_peptide([args.m1, args.m2, args.m3], args.m4):
            print(f'not a compatible peptide: {args.m1} {args.m2} {args.m3} {args.m4}')
            quit()

        ### test that m3_m4 exist in hash dir

        CN_dict_filename = f'{args.hash_dir}_hashtables/CN-{int(args.cart_resl*10)}-{int(args.ori_resl*10)}-{int(args.cart_bound)}-{args.m3}-{args.m4}-dict.bin'

        if not path.exists(CN_dict_filename):
            print(f'{args.m3}_{args.m4} CN dict doesnt exist, exitting')

            quit()

        IJKLs = get_closing_indecies(
            args.m3,
            args.m4,
            m1_m2_NC_dict,
            m1_m2_NC_KV,
            cart_resl=args.cart_resl,
            ori_resl=args.ori_resl,
            cart_bound=args.cart_bound,
            _table_location=args.hash_dir,
        )
        if IJKLs is None:
            print('no matches found')
            quit()

        if args.verbose: print(f'{args.m1} {args.m2} {args.m3} {args.m4}:\n{IJKLs.shape}')

        write_IJKL_HDF5s(
            args.m1,#  string -> full name of residue
            args.m2,#  string -> full name of residue
            args.m3,#       string -> full name of residue
            args.m4,#       string -> full name of residue
            IJKLs,
            CSV_directory=args.csv_dir,
            SUB_directory=args.sub_dir,
            SUB_file=args.sub_file,
            verbose=args.verbose,
        )

        quit()




    # MACRO 4
    # start looping over the compatible dimers
    # loading the C-to-N hashtbale
    # look for matches
    # if there are matches, load the C-to-N KV
    # write the IJKLs to disk
    # repeat ....
    if args.preload_tables:
        CN_dimer_hashes, CN_dimer_KVs = preload_all_tables(
            compatible_dimers,
            cart_resl=args.cart_resl,
            ori_resl=args.ori_resl,
            cart_bound=args.cart_bound,
            _table_location=args.hash_dir,
        )

    if args.verbose: print('starting loop to close...')
    for m3, m4 in compatible_dimers:

        #if args.verbose: print(f'trying {m3}-{m4}')
        if args.preload_tables:

            key = f'{m3}{m4}'
            if key not in CN_dimer_KVs: continue
            if key not in CN_dimer_hashes: continue
            IJKLs = get_closing_indecies(
                CN_dimer_hashes[f'{m3}{m4}'],
                CN_dimer_KVs[f'{m3}{m4}'],
                m1_m2_NC_dict,
                m1_m2_NC_KV,
                cart_resl=args.cart_resl,
                ori_resl=args.ori_resl,
                cart_bound=args.cart_bound,
                _table_location=args.hash_dir,
            )
        else:
            IJKLs = get_closing_indecies(
                m3,
                m4,
                m1_m2_NC_dict,
                m1_m2_NC_KV,
                cart_resl=args.cart_resl,
                ori_resl=args.ori_resl,
                cart_bound=args.cart_bound,
                _table_location=args.hash_dir,
            )


        if IJKLs is None: continue

        if args.verbose: print(f'{args.m1} {args.m2} {m3} {m4}:\n{IJKLs.shape}')

        write_IJKL_HDF5s(
            args.m1,#  string -> full name of residue
            args.m2,#  string -> full name of residue
            m3,#       string -> full name of residue
            m4,#       string -> full name of residue
            IJKLs,
            CSV_directory=args.csv_dir,
            SUB_directory=args.sub_dir,
            SUB_file=args.sub_file,
            verbose=args.verbose,
        )

    quit()
