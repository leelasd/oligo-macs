import sys
import os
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
import coarse_cluster
import setup_minimization


def test_chemotype_match(
    monomer_1,
    monomer_2,
    monomer_3,
    chemotype,
    test_inclusion=False,
):
    '''

    '''
    monomer_1_base_name, monomer_1_mirror = utils.get_base_name(monomer_1)
    monomer_2_base_name, monomer_2_mirror = utils.get_base_name(monomer_2)
    monomer_3_base_name, monomer_3_mirror = utils.get_base_name(monomer_3)

    macrocycle_full_residue_name_array = np.array(
        [monomer_1, monomer_2, monomer_3],
    )
    macrocycle_base_residue_name_array = np.array(
        [monomer_1_base_name, monomer_2_base_name, monomer_3_base_name],
    )
    macrocyle_mirror_array = np.array(
        [monomer_1_mirror, monomer_2_mirror, monomer_3_mirror]
    )
    binned_array, monomer_priorities = coarse_cluster.build_monomer_bin_array(
        macrocycle_base_residue_name_array,
    )
    # sort the arrays...
    alphabetized_binned_array, offset = coarse_cluster.alphabetize_monomer_array(
        binned_array,
        monomer_priorities,
    )

    test_chemotype = ''
    for bin in alphabetized_binned_array: test_chemotype = test_chemotype + bin


    if test_inclusion:
        for bin in chemotype:
            if bin not in test_chemotype: return False
        return True

    if test_chemotype == chemotype: return True

    return False


def load_all_m3_xyz(
    HDF5_location,#
    m1,
    m2,
):
    '''
    pre loads all mononomers xyzs into dict

    only loads monomers that are reasonable given the dimer we are building off of

    returns {'residue_base_name': (Mconf x Natoms x 3)}
    not masked by KT
    '''
    all_m3_xyzs = {}

    HDF5s = glob.iglob(f'{HDF5_location}*.hdf5')

    for HDF5 in HDF5s:
        residue_base_name = HDF5.split('/')[-1].split('.')[0]

        if not utils.check_monomer_compatability_with_peptide([m1, m2], residue_base_name):
            continue

        all_m3_xyzs[residue_base_name] = utils.load_xyzs_from_HDF5(HDF5, kT_threshold=None)

    return all_m3_xyzs

def load_KVs_and_hashes(
    all_residues,
    cart_resl=0.5,
    ori_resl=10.0,
    cart_bound=512.0,
    _table_location='/net/scratch/psalveso/ncaa_hash_output/monomer_hashtables/6kcal_1.0A_15deg/',
):
    '''
    loops over each residue in all_residue

    returns 2python dictioanry that are:
    {'monomer' : getpy_dict}
    {'monomer' : KV numpy array}

    loads the CN tables and arrays
    '''

    KV_dict = {}
    hash_dict = {}

    for residue in all_residues:
        CN_dict_name = f'{_table_location}_hashtables/CN_{int(cart_resl*10)}-{int(ori_resl*10)}-{int(cart_bound)}-{residue}'
        CN_arr_name = f'{_table_location}_KV_arrays/CN_{int(cart_resl*10)}-{int(ori_resl*10)}-{int(cart_bound)}-{residue}'

        # create and load the hash table
        CN_dict = gp.Dict(
            np.dtype('i8'),
            gp.types['byte8array1'],
            default_value=np.zeros(1, np.dtype(gp.types['byte8array1']))
        )
        CN_dict.load(f'{CN_dict_name}_dict.bin')

        # load the KV_array
        CN_sorted_values_array = np.load(f'{CN_arr_name}.npy')

        hash_dict[residue] = CN_dict
        KV_dict[residue] = CN_sorted_values_array



    return hash_dict, KV_dict

def get_m1_m2_xyzs(
    monomer_1,# name is params.residues
    monomer_2,# name is params.residues
    monomer_1_mirror=False,
    monomer_2_mirror=False,
    HDF5_directory='/home/apmoyer/Projects/NCAA-Fragment-Library/_ensembles/',
    kT_threshold=6.0,
):
    '''
    returns energy masked XYZs for monoemr 1 and monomer 2
    '''

    # get the XYYs of the two monomers
    HDF5_1 = HDF5_directory + monomer_1 + '.hdf5'
    HDF5_2 = HDF5_directory + monomer_2 + '.hdf5'

    if monomer_1_mirror:
        monomer_1_xyzs, m1_original_idx = utils.load_xyzs_from_HDF5(
            HDF5_1,
            kT_threshold=kT_threshold,
        )
        monomer_1_xyzs = np.negative(monomer_1_xyzs)
    else:
        monomer_1_xyzs, m1_original_idx = utils.load_xyzs_from_HDF5(
            HDF5_1,
            kT_threshold=kT_threshold,
        )

    if monomer_2_mirror:
        monomer_2_xyzs, m2_original_idx = utils.load_xyzs_from_HDF5(
            HDF5_2,
            kT_threshold=kT_threshold,
        )
        monomer_2_xyzs = np.negative(monomer_2_xyzs)
    else:
        monomer_2_xyzs, m2_original_idx = utils.load_xyzs_from_HDF5(
            HDF5_2,
            kT_threshold=kT_threshold,
        )

    return monomer_1_xyzs, monomer_2_xyzs, m1_original_idx, m2_original_idx

def get_aligned_monomers(
    monomer_1,# name is params.residues
    monomer_1_idx,
    monomer_2,# name is params.residues
    monomer_1_xyz,
    monomer_2_xyzs,
):
    '''
    Returns 1 set of XYZs, and N x 2 numpy array of indecies in HDF5s

    given names of both monomers
    index of monomer 1 we are using
    the single Natoms x 3 coords of monomer 1
    all Mconf x Natoms x 3 coords of monomer 2
    '''
    monomer_1_xyzs = monomer_1_xyz[np.newaxis,:,:]

    # get the cartesian product of indecies to do the alignment
    all_conformer_pair_ijs = utils.numba_product(
        np.arange(monomer_1_xyzs.shape[0]),
        np.arange(monomer_2_xyzs.shape[0]),
    )

    # now i need to make arrays that hold the XYZs to be aligned
    tiled_monomer_1_xyzs = np.empty(
        [all_conformer_pair_ijs.shape[0], monomer_1_xyzs.shape[1], monomer_1_xyzs.shape[2]]
    )
    tiled_monomer_2_xyzs = np.empty(
        [all_conformer_pair_ijs.shape[0], monomer_2_xyzs.shape[1], monomer_2_xyzs.shape[2]]
    )

    for i, ij in enumerate(all_conformer_pair_ijs):
        tiled_monomer_1_xyzs[i] = monomer_1_xyzs[ij[0]]
        tiled_monomer_2_xyzs[i] = monomer_2_xyzs[ij[1]]

    del all_conformer_pair_ijs
    del monomer_1_xyzs
    del monomer_2_xyzs

    # now I need to align ttiled_monomer_2[i] onto tiled_monomer_1[i]
    monomer_1_upper_idx = params.residue_params[monomer_1]['upper_connect_indices']
    monomer_2_lower_idx = params.residue_params[monomer_2]['lower_connect_indices']

    # these are now hard coded becuase of how MConf x 6atoms x 3 XYZs matricies
    #print(monomer_1_upper_idx)
    #print(monomer_2_lower_idx)

    # now align N-term (lower) of monomer_2 onto the C-term (upper) of monomer 1
    aligned_monomer_2_xyzs = nerf.align(
        tiled_monomer_1_xyzs,# reference
        tiled_monomer_2_xyzs,# moving
        mapping=(
            monomer_1_upper_idx, monomer_2_lower_idx
        ),# which atoms in reference get aligned to which atoms in moving
    )

    del tiled_monomer_2_xyzs

    return aligned_monomer_2_xyzs

def get_dimer_hash_and_array(
    monomer_1_xyz,# 3 x 3 of just the lowers
    monomer_1_name,
    monomer_2_xyzs,
    monomer_2_name,
    monomer_2_unmaksed_idx=None,
    cart_resl=0.5,
    ori_resl=10.0,
    cart_bound=512.0,
):
    '''
    Given XYZs and names for two fragments,

    the unmaked indecies for monomer 2 in the HDF5s

    and paramters for the hash function

    The XYZs are already mirrored at this point

    XYZs here are Mconformers x 3atoms x 3


    returns the keys for the relative transform from:
        Lower of monomer_1 to upper of monomer_2
        This is equivalent to NC bins
    '''
    monomer_1_xyzs = np.empty_like(monomer_2_xyzs)
    for i in range(monomer_1_xyzs.shape[0]):
        monomer_1_xyzs[i,:,:] = monomer_1_xyz

    #print(f'shape of monomer_1_xyz {monomer_1_xyz.shape}')
    #print(f'shape of UPPERS {monomer_2_xyzs.shape}')
    #print(f'shape of LOWERS {monomer_1_xyzs.shape}')

    hash_function = xbin.XformBinner(
        cart_resl=cart_resl,
        ori_resl=ori_resl,
        cart_bound=cart_bound,
    )

    LOWER_XFORM = homog.hstub(
        monomer_1_xyzs[:,0,:],
        monomer_1_xyzs[:,1,:],
        monomer_1_xyzs[:,2,:],
    )
    UPPER_XFORM = homog.hstub(
        monomer_2_xyzs[:,0,:],
        monomer_2_xyzs[:,1,:],
        monomer_2_xyzs[:,2,:],
    )
    RT_NC = np.linalg.inv(LOWER_XFORM)@UPPER_XFORM


    # delete things not needed here
    del UPPER_XFORM
    del LOWER_XFORM
    del monomer_1_xyzs
    del monomer_2_xyzs

    NC_bin_array = hash_function.get_bin_index(RT_NC)

    del RT_NC

    #NC_index_array = np.arange(NC_bin_array.shape[0, dtype=np.dtype('i8'))
    NC_bin_index_array = np.column_stack(
        (
            NC_bin_array,
            monomer_2_unmaksed_idx,
        )
    ).view(gp.types['byte8array2'])

    #del NC_index_array

    # create data structure to hold unique KVs
    NC_rif_set = gp.Set(gp.types['byte8array2'])

    # add KV into the above data structure
    NC_rif_set.add(NC_bin_index_array)

    del NC_bin_index_array

    # return unique KV as list
    NC_rif_array = NC_rif_set.items().view({'names':['keys', 'values'], 'formats':['i8', 'i8']})

    # sort the KV by K
    NC_sorted_array = np.sort(NC_rif_array, order='keys')

    del NC_rif_array

    # great arrays of just K and V from sorted arrays
    NC_sorted_keys_array = NC_sorted_array['keys']
    NC_sorted_values_array = NC_sorted_array['values']

    # get the unique set of K, start positions, and range of K in sorted arrays
    NC_unique_array, NC_start_index_array, NC_range_array = np.unique(
        NC_sorted_keys_array,
        return_index=True,
        return_counts=True,
    )

    del NC_sorted_keys_array

    # get end index array for both NC and CN
    NC_end_index_array = NC_start_index_array + NC_range_array

    # get start_end index array (i.e. slices)
    NC_start_end_index_array = np.column_stack(
        (
            NC_start_index_array.astype(np.dtype('u4')),
            NC_end_index_array.astype(np.dtype('u4'))
        )
    )

    del NC_start_index_array
    del NC_range_array
    del NC_end_index_array

    # convert start end index arrays to different data type
    NC_start_end_index_array = NC_start_end_index_array.view(gp.types['byte8array1'])

    # create the dicitoanres that wil hold K:V,
    # where K is garbled transform and V is the start-end index of sorted array
    NC_dict = gp.Dict(
        np.dtype('i8'),
        gp.types['byte8array1'],
        default_value=np.zeros(1, np.dtype(gp.types['byte8array1'])),
    )

    # fill the about dictionaries with repsective K and V for both NC and CN
    NC_dict[NC_unique_array] = NC_start_end_index_array

    # return the hashtable, and the KV array for the dimer
    return NC_dict, NC_sorted_values_array


def get_closing_indecies(
    CN_monomer_name,
    CN_dict,# monomer hash table
    CN_sorted_values_array,# monomer KV array
    NC_dict,
    NC_sorted_values_array,
):
    '''
    Given a name of the hash table to load, and the bined transforms of the dimers

    Currently:

        confomrer indicies for closures:

        [NC_conformer_i, CN_conformer_j]
    '''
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

    # get the actual arrays of the fragment indesices from the slices
    CN_slices_array = [CN_sorted_values_array[slice_] for slice_ in CN_slices]
    NC_slices_array = [NC_sorted_values_array[slice_] for slice_ in NC_slices]

    # get the indecies for the conformers
    macrocycle_set = gp.Set(gp.types['byte8array1'])
    for i in range(len(NC_slices_array)):
        macrocycles = utils.numba_product(NC_slices_array[i], CN_slices_array[i])
        macrocycles = macrocycles.flatten().view(gp.types['byte8array1'])
        macrocycle_set.add(macrocycles)

    return macrocycle_set.items().view(np.int32).reshape(-1, 2)

def build_macrocycles_from_xyzs(
    monomer_1,#           string -> full name of residue
    monomer_2,#           string -> full name of residue
    monomer_3,#           string -> full name of residue
    monomer_1_idx,
    macrocycle_ijs,#    i is index on m2, j is indec on m3
    PNG_directory='/net/scratch/psalveso/ncaa_hash_output/3mer_xyz_hash/PNG/',
    PDB_directory='/net/scratch/psalveso/ncaa_hash_output/3mer_xyz_hash/PDB/',
    CSV_directory='/net/scratch/psalveso/ncaa_hash_output/3mer_xyz_hash/CSV/',
    SUB_directory='0',
    SUB_file='1',
    verbose=False,
):
    '''
    THIS ONE JUST WRITES THE I J K indecies of the clisrue to a csv file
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

    # i need to also alphabetize the indecies, and save those to a different file
    # monomer_1_idx will be a number
    # m2 and m3 will be an array of numbers1
    #print(f'all m1: {monomer_1_idx}')
    #print(f'all m2: {macrocycle_ijs[:,0]}')
    #print(f'all m3: {macrocycle_ijs[:,-1]}')

    m1_idx = np.empty_like(macrocycle_ijs[:,0])
    m2_idx = np.empty_like(m1_idx)
    m3_idx = np.empty_like(m1_idx)

    #print(m1_idx.shape)
    for i, ij in enumerate(macrocycle_ijs):
        #print(f'monomer 1 idx {monomer_1_idx}')
        #print(f'monomer 2 idx {macrocycle_ijs[i,0]}')
        #print(f'monomer 3 idx {macrocycle_ijs[i,-1]}')
        m1_idx[i] = monomer_1_idx
        m2_idx[i] = ij[0]
        m3_idx[i] = ij[-1]

    macrocycle_full_residue_name_array = np.array(
        [monomer_1, monomer_2, monomer_3],
    )
    macrocycle_base_residue_name_array = np.array(
        [monomer_1_base_name, monomer_2_base_name, monomer_3_base_name],
    )
    macrocyle_mirror_array = np.array(
        [monomer_1_mirror, monomer_2_mirror, monomer_3_mirror]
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
    unsorted_index_array = [m1_idx, m2_idx, m3_idx]

    sorted_index_array = coarse_cluster.sort_xyzs_array(
        unsorted_index_array,
        offset,
    )
    #print(sorted_index_array)

    # prealocate the numpy array to hold everything
    sorted_IJKs = np.empty(
        (sorted_index_array[0].shape[0], 3),
        dtype=np.int64,
    )


    for i, idxs in enumerate(sorted_index_array):
        sorted_IJKs[:, i] = idxs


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

    # old, saving CSVs to disk
    #with open(f'{CSV_directory}{chemotype_dir_name}/{SUB_directory}/{name}_{SUB_file}.csv', 'a') as f:
    #    for conformer in range(sorted_IJKs.shape[0]):
    #        string = ''
    #        for res in sorted_index_array:
    #            string = string + f'{res[conformer]} '
    #        f.write(f'{string[:-1]}\n')

    if os.path.isfile(f'{CSV_directory}{chemotype_dir_name}/{SUB_directory}/{name}_{SUB_file}.hdf5'):
        if verbose: print(f'{name} HDF5 already exists...\n')
        # HDF5 already made, resize and add to it
        with h5py.File(f'{CSV_directory}{chemotype_dir_name}/{SUB_directory}/{name}_{SUB_file}.hdf5', 'r') as f:
            sorted_IJKs = np.concatenate([f['ijkl'][:], sorted_IJKs])
            sorted_IJKs = np.unique(
                sorted_IJKs,
                axis=0,
            )
    else:
        if verbose: print(f'creating {name}...\n')
        pass

    with h5py.File(f'{CSV_directory}{chemotype_dir_name}/{SUB_directory}/{name}_{SUB_file}.hdf5', 'w') as f:
        IJKLs_dataset = f.create_dataset('ijkl', data=sorted_IJKs)

def get_arguments(
    *argv,
):
    '''
    Returns the argument parser, given all of the command line stuff
    '''

    parser = argparse.ArgumentParser(
        description="Builds heteropolymeric 3mers using hash tables",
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
        '-hash_dir',
        action='store',
        required=False,
        type=str,
        default='/net/scratch/psalveso/ncaa_hash_output/monomer_hashtables/6kcal_1.0A_15deg/',
        help="Path to the hashtables. This is the parent directory which contains _hashtables/ and _KV_arrays/ ",
    )

    parser.add_argument(
        '-hdf5_dir',
        action='store',
        required=False,
        type=str,
        default='/net/scratch/psalveso/ncaa_hash_output/HDF5_2/',
        help="Path to the all of the HDF5s in which monomers are located",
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
        '-kT',
        action='store',
        required=False,
        type=float,
        default=6.0,
        help="energy threshold, in kT, above which monomers will not be included while building dimers",
    )

    parser.add_argument(
        '--verbose',
        action='store_true',
        dest='verbose',
        help="tells program to combine all of the sub HDF5s into one and then cluster",
    )

    parser.add_argument(
        '-csv_dir',
        action='store',
        required=False,
        type=str,
        default='/net/scratch/psalveso/ncaa_hash_output/3mer_xyz_hash_pre_min_6/CSV/',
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
        '-chemotype',
        action='store',
        required=False,
        type=str,
        default=None,
        help="trimer chemotyupe to sample closures for. (defualt None)",
    )

    parser.add_argument(
        '-chemotypes',
        action='store',
        required=False,
        type=str,
        default=None,
        help="non alphabetized chemotypes that must be present",
    )



    parser.set_defaults(verbose=False)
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

    # get the XYZs here for m1 and m2 (masked by KT), and their unmasked indecies
    monomer_1_xyzs, monomer_2_xyzs, m1_original_idx, m2_original_idx = get_m1_m2_xyzs(
        monomer_1_base_name,# name is params.residues
        monomer_2_base_name,# name is params.residues
        monomer_1_mirror,
        monomer_2_mirror,
        HDF5_directory=args.hdf5_dir,
        kT_threshold=args.kT,
    )
    # these are mirrored properly, depending on the input names


    # now load all KV_arrays as {monomer : KV numpy array}:
    # now load all hashtables as {monomer: getpy_dict}
    # these are so small no need to worry about pruning by checmial compatibility
    all_hashtables, all_KVs = load_KVs_and_hashes(
        utils.all_residues,
        cart_resl=args.cart_resl,
        ori_resl=args.ori_resl,
        cart_bound=args.cart_bound,
        _table_location=args.hash_dir,
    )

    # now grab all XYZs for m3 as {'residue_base_name' : (M,N,3) nparray}
    # THESE ARE NOT MIRRORED
    all_monomer_3_xyzs = load_all_m3_xyz(args.hdf5_dir, args.m1, args.m2)

    # MACRO 2:
    # now start looping over m1_i confomers and getting the hash tables
    for monomer_1_idx in range(monomer_1_xyzs.shape[0]):

        # store the actualy index of monomer_1
        unmaked_monomer_1_idx = m1_original_idx[monomer_1_idx]

    # now i need to align all M2 to m1_i, just the lowers here....
    # no longer need HDF% indicies pairs.. cause they are in mem now
        monomer_2_xyzs_aligned = get_aligned_monomers(
            monomer_1_base_name,# name is params.residues
            monomer_1_idx,
            monomer_2_base_name,# name is params.residues
            monomer_1_xyzs[monomer_1_idx,:,:],# just the single conformer
            monomer_2_xyzs,
        )
        #print(f'shape of monomer 1 : {monomer_1_xyzs.shape}')
        #print(f'shape of unaligned : {monomer_2_xyzs.shape}')
        #print(f'shape of aligned   : {monomer_2_xyzs_aligned.shape}')


    # tesitng buidling the alignmetn of m2 onto m1_i
        #utils.test_build_molecule(
        #    monomer_1_xyzs[monomer_1_idx,:,:],
        #    params.residue_params[monomer_1_base_name]['atoms'],
        #    name=f'm1_{monomer_1_base_name}_{monomer_1_idx}',
        #)
        #utils.test_build_molecule(
        #    monomer_2_xyzs_aligned[100,:,:],
        #    params.residue_params[monomer_2_base_name]['atoms'],
        #    name=f'{monomer_1_base_name}_100',
        #)
        #utils.test_build_molecule(
        #    monomer_2_xyzs_aligned[10,:,:],
        #    params.residue_params[monomer_2_base_name]['atoms'],
        #    name=f'{monomer_1_base_name}_10',
        #)
        #quit()

    # now construct the hash table from the LOWER of M1 to UPPER of M2
        monomer_1_lower_idx = params.residue_params[monomer_1_base_name]['lower_connect_indices']
        monomer_2_upper_idx = params.residue_params[monomer_2_base_name]['upper_connect_indices']

        #print(monomer_1_lower_idx)
        #print(monomer_2_upper_idx)
        dimer_lower_to_upper_hash, dimer_lower_to_upper_KV = get_dimer_hash_and_array(
            monomer_1_xyzs[monomer_1_idx,monomer_1_lower_idx,:],
            monomer_1_base_name,
            monomer_2_xyzs_aligned[:,monomer_2_upper_idx,:],
            monomer_2_base_name,
            monomer_2_unmaksed_idx=m2_original_idx,
            cart_resl=args.cart_resl,
            ori_resl=args.ori_resl,
            cart_bound=args.cart_bound,
        )
        if args.verbose: print(f'shape of dimer KV array 1: {dimer_lower_to_upper_KV.shape}')

        # here the KV array points to the UNMASKED index in the HDF5 for monomer 2



        #print(dimer_lower_to_upper_KV)
    # now start looping over M3s
        for monomer_3 in utils.all_residues:
    # skip monomers that are not compatible
            if not utils.check_monomer_compatability_with_peptide([args.m1, args.m2], monomer_3):
                #if args.verbose: print(f'{monomer_3} not compatable')
                continue

            if args.chemotype is not None:
                #### get chemotype of the bin....
                if not test_chemotype_match(args.m1, args.m2, monomer_3, args.chemotype): continue

            if args.chemotypes is not None:
                if not test_chemotype_match(args.m1, args.m2, monomer_3, args.chemotype, test_inclusion=True): continue

    # now look for closures with m3 for this specific set of dimers
            macrocycle_ijs = get_closing_indecies(
                monomer_3,
                all_hashtables[monomer_3],#     monomer 3 hash table
                all_KVs[monomer_3],#            monomer 3 KV array
                dimer_lower_to_upper_hash,
                dimer_lower_to_upper_KV,
            )

            if macrocycle_ijs is None:
                continue

            if args.verbose: print(f'{args.m1} {args.m2} {monomer_3} : {macrocycle_ijs.shape}')

    # if we are compatible, we need to mirror the XYZs for monomer3
    # if we are compatible, first load all XYZs of m3 (not masked by energy)
            monomer_3_base_name, monomer_3_mirror = utils.get_base_name(monomer_3)

            if monomer_3_mirror:
                monomer_3_xyzs = np.negative(
                    all_monomer_3_xyzs[monomer_3_base_name],
                )
            else:
                monomer_3_xyzs = all_monomer_3_xyzs[monomer_3_base_name]

    ## MACRO 4:
    ##   write teh IJKs to disk
            build_macrocycles_from_xyzs(
                args.m1,#           string -> full name of residue
                args.m2,#           string -> full name of residue
                monomer_3,#         string -> full name of residue
                unmaked_monomer_1_idx,
                macrocycle_ijs,
                CSV_directory=args.csv_dir,
                SUB_directory=args.sub_dir,
                SUB_file=args.sub_file,
                verbose=args.verbose,
            )
