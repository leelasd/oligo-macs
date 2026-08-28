import sys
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


def get_monomers(
    monomer_1,# name is params.residues
    monomer_2,# name is params.residues
    monomer_1_mirror=False,
    monomer_2_mirror=False,
    HDF5_directory='/home/apmoyer/Projects/NCAA-Fragment-Library/_ensembles/',
    kT_threshold=6.0,
):
    '''
    just laods the monomers, does NO aligning
    '''


    # get the XYYs of the two monomers
    HDF5_1 = HDF5_directory + monomer_1 + '.hdf5'
    HDF5_2 = HDF5_directory + monomer_2 + '.hdf5'

    if monomer_1_mirror:
        monomer_1_xyzs, monomer_1_idx = utils.load_xyzs_UPPER_LOWER_from_HDF5(
            monomer_1,
            HDF5_1,
            kT_threshold=kT_threshold,
        )
        monomer_1_xyzs = np.negative(monomer_1_xyzs)
    else:
        monomer_1_xyzs, monomer_1_idx = utils.load_xyzs_UPPER_LOWER_from_HDF5(
            monomer_1,
            HDF5_1,
            kT_threshold=kT_threshold,
        )

    if monomer_2_mirror:
        monomer_2_xyzs, monomer_2_idx = utils.load_xyzs_UPPER_LOWER_from_HDF5(
            monomer_2,
            HDF5_2,
            kT_threshold=kT_threshold,
        )
        monomer_2_xyzs = np.negative(monomer_2_xyzs)
    else:
        monomer_2_xyzs, monomer_2_idx = utils.load_xyzs_UPPER_LOWER_from_HDF5(
            monomer_2,
            HDF5_2,
            kT_threshold=kT_threshold,
        )

    # ensure that we can hold a uint32 worth of conformers...
    assert np.amax(monomer_1_idx) < (2 ** 32)
    assert np.amax(monomer_2_idx) < (2 ** 32)

    # get the cartesian product of HDF5 indiceis, this is to be returned
    HDF5_indecies_pairs = utils.numba_product_uint32(
        monomer_1_idx,
        monomer_2_idx
    )


    return monomer_1_xyzs, monomer_2_xyzs, HDF5_indecies_pairs


def align_monomer2_to_monomer1(
    monomer_1,# name is params.residues
    monomer_1_idx,
    monomer_2,# name is params.residues
    monomer_1_xyz,
    monomer_2_xyzs,
):
    '''
    Returns 2 sets of XYZs
        the lowers of monomer_1
        the uppers of monomer_2
            where monomer_2 lowers were aligned to M1_uppers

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

    # now align N-term (lower) of monomer_2 onto the C-term (upper) of monomer 1
    aligned_monomer_2_xyzs = nerf.align(
        tiled_monomer_1_xyzs,# reference
        tiled_monomer_2_xyzs,# moving
        mapping=(
            [3, 4, 5], [0, 1, 2]
        ),# which atoms in reference get aligned to which atoms in moving
    )


    return tiled_monomer_1_xyzs[:,:3,:], aligned_monomer_2_xyzs[:,3:,:]

def get_dimer_bins(
    monomer_1_xyzs,
    monomer_2_xyzs,
    cart_resl=0.5,
    ori_resl=10.0,
    cart_bound=512.0,
):
    '''
    Given XYZs and names for two fragments, and paramters for the hash function

    The XYZs are already mirrored at this point

    XYZs here are Mconformers x 3atoms x 3


    returns the keys for the relative transform from:
        Lower of monomer_1 to upper of monomer_2
        This is equivalent to NC bins
    '''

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

    return hash_function.get_bin_index(RT_NC)


def make_dimer_hash_and_array(
    NC_bin_array,
    HDF5_idx_pairs,
    cart_resl=0.5,
    ori_resl=10.0,
    cart_bound=512.0,
    label='NC',
    out_path='/home/psalveso/projects/NCAA_hash_fragments/_hashtables/gen4/dimers/',
    monomer_1_name=None,
    monomer_2_name=None,
    verbose=False,
):
    '''
    Given XYZs and names for two fragments, and paramters for the hash function

    The XYZs are already mirrored at this point

    XYZs here are Mconformers x 3atoms x 3


    returns the keys for the relative transform from:
        Lower of monomer_1 to upper of monomer_2
        This is equivalent to NC bins
    '''
    if out_path[-1] != '/':
        out_path = out_path + '/'

    i8_u4_u4 = np.dtype([('keys', np.int64), ('values_i', np.uint32), ('values_j', np.uint32)])
    NC_bin_index_array = np.empty(HDF5_idx_pairs.shape[0], dtype=i8_u4_u4)

    NC_bin_index_array['keys'] = NC_bin_array
    NC_bin_index_array['values_i'] = HDF5_idx_pairs[:,0]
    NC_bin_index_array['values_j'] = HDF5_idx_pairs[:,-1]

    # sort the KV by K
    NC_sorted_array = np.sort(NC_bin_index_array, order='keys')
    #print(f'shape of NC_corted_array: {NC_sorted_array.shape}')
    #print(f'first 2 KVs of NC_sorted: {NC_sorted_array[:2]}')

    del NC_bin_index_array
    if verbose: print('made sorted_array')

    # great arrays of just K and V from sorted arrays
    NC_sorted_keys_array = NC_sorted_array['keys']
    NC_sorted_values_i_array = NC_sorted_array['values_i']
    NC_sorted_values_j_array = NC_sorted_array['values_j']


    del NC_sorted_array
    if verbose: print('made I and J arrarys')
    ################ testing #############
    #print(NC_sorted_keys_array.dtype)
    #print(NC_sorted_values_i_array.dtype)
    #print(NC_sorted_values_j_array.dtype)
    #print(NC_sorted_keys_array[:10])
    #print(NC_sorted_values_i_array[:10])
    #print(NC_sorted_values_j_array[:10])

    # create the KV_array here
    sorted_IJ_KV_array = np.column_stack(
        (
            NC_sorted_values_i_array,
            NC_sorted_values_j_array,
        )
    )

    del NC_sorted_values_i_array
    del NC_sorted_values_j_array
    if verbose: print('column stacked the arrays')
    ###### SAVE THE KV HERE AND DELETE
    #print(f'shape of soreted IJ array: {sorted_IJ_KV_array.shape}')
    #print(f'first 2 items of IJ array: {sorted_IJ_KV_array[:2]}')
    # dump the sorted arrays to be used later for NC and CN
    np.save(
        f'{out_path}_KV_arrays/{label}-{int(cart_resl*10)}-{int(ori_resl*10)}-{int(cart_bound)}-{monomer_1_name}-{monomer_2_name}',
        sorted_IJ_KV_array,
    )
    del sorted_IJ_KV_array

    if verbose: print('saved KV array')

    # get the unique set of K, start positions, and range of K in sorted arrays
    NC_unique_array, NC_start_index_array, NC_range_array = np.unique(
        NC_sorted_keys_array,
        return_index=True,
        return_counts=True,
    )

    del NC_sorted_keys_array
    if verbose: print('made unique arrays')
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
    if verbose: print('made start end array')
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

    if verbose: print('made dict')
    # return the hashtable, and the KV array for the dimer

    # here i need to save
    # dump the dictinaries to files to be used later NC and CN
    NC_dict.dump(
        f'{out_path}_hashtables/{label}-{int(cart_resl*10)}-{int(ori_resl*10)}-{int(cart_bound)}-{monomer_1_name}-{monomer_2_name}-dict.bin'
    )
    if verbose: print('saved dict')


def get_arguments(
    *argv,
):
    '''
    Returns the argument parser, given all of the command line stuff
    '''

    parser = argparse.ArgumentParser(
        description="Builds NC and CN hash tables of dimers",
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
        default='/net/scratch/psalveso/ncaa_hash_output/dimer_hashtables/1_kcal/',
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
        default=1.0,
        help="energy threshold, in kcal/mol, above which monomers will not be included while building dimers",
    )

    parser.add_argument(
        '--verbose',
        action='store_true',
        dest='verbose',
        help="tells program to combine all of the sub HDF5s into one and then cluster",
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
    #   get dimers aligned from two monomers

    # TODO check monomer compatability
    if not utils.check_monomers_compatability_with_eachother([args.m1, args.m2]):
        print(f'{args.m1}_{args.m2} not valid dimer')
        quit()


    monomer_1_base_name, monomer_1_mirror = utils.get_base_name(args.m1)
    monomer_2_base_name, monomer_2_mirror = utils.get_base_name(args.m2)

    if args.verbose: print(f'loading monomers...')
    monomer_1_xyzs, monomer_2_xyzs, HDF5_indecies_pairs = get_monomers(
        monomer_1_base_name,# name in params.residues
        monomer_2_base_name,# name in params.residues
        monomer_1_mirror=monomer_1_mirror,# do we need to mirror the XYZs of monomer 1
        monomer_2_mirror=monomer_2_mirror,# do we need to mirror the XYZs of monomer 2
        kT_threshold=args.kT,# threshold above which monomers will not be considered
        HDF5_directory=args.hdf5_dir,
    )
    if args.verbose: print(f'shape xyzs monomer 1: {monomer_1_xyzs.shape}')
    if args.verbose: print(f'shape xyzs monomer 2: {monomer_2_xyzs.shape}')
    if args.verbose: print(f'shape of tiled HDF5 idx pairs: {HDF5_indecies_pairs.shape}')


    # MACRO 2
    # pre allocate the 2 numpy arrays for the NC and CN bins pre sorted
    NC_bins = np.empty(
        (monomer_1_xyzs.shape[0]*monomer_2_xyzs.shape[0],),
        dtype=np.int64,
    )
    CN_bins = np.empty(
        (monomer_1_xyzs.shape[0]*monomer_2_xyzs.shape[0],),
        dtype=np.int64,
    )

    if args.verbose: print(f'made NC and CN empty bins {NC_bins.shape}')

    # MACRO 3
    # start looping over M confomers of m1, align to m2, hash etc etc
    for monomer_1_idx in range(monomer_1_xyzs.shape[0]):
        current = monomer_1_idx * monomer_2_xyzs.shape[0]
        #tqdm.tqdm.write(f'{current}')
        tiled_monomer_1_xyzs, monomer_2_xyzs_aligned = align_monomer2_to_monomer1(
            monomer_1_base_name,# name is params.residues
            monomer_1_idx,
            monomer_2_base_name,# name is params.residues
            monomer_1_xyzs[monomer_1_idx,:,:],# just the single conformer
            monomer_2_xyzs,
        )

        # get the uppers and lower
        # now I need to align ttiled_monomer_2[i] onto tiled_monomer_1[i]
        monomer_1_lower_idx = params.residue_params[monomer_1_base_name]['lower_connect_indices']
        monomer_2_upper_idx = params.residue_params[monomer_2_base_name]['upper_connect_indices']

        # set the stride to the bins we calcualted after the alignment
        NC_bins[current:current+monomer_2_xyzs.shape[0]] = get_dimer_bins(
            tiled_monomer_1_xyzs,
            monomer_2_xyzs_aligned,
            cart_resl=args.cart_resl,
            ori_resl=args.ori_resl,
            cart_bound=args.cart_bound,
        )

        CN_bins[current:current+monomer_2_xyzs.shape[0]] = get_dimer_bins(
            monomer_2_xyzs_aligned,
            tiled_monomer_1_xyzs,
            cart_resl=args.cart_resl,
            ori_resl=args.ori_resl,
            cart_bound=args.cart_bound,
        )

    # once the NC_bins and CN_bins have been populated,
    # save the arrays now
    make_dimer_hash_and_array(
        NC_bins,
        HDF5_indecies_pairs,
        monomer_1_name=args.m1,
        monomer_2_name=args.m2,
        cart_resl=args.cart_resl,
        ori_resl=args.ori_resl,
        cart_bound=args.cart_bound,
        label='NC',
        out_path=args.hash_dir,
        verbose=args.verbose,
    )

    make_dimer_hash_and_array(
        CN_bins,
        HDF5_indecies_pairs,
        monomer_1_name=args.m1,
        monomer_2_name=args.m2,
        cart_resl=args.cart_resl,
        ori_resl=args.ori_resl,
        cart_bound=args.cart_bound,
        label='CN',
        out_path=args.hash_dir,
        verbose=args.verbose,
    )
