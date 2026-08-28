import sys
import argparse
import getpy as gp
import numpy as np
import h5py
import homog
import xbin
import glob

import os

from params import residue_params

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

def _make_NC_CN_hash(
    LOWER,
    UPPER,
    cart_resl,
    ori_resl,
    fragment_name,
    HDF5_conformer_indicies=None,# dtype=np.dtype('i8')
    out_path='/home/psalveso/projects/NCAA_hash_fragments/_hashtables/',
    cart_bound=512.0,
):
    '''
    Given the XYZs matrix, and the bounds for the hash funcitons,
    Hashes the relative transform from N->C and C->N, and writes the files to disk

    LOWER is the (Nx3x3) numpy matrix for C O N for the N term residue
    UPPER is the (Nx3x3) numpy matric for C O N for the C term residue
    '''

    # enure that the outpath has a / in it
    if out_path[-1] != '/':
        out_path = out_path+'/'

    # make the hash function:
    hash_funciton = xbin.XformBinner(
        cart_resl=cart_resl,
        ori_resl=ori_resl,
        cart_bound=cart_bound,
    )

    # get the transforms
    LOWER_XFORM = homog.hstub(
        LOWER[:,0,:],
        LOWER[:,1,:],
        LOWER[:,2,:],
    )

    UPPER_XFORM = homog.hstub(
        UPPER[:,0,:],
        UPPER[:,1,:],
        UPPER[:,2,:],
    )
    RT_NC = np.linalg.inv(LOWER_XFORM)@UPPER_XFORM
    RT_CN = np.linalg.inv(UPPER_XFORM)@LOWER_XFORM

    # make the K for NC and CN
    NC_bin_array = hash_funciton.get_bin_index(RT_NC)
    CN_bin_array = hash_funciton.get_bin_index(RT_CN)


    # get V for both NC and CN
    # this is probably redundant as both should be identical
    # however making two unique to avoid issues with references
    if HDF5_conformer_indicies is None:
        NC_index_array = np.arange(len(NC_bin_array), dtype=np.dtype('i8'))
        CN_index_array = np.arange(len(CN_bin_array), dtype=np.dtype('i8'))
    else:
        NC_index_array = np.copy(HDF5_conformer_indicies)
        CN_index_array = np.copy(HDF5_conformer_indicies)

    # make KV for NC and CN
    NC_bin_index_array = np.column_stack((NC_bin_array, NC_index_array)).view(gp.types['byte8array2'])
    CN_bin_index_array = np.column_stack((CN_bin_array, CN_index_array)).view(gp.types['byte8array2'])

    # create data structure to hold unique KVs for both NC and CN
    NC_rif_set = gp.Set(gp.types['byte8array2'])
    CN_rif_set = gp.Set(gp.types['byte8array2'])

    # add KV into the above data structure for both NC and CN
    NC_rif_set.add(NC_bin_index_array)
    CN_rif_set.add(CN_bin_index_array)

    # return unique KV as list for both NC and CN
    NC_rif_array = NC_rif_set.items().view({'names':['keys', 'values'], 'formats':['i8', 'i8']})
    CN_rif_array = CN_rif_set.items().view({'names':['keys', 'values'], 'formats':['i8', 'i8']})

    # sort the KV by K for both NC and CN
    NC_sorted_array = np.sort(NC_rif_array, order='keys')
    CN_sorted_array = np.sort(CN_rif_array, order='keys')

    # great arrays of just K and V from sorted arrays for both NC and CN
    NC_sorted_keys_array = NC_sorted_array['keys']
    CN_sorted_keys_array = CN_sorted_array['keys']
    NC_sorted_values_array = NC_sorted_array['values']
    CN_sorted_values_array = CN_sorted_array['values']

    # get the unique set of K, start positions, and range of K in sorted arrays for both NC and CN
    NC_unique_array, NC_start_index_array, NC_range_array = np.unique(
        NC_sorted_keys_array,
        return_index=True,
        return_counts=True,
    )
    CN_unique_array, CN_start_index_array, CN_range_array = np.unique(
        CN_sorted_keys_array,
        return_index=True,
        return_counts=True,
    )

    # get end index array for both NC and CN
    NC_end_index_array = NC_start_index_array + NC_range_array
    CN_end_index_array = CN_start_index_array + CN_range_array

    # get start_end index array (i.e. slices) for both NC and CN
    NC_start_end_index_array = np.column_stack(
        (
            NC_start_index_array.astype(np.dtype('u4')),
            NC_end_index_array.astype(np.dtype('u4'))
        )
    )
    CN_start_end_index_array = np.column_stack(
        (
            CN_start_index_array.astype(np.dtype('u4')),
            CN_end_index_array.astype(np.dtype('u4'))
        )
    )

    # convert start end index arrays to different data type for both NC and CN
    NC_start_end_index_array = NC_start_end_index_array.view(gp.types['byte8array1'])
    CN_start_end_index_array = CN_start_end_index_array.view(gp.types['byte8array1'])

    # create the dicitoanres that wil hold K:V, where K is garbled transform and V is the start-end index of sorted
    # arrays for both NC and CN
    NC_dict = gp.Dict(
        np.dtype('i8'),
        gp.types['byte8array1'],
        default_value=np.zeros(1, np.dtype(gp.types['byte8array1'])),
    )
    CN_dict = gp.Dict(
        np.dtype('i8'),
        gp.types['byte8array1'],
        default_value=np.zeros(1, np.dtype(gp.types['byte8array1'])),
    )

    # fill the about dictionaries with repsective K and V for both NC and CN
    NC_dict[NC_unique_array] = NC_start_end_index_array
    CN_dict[CN_unique_array] = CN_start_end_index_array

    # dump the dictinaries to files to be used later NC and CN
    NC_dict.dump(
        f'{out_path}_hashtables/NC_{int(cart_resl*10)}-{int(ori_resl*10)}-{int(cart_bound)}-{fragment_name}_dict.bin'
    )
    CN_dict.dump(
        f'{out_path}_hashtables/CN_{int(cart_resl*10)}-{int(ori_resl*10)}-{int(cart_bound)}-{fragment_name}_dict.bin'
    )
    # dump the sorted arrays to be used later for NC and CN
    np.save(
        f'{out_path}_KV_arrays/NC_{int(cart_resl*10)}-{int(ori_resl*10)}-{int(cart_bound)}-{fragment_name}',
        NC_sorted_values_array,
    )
    np.save(
        f'{out_path}_KV_arrays/CN_{int(cart_resl*10)}-{int(ori_resl*10)}-{int(cart_bound)}-{fragment_name}',
        CN_sorted_values_array,
    )

def hash_monomers_xyzs(
    HDF5_file,
    cart_resl,
    ori_resl,
    out_path='/home/psalveso/projects/NCAA_hash_fragments/_hashtables/gen2/monomers',
    kT_threshold=6.0,
):
    """
    ***ONLY OPERATES ON MONOMER HDF5 FILES***

    Given a name for an HDF5 file, and paramters for the hash function

    -loads the HDF5 for the MONOMER,
    -grabs the xyz out of that HDF5 file for conformers that are below the kT threshold
    -then calls make_NC_CN_hash to build the hash tables
    -then determines if we need to invert the MONOMER
    -if so, inverts the xyz and makes the mirrored hash tables
    """
    residue_name = HDF5_file.split('/')[-1].split('.')[0]
    lower_idx = residue_params[residue_name]['lower_connect_indices']
    upper_idx = residue_params[residue_name]['upper_connect_indices']


    with h5py.File(f'{HDF5_file}', 'r') as f:
        #print(f'hashing {HDF5_file}...')
            conformer_idx_mask = f['values'] - np.min(f['values']) <= kT_threshold
            conformer_idx = np.where(conformer_idx_mask)[0].astype(np.dtype('i8'))
            LOWER = f['xyzs'][:,lower_idx,:][conformer_idx_mask]# N x 3 x 3
            UPPER = f['xyzs'][:,upper_idx,:][conformer_idx_mask]# N x 3 x 3

            # this is to make sure that I masked the indices correctly
            assert f['xyzs'][:,lower_idx,:][conformer_idx_mask].shape[0] == np.sum(conformer_idx_mask)


            _make_NC_CN_hash(
                LOWER,
                UPPER,
                cart_resl,
                ori_resl,
                residue_name,
                HDF5_conformer_indicies=conformer_idx,
                out_path=out_path,
            )

            if residue_params[residue_name]['chiral']:
                print(f'invert monomer and hash m{residue_name}')
                _make_NC_CN_hash(
                    np.negative(LOWER),
                    np.negative(UPPER),
                    cart_resl,
                    ori_resl,
                    f'm{residue_name}',
                    HDF5_conformer_indicies=conformer_idx,
                    out_path=out_path,
                )
            else:
                print(f'{residue_name} not chiral')

if __name__ =='__main__':


    # step 1, get command line arguments
    args = get_arguments(sys.argv)

    # step 2, creat hash tables for every monomer in the HDF5_DIR
    for monomer_HDF5 in glob.glob(f'/net/scratch/psalveso/ncaa_hash_output/HDF5_2/*.hdf5'):
        if args.verbose:
            print(monomer_HDF5)
            print(f'{args.hash_dir}/{args.kT}kcal_{args.cart_resl}A_{args.ori_resl}deg/')

        hash_monomers_xyzs(
            monomer_HDF5,
            args.cart_resl,
            args.ori_resl,
            kT_threshold=args.kT,
            out_path=f'{args.hash_dir}/{args.kT}kcal_{args.cart_resl}A_{args.ori_resl}deg/',
        )
    print('...done')
