import sys
import argparse
import glob
import getpy as gp
import numpy as np
import pandas as pd
import nerf
from tqdm import tqdm
import hdbscan
import h5py
from collections import deque


import ase
from ase import Atoms
from ase.io import write, read, iread
from ase.units import kcal,mol
from ase.optimize import BFGS

# from this directory
import utils
import utils_build
import params
import setup_minimization

# ploting
from matplotlib import pyplot as plt
import seaborn as sns
sns.set_context('talk', font_scale=1.0)
sns.set_style('ticks')

def write_exemplar_pdbs(
    XYZs,
    atomic_numbers,
    exemplar_idx,
    macrocycle_name='test',
    out_pdb_dir='./',
    verbose=False,
):
    '''
    Given the XYZs of the macrocylces, the atomic numbers, and indecies of the
    exemplars,

    writes PDB files for each index..
    '''
    if verbose:
        print(XYZs.shape)
        print(atomic_numbers.shape)
        print(exemplar_idx.shape)

    for i, idx in enumerate(exemplar_idx):
        # write the lowest energy conformer to a pdb (name_confomer)
        macrocycle = Atoms(
                positions=XYZs[idx, :, :],
                numbers=atomic_numbers,
        )

        if out_pdb_dir[-1] != '/': out_pdb_dir = out_pdb_dir + '/'
        write(f'{out_pdb_dir}{macrocycle_name}.pdb', macrocycle, append=True)


def albhabetized_torsion_array(
    torsion,
    stride_list,
):
    """
    This was written by gaurav
    modified by Patrick to be more general for mixed backbones

    stride list is a pythion list of integers,

    tells us how to roll the bins

    this jsut returns the sorted array
    """

    #print(stride_list)

    native_torsion = deque(torsion)
    permute = []
    for stride in stride_list:
        sort_list = []
        sort_list = native_torsion.copy()
        permute.append(sort_list)
        native_torsion.rotate(-1*stride)

    ori = permute.copy()
    permute.sort()
    offset = ori.index(permute[0])
    npa_sorted_array = np.array(permute[0]).flatten()
    #return npa_sorted_array, int(offset)
    #sorted_torsion_string = '_'.join([str(x) for x in permute[0]])
    #return sorted_torsion_string, int(offset)

    #print(f'sorted torsion          :   {npa_sorted_array}')
    #print(f'shape of sorted torsion : {npa_sorted_array.shape}')

    return npa_sorted_array

def torsion_cluster(
    XYZs,
    backbone_idx,
    HDF5,
    torsion_resolution=60.0,
    permute=False,
    C2_permute=False,
    chemotype='aaa',
    chemical=None,
    write_HDF5_data=True,
    out_dir=None,
):
    '''
    Given the XYZs of all macrocycles, and the backbone indecies

    uses nerf to get the torsions

    Calculates the torsion bins
            (np.around(x / 60.) + 3) % 6 - 3

    Permute the array if required,
        ONLY BY dividinde num backbone atoms by length of chemotype
        i.e. it only makes sense for aaa, bbb, ccc. (not abab)

    Saves them into the HDF5 file

    returns the index of the unique torsion bins, so we can later make
    PDB files of them
    '''

    # get the backbone subset
    backbone_XYZs = XYZs[:,backbone_idx,:]

    #print(f'shape of backbone indecies       : {backbone_idx.shape}')
    #print(f'shape of XYZs masked             : {XYZs[backbone_idx].shape}')
    #print(f'shape of XYZs                    : {XYZs.shape}')
    #print(f'shape of XYZs[:,backbone,:]      : {XYZs[:,backbone_idx,:].shape}')


    # need to preallocate
    # i have to do this becuase three atoms get dropped in nerf
    # a1 a2 a3 are the abcs
    # a4, a5, ... a1, a2, a3 as the XYZs
    # this will give:
    #   dof4, dof5, ... dof1, dof2, dof3
    # which i permute into:
    #   dof1, dof2, dof3, dof4, ... dofN

    all_backbone = np.empty_like(backbone_XYZs)
    all_backbone[:,:-3,:] = backbone_XYZs[:,3:,:]
    all_backbone[:,-3:,:] = backbone_XYZs[:,:3,:]


    dofs = nerf.iNeRF(
        backbone_XYZs[:,:3,:],# abcs. this makes it so the first torsion is "phi"
        all_backbone[:, :, :]# all of the XYZs, rotated
    )

    #print(dofs[0,:,-1])
    #print(((np.around(dofs[0,:,-1] / torsion_resolution) + 3) % 6 - 3).astype(np.int8))

    del backbone_XYZs
    del all_backbone

    # dofs if bond length, bond angle, torsion

    # calcualte the bins
    #raw_bins = ((np.around(dofs[:,:,-1] / 180.) + 1) % 2).astype(np.int8)

    #bins = np.where(raw_bins < 1, raw_bins - 1, raw_bins)

    bins = ((np.around(dofs[:,:,-1] / torsion_resolution) + 3) % 6 - 3).astype(np.int8)

    #del raw_bins
    del dofs


    #print(f'shape of the bins                : {bins.shape}')
    # the last torsion will always be the first torsion of the first residue
    # i.e. the "phi" or its equivalent
    corrected_bins = np.empty_like(bins)
    corrected_bins[:,0] = bins[:,-1]
    corrected_bins[:,1:] = bins[:,:-1]

    #print(bins[:1])
    #print(corrected_bins[:5,:])
    #print(corrected_bins.shape)
    del bins
    #quit()

    #print(corrected_bins[:10])
    #print(f'shape of the bins                : {corrected_bins.shape}')
    #print(f'dtype of the bins                : {corrected_bins.dtype}')


    # here i need to alphabetize if the macrocycle requires it...
    # this is ugly and probably redudant but it works....
    if permute and not C2_permute:
        #print('permuting')

        # preallocate the sorted torsions
        sorted_bins = np.empty_like(corrected_bins)

        strides = [int(sorted_bins.shape[-1] // len(chemotype)) for x in chemotype]

        for i, bin in enumerate(corrected_bins):
            sorted_bins[i,:] = albhabetized_torsion_array(
                bin,
                strides,
            )

        corrected_bins = sorted_bins

    if C2_permute and not permute:

        # pre allocate
        sorted_bins = np.empty_like(corrected_bins)

        strides = [sorted_bins.shape[-1] // (len(chemotype) // 2) for x in range((len(chemotype) // 2))]

        for i, bin in enumerate(corrected_bins):
            sorted_bins[i,:] = albhabetized_torsion_array(
                bin,
                strides,
            )

        corrected_bins = sorted_bins
    #print(corrected_bins[:10])

    # before we fuck up the HDF5 file,
    # we need to test that we have the same number of bins as conformers
    assert corrected_bins.shape[0] == XYZs.shape[0]


    # now get the unique torsion bins and their index
    unique_bins, index = np.unique(corrected_bins, return_index=True, axis=0)


    if not write_HDF5_data:
        return unique_bins, index

    #print(unique_bins)
    #print(index)
    del unique_bins


    # here i need to save them into the HDF5 file
    if write_HDF5_data and out_dir is not None and chemical is not None:

        out_file = f'{out_dir}{chemical}.hdf5'

        with h5py.File(out_file, 'w') as f:
            f.create_dataset('bins', data=corrected_bins)


    return None, index

def moi(
    XYZs=None,
    atoms=None,
    HDF5=None,
    write_HDF5_data=False,
    verbose=False,
):
    '''
    given the xyzs of all macrocycle conformers,

    calcualtes 3 principal axis of inertia, ranks them in accensding
    then adds I1/I3 and I2/I3 vectors to HDF5
    '''

    # calcualte Centor of mass of each conformer
    COMs = np.average(XYZs, axis=1, weights=atoms / atoms.max())

    if verbose:
        print(f'shape of XYZs: {XYZs.shape}')
        print(f'shape of CoMs: {COMs.shape}')

    XYZs_COMs = np.empty_like(XYZs)

    # shift conformers to COMs
    for i, XYZ in enumerate(XYZs):
        XYZs_COMs[i, :, :] = XYZ - COMs[i,:]

    del COMs

    # Calculate MOI tensor
    X = XYZs_COMs[:,:,0]
    Y = XYZs_COMs[:,:,1]
    Z = XYZs_COMs[:,:,2]

    if verbose:
        print(f'X shape: {X.shape}')
        print(f'Y shape: {Y.shape}')
        print(f'Z shape: {Z.shape}')

    Ixx = np.sum(Y**2 + Z**2, axis=-1)
    Iyy = np.sum(X**2 + Z**2, axis=-1)
    Izz = np.sum(X**2 + Y**2, axis=-1)
    Ixy = np.sum(X * Y, axis=-1) * -1
    Iyz = np.sum(Y * Z, axis=-1) * -1
    Ixz = np.sum(X * Z,axis=-1) * -1

    if verbose:
        print(f'Ixx shape: {Ixx.shape}')

    MOIs = np.empty((X.shape[0],3,3))

    for i in range(MOIs.shape[0]):
        MOIs[i,:] = np.array(
            [[Ixx[i], Ixy[i], Ixz[i]],
            [Ixy[i], Iyy[i], Iyz[i]],
            [Ixz[i], Iyz[i], Izz[i]]]
        )


    del Ixx
    del Iyy
    del Izz
    del Ixy
    del Iyz
    del Ixz


    if verbose: print(f'MOI shape: {MOIs.shape}')

    eigen_values, eigen_vectors = np.linalg.eig(MOIs)

    del MOIs

    if verbose: print(f'shape of values : {eigen_values.shape}')

    principal_moi = np.sort(eigen_values, axis=-1)

    I1_I3 = principal_moi[:,0] / principal_moi[:,2]
    I2_I3 = principal_moi[:,1] / principal_moi[:,2]


    if verbose:
        print(f'shape I1_I3: {I1_I3.shape}')
        print(f'shape I2_I3: {I2_I3.shape}')
        print(I1_I3)
        print(I2_I3)
        print(principal_moi)

    del principal_moi

    if write_HDF5_data:
        with h5py.File(HDF5, 'a') as f:
            f.create_dataset('I1_I3_cluster', data=I1_I3)
            f.create_dataset('I2_I3_cluster', data=I2_I3)

def get_arguments(
    *argv,
):
    '''
    Returns the argument parser, given all of the command line stuff
    '''


    parser = argparse.ArgumentParser(
        description="Given a macrocycle, calculates torsions bins, writes new bin HDF5",
        fromfile_prefix_chars='@',
    )

    parser.add_argument(
        '-i',
        action='store',
        required=True,
        type=str,
        help="full path to input HDF5 (combined chemicals)",
    )

    parser.add_argument(
        '--verbose',
        action='store_true',
        dest='verbose',
        help="debugging output into terminal",
    )

    parser.add_argument(
        '--write_cluster_hdf5',
        action='store_true',
        dest='to_hdf5',
        help="saves clusters into a hdf5 file",
    )

    parser.add_argument(
        '-pdb_dir',
        action='store',
        required=False,
        type=str,
        default=None,
        help="location where PDB files of unique conformers will be saved",
    )

    parser.add_argument(
        '-out_dir',
        action='store',
        required=False,
        type=str,
        default=None,
        help="location where HDF5 of bins will be saved",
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
        '-max_cycles',
        action='store',
        required=False,
        type=int,
        default=250,
        help="max number of cycles used in the iterative alignment building (default 250)",
    )

    parser.add_argument(
        '--moi',
        action='store_true',
        dest='moi',
        help="cacluate moment of intertias for all conformers",
    )

    parser.set_defaults(verbose=False, to_hdf5=False, moi=False)
    return parser.parse_args()


if __name__ == '__main__':

    # testing command
    # python analyze_macrocycle.py -i /projects/ncaa_fragments/macrocycles/3mer_xyz_hash/PDB/are-TBG-OZR-mACHA14C.pdb


    #### this is from analyze_macrycle_no_min
    #### changing work flow to take advantage of the IJK storage method now
    args = get_arguments(sys.argv)
    # MACRO 1, get base info needed to load all the required confomres
    # get full name of macrocycle:
    macrocycle_name = utils.get_full_name_from_full_path(f'./{args.i}')
    # get the np array of base reisdue names:
    base_residue_name_array, residue_mirror_array, full_residue_name_array = utils.get_base_residue_name_array_from_full_path(f'./{args.i}')
    # get the backbone indcies for the macrocyle, for RMSD alignments
    backbone_indices = utils.fragments_to_macrocycle_backbone_indecies(
        base_residue_name_array,
    )
    chemotype = macrocycle_name.split('-')[0]

    if chemotype == len(chemotype) * chemotype[0]:
        permute = True
        C2_permute = False
        if args.verbose: print(f'cyclically symmetric chemotype {chemotype}, will permute')
    elif chemotype == chemotype[:2] * int(len(chemotype) / 2):
        permute = False
        C2_permute = True
        if args.verbose: print(f'C2 symmetric chemotype {chemotype}, will permute')
    else:
        permute = False
        C2_permute = False
        if args.verbose: print(f'asymmetric chemotype {chemotype}, will not permute')

    # MACRO 2 load all of the XYZs that we will need from the HDF5s
    monomers_xyzs = utils_build.load_monomers(
        base_residue_name_array,
        residue_mirror_array,
        args.hdf5_dir,
    )


    if args.verbose:
        for base, m_xyzs in zip(base_residue_name_array, monomers_xyzs):
            print(f'{base}: {m_xyzs.shape}')

    # MACRO 3, load the IJKs from the input HDF5 file
    with h5py.File(f'{args.i}', 'r') as f:
        if args.verbose: print(list(f.keys()))

        if 'ijkl' in list(f.keys()):
            IJKs = f['ijkl'][:]
        elif 'ijk' in list(f.keys()):
            IJKs = f['ijk'][:]
        else:
            print('no key recognized in HDF5 not recongized!')
            quit()
        if args.verbose:
            print(f'shape of IJK(L)s               : {IJKs.shape}')

    # now i need to tile the monomer_xyzs to match the HDF5 indecies
    tiled_monomers_xyzs = utils_build.tile_monomers(
        monomers_xyzs,
        IJKs,
    )

    if args.verbose:
        for base, m_xyzs in zip(base_residue_name_array, tiled_monomers_xyzs):
            print(f'{base}: {m_xyzs.shape}')
        print(IJKs[:10,:])
        print(IJKs.dtype)

    del IJKs
    del monomers_xyzs

    # MACRO 4
    # build the macrocyles with nerf
    macrocycles_xyzs, macrocycles_atoms = utils_build.build_macrocycles_from_xyzs(
        tiled_monomers_xyzs,
        monomers=base_residue_name_array,
        max_cycles=args.max_cycles,
    )
    ####### OLD #######

    if args.verbose: print('finsihed building XYZs of macrocycle')
    #print(macrocycles_xyzs.shape)
    #print(macrocycles_atoms.shape)
    #print(macrocycles_atoms)


    # MACRO 5
    # add the torsion bins into the HDF5s
    unique_bins, index = torsion_cluster(
        macrocycles_xyzs,
        backbone_indices,
        args.i,
        torsion_resolution=60.0,
        permute=permute,
        C2_permute=C2_permute,
        chemotype=chemotype,
        write_HDF5_data=args.to_hdf5,
        out_dir=args.out_dir,
        chemical=macrocycle_name,
    )

    if args.moi:
        moi(
            XYZs=macrocycles_xyzs[index][:,backbone_indices,:],
            atoms=macrocycles_atoms[backbone_indices],
            HDF5=f'{args.out_dir}{macrocycle_name}.hdf5',
            write_HDF5_data=True,
            verbose=args.verbose,
        )

    # MACRO 6
    # make a PDB file contianing examples of the backbone torsion bins
    if args.pdb_dir is not None:
        if args.verbose: print(f'writing exemplars to {args.pdb_dir}')
        write_exemplar_pdbs(
            macrocycles_xyzs,
            macrocycles_atoms,
            index,
            macrocycle_name=macrocycle_name,
            out_pdb_dir=args.pdb_dir,
            verbose=args.verbose,
        )
    else:
        if args.verbose: print('not writing exemplars')
        quit()
