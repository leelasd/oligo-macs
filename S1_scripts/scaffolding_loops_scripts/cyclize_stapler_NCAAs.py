import getpy as gp
import numpy as np
import h5py
import tqdm

# imports from this package
import utils
import NumPose
import shake_target_loop_NeRF
import close_loops
import bin_coordinates
import filter_loop_indexes_NCAA
import splice_loops_NeRF
import write_pdbs

def cyclize_stapler(
    target_pose,
    target_loop_index_selector,
    target_PDB=None,
    cart_resl=0.1,
    ori_resl=2.0,
    cart_bound=512.0,
    shake_N=10000,
    shake_F=1.0,
    frag_size='7mers',
    target_bin_coords=None,
    grid_shake_repeats=10000,
    grid_resl=1.0,
    grid_pert_mag=0.5,
    grid_clash_threshold=0,
    ref_point=None,
    distance_cutoff=7.0,
    distance_cutoff_count=2,
    relax_N=500,
    extra_name='',
    hash_location = './_hashtables/',
    hash_version=None,
    master_hdf5=None,
    out_pdb_path=None,
    sub_dirs=None,
    final_target_line=0,
    no_dump=True,
    write_pdb_labels=False,
    phi=None,
    psi=None,
    theta_1=None,
    disulfide=False,
    chemical=None,
):
    """
    Given a target Pose, a residue index selector and (optionally):
        Whether to shake the target loop, cartesian resolution, origin resolution,
        cartesian bound, shake number, shake factor, location of the hash table,
        hash version, and location of the master list

    1st:
        extract the XYZ cooridantes of atoms from the N- and C-termini of the loop
        in the target, shake the target loop if required
    2nd:
        sends those coordinates to the hash look up method 'close_loops' and gets
        the loop indcies of loops that can close the target loop
    3rd:
        loops over all of the loop indecies that close, create a pose of them with
        'loopPose_from_pdb' and splice them into the input target pose loop with
        'splice_loops_NCAC'

    """
    print('starting...')

    ############################################################################
    ## need to make it so that we have the index of the docked loop as input ###
    ############################################################################

    ############################################################################

    # get a string of the target input PDB....
    #target_string = utils.get_target_string(
    #    target_PDB,
    #    final_target_line,
    #)
    ############################################################################

    # first. use the residue selector to figure out where the target and the loop
    # are in the input pose
    loop_index_array, target_index_array = utils.get_target_loop_N_C_residues(
        target_pose,
        target_loop_index_selector,
    )

    # second. Make sub poses for the loop, and the target to be used later
    target, loop = utils.get_subposes_from_input_pose(
        target_pose,
        loop_index_array,
        target_index_array,
    )

    # third,  add the patches to the loop
    utils.add_patches_to_loop(loop)
    if phi:
        print(loop)
        print(f'setting nterm phi to {phi}')
        loop.set_phi(1, phi)
    if theta_1:
        print(loop)
        print(f'setting nterm theta to {theta_1}')
        loop.set_theta(1, theta_1)
    if psi:
        print(f'setting Cterm psi to {psi}')
        loop.set_psi(len(loop.residues), psi)


    loop.dump_pdb('TEST_patches.pdb')

    # Fourth, shake loop and get its coords
    loop_all_xyz, Ncoords, Ccoords, all_xyz_array, LOOP_ANUMS = shake_target_loop_NeRF.shake_target_loop_NeRF(
        loop,
        shake_N=shake_N,
        shake_F=(0.1*shake_F),
        NCAA=True,
    )

    print(f'shape of loop coords: {loop_all_xyz.shape}')
    print(f'shape of N    coords: {Ncoords.shape}')
    print(f'shape of C    coords: {Ccoords.shape}')


    # Forth, pt 2, if single residue stub, try appending residues onto it to close...
    # need to turn on this behavir with a flag. Otherwise as is, i can close to generate 3mer cycles, or close with 3 res hashtables to make 4 res cyclces.
    # Need a method that loads XYZs from HDF5 database, vecotrize align to either Ncoords, or Ccoords
    # Voxel clash check those aligned residues with the target....
    # Creates a new Ccoords or N coords based on the lower / upper of the aligned framgnet....

    # Fifth, construct a dictionary of all chemicals that can close the loop
    chemicals_that_close_dict = close_loops.close_loops_NCAA_scan(
        Ncoords,
        Ccoords,
        cart_resl=cart_resl,
        ori_resl=ori_resl,
        cart_bound=512.0,
        hash_location=hash_location,
        verbose=no_dump,
    )
    print(f'\n\nfound {len(chemicals_that_close_dict.keys())} chemicals that close the target pose\n')

    if len(chemicals_that_close_dict.keys()) == 0: return None

    # Sixth, now i need to start iterating over all chemicals that close
    # build them onto the loop pose
    # test for clashing

    # 6a. get bin of coords for target
    # check if we were suplied a precalcued target bin, if not calcualte it now
    if target_bin_coords is None:
        print('geting target bins now...')
        target_xyz_array = bin_coordinates.get_xyz_from_pose(
            target,
        )

        target_bin_coords = bin_coordinates.bin_coordinates(
            target_xyz_array,
            resl=grid_resl,
            pert_mag=grid_pert_mag,
            shake_repeats=grid_shake_repeats,
        )
        print('...done')

    # 6b start loop:
    for chemical, bin_array in chemicals_that_close_dict.items():
        # first get the IJs from the KV arrays
        chemcial_indecies_that_close = close_loops.close_loops_NCAA(
            chemical,
            bin_array,
            cart_resl=cart_resl,
            ori_resl=ori_resl,
            cart_bound=512.0,
            hash_location=hash_location,
            verbose=no_dump,
        )

        print(f'shape of {chemical} chemcial_indecies_that_close {chemcial_indecies_that_close.shape}')

        # now I need to build the molecule, and filter...
        print('\n\nfiltering solutions...')
        filtered_chemical_indecies_that_close, clash_indexes = filter_loop_indexes_NCAA.filter_loop_indexes_NCAA(
            all_xyz_array,
            chemcial_indecies_that_close,
            target_bin_coords,
            loop_atoms=LOOP_ANUMS,
            extra_name=extra_name,
            pert_mag=0.05,
            resl=1.0,
            chemical=chemical,
            clash_threshold=grid_clash_threshold,
            monomer_HDF5_dir='/net/scratch/psalveso/ncaa_hash_output/HDF5_2/',
            master_hdf5=None,
            frag_size=frag_size,
            low_memory_mode=False,
            verbose=no_dump,
            disulfide=False,
            distance_cutoff=7.0,
            distance_cutoff_count=2,# number of atoms (both N and Cas) that need to be within distance_cutoff to ref_point
            ref_point=None,# None or a (3, ) numpy array of floats
            rif_dict=None,# for checking rif closure, not yet implemented...
            out_path=out_pdb_path,
            sub_dirs=sub_dirs,
        )
        print('...finished')
        print(f'shape of {chemical} filtered indecies {filtered_chemical_indecies_that_close.shape}')

        if len(filtered_chemical_indecies_that_close) < 1: continue

        # at this point in the loop, there are conformers worth building completely...

    ############################ NOT Validated yet
    print(f'...finished')
    return None

if __name__ =='__main__':
    # tests here
    pass
