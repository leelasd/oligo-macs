import numpy as np
import h5py
import tqdm
import nerf

import correct_cyclic_register
import coordinate_frames

def splice_loops_NeRF(
    target_loop_xyz_array,
    splice_loop_indecies,
    numpose,
    relax_N=500,
    shake_F=1.0,
    frag_size='7mers',
    master_hdf5=None,
    low_memory_mode=False,
    verbose=False,
    disulfide=False,
):
    """
    Given:
        a numpy array of XYZ coordinates for the target loop
        a numpy array that contains the indicies of the loops that can be spliced
            onto the target
        an instance of a NumPose object
        (optionally) a path to the hd5y file

    returns:
        a python array of numpy arrays where:
            each numpy array is a (1 x macorycle_length x 3) array of
            X Y Z coordinates for each atom in the backbone of the loop

            These elements have their xyz's corrected from the translatrion of
            DOF -> xyz
    """

    # First. get abc and xyz for the target loop
    abc = target_loop_xyz_array[:,:3,:]
    xyz = target_loop_xyz_array[:,3:,:]

    # First - 2. get all of the frames for the loop
    # get all the coordinate frames for the macrocycles XYZ
    frames = coordinate_frames.get_all_coord_frames(target_loop_xyz_array)

    if verbose: print(frames)

    reference_xyz = frames[:, numpose.sc_frames, :, :].flatten().reshape(-1, 3)

    # Second. get dof for the target loop
    dof = nerf.iNeRF(abc, xyz)

    # Third. open the hd5y file
    f = h5py.File(master_hdf5, 'r')

    if low_memory_mode:
        #master_abcs = f['abcs']
        master_dofs = f[frag_size]
        if disulfide: master_seqs = f['seqs']
    else:
        #master_abcs = f['abcs'][:]
        master_dofs = f[frag_size][:]
        if disulfide: master_seqs = f['seqs'][:]

    master_seq = ['G'] * (int(frag_size[0]) + 2)

    # Fourth. build macrocycle xyzs for each index and store them in an python array
    # that will be returned by the function
    constructed_macrocycles = []

    if disulfide:
        sequence_strings = []
    else:
        sequence_strings = None

    for index in tqdm.tqdm(splice_loop_indecies):
        loop_dof = master_dofs[index].reshape(-1, 3)[np.newaxis]
        # splice loop sequcnes together

        if disulfide:
            print('NOT IMPLEMENTED YET')
            quit()
            # will likely need to split the string here
            numpose.splice_loop_on_loop(
                master_seqs[index].split('_'),
            )
            sequence_strings.append(master_seqs[index])
        else:
            numpose.splice_loop_on_loop(
                master_seq,
            )
        # get masks so that we only perterb the spliced loop
        #mask = numpose.get_mask_for_first_loop_dof(shake_factor=shake_F)

        macrocycle_dof = np.concatenate((dof, loop_dof), axis=1)#[:,3:,:]

        if verbose: tqdm.tqdm.write(f'shape of full macrocycle dof: {macrocycle_dof.shape}')
        if verbose: tqdm.tqdm.write(f'the numpose backbone seq    : {numpose.bb_sequence}')

        # made duplicate abcs and dofs for the macrocycles for shotgun minimization
        macroycle_abcs = np.repeat(abc, relax_N, axis=0)
        macroycle_dofs = np.repeat(macrocycle_dof, relax_N, axis=0)

        # perturb macrocycle dofs in shotgun minimization
        nerf.perturb_dofs(macroycle_dofs, factor=1.0)

        # now have relax_N copies of the built macrocycles xyzs
        macrocycle_xyzs = nerf.NeRF(macroycle_abcs, macroycle_dofs)

        # now calcualte RMSD between abcs and xyzs[:,-3:,:]
        rmsds = nerf.rmsd(macroycle_abcs, macrocycle_xyzs[:,-3:,:])

        # from rmsds, get the lowest RMSD solution
        low_rmsd_index = np.argmin(rmsds)

        # now average the coordinates of the splice point from the RMSD
        macrocycle_xyzs[low_rmsd_index, -3:, :] += macroycle_abcs[low_rmsd_index, :, :]
        macrocycle_xyzs[low_rmsd_index, -3:, :] /= 2

        # correct the xyz registration of the best macrocycle
        # make it a Natom x 3 matrix
        correct_macrocycle_xyz = correct_cyclic_register.correct_xyz_register(
            macrocycle_xyzs[low_rmsd_index, :, :][np.newaxis],
        ).flatten().reshape(-1, 3)

        # align the macrocyles to the reference xyz
        # re add the missing axis...
        aligned_macrocycles_xyz = nerf.align(
            reference_xyz,
            correct_macrocycle_xyz,
            numpose.get_sc_mapping(),
        )[np.newaxis]

        # add the best macrocycle to the final python array to return
        constructed_macrocycles.append(aligned_macrocycles_xyz)
        # clean the spliced loop off of the NumPose object
        numpose.shed_splice()

    f.close()

    return constructed_macrocycles, sequence_strings

if __name__ == '__main__':
    # tests
    print('not yet implemented')
