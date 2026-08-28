import numpy as np
import h5py
import tqdm
import nerf

import bin_coordinates
import coordinate_frames
import params
import correct_cyclic_register
import utils
# for rif scoring portion
import homog
import xbin
# for debugging
import ase
from ase.io import write
from ase import Atoms

def rmsd(xyz1, xyz2):
    """
    returns RMSD of the two matricies
    from https://en.wikipedia.org/wiki/Root-mean-square_deviation_of_atomic_positions
    """
    return np.sqrt(np.mean(np.sum(np.power(xyz1 - xyz2, 2), axis=-1), axis=-1))

def _load_xyzs_from_HDF5(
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
    with h5py.File(f'{HDF5}', 'r') as f:
        xyzs = f['xyzs'][:]
    return xyzs

def load_monomers(
    base_residue_name_array,
    mirror_residues,
    HDF5_directory='/net/scratch/psalveso/ncaa_hash_output/HDF5_2/',
):
    '''
    loads and mirrors the XYZs of all confomers from the hdf5 files

    returns a python list of the XYZs
    '''


    monomers_xyzs = []

    for residue, mirror in zip(base_residue_name_array, mirror_residues):

        m0_xyzs = _load_xyzs_from_HDF5(
            f'{HDF5_directory}{residue}.hdf5',
            kT_threshold=None,
        )

        if mirror:
            monomers_xyzs.append(np.negative(m0_xyzs))
        else:
            monomers_xyzs.append(m0_xyzs)

    return monomers_xyzs

# this is to test alignment of monomers
def test_build_molecule(
    xyz,
    atomic_numbers,
    name='test',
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
    write(f'{name}.pdb', molecule)

def fragments_to_macrocycles(
    monomers_name,
    XYZs,
    LOOP_ATOMS,
    verbose=False,
):
    '''
    returns built macrocycle
    assumes XYZs[0] is the target loop
    '''

    number_of_atoms = XYZs[0].shape[1] - 3

    RES_IDX = [
        np.arange(XYZs[0].shape[1])[2:-1],
    ]
    ATOMS = [
        np.array(LOOP_ATOMS[2:-1]),
    ]

    for residue in monomers_name:

        residue_indicies = np.array(params.residue_params[residue]['residue_indices'])
        atoms = np.array(params.residue_params[residue]['atoms'])[residue_indicies]
        number_of_atoms += atoms.shape[0]

        RES_IDX.append(residue_indicies)
        ATOMS.append(atoms)

    macrocycle_xyzs = np.zeros(
        (XYZs[0].shape[0], number_of_atoms, 3),# shape
    )
    macrocycle_atom_numbers = np.ones(
        (number_of_atoms,),
        dtype=np.int64,
    )

    stride = 0
    for xyz, res, atoms in zip(XYZs, RES_IDX, ATOMS):



        sliced = xyz[:, res, :]
        end = stride + sliced.shape[1]

        if verbose: print(stride, xyz.shape, sliced.shape, atoms.shape, res.shape)

        macrocycle_xyzs[:, stride:end, :] = sliced

        macrocycle_atom_numbers[stride:end] = atoms
        stride = end


    #print(macrocycle_xyzs)

    return macrocycle_xyzs, macrocycle_atom_numbers





def filter_loop_indexes_NCAA(
    target_loop_xyz_array,
    splice_loop_indecies,
    target_bins,
    extra_name='',
    loop_atoms=None,
    pert_mag=0.05,
    resl=1.0,
    chemical=None,
    clash_threshold=0,
    monomer_HDF5_dir='/net/scratch/psalveso/ncaa_hash_output/HDF5_2/',
    master_hdf5=None,
    frag_size='7mers',
    low_memory_mode=False,
    verbose=False,
    disulfide=False,
    distance_cutoff=7.0,
    distance_cutoff_count=2,# number of atoms (both N and Cas) that need to be within distance_cutoff to ref_point
    ref_point=None,# None or a (3, ) numpy array of floats
    rif_dict=None,# for checking rif closure, not yet implemented...
    max_cycles=100,
    out_path='./',
    sub_dirs=None,
):
    """
    Given:
        a numpy array of XYZ coordinates for the target loop
        a numpy array that contains the indicies of the loops that can be spliced
            onto the target
        a getpy Set that contains the bins of the target coordinates
        A chemical name
        an HDF5 Directory
        an index for the loop that was docked on the target
        (optionally) a path to the hd5y file

    crude builds the macrocycles (no shotgun minimizaiton), and test
    filtering criteria:
        a: Clashing with the target
        b: "RIF" score (NOT YET IMPLMENTED)
        c: a distance measurment from all N and CA on loop and some point in the target
            requires that a ref_point, a (3, ) numpy arrays of float is given
            if ref_point = None, it will not run the filter

    returns:
        a numpy array of loop indecies that pass the filters
    """
    # frist load all confomers of the chemicals in chemical
    # need to make the base residue name array and mirror array
    full_residue_name_array = np.array(chemical.split('-'))
    base_residue_name_array, mirror_residue_array = utils.get_base_and_mirror_array(full_residue_name_array)

    #print(full_residue_name_array)
    #print(base_residue_name_array)
    # load the monomers

    if verbose: print('loading monomers...')
    all_monomers_xyzs= load_monomers(
        base_residue_name_array,
        mirror_residue_array,
        HDF5_directory=monomer_HDF5_dir,
    )
    if verbose:
        print(f'{len(all_monomers_xyzs)}')
        print('...done')

    #print(f'shape of indecies: {splice_loop_indecies.shape}')
    #print(f'shape of loop    : {target_loop_xyz_array.shape}')


    # need to tile the loop xyzs to match number of indecies
    target_xyzs_array = np.empty((splice_loop_indecies.shape[0], target_loop_xyz_array.shape[1], 3), dtype=np.float32)
    for i in range(target_xyzs_array.shape[0]):
        target_xyzs_array[i, :, :] = target_loop_xyz_array[:, :].astype(np.float32)

    # now slices out the conformers that i need
    #print(all_monomers_xyzs[0].dtype)
    #print(target_xyzs_array.dtype)
    sliced_monomers = [target_xyzs_array.astype(all_monomers_xyzs[0].dtype)]
    for i, m in enumerate(all_monomers_xyzs):
        slice = m[splice_loop_indecies[:, i], :, :]
        sliced_monomers.append(slice)


    # here, monomer 1 is "the target loop"
    # Now i need to align the monomers
    # first sliced_monomers[0] onto target_loop_xyz_array[-3, :]
    # second sliced_monomers[1] onto sliced_monomers[0][upper]
    # get the UPPER and LOWER idx for each monomer
    UPPERS_idx = [[target_xyzs_array.shape[1]-3, target_xyzs_array.shape[1]-2, target_xyzs_array.shape[1]-1]]
    LOWERS_idx = [[0, 1, 2]]
    for monomer in base_residue_name_array:
        UPPERS_idx.append(params.residue_params[monomer]['upper_connect_indices'])
        LOWERS_idx.append(params.residue_params[monomer]['lower_connect_indices'])


    #for m in sliced_monomers:
    #    print(m.shape)
    #    print(m.dtype)

    #for U, L in zip(UPPERS_idx, LOWERS_idx):
    #    print(U, L)

    # make a copy of the monomer xyzs
    xyzs = sliced_monomers.copy()

    # do the intial alignment here
    # this does the tail-to-head alignment down the chain
    for i, m_i_xyzs in enumerate(xyzs):

        # don't do anythin to M(1) or M(n)
        if i == 0 or i ==len(xyzs): continue

        xyzs[i] = nerf.align(
            xyzs[i-1],# reference
            m_i_xyzs,# moving
            mapping=(
                UPPERS_idx[i-1], LOWERS_idx[i]
            ),# which atoms in reference get aligned to which atoms in moving
        )

    # builds the map (these are C->N)
    maps = []
    for i in range(len(xyzs)):
        maps.append(
            np.concatenate(
                (UPPERS_idx[i], LOWERS_idx[i]),
                axis=-1,
            )
        )

    #print(i)
    flank_lower_and_upper = np.empty(
        [sliced_monomers[i].shape[0], 6, 3],
        dtype=np.float32,
    )
    flank_lower_and_upper_map = np.arange(flank_lower_and_upper.shape[1])


    cycle = 0
    previous_error = 1000.0
    current_error = 0.0

    prev_xyzs = []
    for i, xyz in enumerate(xyzs):
        prev_xyzs.append(np.empty_like(xyz))

    while cycle <= max_cycles:

        cycle += 1
        if verbose: print(f'iterative build cycle: {cycle}')
        #print(cycle)

        # hold best XYZs
        prev_xyzs = xyzs.copy()

        # this will be a for loop that alins M(i)n_c to M(i-1)_c M(i+1)_n

        # first lets aling Mn to M1_M(n-1)
        flank_lower_and_upper[:, :3, :] = xyzs[0][:,LOWERS_idx[0],:]
        flank_lower_and_upper[:, 3:, :] = xyzs[-2][:,UPPERS_idx[-2],:]

        #print(flank_lower_and_upper)
        #print(flank_lower_and_upper.dtype)

        xyzs[-1] = nerf.align(
            flank_lower_and_upper,# reference
            xyzs[-1],# moving
            mapping=(flank_lower_and_upper_map, maps[-1])
        )

        # now the last monomer has been snapped into place
        # now we do the first monomer

        # M(1) to M(n)_M(2)
        flank_lower_and_upper[:, :3, :] = xyzs[1][:,LOWERS_idx[1],:]
        flank_lower_and_upper[:, 3:, :] = xyzs[-1][:,UPPERS_idx[-1],:]
        xyzs[0] = nerf.align(
            flank_lower_and_upper,# reference
            xyzs[0],# moving
            mapping=(flank_lower_and_upper_map, maps[0])
        )

        # now we want to loop over monomer 2 ... monomer N-1
        for i in range(1, len(xyzs)-1):
            flank_lower_and_upper[:, :3, :] = xyzs[i+1][:,LOWERS_idx[i+1],:]
            flank_lower_and_upper[:, 3:, :] = xyzs[i-1][:,UPPERS_idx[i-1],:]
            xyzs[i] = nerf.align(
                flank_lower_and_upper,# reference
                xyzs[i],# moving
                mapping=(flank_lower_and_upper_map, maps[i])
            )

        # now preallocate teh error matrix
        error = np.empty([xyzs[0].shape[0], len(xyzs)])

        for i in range(len(xyzs)):

            j = (i+1)%len(xyzs)

            error[:,i] = rmsd(
                xyzs[i][:,UPPERS_idx[i],:],
                xyzs[j][:,LOWERS_idx[j],:],
            )

        current_error = np.sum(error, axis=-1)

        #print('\n')
        #print(f'current err       : {current_error}')
        #print(current_error.shape, monomer_1_xyzs.shape)

        # true in is mask means previous xyzs are the best
        condition_mask = previous_error <= current_error

        #print(condition_mask)
        #print(f'trying to keep low: {np.where(condition_mask, previous_error, current_error)}')
        # current error is a vecotr of errors for each macrocycle
        # somehow i need to track the best for each,
        # which wont necceserily be at the same index

        # if we have reached point where error is no longer droping, or is rising
        # break, else reset the previous error to current results, then start loop
        # again
        #print(f'{cycle} {current_error}')
        previous_error = np.where(condition_mask, previous_error, current_error)


        # here set the XYZs for the conditon masks to that index
        # set the previous XYZ holders as the current XYZs
        idx = np.where(condition_mask)[0]
        #print(idx)
        if len(idx) > 0:
            #print(f'setting {idx}')

            for i in range(len(xyzs)):

                xyzs[i][idx,:,:] = prev_xyzs[i][idx,:,:].copy()

        # stop the while loop if we'vé already go the best conformer
        if np.sum(condition_mask) == prev_xyzs[0].shape[0]:
            break

    # return previous becuase the final iteration of the loop is worse than
    # penultimate iteration of the loop

    #print(f'optimized {np.sum(condition_mask)} conformers out of {condition_mask.shape[0]} in {cycle} steps')


    if verbose:
        print(f'minimum error: {np.min(current_error)}')
        print(f'maximum error: {np.max(current_error)}')




    #####
    # this will hold the clashing of each monomer
    conformer_mask = np.ones((splice_loop_indecies.shape[0], len(xyzs)), dtype=np.bool)
    #print(conformer_mask)
    # loop over the monomers we spliced on test if they clash with the target:
    for x, monomer in tqdm.tqdm(enumerate(prev_xyzs[1:])):
        #print(monomer.shape)
        for i in range(monomer.shape[0]):
            #print(monomer[i].shape)
            #print(monomer[i][np.newaxis, ...].shape)
            conformer_bins = bin_coordinates.bin_coordinates(
                monomer[i][np.newaxis, ...],
                pert_mag=pert_mag,
                shake_repeats=10,
                resl=resl
            )
            number_of_clashes = bin_coordinates.check_bins(target_bins, conformer_bins)


            if verbose:
                print(f'number of clashes: {number_of_clashes}')

            if number_of_clashes <= clash_threshold:
                conformer_mask[i, x+1] = True
            else:
                conformer_mask[i, x+1] = False

    #print(conformer_mask)
    #print(conformer_mask.sum(axis=-1))
    #print(conformer_mask.sum(axis=-1) == conformer_mask.shape[-1])
    pass_mask = conformer_mask.sum(axis=-1) == conformer_mask.shape[-1]
    fail_mask = conformer_mask.sum(axis=-1) != conformer_mask.shape[-1]

    if np.sum(fail_mask) == conformer_mask.shape[-1]:
        return splice_loop_indecies[pass_mask], splice_loop_indecies[fail_mask]

    ##### here i need to maske the XYZs based on clashes
    #macrocycle_xyzs_array = [prev_m1_xyzs, prev_m2_xyzs, prev_m3_xyzs]

    clashing_indecies_mask = np.ones((prev_xyzs[0].shape[0]), dtype=bool)

    masked_prev_xyzs = []
    for i, xyzs in enumerate(prev_xyzs):
        masked_prev_xyzs.append(
            xyzs[pass_mask]
        )

    ### build the full XYZs and atoms here
    ### neet to stack
    macrocycle_xyzs, macrocycle_atoms = fragments_to_macrocycles(
        base_residue_name_array,
        masked_prev_xyzs,
        loop_atoms,
        verbose=verbose,
    )

    if sub_dirs:
        sub_directory = f'{np.random.randint(0, high=sub_dirs)}/'
    else:
        sub_directory = ''

    for i in range(macrocycle_xyzs.shape[0]):

        out_name = f'{out_path}{sub_directory}{extra_name}-{chemical}-{i}'
        if verbose: print(out_name)
        test_build_molecule(
            macrocycle_xyzs[i,:,:],
            macrocycle_atoms,
            name=out_name,
        )

    return splice_loop_indecies[pass_mask], splice_loop_indecies[fail_mask]

if __name__ == '__main__':
    # tests
    print('not yet implemented')
