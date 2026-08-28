import nerf
import h5py
import numpy as np
import getpy as gp
from numba import njit
import glob

import ase
from ase.io import write
from ase import Atoms

import params
import utils
import re
from collections import deque, Counter


def load_all_monomers_to_dict(
    HDF5_directory='/net/scratch/psalveso/ncaa_hash_output/HDF5_2/',
):
    '''
    returns a dictionary of all of the monomers : xyzs
    '''

    if HDF5_directory[-1] != '/': HDF5_directory += '/'

    ALL_MONOMERS_DICT = {}

    for HDF5 in glob.iglob(f'{HDF5_directory}*hdf5'):

        monomer = HDF5.split('/')[-1].split('.')[0]
        xyzs = utils.load_xyzs_from_HDF5(
            HDF5,
            kT_threshold=None,
        )

        ALL_MONOMERS_DICT[monomer] = xyzs

    return ALL_MONOMERS_DICT


def load_monomers_from_dict(
    base_residue_name_array,
    mirror_residues,
    ALL_MONOMERS_DICT=None,
):
    '''
    accompanies load_all_monomers_to_dict
    '''
    assert ALL_MONOMERS_DICT is not None

    monomers_xyzs = []

    for residue, mirror in zip(base_residue_name_array, mirror_residues):

        m0_xyzs = ALL_MONOMERS_DICT[residue].copy()

        if mirror:
            monomers_xyzs.append(np.negative(m0_xyzs))
        else:
            monomers_xyzs.append(m0_xyzs)

    return monomers_xyzs


def load_monomers(
    base_residue_name_array,
    mirror_residues,
    HDF5_directory='/net/scratch/psalveso/ncaa_hash_output/HDF5_2/',
):
    '''
    loads and mirrors the XYZs of all conformers from the hdf5 files

    returns a python list of the XYZs
    '''


    monomers_xyzs = []

    for residue, mirror in zip(base_residue_name_array, mirror_residues):

        m0_xyzs = utils.load_xyzs_from_HDF5(
            f'{HDF5_directory}{residue}.hdf5',
            kT_threshold=None,
        )

        if mirror:
            monomers_xyzs.append(np.negative(m0_xyzs))
        else:
            monomers_xyzs.append(m0_xyzs)


    return monomers_xyzs


def tile_monomers(
    monomers_xyzs,
    IJKs,
):
    '''
    given the monoemrs from the HDF5s, and their corresponding indecies

    returns the moonomers tiles into their proper positons for the macrocycle
    '''

    tiled_monomers_xyzs = []

    for i in range(IJKs.shape[-1]):
        # preallocate the tiled xyzs to num_conf X Monomer_atoms X 3
        xyzs = np.empty(
            [IJKs.shape[0], monomers_xyzs[i].shape[1], 3]
        )

        # set each confomer of the xyz to the coresponing monomer based on index in IJK
        for j, IJK in enumerate(IJKs):
            xyzs[j,:,:] = monomers_xyzs[i][IJK[i],:,:]

        tiled_monomers_xyzs.append(xyzs)

    return tiled_monomers_xyzs

def clash_check(
    aligned_xyzs_list,
    monomers,
    threshold=0,
    resolution=1.0,
    verbose=False,
):
    '''
    Given the python list of np arys of aligned monmer xyzs

    returns a np array of booleans to mask the monomers.
    '''

    binned_coords = []
    # just add the residue indecies to the clash ckeck
    for xyzs, monomer in zip(aligned_xyzs_list, monomers):
        bins = []
        for i, xyz in enumerate(xyzs):

            #if verbose: print(f'shape of xyz: {xyz.shape}')
            binned = np.around(xyz[params.residue_params[monomer]['residue_indices'], :] / resolution, decimals=0).astype(np.int64).flatten().view(gp.types['byte8array3'])
            coord_set = gp.Set(gp.types['byte8array3'])
            coord_set.add(binned)
            bins.append(coord_set)
        binned_coords.append(bins)

    clash_mask = np.full(aligned_xyzs_list[0].shape[0], True)

    if verbose:
        print(f'shape of mask: {clash_mask.shape}')


    # now i neeed to fill up clash_mask with T/F based on clashing..
    for x in range(len(binned_coords)):
        for y in range(len(binned_coords)):

            if x == y: continue# no need to check a monomer against it self

            # start looping over indiviual confomers and their indecies
            for i, (bin_x, bin_y) in enumerate(zip(binned_coords[x], binned_coords[y])):
                #if verbose: print(f'x{x} y{y}: i {i} {np.sum(bin_x.contains(bin_y.items()))}')

                if np.sum(bin_x.contains(bin_y.items())) > threshold:
                    clash_mask[i] = False

    if verbose: print(clash_mask)

    if verbose:
        print(f'found {np.sum(clash_mask)} non_clashing conformers')

    if np.sum(clash_mask) == 0:
        raise ValueError('every confomer clashes')

    return clash_mask

def fast_Hbond_score(
    xyzs,
    base_residue_name_array,
    residue_mirror_array,
    verbose=False,
    extra_length=0,
):
    '''
    Calculates the quick Hbond score on Mconf x Natoms x 3 numpy arrays

    can send in a  Natoms X 3, it will convert into a 1 X Natoms X 3

    returns a (Mconf, ) numpy array of scores.
    '''

    # helper functions in here
    def normalize(a):
        return a / np.linalg.norm(a, axis=-1, keepdims=True)

    #print(len(xyzs.shape))
    if len(xyzs.shape) < 3:
        xyzs = xyzs[np.newaxis, :, :]
        #print(xyzs.shape)


    # get location of Hbonding atoms in the  XYzs
    N_amide_donor_idx, H_amide_donor_idx, C_CO_acceptor_idx, O_CO_acceptor_idx = utils.get_backbone_hbond_index_from_residue_array(
        base_residue_name_array,
        residue_mirror_array,
        verbose=verbose,
    )

    scores = np.zeros((xyzs.shape[0], ))

    # need to check that there are at least 1 acceptor and 1 donor
    if len(H_amide_donor_idx) < 1 or len(O_CO_acceptor_idx) < 1:
        return scores

    # loop over each pair of i, j
    for i in range(len(N_amide_donor_idx)):
        for j in range(len(C_CO_acceptor_idx)):
            rays_HO = xyzs[:, H_amide_donor_idx[i], :] - xyzs[:, O_CO_acceptor_idx[i], :]
            dists = np.linalg.norm(rays_HO, axis=-1,) - 2.00

            #if dists < 0: dists *= 1.5
            #dists[dists < 0] = dists[dists < 0] * 1.5
            #### BCOV changes this!
            dists += (dists * 0.5).clip(None, 0)
            temp = (dists - extra_length).clip(0, None)
            dists = np.minimum(dists, temp)

            ### also a change on the diff > 0

            rays_HO = normalize(rays_HO)
            rays_CO = normalize(xyzs[:, C_CO_acceptor_idx[j], :] - xyzs[:, O_CO_acceptor_idx[j], :])
            rays_NH = normalize(xyzs[:, N_amide_donor_idx[i], :] - xyzs[:, H_amide_donor_idx[i], :])

            # score
            dist_scores = np.square(1 - np.square(dists/0.8).clip(None, 1))
            a_dirscores = (np.sum(rays_CO*rays_HO, axis=-1) * -1).clip(0, 1)
            h_dirscores = (np.sum(rays_NH*rays_HO, axis=-1)).clip(0, 1)

            if verbose:
                print(i, j)
                print(f'dist_scores: {dist_scores} shape: {dist_scores.shape}')
                print(f'a_dirscores: {a_dirscores} shape: {a_dirscores.shape}')
                print(f'h_dirscores: {h_dirscores} shape: {h_dirscores.shape}')


            ### this changes too
            scores += -1 * dist_scores * a_dirscores * h_dirscores * h_dirscores

        scores[scores > 0.0] = 0

    if verbose:
        print(scores)
        print(scores.min(), scores.max())

    return scores

def fast_Hbond_score_old(
    xyzs,
    base_residue_name_array,
    residue_mirror_array,
    verbose=False,
):
    '''
    Calculates the quick Hbond score on Mconf x Natoms x 3 numpy arrays

    can send in a  Natoms X 3, it will convert into a 1 X Natoms X 3

    returns a (Mconf, ) numpy array of scores.
    '''

    # helper functions in here
    def normalize(a):
        return a / np.linalg.norm(a, axis=-1, keepdims=True)

    #print(len(xyzs.shape))
    if len(xyzs.shape) < 3:
        xyzs = xyzs[np.newaxis, :, :]
        #print(xyzs.shape)


    # get location of Hbonding atoms in the  XYzs
    N_amide_donor_idx, H_amide_donor_idx, C_CO_acceptor_idx, O_CO_acceptor_idx = utils.get_backbone_hbond_index_from_residue_array(
        base_residue_name_array,
        residue_mirror_array,
        verbose=verbose,
    )

    scores = np.zeros((xyzs.shape[0], ))

    # need to check that there are at least 1 acceptor and 1 donor
    if len(H_amide_donor_idx) < 1 or len(O_CO_acceptor_idx) < 1:
        return scores

    # loop over each pair of i, j
    for i in range(len(N_amide_donor_idx)):
        for j in range(len(C_CO_acceptor_idx)):
            rays_HO = xyzs[:, H_amide_donor_idx[i], :] - xyzs[:, O_CO_acceptor_idx[i], :]
            dists = np.linalg.norm(rays_HO, axis=-1,) - 2.00

            #if dists < 0: dists *= 1.5
            #### BCOV changes this!
            dists[dists < 0] = dists[dists < 0] * 1.5

            ### also a change on the diff > 0

            rays_HO = normalize(rays_HO)
            rays_CO = normalize(xyzs[:, C_CO_acceptor_idx[j], :] - xyzs[:, O_CO_acceptor_idx[j], :])
            rays_NH = normalize(xyzs[:, N_amide_donor_idx[i], :] - xyzs[:, H_amide_donor_idx[i], :])

            # score
            dist_scores = 1 - (dists/0.8)**2
            a_dirscores = np.sum(rays_CO*rays_HO, axis=-1) * -1
            h_dirscores = np.sum(rays_NH*rays_HO, axis=-1)

            if verbose:
                print(i, j)
                print(f'dist_scores: {dist_scores} shape: {dist_scores.shape}')
                print(f'a_dirscores: {a_dirscores} shape: {a_dirscores.shape}')
                print(f'h_dirscores: {h_dirscores} shape: {h_dirscores.shape}')


            ### this changes too
            scores += -1 * (np.clip(dist_scores, 0.0, 1.0) ** 2 ) * np.clip(a_dirscores, 0.0, 1.0) * np.clip(h_dirscores, 0.0, 1.0) ** 2

        scores[scores > 0.0] = 0

    if verbose:
        print(scores)
        print(scores.min(), scores.max())

    return scores

def fast_Hbond_score_hash(
    m1_xyzs,
    m2_xyzs,
    verbose=False,
):
    '''
    Calculates the quick Hbond score between 2 Mconf x Natoms x 3 numpy arrays

    returns a (Mconf, ) numpy array of scores.
    '''
    assert m1_xyzs.shape[0] == m2_xyzs.shape[0]
    # helper functions in here
    def normalize(a):
        return a / np.linalg.norm(a, axis=-1, keepdims=True)


    C_CO_acceptor_idx_M1 = 0
    O_CO_acceptor_idx_M1 = 1
    C_CO_acceptor_idx_M2 = 0
    O_CO_acceptor_idx_M2 = 1

    N_amide_donor_idx_M1 = None
    H_amide_donor_idx_M1 = None
    N_amide_donor_idx_M2 = None
    H_amide_donor_idx_M2 = None

    if m1_xyzs.shape[1] == 4:
        N_amide_donor_idx_M1 = 2
        H_amide_donor_idx_M1 = -1
    if m2_xyzs.shape[1] == 4:
        N_amide_donor_idx_M2 = 2
        H_amide_donor_idx_M2 = -1

    scores = np.zeros((m1_xyzs.shape[0], ))

    def score():
        # score
        dist_scores = 1 - (dists/0.8)**2
        a_dirscores = np.sum(rays_CO*rays_HO, axis=-1) * -1
        h_dirscores = np.sum(rays_NH*rays_HO, axis=-1)
        return -1 * (np.clip(dist_scores, 0.0, 1.0) ** 2 ) * np.clip(a_dirscores, 0.0, 1.0) * np.clip(h_dirscores, 0.0, 1.0) ** 2



    # M1 NH OC M2
    if N_amide_donor_idx_M1 is not None:
        rays_HO = m1_xyzs[:, H_amide_donor_idx_M1, :] - m2_xyzs[:, O_CO_acceptor_idx_M2, :]
        dists = np.linalg.norm(rays_HO, axis=-1,) - 2.00
        rays_HO = normalize(rays_HO)
        rays_CO = normalize(m2_xyzs[:, C_CO_acceptor_idx_M2, :] - m2_xyzs[:, O_CO_acceptor_idx_M2, :])
        rays_NH = normalize(m1_xyzs[:, N_amide_donor_idx_M1, :] - m1_xyzs[:, H_amide_donor_idx_M1, :])

        scores += score()


    # M2 NH OC M1
    if N_amide_donor_idx_M2 is not None:
        rays_HO = m2_xyzs[:, H_amide_donor_idx_M2, :] - m1_xyzs[:, O_CO_acceptor_idx_M1, :]
        dists = np.linalg.norm(rays_HO, axis=-1,) - 2.00
        rays_HO = normalize(rays_HO)
        rays_CO = normalize(m1_xyzs[:, C_CO_acceptor_idx_M1, :] - m1_xyzs[:, O_CO_acceptor_idx_M1, :])
        rays_NH = normalize(m2_xyzs[:, N_amide_donor_idx_M2, :] - m2_xyzs[:, H_amide_donor_idx_M2, :])

        scores += score()

    scores[scores > 0.0] = 0

    return scores


def build_macrocycles_from_xyzs(
    monomers_xyzs,
    monomers=None,
    monomers_mirror=None,
    max_cycles=1000,
    check_clash=False,
    clash_count=0,
    clash_resl=1.0,
    hbond_score_min=0.0,
    verbose=False,
):
    '''
    given the tiled xyzs of the conformers, and the names of the monomers

    performs the interative alignmnet style of building
    if wanted, thoughs out things that clash

    returns the macrocycle xyzs and the macrocycle atomic_numbers
    '''


    # get the UPPER and LOWER idx for each monomer
    UPPERS_idx = []
    LOWERS_idx = []
    for monomer in monomers:
        UPPERS_idx.append(params.residue_params[monomer]['upper_connect_indices'])
        LOWERS_idx.append(params.residue_params[monomer]['lower_connect_indices'])


    # make a copy of the monomer xyzs
    xyzs = monomers_xyzs.copy()

    # do the intial alignment here
    # this does not do the final monomer alignment to close
    # this just builds the linear (N-1)mer
    for i, m_i_xyzs in enumerate(xyzs):

        # don't do anythin to M(1) or M(n)
        if i == 0 or i == len(xyzs): continue

        xyzs[i] = nerf.align(
            xyzs[i-1],# reference
            m_i_xyzs,# moving
            mapping=(
                UPPERS_idx[i-1], LOWERS_idx[i]
            ),# which atoms in reference get aligned to which atoms in moving
        )




    # now start the iterative build
    '''
    This alignes:
        M3 to M1-M2
        M1 to M2-M3
        M2 to M3-M1

        (etc etc for longer)

    then checks error (rmsds of uppers/lowers)

    then repeats that until error stops droping, or max cycles reached
    '''

    # builds the map (these are C->N)
    maps = []
    for i in range(len(xyzs)):
        maps.append(
            np.concatenate(
                (UPPERS_idx[i], LOWERS_idx[i]),
                axis=-1,
            )
        )


    flank_lower_and_upper = np.empty(
        [monomers_xyzs[i].shape[0], 6, 3]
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

            error[:,i] = utils.rmsd(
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
        if np.sum(condition_mask) == monomers_xyzs[0].shape[0]:
            break

    # return previous becuase the final iteration of the loop is worse than
    # penultimate iteration of the loop

    #print(f'optimized {np.sum(condition_mask)} conformers out of {condition_mask.shape[0]} in {cycle} steps')

    #macrocycle_xyzs_array = [prev_m1_xyzs, prev_m2_xyzs, prev_m3_xyzs]
    # here I need to do a clash check on the monomers
    # and through out the indecies that have clashes on IJKs
    # if we dont check for clashes, make a np array of [true]
    if check_clash:
        clashing_indecies_mask = clash_check(
            prev_xyzs,
            monomers,
            threshold=clash_count,
            resolution=clash_resl,
            verbose=verbose,
        )
    else:
        clashing_indecies_mask = np.ones((prev_xyzs[0].shape[0]), dtype=bool)

    #if verbose:
    #    for i, (monomer_xyz, monomer) in enumerate(zip(prev_xyzs, monomers)):
    #        utils.test_build_molecule(
    #            monomer_xyz[0,:,:],
    #            params.residue_params[monomer]['atoms'],
    #            name=f'C2_test_monomer_{i}',
    #        )

    masked_prev_xyzs = []
    for xyzs in prev_xyzs:
        masked_prev_xyzs.append(
            xyzs[clashing_indecies_mask]
        )

    macrocycle_xyzs, macrocycle_atoms = utils.fragments_to_macrocycles(
        monomers,
        masked_prev_xyzs,
    )

    if hbond_score_min != 0.0:
        hbond_scores = fast_Hbond_score(
            macrocycle_xyzs,
            monomers,
            monomers_mirror,
            verbose=verbose,
        )

        hbond_mask = hbond_scores < (hbond_score_min * -1)
    else:
        hbond_mask = np.ones(macrocycle_xyzs.shape[0], dtype=bool)

    if verbose:
        print(f'minimum error: {np.min(current_error)}')
        print(f'maximum error: {np.max(current_error)}')

    return macrocycle_xyzs[hbond_mask], macrocycle_atoms



def get_backbone_torsions(
    XYZs,
    backbone_idx,
):
    '''
    Given the XYZs of all macrocycles, and the backbone indecies

    uses nerf to get the torsions

    the torsions will be orded like this:

    w_1, phi_1, psi_1, w_2, phi_2, psi_2....

    i.e. order of torsions in backbone is NTerm omega->phi->psi
    NOT
    phi->psi->Cterm omega
    '''

    # get the backbone subset
    backbone_XYZs = XYZs[:,backbone_idx,:]

    # need to preallocate
    # i have to do this becuase three atoms get dropped in nerf
    # a1 a2 a3 are the abcs
    # a4, a5, ... a1, a2, a3 as the XYZs
    # this will give:
    #   dof4, dof5, ... dof1, dof2, dof3
    # which i permute into:
    #   dofN-1, dofN, dof1, dof2, dof3, dof4, ... dofN-2

    all_backbone = np.empty_like(backbone_XYZs)
    all_backbone[:,:-3,:] = backbone_XYZs[:,3:,:]
    all_backbone[:,-3:,:] = backbone_XYZs[:,:3,:]

    dofs = nerf.iNeRF(
        backbone_XYZs[:,:3,:],# abcs. this makes it so the first torsion is "phi"
        all_backbone[:, :, :]# all of the XYZs, rotated
    )

    # the first DOF is the 4th atom int he chain, analgous to PSI of an alpha AA
    # this makes it such that the first DOF corresponds to the N terminal Omega
    # of residue 1.
    permuted_dofs = np.empty_like(dofs)
    permuted_dofs[:,:2,:] = dofs[:,-2:,:]
    permuted_dofs[:,2:,:] = dofs[:,:-2,:]

    # jsut return the torsions
    return permuted_dofs[:,:,-1]
