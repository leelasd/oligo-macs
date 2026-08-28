import sys
import argparse
import glob
import numpy as np
import pandas as pd
import nerf
import torch
torch.set_num_threads(1)

import h5py
import multiprocessing as mp
from collections import defaultdict

import ase
from ase import Atoms
from ase.io import write, read, iread
from ase.units import kcal,mol
from ase.optimize import BFGS
from ase.constraints import FixInternals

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


def _par_minimize(
    XYZs,
    bonds,
    atoms,
    endpoint,
):
    '''
    This will parallel-ly minimze the XYZs

    this returns a default dict that looks like:
    {
        'xyz'      : [np.arrays],
        'energies' : [kcal/mol],
    }
    '''

    # create the defualt dictioary we will return
    results = defaultdict(list)


    for i, xyz in enumerate(XYZs):
        macrocycle = Atoms(
                positions=xyz,
                numbers=atoms,
        )
        macrocycle.set_constraint(
            FixInternals(
                bonds=[[macrocycle.get_distance(*bond), bond] for bond in bonds],
                epsilon=0.03,
            )
        )
        macrocycle.set_calculator(setup_minimization.calculator)

        def save(atoms=macrocycle, results=results):
            results['energies'].append(atoms.get_total_energy()[0] * (1/(kcal/mol)))
            results['xyz'].append(atoms.get_positions())

        # controls if we save ONLY the endpoint of min, or snapshots of the trajectory
        try:
            opt = BFGS(macrocycle, maxstep=0.5, logfile='/dev/null')
            if not endpoint: opt.attach(save, interval=1)
            opt.run(steps=100, fmax=0.005)
        except:
            pass# conitnue here i htink means we skip adding the coordiantes to the results dict

        # save the last coordinates only!!!!!!
        if endpoint:
            save()

        #min_XYZs[i, :, :] = macrocycle.get_positions()
        #min_Es[i] = np.nan_to_num(macrocycle.get_total_energy())[0] * (1/ (kcal/mol))

    #return {'xyzs' : min_XYZs, 'energies' : min_Es}
    return results


def minimize_macrocycle(
    XYZs,
    atoms,
    bonds,
    n_proc,
    endpoint,
):
    '''
    minimizing all confomers,
    and original scoring

    returns
        Msnapshots x Natoms x 3 np array of XYZs after/during minimzation
        Msnapshots, np array of energies (in kcal/mol) after min
    '''
    # send the (slixed XYZs, atoms) tuple to pool

    if XYZs.shape[0] > n_proc:

        with mp.Pool(processes=n_proc) as pool:
            results = pool.starmap(
                _par_minimize,
                [(XYZs[i::(n_proc*10)], bonds, atoms, endpoint) for i in range(n_proc*10)],
            )
    else:

        with mp.Pool(processes=1) as pool:
            results = pool.starmap(
                _par_minimize,
                [(XYZs, bonds, atoms, endpoint)],
            )

    # pool returns
    #{
    #    'points'   : [int],
    #    'xyz'      : [np.arrays],
    #    'energies' : [kcal/mol],
    #}

    # need to first combind all of the defualt dicts
    #combined_results = defaultdict(list)
    #for dict in results:
    #    for key, value in d.items():
    #        combined_results[key].extend(value)

    list_of_xyz = []
    list_of_energies = []

    for dict in results:
        for energy, xyz in zip(dict['energies'], dict['xyz']):
            list_of_xyz.append(xyz[np.newaxis,:,:])
            list_of_energies.append(energy)


    min_XYZs = np.concatenate(
        list_of_xyz,
        axis=0,
    )

    min_Es = np.array(list_of_energies)

    del results
    del list_of_xyz
    del list_of_energies

    relative_min_energies = min_Es - np.min(min_Es)

    return min_XYZs, relative_min_energies, np.min(min_Es)


def align_to_lowestE_conformer(
    macrocycle_xyzs,
    macrocycle_energies,
    backbone_indices,
    macrocycle_name=None,
):
    '''
    aligns all conformers to the lowest energy conformer, calculates RMSDs
    '''

    # test for symmetry in the chemotype
    chemotype = np.array(
        [x for x in macrocycle_name.split('-')[0]],
    )
    priority = np.array(
        macrocycle_name.split('-')[1:],
    )

    symmetric, count = utils.determine_cyclic_symmetry(chemotype, priority)


    # get indenx of lowest E conformer
    lowE_conformer_idx = np.argmin(macrocycle_energies)
    # make copies of that conformer
    lowE_conformers = np.empty_like(macrocycle_xyzs)
    for i in range(lowE_conformers.shape[0]):
        lowE_conformers[i,:,:] = macrocycle_xyzs[lowE_conformer_idx,:,:].copy()


    if not symmetric:
        # align
        aligned_macrocycles_xyzs = nerf.align(
            lowE_conformers,# reference
            macrocycle_xyzs,# moving
            mapping=(backbone_indices, backbone_indices),# all atom alignment
        )
        # calculate RMSD
        RMSDs = np.empty_like(macrocycle_energies)
        for i in range(lowE_conformers.shape[0]):
            RMSDs[i] = utils.rmsd(
                lowE_conformers[i,backbone_indices,:],
                aligned_macrocycles_xyzs[i,backbone_indices,:],
            )

        return RMSDs

    else:
        RMSDs = np.zeros(
            [macrocycle_energies.shape[0], len(count)]
        )
        #  Here i need to change how i overlay the backbones
        # the easist thing for me to do is to make a copy of backbone_indecies
        # and permute it relative to the original
        permuted_backbone_indecies = backbone_indices.copy()
        # align
        aligned_macrocycles_xyzs = nerf.align(
            lowE_conformers,# reference
            macrocycle_xyzs,# moving
            mapping=(backbone_indices, permuted_backbone_indecies),# all atom alignment
        )
        for i, index in enumerate(count):

            if i == 0:
                for x in range(lowE_conformers.shape[0]):
                    RMSDs[x,i] = utils.rmsd(
                        lowE_conformers[x,backbone_indices,:],
                        aligned_macrocycles_xyzs[x,permuted_backbone_indecies,:],
                    )
            else:
                permuted_backbone_indecies = np.roll(
                    permuted_backbone_indecies,
                    int(permuted_backbone_indecies.shape[0] / len(count))
                )
                aligned_macrocycles_xyzs = nerf.align(
                    lowE_conformers,# reference
                    macrocycle_xyzs,# moving
                    mapping=(backbone_indices, permuted_backbone_indecies),# all atom alignment
                )
                for x in range(lowE_conformers.shape[0]):
                    RMSDs[x,i] = utils.rmsd(
                        lowE_conformers[x,backbone_indices,:],
                        aligned_macrocycles_xyzs[x,permuted_backbone_indecies,:],
                    )
        # at this point RMSDs is a [confomer, permute] array. I need to get the
        # the minumun in the second dimension, and return that
        RMSD = np.min(RMSDs, axis=1)

        assert RMSD.shape == macrocycle_energies.shape

        return RMSD


def plot_ff_funnel(
    RMSDs,
    energies,
    macrocycle_name='test',
    out_png_dir='./',
    pnear_kT=0.62,
    pnear_rmsd=1.0,
):
    '''
    use seaborn to plot a pretty forward folding funnel
    calculates Pnear, which gets saved into the filename
    '''
    assert RMSDs.shape[0] == energies.shape[0]

    # first make a data frame
    df = pd.DataFrame({'rmsd':RMSDs, 'energy':energies})

    # calculate Pnear
    df['boltz_E'] = np.exp(
        ((-1.0 * df['energy']) / pnear_kT),
    )
    df['boltz_RMSD'] = np.exp(
        (-1.0 * ( ( df['rmsd']**2) / pnear_rmsd**2) ),
    )
    df['boltz_weight_RMSD'] = df['boltz_RMSD'] * df['boltz_E']
    Pnear = ( df['boltz_weight_RMSD'].sum() ) / ( df['boltz_E'].sum() )

    # make the plot
    f, ax = plt.subplots(1, 1, figsize=(10, 10))
    sns.scatterplot(x='rmsd', y='energy', data=df, s=5, linewidth=0)

    # configure the plot
    ax.set_ylabel('ΔE (kcal/mol)', fontweight='bold')
    ax.set_ylim(-0.1, 6.1)
    ax.set_xlabel('backbone RMSD to lowest energy conformer', fontweight='bold')
    ax.set_xlim(-0.1, 3.1)
    ax.set_title(f'{macrocycle_name}\nPnear: {round(Pnear*1000, 3)/1000}\n kT: {pnear_kT} λ: {pnear_rmsd}', fontweight='bold')
    plt.tight_layout()

    # save the plot
    if out_png_dir[-1] != '/': out_png_dir = out_png_dir + '/'

    plt.savefig(f'{out_png_dir}{macrocycle_name}_{Pnear}.svg', dpi=300)

def write_pdbs(
        xyzs,
        atoms,
        energies,
        out_pdb_dir,
        max_conformers,
        macrocycle_name,
):
    '''
    Writes up to the mxa_confmers of Lowest Energy conformers to a PDB file
    '''

    sorted_energies_idx = np.argsort(energies)

    if sorted_energies_idx.shape[0] < max_conformers:

        for i in sorted_energies_idx:
            macrocycle = Atoms(
                    positions=xyzs[i, :, :],
                    numbers=atoms,
            )
            write(f'{out_pdb_dir}{macrocycle_name}.pdb', macrocycle, append=True)


    else:
        for i in sorted_energies_idx[:max_conformers]:
            macrocycle = Atoms(
                    positions=xyzs[i, :, :],
                    numbers=atoms,
            )
            write(f'{out_pdb_dir}{macrocycle_name}.pdb', macrocycle, append=True)

def save_HDF5(
    XYZs,
    premin_XYZs,
    atoms,
    deltaEs,
    RMSDs,
    pdb_dir,
    macrocycle_name,
):
    '''
    makes a HDF5 file that contains all of the confoemrs, and relavent info
    '''
    with h5py.File(f'{pdb_dir}{macrocycle_name}.hdf5', 'w') as f:
        XYZs_dataset = f.create_dataset('XYZs', data=XYZs)
        premin_dataset = f.create_dataset('premin_XYZs', data=premin_XYZs)
        atoms_dataset = f.create_dataset('atoms', data=atoms)
        deltaEs_dataset = f.create_dataset('deltaEs', data=deltaEs)
        RMSDs_dataset = f.create_dataset('RMSDs', data=RMSDs)


def get_arguments(
    *argv,
):
    '''
    Returns the argument parser, given all of the command line stuff
    '''


    parser = argparse.ArgumentParser(
        description="creates ff_folding funnels",
        fromfile_prefix_chars='@',
    )

    parser.add_argument(
        '-i',
        action='store',
        required=True,
        type=str,
        help="full path to input macrocycle HDF5, or the chemotype combo HDF5",
    )

    parser.add_argument(
        '--chemical',
        action='store',
        required=False,
        type=str,
        help="name of chemical to process, this needs to exist in the input HDF5",
    )

    parser.add_argument(
        '--pnear_kT',
        action='store',
        required=False,
        type=float,
        default=0.62,
        help="value for kT used in the Pnear calculation, defaults to 0.62",
    )

    parser.add_argument(
        '--hbond_min',
        action='store',
        required=False,
        type=float,
        default=0.0,
        help="positive number, multiplied by -1 inside, high energy Hbond score allowed through..",
    )

    parser.add_argument(
        '--pnear_rmsd',
        action='store',
        required=False,
        type=float,
        default=0.3,
        help="value for Lamda used in Pnear calculation, defaults to 0.3",
    )

    parser.add_argument(
        '--max_conformers',
        action='store',
        required=False,
        type=int,
        default=100,
        help="max number of low E conformers that wilkl be saved to PDBs",
    )

    parser.add_argument(
        '--max_cycles',
        action='store',
        required=False,
        type=int,
        default=10,
        help="max number cycles used in the intial build (default 200)",
    )

    parser.add_argument(
        '--limit',
        action='store',
        required=False,
        type=int,
        default=None,
        help="max number of IJK(L)s to attmept to minimze (defualt: None)",
    )

    parser.add_argument(
        '-j',
        action='store',
        required=False,
        type=int,
        default=20,
        help="number of cores availble to the job",
    )

    parser.add_argument(
        '--verbose',
        action='store_true',
        dest='verbose',
        help="loweder output to terminal for debugging",
    )

    parser.add_argument(
        '--clash_check',
        action='store_true',
        dest='clash_check',
        help="will thorughout conformers that clash, (default is not to)",
    )

    parser.add_argument(
        '--endpoint_only',
        action='store_true',
        dest='endpoint_only',
        help="will only save the endpoint of minization (defualt snaphots of the minimization trajectory)",
    )

    parser.add_argument(
        '--clash_count',
        action='store',
        required=False,
        type=int,
        default=1,
        help="max number of clashes tolerated",
    )

    parser.add_argument(
        '--clash_resl',
        action='store',
        required=False,
        type=float,
        default=1.5,
        help="Voxel size in angstroms used form clash check",
    )

    parser.add_argument(
        '--save_hdf5',
        action='store_true',
        dest='save_hdf5',
        help="Save minimized XYZs, deltaE, RMSD, symmetry to a HDF5 (will put them in pdb_dir)",
    )

    parser.add_argument(
        '-png_dir',
        action='store',
        required=False,
        type=str,
        default='/net/scratch/psalveso/ncaa_hash_output/4mer_xyz_hash_pre_min_6/PNG/',
        help="location where PNG files of forward folding funnels will be saved",
    )

    parser.add_argument(
        '-pdb_dir',
        action='store',
        required=False,
        type=str,
        default='/net/scratch/psalveso/ncaa_hash_output/4mer_xyz_hash_pre_min_6/PDBS/MIN_PDBS/',
        help="location where PDB files of minimzed conformers of PDBs",
    )

    parser.add_argument(
        '-hdf5_dir',
        action='store',
        required=False,
        type=str,
        default='/net/scratch/psalveso/ncaa_hash_output/HDF5_2/',
        help="Path to the all of the HDF5s in which monomers are located",
    )

    parser.set_defaults(
        verbose=False,
        save_hdf5=False,
        endpoint_only=False,
        clash_check=False,
    )
    return parser.parse_args()


if __name__ == '__main__':



    #### this is from analyze_macrycle_no_min
    #### changing work flow to take advantage of the IJK storage method now
    args = get_arguments(sys.argv)
    # MACRO 1, get base info needed to load all the required confomres
    # get full name of macrocycle:
    if args.chemical is not None:
        macrocycle_name = utils.get_full_name_from_full_path(f'./{args.chemical}.hdf5')
        # get the np array of base reisdue names:
        base_residue_name_array, residue_mirror_array, full_residue_name_array = utils.get_base_residue_name_array_from_full_path(f'./{args.chemical}.hdf5')
    else:
        macrocycle_name = utils.get_full_name_from_full_path(args.i)
        base_residue_name_array, residue_mirror_array, full_residue_name_array = utils.get_base_residue_name_array_from_full_path(args.i)

    if args.verbose:
        print(f'{macrocycle_name}')
        print(f'{base_residue_name_array}')
        print(f'{residue_mirror_array}')
        print(f'{full_residue_name_array}')
    # get the backbone indcies for the macrocyle, for RMSD alignments
    backbone_indices = utils.fragments_to_macrocycle_backbone_indecies(
        base_residue_name_array,
    )

    bonds = utils.get_bonds_for_macrocycle(base_residue_name_array, residue_mirror_array)

    chemotype = macrocycle_name.split('-')[0]

    # MACRO 2 load all of the XYZs that we will need from the HDF5s
    monomers_xyzs = utils_build.load_monomers(
        base_residue_name_array,
        residue_mirror_array,
        args.hdf5_dir,
    )


    if args.verbose:
        for base, m_xyzs in zip(base_residue_name_array, monomers_xyzs):
            print(f'{base}: {m_xyzs.shape}')


    if args.chemical is not None:
        # MACRO 3, load the IJKs from the input HDF5 file
        with h5py.File(f'{args.i}', 'r') as f:

            IJKs = f[f'{args.chemical}'][:]

        if args.verbose:
            print(f'shape of IJK(L)s               : {IJKs.shape}')
    else:
        # MACRO 3, load the IJKs from the input HDF5 file
        with h5py.File(f'{args.i}', 'r') as f:
            keys = list(f.keys())
            if 'ijk' in keys:
                IJKs = f['ijk'][:]
            elif 'ijkl' in keys:
                IJKs = f['ijkl'][:]
            else:
                print(f'ijk nor ijkls not HDF5!!!')
                quit()
            if args.verbose:
                print(f'all datasets                : {f.keys()}')

    if args.verbose:
        print(f'shape of IJK(L)s               : {IJKs.shape}')
        #unique = np.unique(IJKs, axis=0)
        #print(f'shape of unique IJK(L)s        : {unique.shape}')


    # provide the option of not miniming everything, should there be too many...
    if args.limit is not None:
        if args.limit > IJKs.shape[0]:
            pass
        else:
            random_indecies = np.random.choice(IJKs.shape[0], size=args.limit, replace=False)
            IJKs = IJKs[random_indecies, :]

        if args.verbose:
            print(f'random IJKs                : {IJKs.shape}')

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
        monomers_mirror=residue_mirror_array,
        max_cycles=args.max_cycles,
        check_clash=args.clash_check,
        clash_count=args.clash_count,
        clash_resl=args.clash_resl,
        hbond_score_min=args.hbond_min,
        verbose=args.verbose,
    )

    # testing
    if args.verbose:
        print(f'shape of XYZs           : {macrocycles_xyzs.shape}')

        #for i in np.random.random_integers(0, macrocycles_xyzs.shape[0]-1, size=10):
        #    utils.test_build_molecule(
        #        macrocycles_xyzs[i,:,:],
        #        macrocycles_atoms,
        #        name=f'test_{i}',
        #    )
        macrocycles_xyzs = macrocycles_xyzs[:args.j+1,:,:]
        print(f'shape of shortened XYZs : {macrocycles_xyzs.shape}')

    # for log file to figure out what is taking a very long time
    print(f'{macrocycle_name} XYZs : {macrocycles_xyzs.shape}')
    if macrocycles_xyzs.size == 0:
        quit()

    # MACRO 5
    # start minimizing the conformers with AIMNet
    min_xyzs, min_Es, minimum_energy = minimize_macrocycle(
        macrocycles_xyzs,
        macrocycles_atoms,
        bonds,
        args.j,
        args.endpoint_only,
    )

    if args.endpoint_only:
        assert min_xyzs.shape == macrocycles_xyzs.shape
        assert min_xyzs.shape[0] == min_Es.shape[0]

    # i can delete the pre minimized XYZs at this point
    # if I do not want to save an oupt HDF5
    if not args.save_hdf5:
        macrocycles_xyzs = None

    # testing
    if args.verbose:
        print(f'shape of min XYZs      : {min_xyzs.shape}')
        print(f'shape of min energies  : {min_Es.shape}')
        print(f'energies               : {min_Es[:5]}')

    # MACRO 6
    lowE_RMSDs = align_to_lowestE_conformer(
        min_xyzs,
        min_Es,
        backbone_indices,
        macrocycle_name=macrocycle_name,
    )

    # testing
    if args.verbose:
        print(f'shape of RMSDs      : {lowE_RMSDs.shape}')
        print(f'RMSDs               : {lowE_RMSDs[:5]}')

    # MACRO 7
    # create the forward folding funnel
    plot_ff_funnel(
        lowE_RMSDs,
        min_Es,
        macrocycle_name,
        out_png_dir=args.png_dir,
        pnear_kT=args.pnear_kT,
        pnear_rmsd=args.pnear_rmsd,
    )

    # MACRO 8
    # write the max_conformers lowest energy conformers to a PDB file
    write_pdbs(
        min_xyzs,
        macrocycles_atoms,
        min_Es,
        args.pdb_dir,
        args.max_conformers,
        macrocycle_name,
    )

    if args.save_hdf5:
        save_HDF5(
            min_xyzs,
            macrocycles_xyzs,
            macrocycles_atoms,
            min_Es + minimum_energy,
            lowE_RMSDs,
            args.pdb_dir,
            macrocycle_name,
        )
