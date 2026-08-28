import sys
import argparse
import glob
import numpy as np
import pyrosetta
from pyrosetta.io import pose_from_pdb
from pyrosetta.rosetta.core.select.residue_selector import ResidueIndexSelector
from pyrosetta.rosetta.core.select.residue_selector import ChainSelector
from pyrosetta.rosetta.utility import vector1_std_string as vec1_string
from pyrosetta.rosetta.utility import vector1_numeric_xyzVector_double_t as xyzVector


# imports from this package
from cyclize_stapler_NCAAs import cyclize_stapler


def get_arguments(
    *argv,
):
    '''
    Returns the argument parser, given all of the command line stuff
    '''
    parser = argparse.ArgumentParser(
        description="Staple loops from hash table onto a loop docked to a target",
        fromfile_prefix_chars='@',
    )

    # input/output related arguments
    parser.add_argument( '-scaffold_dir', action='store', required=True, type=str, help="Path to the all of the target:loop complex to cyclize" )
    parser.add_argument( '-output_dir', action='store', required=True, type=str, help="Path to where all output PDBs will be saved" )
    parser.add_argument( '-subdirs', action='store', required=False, default=None, type=int, help="Number of possible sub directories to save output" )

    parser.add_argument( '-loop_chain', action='store', required=False, type=str, default='2', help="PDB chain letter or Rosetta chain number for the location of the loop (default: 2)" )
    parser.add_argument( '-phi', action='store', required=False, type=float, default=None, help="Phi torsion angle to set the termnal phi. use to pertube molecule to be closed" )
    parser.add_argument( '-psi', action='store', required=False, type=float, default=None, help="psi torsion angle to set the termnal psi. use to pertube molecule to be closed" )
    parser.add_argument( '-theta_1', action='store', required=False, type=float, default=None, help="theta torsion angle to set the first theta. use to pertube molecule to be closed" )

    parser.add_argument( '-final_target_line', action='store', required=True, type=int,  help="The line in the PDB file where the target ends (line of TER between target and loop)" )

    # hash function related arguments
    parser.add_argument( '-cart_resl', action='store', required=False, type=float, default=0.5, help="Cartesian resolution for hash table (default: 0.3)" )
    parser.add_argument( '-ori_resl', action='store', required=False, type=float, default=10.0, help="Angle resolution for the hash table (default: 5.0)" )
    parser.add_argument( '-cart_bound', action='store', required=False, type=float, default=512.0, help="Cartesian bound for hash table (default: 512.0)" )
    parser.add_argument( '-shake_number', action='store', required=False, type=int, default=10000, help="Number of shakes used in hash table generation (default: 10000)" )
    parser.add_argument( '-shake_factor', action='store', required=False, type=float, default=1.0, help="Shake factor used in hash table generation (default: 1.0)" )
    parser.add_argument( '-hash_path', action='store', required=False, type=str, default='/home/psalveso/git_repositories/macrocyclizer/_hashtables/', help="path to hash table and KV array on disk" )
    parser.add_argument( '-hash_version', action='store', required=False, type=str, default='090319-raw7mil', help="Name of the hash table" )
    parser.add_argument( '-hdf5', action='store', required=False, type=str, default='/home/psalveso/git_repositories/macrocyclizer/_hdf5s/090319-raw7mil.hdf5', help="Path and name to hdf5 for the specified hash table" )
    parser.add_argument( '-chemical', action='store', required=False, type=str, default=None, help="Name of chemical to use for NCAA closure..." )


    # fragment size to use
    parser.add_argument( '-size', action='store', required=True, type=str, help="Size of fragment you want to attempt to splice on (e.g. 7mers or 3mers etc)")

    # filtering matches related arguments
    # clash filters
    #parser.add_argument( '-target_bin_coords', action='store', required=False, type=float, defualt=512.0, help="cartesian bound for hash table (defualt: 512.0)" )
    parser.add_argument( '-grid_shake_repeats', action='store', required=False, type=int, default=10000, help="Number of shakes to apply to target for clash check (default: 10000)" )
    parser.add_argument( '-grid_resolution', action='store', required=False, type=float, default=1.0, help="Angstrom resolution for binning coordinates for clash check (default: 1.0)" )
    parser.add_argument( '-grid_pert_mag', action='store', required=False, type=float, default=0.5, help="Magintude of how hard the the target and loop are shaken to check for clashes (default: 0.5)" )
    parser.add_argument( '-grid_clash_threshold', action='store', required=False, type=int, default=0, help="Number of clashes tolerated between target and loop before macrocycle is discarded (default: 0)" )

    # distance cut off filters
    parser.add_argument( '-ref_point', action='store', required=False, type=int, default=None, help="Rosetta residue index for residue from which the distance filter will be applied (default: None" )
    parser.add_argument( '-distance_cutoff', action='store', required=False, type=float, default=7.0, help="Distance in angstorms away from reference point an atom needs to be to count as close (default: 7.0 A)" )
    parser.add_argument( '-distance_cutoff_count', action='store', required=False, type=int, default=1, help="Number of Ns and CAs (checked independently) that need to be within distance_cutoff to pass filter (default: 1)" )

    # building macrocycle related arguments
    parser.add_argument( '-relax_number', action='store', required=False, type=int, default=500, help="Number of attempts to relax built macrocycles (default: 500)" )

    # rosetta related arguments
    parser.add_argument( '-extra_res', dest='extra_res', action='append', required=False, type=str, default=None, help="Path and name of extra residue required to rosetta" )

    # PDB label stuff
    parser.add_argument( '-pdb_labels', action='store_false', dest='no_pdb_labels', help="stops writing PDBLabels into the pose" )


    # disulfide stuff
    parser.add_argument( '-disulfide', action='store_false', dest='disulfides', help="changes behavior or modules if we are closing with disulfidies" )


    # development related arugments
    parser.add_argument( '-DEBUG', action='store_true', dest='DEBUG', help="switches to development mode, turns off pdb dumping" )
    parser.set_defaults(DEBUG=False, pdb_labels=True, disulfide=False)

    # return all of the arugments
    return parser.parse_args()

def get_init_string(
    extra_res,
):
    '''
    Formats the string for pyrosetta.init() with extra residues that are needed
    '''
    string = '-beta -mute all '
    if extra_res is None:
        return string
    else:
        for res in extra_res:
            string += '-in:file:extra_res_fa ' + res + ' '

    return string

def main(
    command_line_arguments,
):
    '''
    Given the command line input paramters,

    runs cyclize_stapler
    '''
    test_target_bin_coords=None

    # 1. get the command line arguments
    args = get_arguments(command_line_arguments)

    # 2. initilze pyrosetta with the extra residues, if needed
    pyrosetta.init(
        get_init_string(
            args.extra_res,
        )
    )

    # 3. glob all of the input pdb files
    #    test if the path has a forward slash in it...
    if args.scaffold_dir[-1] == '/':
        PDB_files = glob.glob(
            f'{args.scaffold_dir}*.pdb'
        )
    else:
        PDB_files = glob.glob(
            f'{args.scaffold_dir}/*.pdb'
        )


    # 4. loop over all PDB files in the glob,
    #    build the chain selector to select the loop chain,
    #    create the pose,
    #    get the XYZs for the CA of the reference point, if given
    #    run the stapler
    for PDB_file in PDB_files:

        print(PDB_file)

        name = PDB_file.split('/')[-1].split('.')[0]

        print(f'searching for {args.size} that close')

        chain_string = vec1_string()
        chain_string.append(args.loop_chain)
        chain_selector = ChainSelector()
        chain_selector.set_chain_strings(chain_string)

        complex_pose = pose_from_pdb(PDB_file)

        if args.ref_point is not None:
            print(f'getting xyz of CA of res {args.ref_point}')
            if args.DEBUG: print(f'residue: {complex_pose.residues[args.ref_point]}')
            if args.DEBUG: print(f'sequence: {complex_pose.sequence()}')
            ref_coords_holder = xyzVector()
            ref_coords_holder.append(
                complex_pose.residues[args.ref_point].xyz('CA')
            )
            for coord in ref_coords_holder:
                ref_coords = np.array(coord)

        else:
            ref_coords = None
            print('Not calculating a reference point, will not filter on distance')

        #print(ref_coords)
        #print(ref_coords.shape)
        #chain_A_selector.apply(complex_pose)
        #chain_B_selector.apply(complex_pose)
        #print(complex_pose)
        #print(chain_A_selector.apply(complex_pose))
        #print(chain_B_selector.apply(complex_pose))

        #print(chain_selector.apply(complex_pose))
        #print(complex_pose)

        if args.pdb_labels:
            print('will write PDBLabels')
        else:
            print('will not write PDBLabels')

        _ =  cyclize_stapler(
            complex_pose,
            chain_selector,
            target_PDB=PDB_file,
            extra_name=name,
            phi=args.phi,
            psi=args.psi,
            theta_1=args.theta_1,
            cart_resl=args.cart_resl,
            ori_resl=args.ori_resl,
            cart_bound=args.cart_bound,
            shake_N=args.shake_number,
            shake_F=args.shake_factor,
            frag_size=args.size,
            target_bin_coords=None,# I do not have a way yet to add these to the command line.....
            grid_shake_repeats=args.grid_shake_repeats,
            grid_resl=args.grid_resolution,
            grid_pert_mag=args.grid_pert_mag,
            grid_clash_threshold=args.grid_clash_threshold,
            ref_point=ref_coords,# this will be None or a (3, ) numpy array of floats
            distance_cutoff=args.distance_cutoff,
            distance_cutoff_count=args.distance_cutoff_count,
            relax_N=args.relax_number,
            hash_location =args.hash_path,
            hash_version=f'{args.hash_version}_{args.size}',
            chemical=args.chemical,
            master_hdf5=args.hdf5,
            out_pdb_path=args.output_dir,
            sub_dirs=args.subdirs,
            final_target_line=args.final_target_line,
            write_pdb_labels=args.pdb_labels,
            no_dump=args.DEBUG,
            disulfide=args.disulfide
        )


if __name__ =='__main__':

    main(sys.argv)
