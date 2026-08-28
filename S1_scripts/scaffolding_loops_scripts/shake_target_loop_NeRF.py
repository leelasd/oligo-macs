import numpy as np
np.set_printoptions(suppress=True)
import tqdm
import nerf

# pyrosetta based imports
import pyrosetta
from pyrosetta.rosetta.utility import vector1_numeric_xyzVector_double_t as rosetta_xyz_vec


# needs to be structres as list of atom names
# N -> C
atoms_from_resName_dict = {
    'Alpha' : ['N', 'CA', 'C'],
    'Beta' : ['N', 'CA', 'CM', 'C'],
    'CYB' : ['N', 'CA', 'CB', 'SG', 'CD', 'CE']
}

# order for backbone atoms for patched residues
patch_atoms_from_resName_dict = {
    'Nterm' : ['CO', 'OP1', 'N', 'CA', 'C'],
    'Cterm' : [ 'N', 'CA', 'C', 'O', 'NM'],
    'single_AA' : ['CO', 'OP1', 'N', 'CA', 'C', 'O', 'NM'],
}

atom_mass_dict = {
    'C' : 6,
    'N' : 7,
    'O' : 8,
    'H' : 1,
    'Cl' : 17,
    'F' : 9,
    'S' : 16,
    '1' : 1,
    '2' : 1,
    '3' : 1,
}

def _get_XYZ_matrix(
    input_pose
):
    """
    Given the target pose
    returns:

    a Nx3 array numpy array with the XYZ as columns,
    and backbone atoms as rows

    """
    coords = rosetta_xyz_vec()
    # loop over each residue in the loop
    for res_index in range(1, len(input_pose.residues)+1):
        # loop over the correct set of atoms depending on the residue's name
        #print(input_pose.residue(res_index).n_mainchain_atoms())

        if input_pose.residue(res_index).n_mainchain_atoms() == 3:
            #print('this is alpha-AA or alpha-peptoid')
            for atom in atoms_from_resName_dict['Alpha']:
                coords.append(input_pose.residues[res_index].xyz(atom))
        elif input_pose.residue(res_index).n_mainchain_atoms() == 4:
            #print('this is beta-AA or beta-peptoid')

            # check for the annoying patch
            if input_pose.residue(res_index).name3() == 'GLY':
                for atom in atoms_from_resName_dict['Alpha']:
                    coords.append(input_pose.residues[res_index].xyz(atom))
            else:
                for atom in atoms_from_resName_dict['Beta']:
                    coords.append(input_pose.residues[res_index].xyz(atom))

        elif input_pose.residue(res_index).n_mainchain_atoms() == 6:
            if input_pose.residue(res_index).name3() == 'CYB':
                for atom in atoms_from_resName_dict['CYB']:
                    coords.append(input_pose.residues[res_index].xyz(atom))
        else:
            print(input_pose.residues[res_index])
            print(f'DO NOT KNOW HOW TO GET BACKBONE XYZs for {res_index} of loop')
            print('THIS WILL CAUSE AN ERROR DOWN STREAM...')

    flat_array = []

    for index in range(1, len(coords)+1):
        flat_array.append([coord for coord in coords[index]])

    return np.array([flat_array])

def _get_XYZ_matrix_NCAA(
    input_pose
):
    """
    Given the target pose
    returns:

    a Nx3 array numpy array with the XYZ as columns,
    and backbone atoms as rows

    """

    coords = rosetta_xyz_vec()
    # loop over each residue in the loop
    if input_pose.size() == 1:
        for atom in patch_atoms_from_resName_dict['single_AA']:
            coords.append(input_pose.residues[1].xyz(atom))
    else:
        for res_index in range(1, len(input_pose.residues)+1):
            # loop over the correct set of atoms depending on the residue's name
            #print(input_pose.residue(res_index).n_mainchain_atoms())
            if res_index == 1:
                for atom in patch_atoms_from_resName_dict['Nterm']:
                    coords.append(input_pose.residues[res_index].xyz(atom))
            elif res_index == len(input_pose.residues):
                for atom in patch_atoms_from_resName_dict['Cterm']:
                    coords.append(input_pose.residues[res_index].xyz(atom))
            elif input_pose.residue(res_index).n_mainchain_atoms() == 3:
                #print('this is alpha-AA or alpha-peptoid')
                for atom in atoms_from_resName_dict['Alpha']:
                    coords.append(input_pose.residues[res_index].xyz(atom))
            elif input_pose.residue(res_index).n_mainchain_atoms() == 4:
                #print('this is beta-AA or beta-peptoid')
                # check for the annoying patch
                if input_pose.residue(res_index).name3() == 'GLY':
                    for atom in atoms_from_resName_dict['Alpha']:
                        coords.append(input_pose.residues[res_index].xyz(atom))
                else:
                    for atom in atoms_from_resName_dict['Beta']:
                        coords.append(input_pose.residues[res_index].xyz(atom))
            elif input_pose.residue(res_index).n_mainchain_atoms() == 6:
                if input_pose.residue(res_index).name3() == 'CYB':
                    for atom in atoms_from_resName_dict['CYB']:
                        coords.append(input_pose.residues[res_index].xyz(atom))
            else:
                print(input_pose.residues[res_index])
                print(f'DO NOT KNOW HOW TO GET BACKBONE XYZs for {res_index} of loop')
                print('THIS WILL CAUSE AN ERROR DOWN STREAM...')
    flat_array = []

    for index in range(1, len(coords)+1):
        flat_array.append([coord for coord in coords[index]])

    return np.array([flat_array])

def _get_ALL_XYZ_NCAA(
    input_pose
):
    """
    Given the target pose
    returns:

    a [N] list of atomic numbers for the atoms in the loop
    and an XYZs matrix of every atom in the loop

    import that xyzs look like this:

    CO-OP1-N ......... C-O-NM

    """
    ANUMS = []
    coords = rosetta_xyz_vec()
    # loop over each residue in the loop
    if input_pose.size() == 1:
        pass
        coords.append(input_pose.residue(1).xyz('CO'))
        coords.append(input_pose.residue(1).xyz('OP1'))
        ANUMS.append(6)
        ANUMS.append(8)
        NUM_ATOMS = len(input_pose.residues[1].atoms())
        for atom_index in range(1, NUM_ATOMS+1):
            xyz = input_pose.residue(1).xyz(atom_index)
            atom_name =  input_pose.residue(1).atom_name(atom_index).strip()
            if atom_name == 'NV': continue
            if atom_name in ['CO', 'CP2', 'OP1', '1HP2', '2HP2', '3HP2', 'C', 'O', 'NM', 'CN', 'HM', '1HN', '2HN', '3HN',]: continue
            ANUMS.append(atom_mass_dict[atom_name[0]])
            coords.append(xyz)
        coords.append(input_pose.residue(1).xyz('C'))
        coords.append(input_pose.residue(1).xyz('O'))
        coords.append(input_pose.residue(1).xyz('NM'))
        ANUMS.append(6)
        ANUMS.append(8)
        ANUMS.append(7)
    else:
        for res_index in range(1, len(input_pose.residues)+1):
            # loop over the correct set of atoms depending on the residue's name
            #print(input_pose.residue(res_index).n_mainchain_atoms())
            #print(input_pose.residue(res_index))
            if res_index != 1 and res_index != len(input_pose.residues):
                #print(input_pose.residue(res_index))
                NUM_ATOMS = len(input_pose.residues[res_index].atoms())
                for atom_index in range(1, NUM_ATOMS+1):
                    xyz = input_pose.residue(res_index).xyz(atom_index)
                    atom_name =  input_pose.residue(res_index).atom_name(atom_index).strip()
                    if atom_name == 'NV': continue
                    ANUMS.append(atom_mass_dict[atom_name[0]])
                    coords.append(xyz)
            #'CO', 'OP1',
            elif res_index == 1:
                coords.append(input_pose.residue(1).xyz('CO'))
                coords.append(input_pose.residue(1).xyz('OP1'))
                ANUMS.append(6)
                ANUMS.append(8)
                #print(input_pose.residue(res_index))
                NUM_ATOMS = len(input_pose.residues[res_index].atoms())
                for atom_index in range(1, NUM_ATOMS+1):
                    xyz = input_pose.residue(res_index).xyz(atom_index)
                    atom_name =  input_pose.residue(res_index).atom_name(atom_index).strip()
                    if atom_name == 'NV': continue
                    if atom_name in ['CO', 'CP2', 'OP1', '1HP2', '2HP2', '3HP2',]: continue
                    ANUMS.append(atom_mass_dict[atom_name[0]])
                    coords.append(xyz)
            elif res_index == len(input_pose.residues):
                #print(input_pose.residue(res_index))
                NUM_ATOMS = len(input_pose.residues[res_index].atoms())
                for atom_index in range(1, NUM_ATOMS+1):
                    xyz = input_pose.residue(res_index).xyz(atom_index)
                    atom_name =  input_pose.residue(res_index).atom_name(atom_index).strip()
                    if atom_name == 'NV': continue
                    if atom_name in ['C', 'O', 'NM', 'CN', 'HM', '1HN', '2HN', '3HN']: continue
                    ANUMS.append(atom_mass_dict[atom_name[0]])
                    coords.append(xyz)
                coords.append(input_pose.residue(len(input_pose.residues)).xyz('C'))
                coords.append(input_pose.residue(len(input_pose.residues)).xyz('O'))
                coords.append(input_pose.residue(len(input_pose.residues)).xyz('NM'))
                ANUMS.append(6)
                ANUMS.append(8)
                ANUMS.append(7)

    flat_array = []

    for index in range(1, len(coords)+1):
        flat_array.append([coord for coord in coords[index]])

    #print(f'{np.array([flat_array]).shape}  {len(ANUMS)}')
    #print(ANUMS[:3], ANUMS[-3:])

    assert ANUMS[0] == ANUMS[-3] and ANUMS[1] == ANUMS[-2] and ANUMS[2] == ANUMS[-1]
    assert len(ANUMS) == np.array([flat_array]).shape[1]

    return np.array([flat_array]), ANUMS


def shake_target_loop_NeRF(
    loop_pose,
    shake_N=10000,
    shake_F=1.0,
    NCAA=False,
):
    """
    Given a loop Pose, uses NeRF to shake the N and C coords of the loop

    returns:
        a numpy array of all xyzs for the loop

        the two Nx3x3 coordinate arrays for the N and C terminal residues
        in the loop pose shake
    """
    # first get the XYZ matrix for N CA C for each atom in the loop
    LOOP_ANUMS = None
    all_xyz_array = None

    if NCAA:
        print(f'perfomring this on NCAA...')
        loop_xyz_array = _get_XYZ_matrix_NCAA(loop_pose)
        all_xyz_array, LOOP_ANUMS = _get_ALL_XYZ_NCAA(loop_pose)
        print(LOOP_ANUMS, len(LOOP_ANUMS))
    else:

        all_xyz_array = _get_XYZ_matrix(loop_pose)

    # from this get abc_array and xyz_array
    abc = loop_xyz_array[:,:3,:]
    xyz = loop_xyz_array[:,3:,:]

    # from the split xyz and abc get the dof that connect them
    dof = nerf.iNeRF(abc, xyz)

    # make replicates of dof and perterb
    dofs = np.repeat(dof, shake_N, axis=0)

    nerf.perturb_dofs(dofs, factor=shake_F)

    # make replciates of abc
    abcs = np.repeat(abc, shake_N, axis=0)

    # get all xyzs from abcs and dofs
    xyzs = nerf.NeRF(abcs, dofs)

    Nter_coords = abcs
    Cter_coords = xyzs[:,-3:,:]

    return loop_xyz_array, Nter_coords, Cter_coords, all_xyz_array, LOOP_ANUMS

if __name__ =='__main__':
    # tests here
    import pyrosetta
    from pyrosetta.io import pose_from_pdb
    from pyrosetta.rosetta.core.pose import Pose
    from pyrosetta.rosetta.core.chemical import residue_type_base_name
    from loopPose_from_pdb import loopPose_from_pdb
    pyrosetta.init('-mute all -in:file:extra_res_fa ./_inputs/430_pc_v3.params')

    # make a half loop to shake
    working_master_list = './_tests/3mers_loopNames_abspath.csv'

    # make two poses to splice
    test_indexes_2D = [[7485, 5169], [7484, 5161], [7483, 5121]]# first tuple is a good splice
    test_index_2D_np = np.array(test_indexes_2D, dtype=np.int32)

    # make the two poses
    loop = loopPose_from_pdb(test_index_2D_np[0][0], master_list_path=working_master_list)

    print(loop.residue(2).name())
    base_name = residue_type_base_name(loop.residue(2).type())
    print(base_name)
    #run the shaker with values to point to
    all_xyz, Ncoords, Ccoords = shake_target_loop_NeRF(
        loop,
    )
    print(f'shape of Ncoords: {Ncoords.shape}')
    print(f'dimension of Ncoords: {Ncoords.ndim}')
    print(f'dtype of Ncoords: {Ncoords.dtype}')
    print(f'shape of Ccoords: {Ccoords.shape}')
    print(f'dimension of Ccoords: {Ccoords.ndim}')
    print(f'dtype of Ccoords: {Ccoords.dtype}')
    print(f'1st two elements of Ncoords:\n{Ncoords[0:2,:,:]}')
    print(f'1st two elements of Ccoords:\n{Ccoords[0:2,:,:]}')
    print(f'C term coords of all xyz:\n{all_xyz[:,-3:,:]}')
