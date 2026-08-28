import pyrosetta
from pyrosetta.rosetta.utility import vector1_numeric_xyzVector_double_t as rosetta_xyz_vec
from pyrosetta.rosetta.core.pose import Pose
from pyrosetta.rosetta.core.pose import append_subpose_to_pose
from pyrosetta.rosetta.core.chemical import residue_type_base_name
from pyrosetta.rosetta.protocols.simple_moves import MutateResidue
# for remove variant type
from pyrosetta.rosetta.core.pose import remove_variant_type_from_pose_residue as rmvt
from pyrosetta.rosetta.core.chemical import UPPER_TERMINUS_VARIANT
from pyrosetta.rosetta.core.chemical import LOWER_TERMINUS_VARIANT
from pyrosetta.rosetta.core.chemical import CUTPOINT_LOWER
from pyrosetta.rosetta.core.chemical import CUTPOINT_UPPER
from pyrosetta.rosetta.core.pose import add_variant_type_to_pose_residue
from pyrosetta.rosetta.core.chemical import VariantType


import numpy as np
import h5py

def get_target_loop_N_C_residues(
    target_pose,
    target_loop_index_selector
):
    """
    Given the target pose, and a ResidueSelector that specifies the location of
    the loop in the pose

    returns:
        2 arrays of rosetta residue indecies:
            target_loop_residue_index = where the loop is
            target_residue_index = where the target it
    """

    applied_selector = target_loop_index_selector.apply(target_pose)
    i = 1
    target_loop_residue_index = []
    target_residue_index = []
    for index in applied_selector:
        if index == True:
            target_loop_residue_index.append(i)
        else:
            target_residue_index.append(i)
        if i > len(target_pose.residues):
            print('ERROR, index larger than input target pose')
        i += 1

    return target_loop_residue_index, target_residue_index

def get_subposes_from_input_pose(
    input_pose,
    loop_index_array,
    target_index_array
):
    """
    Given an input pose that contains the target and the half loop we want to splice
    an array of rosetta indicies that tell us where the loop is, and an array of
    rosetta indicies that tell us where the target is

    returns:
        target_pose
        loop_pose

        as two seperate pose objects

        both maintain the aboslute XYZs of the input pose
    """
    target = Pose()
    append_subpose_to_pose(target, input_pose, target_index_array[0], target_index_array[-1])

    loop = Pose()
    append_subpose_to_pose(loop, input_pose, loop_index_array[0], loop_index_array[-1])

    return target, loop


def _mutator(
    pose,
    residue_index,
    mutation_name,
):
    '''
    mutates on the residue name to the positon
    '''
    mutator = MutateResidue()
    mutator.set_target(str(residue_index))#mutate the ith positon
    mutator.set_res_name(mutation_name)
    mutator.apply(pose)

def _variant_remove(p):
    '''
    this is from parisa. I dont want to rewrite it...
    '''
    for ir in range(1,p.size()+1):
        if ( p.residue(ir).has_variant_type(UPPER_TERMINUS_VARIANT)):
            rmvt(p, UPPER_TERMINUS_VARIANT, ir)
        if ( p.residue(ir).has_variant_type(LOWER_TERMINUS_VARIANT)):
            rmvt( p, LOWER_TERMINUS_VARIANT, ir)
        if ( p.residue(ir).has_variant_type(CUTPOINT_LOWER)):
            rmvt( p, CUTPOINT_LOWER, ir)
        if ( p.residue(ir).has_variant_type(CUTPOINT_UPPER)):
            rmvt( p, CUTPOINT_UPPER, ir)

def add_patches_to_loop(
    loop_pose
):
    '''
    Adds the Nterm Ac patch and CTerm NMethylamide patch to the loop
    '''
    _variant_remove(loop_pose)
    #loop_pose.dump_pdb('var_remove_loop_pose.pdb')
    for i, res in enumerate(loop_pose.residues):
        base_name = residue_type_base_name(res.type())
        if i == 0:
            add_variant_type_to_pose_residue(
                loop_pose,
                VariantType.ACETYLATED_NTERMINUS_VARIANT,
                i+1
            )
        if i == len(loop_pose.residues) - 1:
            add_variant_type_to_pose_residue(
                loop_pose,
                VariantType.METHYLATED_CTERMINUS_VARIANT,
                i+1
            )

    #loop_pose.dump_pdb('test_patched_pose.pdb')
    ### rebuild the polymer dependent atoms...
    loop_pose.conformation().rebuild_polymer_bond_dependent_atoms_this_residue_only(1)


def get_pose_sc_seq(
    loop_pose,
):
    """
    given a pose of the loop
    returns a python array contaning None or Restype base name, used for NumPose
    """
    sc_seq = []
    for res in loop_pose.residues:
        if residue_type_base_name(res.type()) != 'GLY':
            sc_seq.append(residue_type_base_name(res.type()))
        else:
            sc_seq.append(None)

    return sc_seq

def get_XYZ_matrix(
    target,
    res_index
):
    """
    Given the target pose and a index,
    returns a (3x3) numpy array with the XYZ as columns, and N, CA, C as row
    """
    coords = rosetta_xyz_vec()
    coords.append(target.residues[res_index].xyz('N'))
    coords.append(target.residues[res_index].xyz('CA'))
    coords.append(target.residues[res_index].xyz('C'))

    flat_array = []
    flat_array.append([coord for coord in coords[1]])
    flat_array.append([coord for coord in coords[2]])
    flat_array.append([coord for coord in coords[3]])

    return np.array(flat_array)


def get_target_string(
    target_PDB,
    final_line,# for KRAS:2546
):
    """
    get the string of the target for quick writing complexes to disk
    """
    with open(target_PDB) as input_pdb_file:
        target_string = [next(input_pdb_file) for x in range(final_line)]
        target_string = ''.join(target_string)

    return target_string

def get_base_name(residue_name):
    if residue_name[0] == 'm':
        return residue_name[1:], True
    else:
        return residue_name, False

def get_base_and_mirror_array(
    full_macrocycle_array,
):
    '''
    Given the full path to the macrocycle.pdb,

    returns
        base residue name as np array of strings
        mirror array as booleans
    '''

    macrocycle_array = []
    mirror_array = []

    for i, res in enumerate(full_macrocycle_array):
        base_name, bool = get_base_name(res)
        macrocycle_array.append(base_name)
        mirror_array.append(bool)


    return np.array(macrocycle_array), np.array(mirror_array)

if __name__ =='__main__':
    # tests here
    pass
