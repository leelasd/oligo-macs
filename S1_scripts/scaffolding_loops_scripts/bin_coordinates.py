import numpy as np
import getpy as gp

def check_bins(
    bin_set1,
    bin_set2,
):
    """
    Given:
        two getpy.Set of byte8array3s

    returns:
        the number (int) of items from set2 that are set1

    Assumes that both getpy.Sets were created at the same resolution,
    otherwise the check makes no sense.

    It does not matter which order the sets are given:
        target, loop and loop, target return the same count
    """

    return np.sum(bin_set1.contains(bin_set2.items()))

def bin_coordinates(
    xyz_array,
    pert_mag=0.5,
    shake_repeats=10000,
    resl = 0.5,
):
    """
    Given:
        a numpy array of XYZ coordinates for some set of atoms formated as (1xNx3)
        (optionally) a magnitde in Angstroms to shake the coords as a float
        (optionally) number of "trajecotries" to shake the input coords as an int
        (optionally) resolution (in angstroms) to bin the cooridantes as a float

    returns:
        a getpy Set containing the bins of the coordinates as byte8array3
    """

    # First. make some number of copies of the coords
    shaken_coords = np.repeat(xyz_array, shake_repeats, axis=0)
    # Second. make some number of random perturbations as NxMx3 matrix
    random_perturbation = np.random.uniform(
                                        low=-pert_mag,
                                        high=pert_mag,
                                        size=(shake_repeats*shaken_coords.shape[1]*3)
                                    ).reshape(shake_repeats, shaken_coords.shape[1], 3)

    # Third. apply the random perturbations to each "trajectory"
    shaken_coords += random_perturbation
    # Fourth. round the coordinates as view as int, flatten on the first axis
    rounded_coords = np.around(shaken_coords / resl, decimals=0).astype(np.int64).flatten().view(gp.types['byte8array3'])
    # Fifth. set the coordinates in a getpy set
    coord_set = gp.Set(gp.types['byte8array3'])
    coord_set.add(rounded_coords)

    return coord_set

def get_xyz_from_pose(
    pose,
):
    """
    Given:
        a pyrosetta Pose object

    returns:
        a numpy array of all the XYZ coordinates in that pose
        formatted as (1 x Natoms x 3) matric
    """

    coordinates = []
    for r in range(1 , pose.total_residue()+1):
        r = pose.residue(r)
        for a in range(1, r.natoms()):
            xyz = r.xyz( a )
            coordinates.append([xyz[0], xyz[1], xyz[2]])

    return np.array(coordinates)[np.newaxis]

if __name__ == '__main__':
    # tests
    print('not yet implemented')
