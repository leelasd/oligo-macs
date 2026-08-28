import numpy as np
from numba import njit
np.set_printoptions(suppress=True)

@njit(cache=True)
def correct_xyz_register(
    xyz_matrix,
):
    """
    Given:
        a (Nscaffolds x Matom x 3) numpy array of XYZ coordinates

    returns:
        a (Nscaffolds x Matom x 3) numpy array XYZ coordinates with the last three XYZ,
        now being the first.

    Warning:
        assumes that the terminal set of XYZs come from an alpha-amino acid...
    """

    # prealocate the numpy array that will be returned
    corrected_xyz = np.empty((xyz_matrix.shape[0],xyz_matrix.shape[1],3), dtype=np.float64)
    corrected_xyz[:,:3,:] = xyz_matrix[:,-3:,:]
    corrected_xyz[:,3:,:] = xyz_matrix[:,:-3,:]

    return corrected_xyz

if __name__ == '__main__':
    # tests
    test_xyz_matrix = np.array(
    [[[ -4.874, 6.612, 3.091],
    [ -3.639, 6.206, 3.753],
    [ -3.674, 4.732, 4.131],
    [ -3.378, 3.872, 3.163],
    [ -3.04, 4.318, 1.817],
    [ -2.677, 3.14, 0.921],
    [ -1.397, 2.778, 0.919],
    [ -0.404, 3.471, 1.731],
    [  0.084, 4.737, 1.042],
    [  0.855, 5.541, 1.768],
    [  1.389, 6.786, 1.227],
    [  1.761, 7.755, 2.341],
    [  0.785, 8.536, 2.788],
    [ -0.565, 8.467, 2.241],
    [ -0.693, 9.313, 0.981],
    [ -1.7, 9.008, 0.169],
    [ -1.933, 9.741,-1.07],
    [ -3.409, 10.08, -1.238],
    [ -3.75711806, 10.62846255, -2.39678758],
    [ -5.13723368, 11.00020258, -2.68466117],
    [ -5.33928831, 12.50491513, -2.56100404],
    [ -6.57764008, 12.91042272, -2.3000491 ],
    [ -7.67650409, 11.96573775, -2.14300386],
    [ -8.14265801, 11.43468433, -3.49211163],
    [ -9.18441194, 10.60921696, -3.46963088],
    [ -9.73065445, 10.03060101, -4.69155915],
    [-10.11090804, 8.57026292, -4.48641078],
    [ -9.14419556, 7.67951596, -4.68155649],
    [ -7.79745816, 8.08239298, -5.0674509 ],
    [ -6.8170286,  6.92302057, -4.94026416],
    [ -6.35680157, 6.67620855, -3.71841683],
    [ -6.76879946, 7.4725471,  -2.56827438],
    [ -6.66140928, 6.67221475, -1.27735165],
    [ -6.03169731, 7.26647306, -0.26925547],
    [ -5.86074048, 6.61019733, 1.02068171],
    [ -4.38766383, 6.50498082, 1.39449405]]]
    )

    frames = correct_xyz_register(test_xyz_matrix)
    print(f' shape of input matrix: {test_xyz_matrix.shape}')
    print(f' shape of output matrix: {frames.shape}')
    print('\n')
    print(f'1st 3 atoms of input matrix:\n{test_xyz_matrix[0,:3,:]}')
    print(f'1st 3 atoms of output matrix:\n{frames[0,:3,:]}')
    print('\n')
    print(f'1nd 3 atoms of input matrix:\n{test_xyz_matrix[0,0:3,:]}')
    print(f'2nd 3 atoms of output matrix:\n{frames[0,3:6,:,]}')
    print('\n')
    print(f'last 3 atoms of input matric:\n{test_xyz_matrix[0,-3:,:]}')
    print(f'1st three atoms of output matrix:\n{frames[0,:3,:,]}')
