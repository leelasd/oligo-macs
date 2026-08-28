import numpy as np
from collections import Counter
from numba import njit
np.set_printoptions(suppress=True)

res_type_stride = {
    'G' : 3,
    'NMX' : 3,
    'BETA' : 4,
}

def get_frame_idx_from_seq(
    sequence,
):
    """
    Given:
        a python array of sequences

    returns:
        three np arrays that contain the indexes from which to grab the proper frames
        i.e the peptoid index array points to which frame is peptoid
        etc., etc..
    """
    # need to test if the the items in seuqnece are in res_type_stride
    np_seq = np.array(sequence)
    # strides is corrected such that is starts at 0, instead of 3, or 4 (AA or G...)
    strides = np.cumsum(
        np.array([res_type_stride[res] for res in sequence])
    ) - np.array(
        [res_type_stride[res] for res in sequence]
    )

    peptoid_indecies = strides[np_seq == 'NMX'] - 1
    alphaAA_indecies = np.concatenate((strides[np_seq == 'G'], peptoid_indecies+1))
    betaAA_indecies = strides[np_seq == 'BETA']

    return alphaAA_indecies, peptoid_indecies, betaAA_indecies




@njit(cache=True)
def get_all_coord_frames(
    xyz_matrix,
):
    """
    Given:
        a (Nscaffolds x Matom x 3) numpy array of XYZ coordinates

    returns:
        a (Nscaffolds x Matoms x 3 x 3) numpy array XYZ coordinates
    """

    # prealocate the numpy array that will be returned
    frame_array = np.empty((xyz_matrix.shape[0], xyz_matrix.shape[1],3,3), dtype=np.float64)

    # loop over each 3 row strides of the matrix
    for i in range(xyz_matrix.shape[1]):
        frame_array[:,i,0,:] = xyz_matrix[:,i,:]
        frame_array[:,i,1,:] = xyz_matrix[:,((i+1) % xyz_matrix.shape[1]),:]
        frame_array[:,i,2,:] = xyz_matrix[:,((i+2) % xyz_matrix.shape[1]),:]

    return frame_array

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

    frames = get_all_coord_frames(test_xyz_matrix)

    print(f' shape of input matrix: {test_xyz_matrix.shape}')
    print(f' shape of output frame matrix: {frames.shape}')
    print('\n')
    print(f'1st 3 atoms of input matrix:\n{test_xyz_matrix[0,:3,:]}')
    print(f'1st frame of output matrix:\n{frames[:,0,:,:]}')
    print('\n')
    print(f'2nd 3 atoms of input matrix:\n{test_xyz_matrix[0,1:4,:]}')
    print(f'2nd frame of output matrix:\n{frames[:,1,:,:]}')
    print('\n')
    print(f'last and first 2 atoms of input matrix:\n{test_xyz_matrix[0,-1,:]}\n{test_xyz_matrix[0,0,:]}\n{test_xyz_matrix[0,1,:]}')
    print(f'last frame of output matrix:\n{frames[:,-1,:,:]}')

    test_seq = ['G', 'NMX', 'NMX', 'NMX', 'NMX', 'NMX', 'G', 'NMX', 'NMX', 'NMX', 'NMX', 'NMX']

    aa_idx, pep_idx, beta_idx = get_frame_idx_from_seq(
        test_seq,
    )

    print(f'shape of alpha: {aa_idx.shape}')
    print(f'alpha index: {aa_idx}')
    print(f'alpha frames:\n{frames[:, aa_idx, :, :]}')

    print(f'shape of peptoid: {pep_idx.shape}')
    print(f'peptoid index: {pep_idx}')
    print(f'peptoid frames:\n{frames[:, pep_idx, :, :]}')

    print(f'shape of beta: {beta_idx.shape}')
    print(f'beta index: {beta_idx}')
    print(f'beta frames:\n{frames[:, beta_idx, :, :]}')
