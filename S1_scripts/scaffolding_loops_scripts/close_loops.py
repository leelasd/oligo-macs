import getpy as gp
import numpy as np
import tqdm
import glob
# for getting the realtive transform and translating to keys
import homog
import xbin

def _get_filename(
    cart_resl,
    ori_resl,
    cart_bound,
    shake_N,
    shake_F,
    hash_location,
    hash_version
):
    """
    Given the input paramters,
    returns a tuple that contains contains the input names:
        (inputNC, inputCN)
    """

    if shake_N == None or shake_F == None or hash_version == None:
        input_nameNC = f'{hash_location}NC_{int(cart_resl*10)}_{int(ori_resl*10)}_{int(cart_bound)}'
        input_nameCN = f'{hash_location}CN_{int(cart_resl*10)}_{int(ori_resl*10)}_{int(cart_bound)}'

    else:
        input_nameNC = f'{hash_location}NC_{int(cart_resl*10)}_{int(ori_resl*10)}_{int(cart_bound)}_{hash_version}'
        input_nameCN = f'{hash_location}CN_{int(cart_resl*10)}_{int(ori_resl*10)}_{int(cart_bound)}_{hash_version}'

    return (input_nameNC, input_nameCN)

def close_loops(
    Ncoords,
    Ccoords,
    cart_resl=0.1,
    ori_resl=2.0,
    cart_bound=512.0,
    shake_N=10000,
    shake_F=1.0,
    hash_location='./_hashtables/',
    hash_version=None,
    verbose=False
):
    """
    This is for building closed macrocycles from a single loop (or its ensemble)
    i.e. the binder design case

    Given two Nx(3x3) np array of N CA C XYZs for the scaffolds
        and (optionally) cartesian resolution, origin resolution, cartesian bound,
        shake number, shake factor

    loads the required N-to-C hash table and its associated sorted KV array and
    querys that table with the C-to-N hashed relative transform between the coords
    that were passed to the method

    returns:
            np array of loop indecies from the master_list to be spliced together
            with the scaffold as a N x 1 nparray formated as:
                [ loopj, ... ]
            loopj:
                the index of the loop in the master list, comes from the hash table

    shake number and shake factor can be None
    """
    print('starting hash lookup of loops that span...')
    # get the NCinput, CNinput, NCoutput, CNoutput names
    filenames = _get_filename(
        cart_resl,
        ori_resl,
        cart_bound,
        shake_N,
        shake_F,
        hash_location,
        hash_version
    )
    # create empty dictionaries
    NC_dict = gp.Dict(
        np.dtype('i8'),
        gp.types['byte8array1'],
        default_value=np.zeros(1, np.dtype(gp.types['byte8array1']))
    )

    # load the required hash table based on the input filename for NC
    NC_dict.load(f'{filenames[0]}_dict.bin')

    if verbose:
        print(f'hash table has {len(NC_dict)} keys')
        print(f'loaded following hash table and KV-array from {hash_location}:')
        print(f'{filenames[0]}_dict.bin\n{filenames[0]}.npy')

    # make the hashfunction
    hash_function = xbin.XformBinner(
        cart_resl=cart_resl,
        ori_resl=ori_resl,
        cart_bound=cart_bound
    )

    if verbose:
        tqdm.tqdm.write(f'shape of the input coord array: {Ccoords.shape}')
        tqdm.tqdm.write(f'ndim of the input coord array: {Ccoords.ndim}')

    # change how the xforms are calcualted based on dimenstions of the coord array
    # through how the bin array is made based on dimension
    if Ncoords.ndim > 2:
        Cxform = homog.hstub(Ccoords[:,0,:], Ccoords[:,1,:], Ccoords[:,2,:])
        Nxform = homog.hstub(Ncoords[:,0,:], Ncoords[:,1,:], Ncoords[:,2,:])
        #RT_NC = np.linalg.inv(Nxform)@Cxform
        RT_CN = np.linalg.inv(Cxform)@Nxform
        bin_array = hash_function.get_bin_index(RT_CN)
    else:
        Cxform = homog.hstub(Ccoords[0,:], Ccoords[1,:], Ccoords[2,:])
        Nxform = homog.hstub(Ncoords[0,:], Ncoords[1,:], Ncoords[2,:])
        #RT_NC = np.linalg.inv(Nxform)@Cxform
        RT_CN = np.linalg.inv(Cxform)@Nxform
        bin_array_temp = [hash_function.get_bin_index(RT_CN)]
        bin_array = np.array(bin_array_temp)

    if verbose:
        tqdm.tqdm.write(f'shape of bin array: {bin_array.shape}')
        tqdm.tqdm.write(f'data type of bin array: {bin_array.dtype}')

    # create an array that contains the start and end index for each match
    NC_start_end_index_array = NC_dict[bin_array].view(
        {'names':['start', 'end'], 'formats':['u4', 'u4']}
    )
    del NC_dict

    # create the slices needed for each range
    NC_slices = np.array(
        [np.arange(*start_end_index) for start_end_index in NC_start_end_index_array]
    )
    del NC_start_end_index_array

    # load the sorted values array for NC
    NC_sorted_values_array = np.load(f'{filenames[0]}.npy')

    # get the actualy arrays of loop indeces form the slices now
    NC_slices_array = [NC_sorted_values_array[slice_] for slice_ in NC_slices]
    # clean up here
    del NC_sorted_values_array
    del NC_slices

    # only add unique indecies to the final set
    loop_set = gp.Set(np.int64)
    for i in tqdm.tqdm(range(0, len(NC_slices_array)), total=len(NC_slices_array)+1):

        if NC_slices_array[i].shape[0] == 0:
            continue

        loop_set.add(NC_slices_array[i])

    print('...finished')

    # now return the itmes in the set
    return loop_set.items()


def _get_filename_NCAA(
    cart_resl,
    ori_resl,
    cart_bound,
    hash_location,
    chemical,
):
    """
    Given the input paramters,
    returns a tuple that contains contains the input names:
        (inputNC, inputCN)
    """

    NC_name_hash = f'{hash_location}_hashtables/NC-{int(cart_resl*10)}-{int(ori_resl*10)}-{int(cart_bound)}-{chemical}'
    NC_name_KV = f'{hash_location}_KV_arrays/NC-{int(cart_resl*10)}-{int(ori_resl*10)}-{int(cart_bound)}-{chemical}'

    return (NC_name_hash, NC_name_KV)

def close_loops_NCAA_scan(
    Ncoords,
    Ccoords,
    cart_resl=0.5,
    ori_resl=10.0,
    cart_bound=512.0,
    hash_location='/projects/hashtables/ncaa/dimer_hashtables/1_kcal/',
    chemical=None,
    verbose=False,
):
    """
    This is for building closed macrocycles from a single loop (or its ensemble)
    i.e. the binder design case

    Given two Nx(3x3) np array of C O M XYZs for the scaffolds
        and (optionally) cartesian resolution, origin resolution, cartesian bound,


    iteratees over all NC hash tables in hash_location/_hashtables/

    concsturcts a dictioany of matches

    loads the required N-to-C hash table and its associated sorted KV array and
    querys that table with the C-to-N hashed relative transform between the coords
    that were passed to the method

    returns:
            a dictionary that is:
                {chemical : bin_array in hashtable of chemical}

    """

    # first has the loop coords
    # make the hashfunction
    hash_function = xbin.XformBinner(
        cart_resl=cart_resl,
        ori_resl=ori_resl,
        cart_bound=cart_bound
    )
    if verbose:
        tqdm.tqdm.write(f'shape of the input coord array: {Ccoords.shape}')
        tqdm.tqdm.write(f'ndim of the input coord array: {Ccoords.ndim}')
        tqdm.tqdm.write(f'{hash_location}')
        tqdm.tqdm.write(f'{cart_resl}, {ori_resl}, {cart_bound}')

    # change how the xforms are calcualted based on dimenstions of the coord array
    # through how the bin array is made based on dimension
    if Ncoords.ndim > 2:
        Cxform = homog.hstub(Ccoords[:,0,:], Ccoords[:,1,:], Ccoords[:,2,:])
        Nxform = homog.hstub(Ncoords[:,0,:], Ncoords[:,1,:], Ncoords[:,2,:])
        #RT_NC = np.linalg.inv(Nxform)@Cxform
        RT_CN = np.linalg.inv(Cxform)@Nxform
        bin_array = hash_function.get_bin_index(RT_CN)
    else:
        Cxform = homog.hstub(Ccoords[0,:], Ccoords[1,:], Ccoords[2,:])
        Nxform = homog.hstub(Ncoords[0,:], Ncoords[1,:], Ncoords[2,:])
        #RT_NC = np.linalg.inv(Nxform)@Cxform
        RT_CN = np.linalg.inv(Cxform)@Nxform
        bin_array_temp = [hash_function.get_bin_index(RT_CN)]
        bin_array = np.array(bin_array_temp)

    if verbose:
        tqdm.tqdm.write(f'shape of bin array: {bin_array.shape}')
        tqdm.tqdm.write(f'data type of bin array: {bin_array.dtype}')

    print('starting hash lookup of loops that span...')
    # build the dict, that holds chemical: bins that close
    matches_dict = {}
    for NC_hash in tqdm.tqdm(glob.glob(f'{hash_location}_hashtables/NC*.bin')):

        NC_name_list = NC_hash.split('-')
        if len(NC_name_list) == 8:
            chemical = '-'.join(NC_hash.split('-')[-4:-1])
        elif len(NC_name_list) == 7:
            chemical = '-'.join(NC_hash.split('-')[-3:-1])
        else:
            print(f'do not recognize size of {NC_hash} is this new fragment length???')
            quit()
        #tqdm.tqdm.write(f'TRYING {chemical}')
        # create empty dictionaries
        NC_dict = gp.Dict(
            np.dtype('i8'),
            gp.types['byte8array1'],
            default_value=np.zeros(1, np.dtype(gp.types['byte8array1']))
        )

        # load the required hash table based on the input filename for NC
        NC_dict.load(NC_hash)
        keys = NC_dict.keys()
        matches = np.isin(bin_array, keys)

        if matches.sum() > 0:
            matches_dict[chemical] = bin_array[matches]
            tqdm.tqdm.write(f'{chemical} match')

        # for debugging, stopping after we get so far in the process
        if verbose:
           if len(matches_dict.keys()) > 5: break


    # now return the matches dict
    return matches_dict


def close_loops_NCAA(
    chemical,
    bin_array,
    cart_resl=0.5,
    ori_resl=10.0,
    cart_bound=512.0,
    hash_location='/projects/hashtables/ncaa/dimer_hashtables/1_kcal/',
    verbose=False,
):
    """

    """
    print('getting chemical indeices')
    # get the NCinput, CNinput, NCoutput, CNoutput names
    filenames = _get_filename_NCAA(
        cart_resl,
        ori_resl,
        cart_bound,
        hash_location,
        chemical,
    )
    NC_dict = gp.Dict(
        np.dtype('i8'),
        gp.types['byte8array1'],
        default_value=np.zeros(1, np.dtype(gp.types['byte8array1']))
    )
    # load the required hash table based on the input filename for NC
    NC_dict.load(f'{filenames[0]}-dict.bin')

    if verbose:
        print(f'using {filenames[0]} as hashtable for {chemical}')
        print(f'using {filenames[-1]} as KV arrays for {chemical}')

    # create an array that contains the start and end index for each match
    NC_start_end_index_array = NC_dict[bin_array].view(
        {'names':['start', 'end'], 'formats':['u4', 'u4']}
    )
    del NC_dict

    # create the slices needed for each range
    NC_slices = np.array(
        [np.arange(*start_end_index) for start_end_index in NC_start_end_index_array]
    )
    del NC_start_end_index_array

    # load the sorted values array for NC
    NC_sorted_values_array = np.load(f'{filenames[-1]}.npy')

    # get the actualy arrays of loop indeces form the slices now
    NC_slices_array = [NC_sorted_values_array[slice_] for slice_ in NC_slices]
    # clean up here
    del NC_sorted_values_array
    del NC_slices

    # only add unique indecies to the final set

    ####3 TO DO  - The byte8array1 is to get the unique indiceis.  this is gonna be a problem....
    if len(chemical.split('-')) == 3:
        close=3
    elif len(chemical.split('-')) == 2:
        close=2
    else:
        print('WRONG SIZE CHEMICAL')
        quit()


    if close == 2:

        loop_set = gp.Set(gp.types['byte8array1'])
        for i in tqdm.tqdm(range(0, len(NC_slices_array)), total=len(NC_slices_array)+1):
            if NC_slices_array[i].shape[0] == 0: continue
            indcies = NC_slices_array[i].flatten().view(gp.types['byte8array1'])
            loop_set.add(indcies)
            #print(f'raw_index:\n{NC_slices_array[i]}')
            #print(f'raw_index dtype: {NC_slices_array[i].dtype}')
            #print(f'reprocessed index:\n{indcies.view(np.uint32).reshape(-1, 2)}')
        print('...finished')

        # now return the itmes in the set
        return loop_set.items().view(np.uint32).reshape(-1, 2)

    # this is probably slower then getpy set usage
    elif close == 3:
        loop_set = []
        for i in tqdm.tqdm(range(0, len(NC_slices_array)), total=len(NC_slices_array)+1):
            if NC_slices_array[i].shape[0] == 0: continue
            indcies = NC_slices_array[i]
            loop_set.append(indcies)
            #print(f'raw_index:\n{NC_slices_array[i]}')
            #print(f'raw_index dtype: {NC_slices_array[i].dtype}')
            #print(f'reprocessed index:\n{indcies.view(np.uint32).reshape(-1, 2)}')
        print('...finished')

        # now return the itmes in the set
        return np.unique( np.concatenate(loop_set, axis=0), axis=0)

    else:
        print('SHOULDNT GET HERE')
        quit()


if __name__ == '__main__':
    print('run test_close_loops.py instead')
