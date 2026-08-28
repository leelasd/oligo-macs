
# adapted from something Gaurav wrote

import os
import numpy as np
import h5py
import glob
import sys

import params
import utils




def get_name_from_path(
    path,
):
    name = path.split('.')[0].split('/')[-1].split('_')
    return '_'.join(name[:-1])


chemotype = sys.argv[1]
base_dir = sys.argv[2]


os.mkdir(f'{base_dir}/HDF5/{chemotype}')

sub_dirs = np.arange(50) + 1


processed_macrocycles = []

empty_dir_count = 0

for sub_dir in sub_dirs:

    # if the directory is empty, delete it, continue onto the next one
    if not os.listdir(f'{base_dir}/CSV/{chemotype}/{sub_dir}/'):
        empty_dir_count += 1
        #print("Directory is empty")
        os.rmdir(f'{base_dir}/CSV/{chemotype}/{sub_dir}/')



        # now check how many times we have encountered an empty direcotry
        # it is equal to the number of possible sub direcotrys, that means
        # that this chemotype had no closures.
        # i am going to write that to the SLURM log file
        if empty_dir_count == sub_dirs.shape[0]:
            print(f'{chemotype} has no closures')

            quit()

        # continue onto the next sub directory if we havent yet hit everyting
        continue



    for sub_set in glob.iglob(f'{base_dir}/CSV/{chemotype}/{sub_dir}/*.csv'):

        # get name of macrocycle
        name = get_name_from_path(sub_set)

        # make sure we already havent processed this macrocycle
        if name in processed_macrocycles:
            continue
        else:
            processed_macrocycles.append(name)

        #print(name)

        # now grab every other CSV with this name
        all_subset_macrocycles = glob.glob(f'{base_dir}/CSV/{chemotype}/*/{name}_*.csv')


        # now we need to loop over all CSVs in subset, load them into numpy arrays
        # and create HDF5s of the indecies?
        IJK_holder = []
        for i, CSV in enumerate(all_subset_macrocycles):

            #print(f'{base_dir}/CSV/{chemotype}/{sub_dir}')
            #print(CSV)
            #quit()

            ijk = np.genfromtxt(f'{CSV}', delimiter=' ', dtype=np.int64)

            # test for the shape here, add dimension if its not N x 3
            if ijk.ndim == 1:
                ijk = ijk[np.newaxis,:]

            IJK_holder.append(
                np.unique(ijk, axis=0)
            )



            # here i need to delete the CSV file as I no longer need it
            try:
                os.remove(CSV)
            except:
                continue


        # now column stack the numpy arrays
        all_ijk = np.concatenate(IJK_holder)

        del IJK_holder

        unique_IJKs = np.unique(all_ijk, axis=0)

        #print(f'all   : {all_ijk.shape}')
        #print(f'unique: {unique_IJKs.shape}')

        with h5py.File(f'{base_dir}/HDF5/{chemotype}/{name}.hdf5', 'w') as f:
                xyzs_dataset = f.create_dataset('ijk', data=unique_IJKs)


    # Here i can delte the sub_dir, becuase it is empty at this point
    try:
        os.rmdir(f'{base_dir}/CSV/{chemotype}/{sub_dir}')
    except:
        continue
    #quit()
