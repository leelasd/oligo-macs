from collections import deque, Counter

from rdkit import Chem
import rdkit.Chem.Draw as Draw

from params import residue_params, residue_priority

import numpy as np

# these are hard coded...
alphaAA_bb_atoms = np.array([7, 6, 6])
alphaAA_bb_hybirdization = np.array(['SP2', 'SP3', 'SP2'])
alphaAA_bb_hybirdization_alt = np.array(['SP2', 'SP2', 'SP2'])

betaAA_bb_atoms = np.array([7, 6, 6, 6])
betaAA_bb_hybirdization = np.array(['SP2', 'SP3', 'SP3', 'SP2'])
ben2AA_bb_hybirdization = np.array(['SP2', 'SP2', 'SP2', 'SP2'])

gammaAA_bb_atoms = np.array([7, 6, 6, 6, 6])
gammaAA_bb_hybirdization = np.array(['SP2', 'SP3', 'SP3', 'SP3', 'SP2'])
ben3AA_bb_hybirdization = np.array(['SP2', 'SP2', 'SP2', 'SP2', 'SP2'])
Amben2AA_bb_hybirdization = np.array(['SP2', 'SP3', 'SP2', 'SP2', 'SP2'])
Acben2AA_bb_hybirdization = np.array(['SP2', 'SP2', 'SP2', 'SP3', 'SP2'])

deltaAA_bb_atoms = np.array([7, 6, 6, 6, 6, 6])
deltaAA_bb_hybirdization = np.array(['SP2', 'SP3', 'SP3', 'SP3', 'SP3', 'SP2'])
ben4AA_bb_hybirdization = np.array(['SP2', 'SP2', 'SP2', 'SP2', 'SP2', 'SP2'])
amben3AA_bb_hybirdization = np.array(['SP2', 'SP3', 'SP2', 'SP2', 'SP2', 'SP2'])
acben3AA_bb_hybirdization = np.array(['SP2', 'SP2', 'SP2', 'SP2', 'SP3', 'SP2'])
amaben2AA_bb_hybirdization = np.array(['SP2', 'SP3', 'SP2', 'SP2', 'SP3', 'SP2'])

epsilonAA_bb_atoms = np.array([7, 6, 6, 6, 6, 6, 6])
epsilonAA_bb_hybirdization = np.array(['SP2', 'SP3', 'SP3', 'SP3', 'SP3', 'SP3', 'SP2'])
amben4AA_bb_hybirdization = np.array(['SP2', 'SP3', 'SP2', 'SP2', 'SP2', 'SP2', 'SP2'])
acben4AA_bb_hybirdization = np.array(['SP2', 'SP2', 'SP2', 'SP2', 'SP2', 'SP3', 'SP2'])
amaben3AA_bb_hybirdization = np.array(['SP2', 'SP3', 'SP2', 'SP2', 'SP2', 'SP3', 'SP2'])

zetaAA_bb_atoms = np.array([7, 6, 6, 6, 6, 6, 6, 6])
zetaAA_bb_hybirdization = np.array(['SP2', 'SP3', 'SP3', 'SP3', 'SP3', 'SP3', 'SP3', 'SP2'])
amacben4AA_bb_hybirdization = np.array(['SP2', 'SP3', 'SP2', 'SP2', 'SP2', 'SP2', 'SP3', 'SP2'])


suga_bb_atoms = np.array([7, 6, 6, 16, 6, 6])
suga_bb_hybirdization = np.array(['SP2', 'SP3', 'SP3', 'SP3', 'SP3', 'SP2'])

agl_bb_atoms = np.array([7, 6, 6, 7, 6, 6])
agl_bb_hybirdization = np.array(['SP2', 'SP3', 'SP2', 'SP2', 'SP3', 'SP2'])
azole_bb_hybirdization = np.array(['SP2', 'SP3', 'SP2', 'SP2', 'SP2', 'SP2'])
quinoline_bb_hybirdization = np.array(['SP2', 'SP2', 'SP2', 'SP2', 'SP2', 'SP2'])

triazole_bb_atoms = np.array([7, 6, 6, 6, 7, 6, 6])
triazole_bb_hybirdization = np.array(['SP2', 'SP3', 'SP2', 'SP2', 'SP2', 'SP3', 'SP2'])


def check_residue_bins():
    '''
    This just looks into params and prints out what bins things are
    Use grep to check for new things...
    '''


    for monomer_name, values in residue_params.items():

        monomer_smiles = f'{values["lower_smiles"]}{values["residue_smiles"]}{values["upper_smiles"]}'

        backbone = np.array(values['backbone_indices'][2:-2])
        atoms = np.array(values['atoms'])
        atom_types = np.array(values['atom_types'])



        backbone_length = backbone.shape[0]

        # first check if its an Alpha AA
        # only need to look for N C C
        if np.array_equal(atoms[backbone], alphaAA_bb_atoms):
            print(f'{monomer_name} {backbone.shape[0]} in backbone: alpha {atoms[backbone]} {atom_types[backbone]}')

        # second check for beta AAs
        elif np.array_equal(atoms[backbone], betaAA_bb_atoms):

            if np.array_equal(atom_types[backbone], betaAA_bb_hybirdization):
                print(f'{monomer_name} {backbone.shape[0]} in backbone: beta {atoms[backbone]} {atom_types[backbone]}')
            elif np.array_equal(atom_types[backbone], ben2AA_bb_hybirdization):
                print(f'{monomer_name} {backbone.shape[0]} in backbone: BEN2 {atoms[backbone]} {atom_types[backbone]}')
            else:
                print(f'{monomer_name} {backbone.shape[0]} in backbone: like beta {atoms[backbone]} {atom_types[backbone]}')

        # Third check for gamma AAs
        elif np.array_equal(atoms[backbone], gammaAA_bb_atoms):
            if np.array_equal(atom_types[backbone], gammaAA_bb_hybirdization):
                print(f'{monomer_name} {backbone.shape[0]} in backbone: gamma {atoms[backbone]} {atom_types[backbone]}')
            elif np.array_equal(atom_types[backbone], ben3AA_bb_hybirdization):
                print(f'{monomer_name} {backbone.shape[0]} in backbone: BEN3 {atoms[backbone]} {atom_types[backbone]}')
            elif np.array_equal(atom_types[backbone], Amben2AA_bb_hybirdization):
                print(f'{monomer_name} {backbone.shape[0]} in backbone: AmBEN2 {atoms[backbone]} {atom_types[backbone]}')
            elif np.array_equal(atom_types[backbone], Acben2AA_bb_hybirdization):
                print(f'{monomer_name} {backbone.shape[0]} in backbone: AcBEN2 {atoms[backbone]} {atom_types[backbone]}')
            else:
                print(f'{monomer_name} {backbone.shape[0]} in backbone: like gamma {atoms[backbone]} {atom_types[backbone]}')

        # forth check for delta AAs
        elif np.array_equal(atoms[backbone], deltaAA_bb_atoms):
            if np.array_equal(atom_types[backbone], deltaAA_bb_hybirdization):
                print(f'{monomer_name} {backbone.shape[0]} in backbone: delta {atoms[backbone]} {atom_types[backbone]}')
            elif np.array_equal(atom_types[backbone], ben4AA_bb_hybirdization):
                print(f'{monomer_name} {backbone.shape[0]} in backbone: BEN4 {atoms[backbone]} {atom_types[backbone]}')
            elif np.array_equal(atom_types[backbone], amben3AA_bb_hybirdization):
                print(f'{monomer_name} {backbone.shape[0]} in backbone: AmBEN3 {atoms[backbone]} {atom_types[backbone]}')
            elif np.array_equal(atom_types[backbone], acben3AA_bb_hybirdization):
                print(f'{monomer_name} {backbone.shape[0]} in backbone: AcBEN3 {atoms[backbone]} {atom_types[backbone]}')
            elif np.array_equal(atom_types[backbone], amaben2AA_bb_hybirdization):
                print(f'{monomer_name} {backbone.shape[0]} in backbone: AmaBEN2 {atoms[backbone]} {atom_types[backbone]}')
            else:
                print(f'{monomer_name} {backbone.shape[0]} in backbone: like delta {atoms[backbone]} {atom_types[backbone]}')

        # fifth check for epsilon AAs
        elif np.array_equal(atoms[backbone], epsilonAA_bb_atoms):
            if np.array_equal(atom_types[backbone], epsilonAA_bb_hybirdization):
                print(f'{monomer_name} {backbone.shape[0]} in backbone: epsilon {atoms[backbone]} {atom_types[backbone]}')
            elif np.array_equal(atom_types[backbone], amben4AA_bb_hybirdization):
                print(f'{monomer_name} {backbone.shape[0]} in backbone: AmBEN4 {atoms[backbone]} {atom_types[backbone]}')
            elif np.array_equal(atom_types[backbone], acben4AA_bb_hybirdization):
                print(f'{monomer_name} {backbone.shape[0]} in backbone: AcBEN4 {atoms[backbone]} {atom_types[backbone]}')
            elif np.array_equal(atom_types[backbone], amaben3AA_bb_hybirdization):
                print(f'{monomer_name} {backbone.shape[0]} in backbone: AmaBEN3 {atoms[backbone]} {atom_types[backbone]}')
            else:
                print(f'{monomer_name} {backbone.shape[0]} in backbone: like epsilon {atoms[backbone]} {atom_types[backbone]}')

        # fifth check for zeta AAs
        elif np.array_equal(atoms[backbone], zetaAA_bb_atoms):
            if np.array_equal(atom_types[backbone], zetaAA_bb_hybirdization):
                print(f'{monomer_name} {backbone.shape[0]} in backbone: zeta {atoms[backbone]} {atom_types[backbone]}')
            elif np.array_equal(atom_types[backbone], amacben4AA_bb_hybirdization):
                print(f'{monomer_name} {backbone.shape[0]} in backbone: AmacBEN4 {atoms[backbone]} {atom_types[backbone]}')
            else:
                print(f'{monomer_name} {backbone.shape[0]} in backbone: like zeta {atoms[backbone]} {atom_types[backbone]}')

        # sixth check for Suga
        elif np.array_equal(atoms[backbone], suga_bb_atoms):
            if np.array_equal(atom_types[backbone], suga_bb_hybirdization):
                print(f'{monomer_name} {backbone.shape[0]} in backbone: suga {atoms[backbone]} {atom_types[backbone]}')
            else:
                print(f'{monomer_name} {backbone.shape[0]} in backbone: like suga {atoms[backbone]} {atom_types[backbone]}')

        # seventh check for amino gamma lactams (includes azoles and azolidines, quinoliness)
        elif np.array_equal(atoms[backbone], agl_bb_atoms):
            if np.array_equal(atom_types[backbone], agl_bb_hybirdization):
                print(f'{monomer_name} {backbone.shape[0]} in backbone: AGL {atoms[backbone]} {atom_types[backbone]}')
            elif np.array_equal(atom_types[backbone], azole_bb_hybirdization):
                print(f'{monomer_name} {backbone.shape[0]} in backbone: OZL {atoms[backbone]} {atom_types[backbone]}')
            elif np.array_equal(atom_types[backbone], quinoline_bb_hybirdization):
                print(f'{monomer_name} {backbone.shape[0]} in backbone: HUC {atoms[backbone]} {atom_types[backbone]}')
            else:
                print(f'{monomer_name} {backbone.shape[0]} in backbone: like AGL {atoms[backbone]} {atom_types[backbone]}')

        # eigth check for triazoles
        elif np.array_equal(atoms[backbone], triazole_bb_atoms):
            if np.array_equal(atom_types[backbone], triazole_bb_hybirdization):
                print(f'{monomer_name} {backbone.shape[0]} in backbone: CLICK {atoms[backbone]} {atom_types[backbone]}')
            else:
                print(f'{monomer_name} {backbone.shape[0]} in backbone: like CLICK {atoms[backbone]} {atom_types[backbone]}')
        # finally print out things that arent binned
        else:
            print(f'{monomer_name} {backbone.shape[0]} in backbone: NOBIN {atoms[backbone]} {atom_types[backbone]}')


def check_residue_priority():
    '''
    Prints the ordered priority of the residues,
    just iterates through the items in residue_params
    '''
    monomer_array = []
    for monomer_name, values in residue_params.items():

        monomer_array.append(monomer_name)

    print(monomer_array)


def build_monomer_bin_array(
    residue_names,
    give_priority=True,
):
    """
    Given an numpy array of residue names (in params.py)

    returns an array that contains single character bins for the residues based
    on their backbone composition

    if we do not recognize the residue name, we will append 0
    if we recognize the residue name, but dont have a character for it, we will
        append 1
    """

    monomer_bin_array = np.empty_like(residue_names)

    monomer_priority_array = np.empty(residue_names.shape, dtype=np.int64)

    residue_priorities = np.array(residue_priority)

    for i, residue in enumerate(residue_names):

        if residue not in residue_params:
            monomer_bin_array[i] = '0'
            monomer_priority_array = '-1'
            continue


        if give_priority:
            monomer_priority_array[i] = int(np.where(residue_priorities == residue)[0][0])


        backbone = np.array(residue_params[residue]['backbone_indices'][2:-2])
        atoms = np.array(residue_params[residue]['atoms'])
        atom_types = np.array(residue_params[residue]['atom_types'])

        # first check if its an Alpha AA
        # only need to look for N C C
        if np.array_equal(atoms[backbone], alphaAA_bb_atoms):
            monomer_bin_array[i] = 'a'

        # second check for beta AAs
        elif np.array_equal(atoms[backbone], betaAA_bb_atoms):

            if np.array_equal(atom_types[backbone], betaAA_bb_hybirdization):
                monomer_bin_array[i] = 'b'
            elif np.array_equal(atom_types[backbone], ben2AA_bb_hybirdization):
                monomer_bin_array[i] = 'c'
            else:
                monomer_bin_array[i] = '1'

        # Third check for gamma AAs
        elif np.array_equal(atoms[backbone], gammaAA_bb_atoms):
            if np.array_equal(atom_types[backbone], gammaAA_bb_hybirdization):
                monomer_bin_array[i] = 'g'
            elif np.array_equal(atom_types[backbone], ben3AA_bb_hybirdization):
                monomer_bin_array[i] = 'f'
            elif np.array_equal(atom_types[backbone], Amben2AA_bb_hybirdization):
                monomer_bin_array[i] = 'h'
            elif np.array_equal(atom_types[backbone], Acben2AA_bb_hybirdization):
                monomer_bin_array[i] = 'i'
            else:
                monomer_bin_array[i] = '1'

        # forth check for delta AAs
        elif np.array_equal(atoms[backbone], deltaAA_bb_atoms):
            if np.array_equal(atom_types[backbone], deltaAA_bb_hybirdization):
                monomer_bin_array[i] = 'd'
            elif np.array_equal(atom_types[backbone], ben4AA_bb_hybirdization):
                monomer_bin_array[i] = 'j'
            elif np.array_equal(atom_types[backbone], amben3AA_bb_hybirdization):
                monomer_bin_array[i] = 'k'
            elif np.array_equal(atom_types[backbone], acben3AA_bb_hybirdization):
                monomer_bin_array[i] = 'l'
            elif np.array_equal(atom_types[backbone], amaben2AA_bb_hybirdization):
                monomer_bin_array[i] = 'm'
            else:
                monomer_bin_array[i] = '1'

        # fifth check for epsilon AAs
        elif np.array_equal(atoms[backbone], epsilonAA_bb_atoms):
            if np.array_equal(atom_types[backbone], epsilonAA_bb_hybirdization):
                monomer_bin_array[i] = 'e'
            elif np.array_equal(atom_types[backbone], amben4AA_bb_hybirdization):
                monomer_bin_array[i] = 'n'
            elif np.array_equal(atom_types[backbone], acben4AA_bb_hybirdization):
                monomer_bin_array[i] = 'o'
            elif np.array_equal(atom_types[backbone], amaben3AA_bb_hybirdization):
                monomer_bin_array[i] = 'p'
            else:
                monomer_bin_array[i] = '1'

        # fifth check for zeta AAs
        elif np.array_equal(atoms[backbone], zetaAA_bb_atoms):
            if np.array_equal(atom_types[backbone], zetaAA_bb_hybirdization):
                monomer_bin_array[i] = 'z'
            elif np.array_equal(atom_types[backbone], amacben4AA_bb_hybirdization):
                monomer_bin_array[i] = 'q'
            else:
                monomer_bin_array[i] = '1'

        # sixth check for Suga
        elif np.array_equal(atoms[backbone], suga_bb_atoms):
            if np.array_equal(atom_types[backbone], suga_bb_hybirdization):
                monomer_bin_array[i] = 's'
            else:
                monomer_bin_array[i] = '1'

        # seventh check for amino gamma lactams
        elif np.array_equal(atoms[backbone], agl_bb_atoms):
            if np.array_equal(atom_types[backbone], agl_bb_hybirdization):
                monomer_bin_array[i] = 'r'
            elif np.array_equal(atom_types[backbone], azole_bb_hybirdization):
                monomer_bin_array[i] = 't'
            elif np.array_equal(atom_types[backbone], quinoline_bb_hybirdization):
                monomer_bin_array[i] = 'u'
            else:
                monomer_bin_array[i] = '1'

        # eith check for triazoles:
        elif np.array_equal(atoms[backbone], triazole_bb_atoms):
            if np.array_equal(atom_types[backbone], triazole_bb_hybirdization):
                monomer_bin_array[i] = 'v'
            else:
                monomer_bin_array[i] = '1'

    #print(f'residue names:    {residue_names}')
    #print(f'residue priority: {monomer_priority_array}')
    #print(f'monomer bins:     {monomer_bin_array}')
    if give_priority:
        return monomer_bin_array, monomer_priority_array
    else:
        return monomer_bin_array

def alphabetize_monomer_array(
    monomer_list,
    monomer_priority_list
):
    """
    Given a numpy array of monomer characters, and the residue priority

    returns the sorted array, and the offset from the input

    This was written by gaurav for his clustering...
    """
    native_monomers = deque(monomer_list)
    native_priority = deque(monomer_priority_list)
    permute = []
    priority = []
    for _ in native_monomers.copy():
        sort_list = []
        sort_list = native_monomers.copy()
        permute.append(sort_list)
        native_monomers.rotate(-1)

        priority_list = []
        priority_list = native_priority.copy()
        priority.append(priority_list)
        native_priority.rotate(-1)


    # now make the copy of the permute, and then sort permute
    ori = permute.copy()
    permute.sort()

    ## at this point permute is [ [], [], ..., [] ]
    # i need to count how many times the permute[0] is in the sorted permute:

    count = 0
    for a in permute:
        if a == permute[0]: count += 1

    if count == 1:
        offset = ori.index(permute[0])

        return np.array(permute[0]), int(offset)

    elif count == 0:
        return None

    else:
        #print(f'{count} need to permute on residue name too')
        ori1 = priority.copy()
        priority.sort()

        #print('\n')
        #print('priority')
        #for a in ori1: print(a)
        #print('\n')

        #print('\n')
        #print('sorted priority')
        #for a in priority: print(a)
        #print('\n')

        # first i need to get the indicies of all instance of a in unsorted permute
        permute_indexPosList = [ i for i in range(0, len(ori)) if ori[i] == permute[0] ]
        # then i need to get their indices in the
        priority_indexPosList = []
        for index in permute_indexPosList:
            priority_indexPosList.append(priority.index(ori1[index]))
            #print(priority.index(ori1[index]))

        #print(permute_indexPosList)
        #print(priority_indexPosList)

        sorted_priority_indexPosList = priority_indexPosList.copy()
        sorted_priority_indexPosList.sort()

        #print('\n')
        #print('sorted priority index')
        #print(sorted_priority_indexPosList)

        ##index_of_lowest_priority = priority_indexPosList.index(sorted_priority_indexPosList[0])

        #print('\n')
        #print('lowest priority thing')
        #print(sorted_priority_indexPosList[0])

        #print('\n')
        #print('index of offset')
        #print(priority_indexPosList.index(sorted_priority_indexPosList[0]))

        #print('\n')
        #print('offset')
        #print(permute_indexPosList[priority_indexPosList.index(sorted_priority_indexPosList[0])])

        offset = permute_indexPosList[priority_indexPosList.index(sorted_priority_indexPosList[0])]

        return np.array(permute[0]), offset


def build_sorted_array(
    input_array_to_sort,
    reference_array,
    offset,
):
    """
    This method takes an array, and permutes it into the sorted array based on
    the offset value

    input and reference need to be the same size (i.e. smae # of residues)
    reference will be the alphabitezed_monomer_array (i.e ['a' 'a' 'a' 'b'])
    input will typically be the full chemical name
    """

    assert input_array_to_sort.shape == reference_array.shape

    sorted_array = np.empty_like(input_array_to_sort)

    for i in range(sorted_array.shape[0]):
        sorted_array[i] = input_array_to_sort[(i+offset) % sorted_array.shape[0]]

    return sorted_array

def sort_xyzs_array(
    xyzs_python_array,
    offset,
):
    '''
    like build_sorted_array,

    but permute the XYZs of the monomers

    This will likely work with anything. it just permutes the python list
    '''
    return xyzs_python_array[offset::] + xyzs_python_array[:offset:]



def _test(
    test_monomers=[]
):
    '''
    helper function to test the priotitization of the monomers
    '''
    monomer_bins, monomer_priorities = build_monomer_bin_array(test_monomers)
    sorted_array, offset = alphabetize_monomer_array(monomer_bins, monomer_priorities)
    sorted_monomers = build_sorted_array(test_monomers, sorted_array, offset)
    print(f'\n')
    print(f'monomers        :   {test_monomers}')
    print(f'bins            :   {monomer_bins}')
    print(f'priority        :   {monomer_priorities}')
    print(f'offset          :   {offset}')
    print(f'sorted monomers :   {sorted_monomers}')
    print(f'bins            :   {sorted_array}')


def construct_bin_dict():
    '''
    constructs s dictionary that looks like this:

    {
        bin : [residues....]
    }
    '''
    bin_dict = {}
    for residue_name, param in residue_params.items():
        bin_np, int = build_monomer_bin_array(
            np.array([residue_name])
        )
        bin = bin_np[0]
        # test if bin is in bin dict
        if bin not in bin_dict:
            bin_dict[bin] = [residue_name]
        else:
            bin_dict[bin].append(residue_name)

        # add enantiomer if relavant
        if param['chiral']:
            bin_dict[bin].append(f'm{residue_name}')

    return bin_dict



if __name__ == '__main__':


    # these are to test priotitization of the the chemotype and sequence
    _test(test_monomers = np.array(['AGLY', 'VAL', 'VAL']))
    _test(test_monomers = np.array(['VAL', 'VAL', 'AGLY']))
    _test(test_monomers = np.array(['VAL', 'AGLY', 'VAL']))
    _test(test_monomers = np.array(['AGLY', 'AGLY', 'AGLY', 'VAL']))
    _test(test_monomers = np.array(['AGLY', 'AGLY', 'VAL', 'AGLY']))
    _test(test_monomers = np.array(['AGLY', 'VAL', 'AGLY', 'AGLY']))
    _test(test_monomers = np.array(['VAL', 'AGLY', 'AGLY', 'AGLY']))
    _test(test_monomers = np.array(['LEU', 'BEN2', 'LEU', 'BEN2']))
    _test(test_monomers = np.array(['BEN2', 'LEU', 'BEN2', 'LEU']))
    _test(test_monomers = np.array(['AGLY', 'VAL', 'VAL', 'AGLY', 'VAL', 'VAL']))


    #print(f'\noriginal: {monomer_bins}\n  sorted: {sorted_array}\n offset: {offset}')
    #manual_sorted_array = build_sorted_array(test_monomers, sorted_array, offset)
    #print(f'\nalphabtized: {sorted_array}\n     manual: {manual_sorted_array}')

    #test_monomers = np.array(['AGLY', 'X', 'BGLY', 'AGLY'])
    #monomer_bins = build_monomer_bin_array(test_monomers)
    #print(f'\nmonomers: {test_monomers}\n     bins: {monomer_bins}')
    #sorted_array, offset = alphabetize_monomer_array(monomer_bins)
    #print(f'\noriginal: {monomer_bins}\n  sorted: {sorted_array}\n offset: {offset}')
    #manual_sorted_array = build_sorted_array(test_monomers, sorted_array, offset)
    #print(f'\nalphabtized: {sorted_array}\n     manual: {manual_sorted_array}')


    test = [0, 1, 2]
    print(test)
    print(sort_xyzs_array(test, 0))
    print(sort_xyzs_array(test, 1))
    print(sort_xyzs_array(test, 2))
    print(sort_xyzs_array(test, 3))


    #check_residue_priority()
    #check_residue_bins()

    for residue_name, param in residue_params.items():
        bin, int = build_monomer_bin_array(
            np.array([residue_name])
        )
        print(f'X_{bin[0]}_X : {residue_name}')
