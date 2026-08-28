import numpy as np
import itertools
np.set_printoptions(suppress=True)

class NumPose:
    """
    A "pose" object represented largely in numpy or python lists that will mainly
    hold informaiton about the loops/macrocycles we are building

    Responible for holding the sequence of the loop/macrocycle backbone
    And calcualting informaiton based on that sequence

    Attributes:

        residue_type_strides = {'STRING' : int} dict that contains name of residue
            and the length in backbone atoms for that sequence

        RESTYPE_atom_index = '{STRING' : int} dictionary taht contains the atom
            name and how to incrment based on that

        sequence: a np array of strings that designated the backbone ID
            ['G' 'NMX' 'NMX' 'G'] for example

        initial_length = an integer that tells how long the intilizing loop is
            used to remove any reisdues that are spliced onto the initil loop

        @property
        strides: a numpy array of indexes that tell us where each reidues starts
            in the XYZ matrix. In other words this is the index of all the N in
            the peptide

        @property
        bb_resnum: a python array of integers that tells us the residue number
            for each index in an XYZ matrix

        @property
        sc_resnums: a python array of integers that tells us the residue number
            for positions with a side chain already placed

        @property
        sc_frames: a numpy array of indexes for frames (3atom x 3) xyz correpsonding
            to positons with side chains.

    Methods

        splice_loop_on_loop(sequence)
            given another python list of strings
            updates the class's sequence

        shed_splice()
            sets the Class's sequnce to the original sequence before splicing

        get_atomtype_idx_from_restype(restype, atomName) -> numpy array of indecies
            returns all of the indexs for the specified atom in the specified restype

        get_atom_idx_from_resnum(atomName, resNum) -> numpy array of single index
            returns the index for the specified atom in the specified residue

        get_atom_idx_from_atomtype(atomName) -> numpy array of indecies
            returns all indexes for the specific atom

        get_frame_idx_from_restypes(restype) -> numpy array of indecies
            returns all frame indexes for the specific residue types
            G is based on Ns, NMX is based on C precedeing peptoid N, Beta is
            based on N-CA-CB

        get_idx_from_restypes(restype):
            returns the indexes of all instances of the residue type

    """

    residue_name = {
        'G'   : 'GLY',
        'NMX' : 'GLY',
        'B3G' : 'B3G',
        'B3Z' : 'B3Z',
        'CYN' : 'CYS',
        'CYC' : 'CYS',
        'CYCINTERNAL' : 'CYS',
    }

    residue_type_strides = {
        'G'   : 3,
        'NMX' : 3,
        'B3G' : 4,
        'B3Z' : 4,
        'CYN' : 4,
        'CYC' : 4,
        'CYCINTERNAL' : 2,
    }

    restype_atom_index = {
        'G' : {
            'N'  : 0,
            'CA' : 1,
            'C'  : 2,
        },
        'NMX' : {
            'N'  : 0,
            'CA' : 1,
            'C'  : 2,
        },
        'B3G' : {
            'N'  : 0,
            'CA' : 1,
            'CM' : 2,
            'C'  : 3,
        },
        'B3Z' : {
            'N'  : 0,
            'CA' : 1,
            'CM' : 2,
            'C'  : 3,
        },
        'CYN' : {
            'N'  : 0,
            'CA' : 1,
            'CB' : 2,
            'SG' : 3,
        },
        'CYC' : {
            'SG' : 0,
            'CB' : 1,
            'CA' : 2,
            'C'  : 3,
        },
        'CYCINTERNAL' : {
            'SG' : 0,
            'CB' : 1,
        },
    }

    def __init__(self, bb_sequence, sc_sequence=None):
        """
        given a python list of sequences
        returns a NumPose object whose sequence is *sequence*
        """
        self.bb_sequence = np.array(bb_sequence)
        self.initial_length = len(bb_sequence)

        self.internal_cys_residue = None

        # check if the side chain sequence was given...
        if sc_sequence is None:
            temp = [None] * self.initial_length
            self.sc_sequence = np.array(temp)
        else:
            self.sc_sequence = np.array(sc_sequence)


    @property
    def strides(self):
        """
        sets the class strides based on the current version of sequence
        strides are set to the start of the residue currently
        """
        return np.cumsum(
            [self.residue_type_strides[res] for res in self.bb_sequence]
        ) - np.array(
            [self.residue_type_strides[res] for res in self.bb_sequence]
        )

    @property
    def bb_resnum(self):
        """
        Returns a python array of ints for backbone numbering based on sequence
        E.G.:
            [1, 1, 1, 2, 2, 2, 2, 3, 3, 3, ...]
        """
        return list(
            itertools.chain.from_iterable(
                [[i+1] * self.residue_type_strides[
                    self.bb_sequence[i]] for i in range(len(self.bb_sequence))
                ]
            )
        )

    @property
    def resnames(self):
        """
        returns a python array of residue names, like the above method
        Unions the sidechain sequence and the backbone sequence
        """

        resnames = []
        for i, residue in enumerate(self.sc_sequence):
            if residue != None:
                resnames.append(
                    [residue] * self.residue_type_strides[self.bb_sequence[i]]
                )
            else:
                resnames.append(
                [self.residue_name[self.bb_sequence[i]]] * self.residue_type_strides[self.bb_sequence[i]]
            )

        return [resname for residue in resnames for resname in residue]

    @property
    def sc_resnums(self):
        """
        returns a python array of what reisdues currently have side chains
        """
        resnum = 1
        side_chains = []
        for residue in self.sc_sequence:
            if residue != None:
                side_chains.append(resnum)
            resnum += 1
        return side_chains

    @property
    def sc_frames(self):
        '''
        Given an array of 1 indexed reisdue postions that have sidechains
        returns a numpy array of frame indexes for those positions, with option
        to change frame based on the backbone type at those postions
        so for peptoids it will be C-N-CA, AAs N-CA-C, BETAs N-CA-CB
        '''
        return np.array(self.strides)[np.array(self.sc_resnums) - 1]

    def update_sequence(self, new_sequence):
        """
        Used to set the Class's sequence to a brand new sequence
        Probably better to init a new class. I dont know why youd use this...
        """
        self.bb_sequence = np.array(new_sequence)
        self.initial_length = len(new_sequence)

    def splice_loop_on_loop(self, sequence, pos=None):
        """
        given a python list of sequences
        splices the class sequence with the given sequence
        adds on apprpriate amount of Nones to sc_sequence
        updates the class's sequence and strides

        position in opional, used to map which residue in original loop
        should be
        """
        if 'CYCINTERNAL' not in sequence:
            assert self.bb_sequence[-1] == sequence[0]
            assert self.bb_sequence[0] == sequence[-1]

            self.bb_sequence = np.concatenate(
                (self.bb_sequence[:-1], np.array(sequence[:-1]))
            )
            temp = [None] * (len(sequence) - 2)
            self.sc_sequence = np.concatenate(
                (self.sc_sequence, np.array(temp))
            )

        else:
            # nothing to check for in this situation
            self.bb_sequence = np.concatenate(
                (self.bb_sequence, np.array(sequence[1:]))
            )
            temp = [None] * (len(sequence) - 1)
            self.sc_sequence = np.concatenate(
                (self.sc_sequence, np.array(temp))
            )

            self.internal_cys_residue = pos

        # replace Nones of CYC and CYN to CYS
        for i, res in enumerate(self.bb_sequence):
            if res == 'CYC' or res == 'CYN':
                self.sc_sequence[i] = 'CYS'

    def shed_splice(self):
        """
        removes the spliced loop form the sequence
        """
        self.bb_sequence = self.bb_sequence[:self.initial_length]
        self.sc_sequence = self.sc_sequence[:self.initial_length]
        self.internal_cys_residue = None

    def get_atomtype_idx_from_restype(self, restype, atomName):
        """
        Given an atom type, returns the index for that atom type
        """
        return self.strides[self.bb_sequence == restype] + self.restype_atom_index[restype][atomName]

    def get_atom_idx_from_resnum(self, atomName, resNum):
        """
        This is in xyz, numbering is 1, 2, 3, ...

        given an atom name, and a rsidue number
        return the index of that atom
        """
        assert resNum <= len(self.bb_sequence)
        return self.strides[resNum-1] + self.restype_atom_index[self.bb_sequence[resNum-1]][atomName]

    def get_atom_idx_from_atomtype(self, atomName):
        """
        This is in xyz, numbering is 1, 2, 3, ...

        given an atom type
        returns:
            a numpy array of indicies for all instances of that atom type
            in the pose
        """
        holder = []
        # have to do something special for CBs which re unique to beta amino acids
        if atomName == 'CM':
            if 'B3G' not in self.bb_sequence and 'B3Z' not in self.bb_sequence:
                return np.array([])
            else:
                # this could be B3G or B3Z in the last part, it doenst mater
                return self.get_idx_from_restypes('BETA') + self.restype_atom_index['B3G'][atomName]

        elif atomName == 'CB' or atomName == 'SG':
            if 'CYN' not in self.bb_sequence and 'CYC' not in self.bb_sequence and 'CYCINTERNAL' not in self.bb_sequence:
                return np.array([])
            else:
                temp_CYN = self.get_idx_from_restypes('CYN') + self.restype_atom_index['CYN'][atomName]
                temp_CYC = self.get_idx_from_restypes('CYC') + self.restype_atom_index['CYC'][atomName]
                temp_CYCINT = self.get_idx_from_restypes('CYCINTERNAL') + self.restype_atom_index['CYCINTERNAL'][atomName]

                return np.concatenate(
                    (temp_CYN, temp_CYC, temp_CYCINT),
                )

        elif atomName == 'N':
            for i, res in enumerate(self.bb_sequence):
                if res == 'CYC': continue
                if res == 'CYCINTERNAL': continue
                holder.append(
                    self.strides[i] + self.restype_atom_index[self.bb_sequence[i]][atomName],
                )
            return np.array(holder)

        elif atomName == 'CA':
            for i, res in enumerate(self.bb_sequence):
                if res == 'CYCINTERNAL': continue
                holder.append(
                    self.strides[i] + self.restype_atom_index[self.bb_sequence[i]][atomName],
                )
            return np.array(holder)

        elif atomName == 'C':
            for i, res in enumerate(self.bb_sequence):
                if res == 'CYN': continue
                if res == 'CYCINTERNAL': continue
                holder.append(
                    self.strides[i] + self.restype_atom_index[self.bb_sequence[i]][atomName],
                )
            return np.array(holder)
        else:
            for i in range(len(self.bb_sequence)):
                holder.append(
                    self.strides[i] + self.restype_atom_index[self.bb_sequence[i]][atomName],
                    )
            return np.array(holder)

    def get_frame_idx_from_restypes(self, restype):
        """
        This is in xyz, numbering is 1, 2, 3, ...

        Given a residue type (G, NMX, BETA)
        returns a numpy array that points to the index for the corresponding
        frames

        A frame is the 3 atom chunk used to rif table look ups
        """
        assert restype == 'G' or restype == 'NMX' or restype == 'BETA' or restype == 'B3G' or restype == 'B3Z' or restype == 'CYN' or restype == 'CYC' or restype == 'CYCINTERNAL'
        if restype == 'G':
            return np.concatenate(
                (self.strides[self.bb_sequence == 'G'], self.strides[self.bb_sequence == 'NMX'])
            )
        elif restype == 'NMX':
            # both alpha peptoid and beta peptoid, minus 1
            return np.concatenate(
                (self.strides[self.bb_sequence == 'NMX'], self.strides[self.bb_sequence == 'B3Z'])
            ) - 1
        elif restype == 'B3G' or restype == 'B3Z':
            return self.strides[self.bb_sequence == restype]
        elif restype == 'BETA':
            return np.concatenate(
                (self.strides[self.bb_sequence == 'B3G'], self.strides[self.bb_sequence == 'B3Z'])
            )
        elif restype == 'CYCINTERNAL':
            return np.array([])
        else:
            return np.array(self.strides[self.bb_sequence == restype])

    def get_idx_from_restypes(self, restype):
        """
        This is in xyz, numbering is 1, 2, 3, ...

        Given a residue type (G, NMX, BETA, B3G, B3Z)
        returns a numpy array that points to the index for the corresponding
        residue type

        Beta is a special call for both B3Z and B3G
        """
        assert restype == 'G' or restype == 'NMX' or restype == 'BETA' or restype == 'B3G' or restype == 'B3Z' or restype == 'CYN' or restype == 'CYC' or restype == 'CYCINTERNAL'
        if restype == 'BETA':
            # all possible beta residues...
            return np.concatenate(
                (
                    self.strides[self.bb_sequence == 'B3G'],
                    self.strides[self.bb_sequence == 'B3Z'],
                ),
                axis=None,
            )
        else:
            return self.strides[self.bb_sequence == restype]

    def get_mask_for_first_loop_dof(self, shake_factor=1.0):
        """
        # these are in DOFs, the residue number is 10, 1, 2, 3, 4 ...
        # not 1, 2, 3, 4, ...

        given a shake factor
        returns a numpy array of floats where [0 - self.initial_length] is 0.0
        and (self.initial_length - len(sequence)] is shake_factor

        shape will be ( len(self.bb_resnum), )

        We HAVE to allow the final position to be able to be moved to ensure
        good closure geometry
        """
        reshuffled = ((np.arange(self.initial_length) - 1) % len(self.bb_sequence)) + 1
        mask = np.empty(len(self.bb_resnum), dtype=np.float64)
        for i, resnum in enumerate(self.bb_resnum):
            if resnum == len(self.bb_sequence):
                mask[i] = shake_factor
            elif resnum in reshuffled:
                mask[i] = 0.
            else:
                mask[i] = shake_factor
        return mask

    def get_mask_for_residues_dof(self, residues, shake_factor=1.0):
        """
        # these are in DOFs, the residue number is 10, 1, 2, 3, 4 ...
        # not 1, 2, 3, 4, ...

        given an python list of residues (not 0-indexed), and a shake_factor
        returns a numpy array of floats where everything in residues is 0.0
        and not in residues is shake_factor

        shape will be ( len(self.bb_resnum), )

        We HAVE to allow the final position to be able to be moved to ensure
        good closure geometry
        """
        reshuffled = ((np.array(residues) - 2) % len(self.bb_sequence)) + 1
        mask = np.empty(len(self.bb_resnum))
        for i, resnum in enumerate(self.bb_resnum):
            if resnum == len(self.bb_sequence):
                mask[i] = shake_factor
            elif resnum in reshuffled:
                mask[i] = 0.
            else:
                mask[i] = shake_factor
        return mask

    def get_shake_factor_for_residues_dof(self, residues, shake_factor=1.0):
        """
        # these are in DOFs, the residue number is 10, 1, 2, 3, 4 ...
        # not 1, 2, 3, 4, ...

        given an python list of residues (not 0-indexed), and a shake_factor
        returns a numpy array of floats where everything in residues is shake_factor
        and not in residues is 0

        shape will be ( len(self.bb_resnum), )

        We HAVE to allow the final position to be able to be moved to ensure
        good closure geometry
        """
        reshuffled = ((np.array(residues) - 2) % len(self.bb_sequence)) + 1
        mask = np.empty(len(self.bb_resnum))
        for i, resnum in enumerate(self.bb_resnum):
            if resnum == len(self.bb_sequence):
                mask[i] = shake_factor
            elif resnum in reshuffled:
                mask[i] = shake_factor
            else:
                mask[i] = 0.
        return mask

    def get_sidechain_at_resnum(self, resnum):
        '''
        Given a 1-indexed array of position that has a side chain
        returns the side chain at that positon
        '''
        return self.sc_sequence[resnum-1]

    def get_sc_mapping(self):
        '''
        uses self.sc_frames to return an array of 2 item sub arrays arrays
        used with nerf.align to mapp the reference coords to the full xyzs
        '''
        mapping = []
        x = 0
        for i in self.sc_frames:
            mapping.append([x, i])
            mapping.append([x+1, i+1])
            mapping.append([x+2, i+2])
            x += 3
        return mapping

def numpose_from_pose(
    pose,
):
    '''
    given a pose, returns a NumPose class
    '''

    # get a python array of backbone types
    # get a python array of side chain Identies

    backbone_3letter_to_numpose = {
        'GLY' : 'G',
        'NMX' : 'NMX',
        'B3Z' : 'B3Z',
        'B3G' : 'B3G',
        '101' : 'NMX',
    }

    base_types = ['GLY', 'NMX', 'B3Z', 'B3G']

    init_bb_seq = []
    init_sc_seq = []
    for residue in pose.residues:

        # see if this is a base type to add...
        if residue.name3() in backbone_3letter_to_numpose.keys():
            init_bb_seq.append(
                backbone_3letter_to_numpose[residue.name3()],
            )
        else:
            if residue.n_mainchain_atoms() == 4:
                init_bb_seq.append('BETA')
            elif residue.n_mainchain_atoms() == 3:
                if 'N_Methylation' in residue.name():
                    init_bb_seq.append('NMX')
                else:
                    init_bb_seq.append('G')

        if residue.name3() in base_types:
            init_sc_seq.append(None)
        else:
            init_sc_seq.append(residue.name3())


    numpose = NumPose(init_bb_seq, init_sc_seq)

    return numpose



if __name__ == '__main__':
    # tests
    init_seq = ['G', 'B3Z', 'B3G', 'NMX', 'NMX', 'NMX', 'G']
    init_sc = [None, None, None, 'ALA', 'PHE', None, None]
    test_seq = ['G', 'NMX', 'NMX', 'NMX', 'G']
    numpose = NumPose(init_seq, init_sc)
    print(numpose.bb_sequence)
    print(numpose.sc_sequence)
    print(f'side chain resnums property {numpose.sc_resnums}')
    print(f'the strides of the loop: {numpose.strides}')
    numpose.splice_loop_on_loop(test_seq)

    print(f'side chain sequence shape {numpose.bb_sequence.shape}')
    print(f'sequence array masked {numpose.sc_sequence[numpose.sc_sequence != None]}')
    print(f'side chain at position: {numpose.get_sidechain_at_resnum(numpose.sc_resnums[0])}')
    print(f'frames of the side chains: {numpose.sc_frames}')



    print(f'mapping {numpose.get_sc_mapping()}')


    print(numpose.bb_sequence)
    print(numpose.sc_sequence)
    print(f'sequence shape {numpose.bb_sequence.shape}')
    print(f'the strides of the loop: {numpose.strides}')
    NMX_C_idx = numpose.get_atomtype_idx_from_restype('NMX', 'C')
    print(f'index for all NMX C: {NMX_C_idx}')
    res3_N_idx = numpose.get_atom_idx_from_resnum('N', 3)
    print(f'index res3 N: {res3_N_idx}')
    all_carbons = numpose.get_atom_idx_from_atomtype('C')
    print(f'all carbons: {all_carbons}')
    numpose.shed_splice()
    print('shedded the splice:')
    print(numpose.bb_sequence)
    print(numpose.sc_sequence)
    numpose.splice_loop_on_loop(test_seq)
    print('respliced the loop:')
    print(numpose.bb_sequence)
    print(numpose.sc_sequence)
    print(f'the alpha frames: {numpose.get_frame_idx_from_restypes("G")}')
    print(f'all beta frames: {numpose.get_frame_idx_from_restypes("BETA")}')
    print(f'the peptoid frames: {numpose.get_frame_idx_from_restypes("NMX")}')
    print(f'the Nmethyl beta frames: {numpose.get_frame_idx_from_restypes("B3Z")}')
    print(f'the N-H beta frames: {numpose.get_frame_idx_from_restypes("B3G")}')
    all_CM = numpose.get_atom_idx_from_atomtype('CM')
    print(f'all CMs: {all_CM}')
    all_CA = numpose.get_atom_idx_from_atomtype('CA')
    print(f'all CAs: {all_CA}')
    print(f'residue numbering {numpose.bb_resnum}')


    print(f'loop1 mask {numpose.get_mask_for_first_loop_dof()}')
    print(f'loop1 mask shape {numpose.get_mask_for_first_loop_dof().shape}')
    print(f'residues 1,2,3,4,5 turned off\n{numpose.get_mask_for_residues_dof([1,2,3,4,5])}')
    print(f'shape of mask\n{numpose.get_mask_for_residues_dof([1,2,3,4,5]).shape}')
    print(f'residues 1,5,7,9 turned off\n{numpose.get_mask_for_residues_dof([1,5,7,9])}')
    print(f'residues 1,5,7,9 turned on\n{numpose.get_shake_factor_for_residues_dof([1,5,7,9])}')

    print(numpose.resnames)
    print(f'length of resnames {len(numpose.resnames)} length of resnumbers {len(numpose.bb_resnum)}')


    print('\n\n\n')

    init_seq = ['G', 'B3Z', 'B3G', 'NMX', 'NMX', 'NMX', 'G']
    init_sc = [None, None, None, 'ALA', 'PHE', None, None]
    test_seq = ['G', 'CYN', 'CYC', 'NMX', 'G']

    numpose = NumPose(init_seq, init_sc)
    print(numpose.bb_sequence)
    print(numpose.sc_sequence)
    print(f'side chain resnums property {numpose.sc_resnums}')
    print(f'the strides of the loop: {numpose.strides}')
    numpose.splice_loop_on_loop(test_seq)
    print(numpose.bb_sequence)
    print(numpose.sc_sequence)
    print(f'side chain resnums property {numpose.sc_resnums}')
    print(f'the strides of the loop: {numpose.strides}')

    print('\n')
    print(f'the alpha frames: {numpose.get_frame_idx_from_restypes("G")}')
    print(f'the CYN frames: {numpose.get_frame_idx_from_restypes("CYN")}')
    print(f'the CYC frames: {numpose.get_frame_idx_from_restypes("CYC")}')
    print(f'all beta frames: {numpose.get_frame_idx_from_restypes("BETA")}')
    print(f'the peptoid frames: {numpose.get_frame_idx_from_restypes("NMX")}')
    print(f'the Nmethyl beta frames: {numpose.get_frame_idx_from_restypes("B3Z")}')
    print(f'the N-H beta frames: {numpose.get_frame_idx_from_restypes("B3G")}')
    all_CM = numpose.get_atom_idx_from_atomtype('CM')
    print(f'all CMs: {all_CM}')
    all_CA = numpose.get_atom_idx_from_atomtype('CA')
    print(f'all CAs: {all_CA}')
    all_CB = numpose.get_atom_idx_from_atomtype('CB')
    print(f'all CBs: {all_CB}')
    all_SG = numpose.get_atom_idx_from_atomtype('SG')
    print(f'all SGs: {all_SG}')
    all_C = numpose.get_atom_idx_from_atomtype('C')
    print(f'all Cs: {all_C}')
    print(f'residue numbering {numpose.bb_resnum}')


    print(f'side chain resnums property {numpose.sc_resnums}')
    print(numpose.bb_sequence)
    print(numpose.sc_sequence)

    numpose.shed_splice()
    print('shedded the splice:')
    print(numpose.bb_sequence)
    print(numpose.sc_sequence)


    print('\n\n\n')

    init_seq = ['G', 'B3Z', 'B3G', 'NMX', 'NMX', 'NMX', 'G']
    init_sc = ['CYS', None, None, 'ALA', 'PHE', None, 'CYS']
    test_seq = ['G', 'G', 'G', 'CYN', 'CYCINTERNAL']

    numpose = NumPose(init_seq, init_sc)
    print(numpose.bb_sequence)
    print(numpose.sc_sequence)
    print(f'side chain resnums property {numpose.sc_resnums}')
    print(f'the strides of the loop: {numpose.strides}')
    numpose.splice_loop_on_loop(test_seq, pos=0)
    print(numpose.bb_sequence)
    print(numpose.sc_sequence)
    print(f'side chain resnums property {numpose.sc_resnums}')
    print(f'the strides of the loop: {numpose.strides}')


    print('\n')
    print(f'the alpha frames: {numpose.get_frame_idx_from_restypes("G")}')
    print(f'the CYN frames: {numpose.get_frame_idx_from_restypes("CYN")}')
    print(f'the CYC frames: {numpose.get_frame_idx_from_restypes("CYC")}')
    print(f'the CYC Internal frames: {numpose.get_frame_idx_from_restypes("CYCINTERNAL")}')
    print(f'all beta frames: {numpose.get_frame_idx_from_restypes("BETA")}')
    print(f'the peptoid frames: {numpose.get_frame_idx_from_restypes("NMX")}')
    print(f'the Nmethyl beta frames: {numpose.get_frame_idx_from_restypes("B3Z")}')
    print(f'the N-H beta frames: {numpose.get_frame_idx_from_restypes("B3G")}')
    all_CM = numpose.get_atom_idx_from_atomtype('CM')
    print(f'all CMs: {all_CM}')
    all_CA = numpose.get_atom_idx_from_atomtype('CA')
    print(f'all CAs: {all_CA}')
    all_CB = numpose.get_atom_idx_from_atomtype('CB')
    print(f'all CBs: {all_CB}')
    all_SG = numpose.get_atom_idx_from_atomtype('SG')
    print(f'all SGs: {all_SG}')
    all_C = numpose.get_atom_idx_from_atomtype('C')
    print(f'all Cs: {all_C}')
    print(f'residue numbering {numpose.bb_resnum}')
    print(numpose.sc_sequence)
