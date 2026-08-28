# adapted from code written by apmoyer
import numpy as np
import nerf
import coordinate_frames
import itertools

def _format_atom(
    atomi=0,
    atomn='C',
    idx=' ',
    resn='RES',
    chain='Z',
    resi=0,
    insert=' ',
    x=0,
    y=0,
    z=0,
    occ=1,
    b=0,
):
    return 'ATOM  {atomi:5d} {atomn:^4}{idx:^1}{resn:3s} {chain:1}{resi:4d}{insert:1s}   {x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{b:6.2f}\n'.format(**locals())


def write_pdb(
    filename,
    xyzs,
    numpose,
    target_string,
    atomi=0,
    target_resnum_offset=0,
    write_pdb_labels=False,
):
    """
    Given:
        An output file name

        XYZ array (Natoms x 3) of atom xyzs that has been corrected for
            cyclic registration

        An instance of a NumPose object that has the full sequnce corresponding
            to the XYZ array

        A python string that contains the PDB strucutre of the target

        An atom index at which target ends at
            (defualts at 0)

        A residue index at which target ends
            (defaults at 0)

        A boolean stating whether to write pdb labels into the pdb file

    Writes the final complex to a pdb file
    """
    #### DEBUG print statments
    #print(f'filename: {filename}')
    #print(f'shape of xyz: {xyzs.shape}')
    #print(f'seqs: {seqs}')
    #print(f'target stirng\n{target_string}')

    N_idx = numpose.get_atom_idx_from_atomtype('N')
    CN_idx = np.concatenate(
        (
            numpose.get_atomtype_idx_from_restype('NMX', 'N'),
            numpose.get_atomtype_idx_from_restype('B3Z', 'N'),
        )
    )
    CA_idx = numpose.get_atom_idx_from_atomtype('CA')
    CM_idx = numpose.get_atom_idx_from_atomtype('CM')
    C_idx = numpose.get_atom_idx_from_atomtype('C')
    CB_idx = numpose.get_atom_idx_from_atomtype('CB')
    SG_idx = numpose.get_atom_idx_from_atomtype('SG')
    resnums = np.array(numpose.bb_resnum, dtype=np.int64) + target_resnum_offset
    resnames = numpose.resnames

    #### DEBUG print statments
    #print(f'{numpose.bb_sequence}')
    #print(f'N index: {N_idx}')
    #print(f'CN index: {CN_idx}')
    #print(f'CA index: {CA_idx}')
    #print(f'CM index: {CM_idx}')
    #print(f'C index: {C_idx}')
    #print(f'backbone numbering: {resnums}')

    with open(filename, 'w') as pdb_file:
        pdb_file.write(target_string)
        for i, xyz in enumerate(xyzs):
            atomi += 1
            if i in N_idx:
                pdb_file.write(
                    _format_atom(
                        atomi=atomi,
                        atomn='N',
                        resn=resnames[i],
                        resi=resnums[i],
                        x=xyz[0],
                        y=xyz[1],
                        z=xyz[2],
                    )
                )
                if i in CN_idx:
                    atomi += 1
                    # write CNs here
                    xyz_CN = nerf.NeRF(
                        np.array([[xyzs[(i+1)%len(xyzs)],
                        xyzs[(i-1)%len(xyzs)],
                        xyzs[i]]]),
                        np.array([[[1.463, 121.840, 180.000]]]),
                    )[0,0,:]

                    pdb_file.write(
                        _format_atom(
                            atomi=atomi,
                            atomn='CN',
                            resn=resnames[i],
                            resi=resnums[i],
                            x=xyz_CN[0],
                            y=xyz_CN[1],
                            z=xyz_CN[2],
                        )
                    )

            if i in CA_idx:
                pdb_file.write(
                    _format_atom(
                        atomi=atomi,
                        atomn='CA',
                        resn=resnames[i],
                        resi=resnums[i],
                        x=xyz[0],
                        y=xyz[1],
                        z=xyz[2],
                    )
                )
            if i in CM_idx:
                pdb_file.write(
                    _format_atom(
                        atomi=atomi,
                        atomn='CM',
                        resn=resnames[i],
                        resi=resnums[i],
                        x=xyz[0],
                        y=xyz[1],
                        z=xyz[2],
                    )
                )
            if i in CB_idx:
                pdb_file.write(
                    _format_atom(
                        atomi=atomi,
                        atomn='CB',
                        resn=resnames[i],
                        resi=resnums[i],
                        x=xyz[0],
                        y=xyz[1],
                        z=xyz[2],
                    )
                )
            if i in SG_idx:
                pdb_file.write(
                    _format_atom(
                        atomi=atomi,
                        atomn='SG',
                        resn=resnames[i],
                        resi=resnums[i],
                        x=xyz[0],
                        y=xyz[1],
                        z=xyz[2],
                    )
                )
            if i in C_idx:
                pdb_file.write(
                    _format_atom(
                        atomi=atomi,
                        atomn='C',
                        resn=resnames[i],
                        resi=resnums[i],
                        x=xyz[0],
                        y=xyz[1],
                        z=xyz[2],
                    )
                )
                atomi += 1
                xyz_O = nerf.NeRF(
                    np.array([[xyzs[(i+1)%len(xyzs)],
                    xyzs[(i-1)%len(xyzs)],
                    xyzs[i]]]),
                    np.array([[[1.219, 122.698, 180.000]]]),
                )[0,0,:]

                pdb_file.write(
                    _format_atom(
                        atomi=atomi,
                        atomn='O',
                        resn=resnames[i],
                        resi=resnums[i],
                        x=xyz_O[0],
                        y=xyz_O[1],
                        z=xyz_O[2],
                    )
                )

        # check to write labels, if so, do so
        if write_pdb_labels:
            pass
            stub_start = target_resnum_offset + 1

            for i, res in enumerate(numpose.sc_sequence):
                if res is None:
                    continue
                else:
                    pdb_file.write(f'REMARK PDBinfo-LABEL:{stub_start+i:>5} STUB AA{i+1}\n')


if __name__ == '__main__':
    # tests
    # tests
    test_xyz_matrix = np.array(
    [[ -6.03169731, 7.26647306, -0.26925547],
    [ -5.86074048, 6.61019733, 1.02068171],
    [ -4.38766383, 6.50498082, 1.39449405],
    [ -4.874, 6.612, 3.091],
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
    [ -6.66140928, 6.67221475, -1.27735165]]
    )
    import NumPose
    test_seq = ['G', 'NMX', 'NMX', 'NMX', 'NMX', 'NMX', 'G', 'NMX', 'NMX', 'NMX', 'NMX', 'NMX', 'NMX']
    init_sc = ['ALA', 'ALA', 'ALA', 'ALA', 'PHE', None, None, None, 'GLY', None, None, None, None]
    test_pose = NumPose.NumPose(test_seq, init_sc)
    print(f'shape of xyz: {test_xyz_matrix.shape}')
    write_pdb(
        './_tests/_test_write_pdbs/test.pdb',
        test_xyz_matrix,
        test_pose,
        '\n',
        atomi=0,
        target_resnum_offset=0,
        write_pdb_labels=False,
    )

    write_pdb(
        './_tests/_test_write_pdbs/test_2.pdb',
        test_xyz_matrix,
        test_pose,
        '\n',
        atomi=0,
        target_resnum_offset=10,
        write_pdb_labels=False,
    )

    write_pdb(
        './_tests/_test_write_pdbs/test_3.pdb',
        test_xyz_matrix,
        test_pose,
        '\n',
        atomi=0,
        target_resnum_offset=10,
        write_pdb_labels=True,
    )
