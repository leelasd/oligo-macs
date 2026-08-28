base_residues = {
    'a' : ['AGLY', 'SAR', 'PRO'],
    'b' : ['BGLY', 'BPRO', 'NIP', 'PRR', 'BAZE', 'ABOC', 'ACBC12C', 'ACBC12T', 'ACHC12C', 'ACHC12T', 'ACPenC12C', 'ACPenC12T'],
    'c' : ['BEN2', 'NMBEN2',],
    'd' : ['DGLY', 'ACHC14C', 'ACHC14T',],
    'e' : ['EGLY', 'AMC14C', 'AMC14T', 'ACHA14C', 'ACHA14T'],
    'f' : ['BEN3', 'NMBEN3'],
    'g' : ['GGLY', 'INIP', 'ACHC13C', 'ACHC13T', 'ACPeneC13C', 'ACPenC13C', 'ACPenC13T', 'ACBC13C', 'ACBC13T'],
    'h' : ['AMBEN2',],
    'i' : ['ACBEN2',],
    'j' : ['BEN4', 'NMBEN4',],
    'k' : ['AMBEN3',],
    'l' : ['ACBEN3',],
    'm' : ['AMACBEN2',],
    'n' : ['AMBEN4'],
    'o' : ['ACBEN4',],
    'p' : ['AMACBEN3',],
    'q' : ['AMACBEN4',],
    'r' : ['AGLS', 'AGLR', 'OZS', 'OZR', 'VIC',],# 'TZS', 'TZR', VIC
    's' : ['SUGA',],
    't' : ['OZL', 'HUCP',],#  'TZL',
    'u' : ['HUCQ',],
    'v' : ['CLICK',]
}

child_residues = {
    'AGLY' : ['AGLY', 'ALA', 'ABU', 'SER', 'ASN', 'CLA', 'VAL', 'TBG', 'NVL', 'LEU', 'TBA', 'PHG', 'PHE', 'FPA', 'NAP1', 'NAP2', 'ANT9', 'PYR3', 'AIB', 'ACPC', 'ACHC', 'ACBC', 'ACPenC', 'ACPhenC', 'DHA'],
    'SAR' : ['SAR', 'PTABU', 'PTIPA', 'PTTBA', 'PTANI', 'PTAMBA', 'NMALA', 'NMABU', 'NMVAL', 'NMPHG', 'NMLEU', 'NMPHE', 'NMSER', 'NMASN',],
    'PRO' : ['AZE', 'PRO', 'PIP', 'TIQ', 'TIC', 'NHM', 'THP', 'DHP', 'FPS', 'FPR', 'HPS', 'HPR', 'OXO', 'PPS', 'PPR', 'AMP', 'IDC',],
    'BGLY' : ['BGLY', 'B3ALA', 'B3VAL', 'B3PHG', 'B3LEU', 'B3PHE', 'B2ALA', 'LARD', 'ACPC12C', 'ACPC12T'],# ACPC12C is new demarcation
    'BPRO' : ['BPRO', 'BPIP'],
    'NIP' : [],
    'PRR' : [],
    'BAZE' : [],
    'ABOC' : [],
    'ACBC12C' : [],
    'ACBC12T' : [],
    'ACHC12C' : [],
    'ACHC12T' : [],
    'ACPenC12C' : [],
    'ACPenC12T' : [],
    'BEN2' : [],
    'NMBEN2' : [],
    'GGLY' : ['GGLY', 'G4ALA', 'GPN', 'LARE'],
    'DGLY' : ['DGLY', 'D4ALA'],
    'ACHC14C' : [],
    'ACHC14T' : [],
    'EGLY' : [],
    'AMC14C' : [],
    'AMC14T' : [],
    'ACHA14C' : [],
    'ACHA14T' : [],
    'INIP' : [],
    'ACHC13C' : [],
    'ACHC13T' : [],
    'ACPeneC13C' : [],
    'ACPenC13C' : [],
    'ACPenC13T' : [],
    'ACBC13C' : [],
    'ACBC13T' : [],
    'AMBEN2' : [],
    'ACBEN2' : [],
    'BEN4' : [],
    'NMBEN4' : [],
    'NMBEN3' : [],
    'AMBEN3' : [],
    'ACBEN3' : [],
    'AMACBEN2' : [],
    'AMBEN4' : [],
    'ACBEN4' : [],
    'AMACBEN3' : [],
    'AMACBEN4' : [],
    'AGLS' : [],
    'AGLR' : [],
    'OZS' : ['TZS'],
    'OZR' : ['TZR'],
    'VIC' : [],
    'SUGA' : [],
    'OZL' : ['TZL',],
    'HUCP' : [],
    'HUCQ' : [],
    'CLICK' : ['CLICK', 'CLICKS',],
}



restircted_child_residues = {
    'AGLY' : ['AGLY', 'ALA', 'ABU', 'VAL', 'PHE', 'AIB', 'ACPC', 'ACHC', 'ACBC', 'ACPenC', 'ACPhenC', 'DHA',],
    'SAR' : ['SAR', 'NMALA', 'NMABU', 'NMVAL', 'NMPHE',],
    'PRO' : ['AZE', 'PRO', 'PIP', 'TIQ', 'TIC', 'NHM', 'FPS', 'FPR', 'HPS', 'HPR', 'PPS', 'PPR', 'IDC',],
    'BGLY' : ['BGLY', 'B3ALA', 'B3VAL', 'B3PHG', 'B3LEU', 'B3PHE', 'B2ALA', 'LARD', 'ACPC12C', 'ACPC12T'],# ACPC12C is new demarcation
    'BPRO' : ['BPRO', 'BPIP'],
    'NIP' : [],
    'PRR' : [],
    'BAZE' : [],
    'ABOC' : [],
    'ACBC12C' : [],
    'ACBC12T' : [],
    'ACHC12C' : [],
    'ACHC12T' : [],
    'ACPenC12C' : [],
    'ACPenC12T' : [],
    'BEN2' : [],
    'NMBEN2' : [],
    'GGLY' : ['GGLY', 'GPN', 'LARE'],
    'DGLY' : [],
    'ACHC14C' : [],
    'ACHC14T' : [],
    'EGLY' : [],
    'AMC14C' : [],
    'AMC14T' : [],
    'ACHA14C' : [],
    'ACHA14T' : [],
    'INIP' : [],
    'ACHC13C' : [],
    'ACHC13T' : [],
    'ACPeneC13C' : [],
    'ACPenC13C' : [],
    'ACPenC13T' : [],
    'ACBC13C' : [],
    'ACBC13T' : [],
    'AMBEN2' : [],
    'ACBEN2' : [],
    'BEN4' : [],
    'NMBEN4' : [],
    'NMBEN3' : [],
    'AMBEN3' : [],
    'ACBEN3' : [],
    'AMACBEN2' : [],
    'AMBEN4' : [],
    'ACBEN4' : [],
    'AMACBEN3' : [],
    'AMACBEN4' : [],
    'AGLS' : [],
    'AGLR' : [],
    'OZS' : ['TZS'],
    'OZR' : ['TZR'],
    'VIC' : [],
    'SUGA' : [],
    'OZL' : ['TZL',],
    'HUCP' : [],
    'HUCQ' : [],
    'CLICK' : ['CLICK', 'CLICKS',],
}

pruned_monomers = [
    'THP',
    'THP_pp',
    'mTHP',
    'mTHP_pp',
    'ACPC12T',
    'ACPC12T_pp',
    'mACPC12T',
    'mACPC12C_pp',
    'ACPC12C',
    'ACPC12C_pp',
    'mACPC12C',
    'mACPC12C_pp',
    'ACBC12T',
    'ACBC12T_pp',
    'mACBC12T',
    'mACBC12C_pp',
    'ACBC12C',
    'ACBC12C_pp',
    'mACBC12C',
    'mACBC12C_pp',
    'ACBC13C',
    'ACBC13C_pp',
    'mACBC13C',
    'mACBC13C_pp',
    'ABOC',
    'ABOC_pp',
    'mABOC',
    'mABOC_pp',
    'mB3PHE',# D version of most B3 aas no avaible
    'mB3PHE_pp',# D version of most B3 aas no avaible
    'mB3VAL',
    'mB3VAL_pp',
    'BPIP',# cant find Beta pipercolic acid commerically avaible
    'BPIP_pp',
    'mBPIP',
    'mBPIP_pp',
    'mCLA',# cant find D chloroalanine
    'mCLA_pp',
    'CLA',# dont want to deal with chloroalanine
    'CLA_pp',
    'mDHP',# cant find enantiomer of dehydroproline
    'mDHP_pp',
    'DHP',# i dont want to make dehydroproline
    'DHP_pp',
    'mFPR',# can only find L version of fluoroproline
    'mFPR_pp',
    'mFPS',
    'mFPS_pp',
    'D4ALA',# can only find the glycine version comercially avaible...
    'mD4ALA',
    'D4ALA_pp',
    'mD4ALA_pp',
    'G4ALA',# likewise as above
    'mG4ALA',
    'G4ALA_pp',
    'mG4ALA_pp',
    'PYR3',
    'PYR3_pp',
    'mPYR3',
    'mPYR3_pp',
    'ANT9',
    'ANT9_pp',
    'mANT9',
    'mANT9_pp',
    'NAP1',
    'NAP2',
    'NAP1_pp',
    'NAP2_pp',
    'mNAP1',
    'mNAP2',
    'mNAP1_pp',
    'mNAP2_pp',
    'GAPC',
    'GAPC_pp',
    'GAPT',
    'GAPT_pp',
    'mGAPC',
    'mGAPC_pp',
    'mGAPT',
    'mGAPT_pp',
    'NMPHG',
    'NMPHG_pp',
    'mNMPHG',
    'mNMPHG_pp',
    'OXO',
    'OXO_pp',
    'mOXO',
    'mOXO_pp',
    'PTTBA',
    'PTTBA_pp',
    'PTANI',
    'PTANI_pp'
    'PTIPA',
    'PTIPA_pp'
    'PTABU',
    'PTABU_pp',
    'PTANI',
    'PTANI_pp',
    'PTIPA',
    'PTIPA_pp',
    'VIC',
    'VIC_pp',
    'mVIC',
    'mVIC_pp',
    'EGLY',
    'EGLY_pp',
    'AMP',# dont think chemistry for 2-methylproline would be fun
    'mAMP',
    'AMP_pp',
    'mAMP_pp',
    'DHA',# dont want to deal with dehydro alanine
    'DHA_pp',
    'NMBEN2',
    'NMBEN2_pp',
    'NMBEN3',
    'NMBEN3_pp',
    'NMBEN4',
    'NMBEN4_pp'
]



import params
inverted_child_residues = {}
inverted_restricted_child_residues = {}
for parent, child_list in child_residues.items():

    if child_list:
        for res in child_list:
            if params.residue_params[res]['chiral']:
                inverted_child_residues[f'm{res}'] = f'm{parent}'
                inverted_child_residues[f'm{res}_pp'] = f'm{parent}'
            inverted_child_residues[f'{res}'] = f'{parent}'
            inverted_child_residues[f'{res}_pp'] = f'{parent}'
    else:
        if params.residue_params[parent]['chiral']:
            inverted_child_residues[f'm{parent}'] = f'm{parent}'
            inverted_child_residues[f'm{parent}_pp'] = f'm{parent}'
        inverted_child_residues[f'{parent}'] = f'{parent}'
        inverted_child_residues[f'{parent}_pp'] = f'{parent}'


for parent, child_list in child_residues.items():
    if child_list:
        for res in child_list.copy():
            if params.residue_params[res]['chiral']:
                child_residues[parent].append(f'm{res}')
                child_residues[parent].append(f'm{res}_pp')
            child_residues[parent].append(f'{res}_pp')
    else:
        if params.residue_params[parent]['chiral']:
            child_residues[parent].append(f'm{parent}')
            child_residues[parent].append(f'm{parent}_pp')
        child_residues[parent].append(f'{parent}_pp')

#### this is the more restricted child residue list

for parent, child_list in restircted_child_residues.items():

    if child_list:
        for res in child_list:
            if params.residue_params[res]['chiral']:
                inverted_restricted_child_residues[f'm{res}'] = f'm{parent}'
                inverted_restricted_child_residues[f'm{res}_pp'] = f'm{parent}'
            inverted_restricted_child_residues[f'{res}'] = f'{parent}'
            inverted_restricted_child_residues[f'{res}_pp'] = f'{parent}'
    else:
        if params.residue_params[parent]['chiral']:
            inverted_restricted_child_residues[f'm{parent}'] = f'm{parent}'
            inverted_restricted_child_residues[f'm{parent}_pp'] = f'm{parent}'
        inverted_restricted_child_residues[f'{parent}'] = f'{parent}'
        inverted_restricted_child_residues[f'{parent}_pp'] = f'{parent}'


for parent, child_list in restircted_child_residues.items():
    if child_list:
        for res in child_list.copy():
            if params.residue_params[res]['chiral']:
                restircted_child_residues[parent].append(f'm{res}')
                restircted_child_residues[parent].append(f'm{res}_pp')
            restircted_child_residues[parent].append(f'{res}_pp')
    else:
        if params.residue_params[parent]['chiral']:
            restircted_child_residues[parent].append(f'm{parent}')
            restircted_child_residues[parent].append(f'm{parent}_pp')
        restircted_child_residues[parent].append(f'{parent}_pp')
        
if __name__ == '__main__':


    for k, v in base_residues.items():
        print(k, v)

    print('\n')

    for k, v in child_residues.items():
        print(k, v)

    for k, v in inverted_child_residues.items():
        print(k, v)
