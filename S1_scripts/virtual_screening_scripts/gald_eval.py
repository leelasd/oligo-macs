import os
import glob

import numpy as np

import pyrosetta

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--params_file', help='path to params file/s')
    parser.add_argument('--target_file', help='path to PDB file of target molecule')
    parser.add_argument('--output_dir', help='path to output files')
    args = parser.parse_args()

    # pyrosetta.init(f'-beta -mute all -extra_res_fa {args.params_file}')
    pyrosetta.init(f'-beta -extra_res_fa {args.params_file}')

    target_filename = os.path.basename(args.target_file).split('.')[0]
    params_filename = os.path.basename(args.params_file).split('.')[0]

    ligand = pyrosetta.pose_from_pdb(f'{args.params_file[:-7]}_0001.pdb')
    target = pyrosetta.pose_from_file(args.target_file)
    target.append_pose_by_jump(ligand, len(target.residues))
    # target.replace_residue(len(target.residues), ligand.residue(1), False)
    # target.dump_pdb(f'{args.output_dir}/{target_filename}-{params_filename}_test.pdb')

    constraint_atoms = range(3)
    constraints = [
        pyrosetta.rosetta.core.scoring.constraints.AtomPairConstraint(
            pyrosetta.rosetta.core.id.AtomID(i+1, len(target.residues)),
            pyrosetta.rosetta.core.id.AtomID(1, i+1),
            pyrosetta.rosetta.core.scoring.func.HarmonicFunc(target.residue(len(target.residues)).xyz(i+1).distance(target.residue(i+1).xyz(1)), 0.1)
        )
        for i in constraint_atoms
    ]

    for constraint in constraints:
        target.add_constraint(constraint)

    dock_xml = f'''\
<ROSETTASCRIPTS>
<SCOREFXNS>

<ScoreFunction name="genpot_soft" weights="beta_cart">
  <Reweight scoretype="fa_rep" weight="0.2"/>
  <Reweight scoretype="atom_pair_constraint" weight="1.0"/>
</ScoreFunction>

<ScoreFunction name="genpot" weights="beta_cart">
  <Reweight scoretype="atom_pair_constraint" weight="1.0"/>
</ScoreFunction>

</SCOREFXNS>

<RESIDUE_SELECTORS>
<ResidueName name="sele" residue_names="LG1" />
</RESIDUE_SELECTORS>

<TASKOPERATIONS>
<PreventResiduesFromRepacking name="no_repack_except_lig" residues="{','.join([str(i) for i in range(1,len(target.residues))])}"/>
<RestrictResidueToRepacking name="repack_lig" resnum="{len(target.residues)}"/>
</TASKOPERATIONS>

<MOVE_MAP_FACTORIES>
	<MoveMapFactory name="mm_only_lig" bb="0" chi="0" jumps="1">
		<Chi residue_selector="sele" />
	</MoveMapFactory>
</MOVE_MAP_FACTORIES>

<MOVERS>
<FastRelax name="relax" scorefxn="genpot" cartesian="True" movemap_factory="mm_only_lig" task_operations="no_repack_except_lig"/>
<GALigandDock name="dock_eval" scorefxn="genpot_soft" scorefxn_relax="genpot" runmode="eval" estimate_dG="True" />
</MOVERS>

<PROTOCOLS>
<Add mover="relax"/>
<Add mover="dock_eval"/>
</PROTOCOLS>

<OUTPUT scorefxn="genpot"/>
</ROSETTASCRIPTS>
'''

    xml = pyrosetta.rosetta.protocols.rosetta_scripts.XmlObjects.create_from_string(dock_xml)

    try:
        xml.get_mover('ParsedProtocol').apply(target)

        pdb_info = pyrosetta.rosetta.core.pose.PDBInfo(target)
        target.pdb_info(pdb_info)
        target.pdb_info().name(f'{target_filename}-{params_filename}')

        sf = xml.get_score_function('genpot')
        target.dump_scored_pdb(f'{args.output_dir}/{target_filename}-{params_filename}_eval.pdb', sf)
    except:
        pass
