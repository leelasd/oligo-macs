"""Standalone docking & OpenMM refinement script for docking any macrocycle SDF into SARS-CoV-2 Mpro."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from oligo_macs.docking import (
    build_factorized_pocket_grid,
    dock_ensemble_numba_grid,
    dock_ensemble_vina,
    refine_complex_openmm,
    write_complex_pdb,
)
from oligo_macs.receptor import prepare_receptor


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dock a macrocycle SDF ensemble into SARS-CoV-2 Mpro using AutoDock Vina / Numba + OpenMM"
    )
    parser.add_argument(
        "--ligand",
        type=Path,
        default=REPO_ROOT / "demo_pipeline/output/designed_macrocycle.sdf",
        help="Input macrocycle SDF file (single or multi-conformer)",
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=REPO_ROOT / "S1_scripts/scaffolding_loops_scripts/mpro_example/MPro_QF.pdb",
        help="Target protein PDB path",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "demo_pipeline/output",
        help="Output directory for docked SDF/PDB and refined complex",
    )
    parser.add_argument(
        "--engine",
        choices=["vina", "vinardo", "grid"],
        default="vina",
        help="Docking engine (default: vina)",
    )
    parser.add_argument("--exhaustiveness", type=int, default=8)
    parser.add_argument("--no-openmm", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    suppl = Chem.SDMolSupplier(str(args.ligand), removeHs=False)
    mols = [m for m in suppl if m is not None]
    if not mols:
        raise RuntimeError(f"No valid molecules loaded from {args.ligand}")

    # Combine multi-record SDF conformers of the same molecule into one multi-conf Mol
    macro_mol = Chem.Mol(mols[0])
    for extra in mols[1:]:
        if extra.GetNumAtoms() == macro_mol.GetNumAtoms():
            macro_mol.AddConformer(extra.GetConformer(0), assignId=True)

    rec = prepare_receptor(
        args.target,
        out_dir=args.out_dir.parent / "receptor",
        name="MPro_target",
        ph=7.4,
        protein_chain="A",
        ligand_chain="B",
        fallback_center=np.array([-4.72, -21.99, -41.41]),
    )
    print(f"Prepared pH 7.4 receptor ({rec['n_heavy_atoms']} heavy + {rec['n_hydrogens']} H atoms)")
    print(f"Active site centroid: {np.round(rec['pocket_center'], 3)}")

    if args.engine in ("vina", "vinardo"):
        res = dock_ensemble_vina(
            rec["pdbqt_path"],
            rec["protonated_pdb"],
            macro_mol,
            rec["pocket_center"],
            scoring_function=args.engine,
            exhaustiveness=args.exhaustiveness,
            seed=args.seed,
        )
        docked_mol = res["best_mol"]
        print(
            f"Best AutoDock Vina ({args.engine}) Affinity = {res['best_affinity_kcal']:.2f} kcal/mol "
            f"(conf #{res['best_conf_id']}, {res['elapsed_s']:.2f}s)"
        )
    else:
        grid = build_factorized_pocket_grid(rec["protonated_pdb"], rec["pocket_center"])
        res = dock_ensemble_numba_grid(grid, rec["protonated_pdb"], macro_mol, seed=args.seed)
        docked_mol = res["best_mol"]
        print(
            f"Best Numba Grid Score = {res['best_score_kcal']:.2f} kcal/mol "
            f"({res['poses_per_sec']:,.0f} poses/sec)"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    docked_sdf = args.out_dir / "docked_macrocycle_mpro.sdf"
    docked_pdb = args.out_dir / "docked_macrocycle_mpro.pdb"
    complex_pdb = args.out_dir / "docked_complex_mpro_with_macrocycle.pdb"

    if not args.no_openmm:
        omm = refine_complex_openmm(
            rec["protonated_pdb"],
            docked_mol,
            out_refined_sdf=docked_sdf,
            out_refined_complex_pdb=complex_pdb,
        )
        Chem.MolToPDBFile(omm["refined_mol"], str(docked_pdb), confId=0)
        print(
            f"OpenMM Refinement: {omm['complex_energy_init_kcal']:.1f} -> "
            f"{omm['complex_energy_final_kcal']:.1f} kcal/mol | "
            f"dE_strain = {omm['bound_strain_kcal']:.2f} kcal/mol | "
            f"clashes(<2.5A) = {omm['interactions']['heavy_clashes_lt_2p5A']}"
        )
    else:
        w = Chem.SDWriter(str(docked_sdf))
        w.write(docked_mol, confId=0)
        w.close()
        Chem.MolToPDBFile(docked_mol, str(docked_pdb), confId=0)
        write_complex_pdb(rec["protonated_pdb"], docked_mol, complex_pdb, conf_id=0)

    print(f"Saved docked pose -> {docked_sdf}")
    print(f"Saved docked complex -> {complex_pdb}")


if __name__ == "__main__":
    main()
