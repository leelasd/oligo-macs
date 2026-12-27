"""End-to-end Oligo-Macs v2.0 benchmark on Revolution Medicines' CypA : KRAS(G12V) tri-complex (PDB 8TBM).

Demonstrates multi-chain protein-protein interface (molecular glue) macrocycle design:
  - Target: Human KRAS(G12V) [Chain B] + Human Cyclophilin A (CypA) [Chain C] from PDB 8TBM (1.57 A).
  - Positive control: Co-crystallized RMC-7977 (CCD ligand ZNI, Chain C) scored & re-docked in the exact
    same pH 7.4 PDBFixer/OpenMM prepared neomorphic interface pocket.
  - De novo candidates: Three rationally chosen non-canonical macrocyclic oligoamides combining
    CypA-binding cyclic imino acids (PIP, PRO) with KRAS Switch I/II aromatic/hydrophobic residues
    (BEN2, BEN3, VAL, NMVAL, PHE, NAP1, SAR).
  - Evaluates per-chain bridging contacts (KRAS Chain B + CypA Chain C simultaneously), AutoDock Vina 1.2
    binding affinity, Numba 3D factorized grid pre-screening, and OpenMM (AMBER ff14SB + OpenFF Sage 2.2)
    tri-complex refinement + bound strain energy (dE_strain).
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from oligo_macs.docking import analyze_pose_interactions, dock_ensemble_vina
from oligo_macs.pipeline import run_macrocycle_pipeline
from oligo_macs.receptor import prepare_receptor


def ensure_8tbm_pdb(input_dir: Path) -> Path:
    pdb_path = input_dir / "8TBM.pdb"
    if not pdb_path.exists():
        input_dir.mkdir(parents=True, exist_ok=True)
        print("Downloading PDB 8TBM (RMC-7977 : KRAS G12V : CypA, 1.57 A) from RCSB PDB...")
        urllib.request.urlretrieve("https://files.rcsb.org/download/8TBM.pdb", pdb_path)
    return pdb_path


def ensure_crystal_zni_sdf(input_dir: Path) -> Path:
    """Download the exact crystal-coordinate SDF for RMC-7977 (ZNI, auth chain C) from RCSB."""
    sdf_path = input_dir / "8TBM_ZNI_chainC.sdf"
    if not sdf_path.exists():
        input_dir.mkdir(parents=True, exist_ok=True)
        # RCSB ModelServer / ligand instance SDF for 8TBM, auth_asym_id=C, label_comp_id=ZNI
        url = "https://models.rcsb.org/v1/8TBM/ligand?auth_asym_id=C&auth_seq_id=201&encoding=sdf"
        urllib.request.urlretrieve(url, sdf_path)
    return sdf_path


def evaluate_crystal_control(
    rec_res: Dict[str, object],
    zni_sdf: Path,
    box_size=(20.0, 26.0, 18.0),
    exhaustiveness: int = 4,
    seed: int = 42,
) -> Dict[str, object]:
    """Score crystal pose and re-dock RMC-7977 (ZNI) into the prepared CypA-KRAS(G12V) pocket."""
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    from vina import Vina

    mol = Chem.SDMolSupplier(str(zni_sdf), removeHs=False)[0]
    if mol is None:
        raise RuntimeError(f"Failed to parse crystal ligand SDF: {zni_sdf}")
    mol_h = Chem.AddHs(mol, addCoords=True)
    mol_no_h = Chem.RemoveHs(mol_h)

    crystal_inter = analyze_pose_interactions(rec_res["protonated_pdb"], mol_h, conf_id=0)

    # Score exact crystal pose (in-place score + local minimization) with AutoDock Vina 1.2
    prep = MoleculePreparation(rigid_macrocycles=True)
    setup = prep.prepare(mol_h)[0]
    pdbqt_str, is_ok, err = PDBQTWriterLegacy.write_string(setup)
    if not is_ok:
        raise RuntimeError(f"Meeko prep failed for ZNI: {err}")

    v = Vina(sf_name="vina", cpu=0, seed=seed, verbosity=0)
    v.set_receptor(str(rec_res["pdbqt_path"]))
    v.compute_vina_maps(center=[float(c) for c in rec_res["pocket_center"]], box_size=list(box_size))
    v.set_ligand_from_string(pdbqt_str)
    score_inplace = float(v.score()[0])
    score_opt = float(v.optimize()[0])
    print(
        f"  ✓ RMC-7977 crystal Vina score: in-place = {score_inplace:.2f} kcal/mol | "
        f"local-opt = {score_opt:.2f} kcal/mol (re-docking...)",
        flush=True,
    )

    # Full blind-in-box re-docking of RMC-7977
    redock = dock_ensemble_vina(
        rec_res["pdbqt_path"],
        rec_res["protonated_pdb"],
        mol_h,
        rec_res["pocket_center"],
        box_size=box_size,
        scoring_function="vina",
        exhaustiveness=exhaustiveness,
        n_poses_per_conf=3,
        rigid_macrocycles=True,
        seed=seed,
    )
    # Heavy-atom RMSD between crystal ZNI and re-docked ZNI
    orig_heavy = np.array(
        [mol_h.GetConformer(0).GetAtomPosition(a.GetIdx()) for a in mol_h.GetAtoms() if a.GetAtomicNum() > 1]
    )
    redock_mol = redock["best_mol"]
    match = redock_mol.GetSubstructMatch(mol_no_h)
    if len(match) == len(orig_heavy):
        redock_heavy = np.array([redock_mol.GetConformer(0).GetAtomPosition(i) for i in match])
        redock_rmsd = float(np.sqrt(np.mean(np.sum((orig_heavy - redock_heavy) ** 2, axis=-1))))
    else:
        redock_rmsd = float("nan")

    return {
        "name": "RMC-7977 (8TBM crystal ZNI)",
        "formula": rdMolDescriptors.CalcMolFormula(mol_no_h),
        "mw": float(Descriptors.MolWt(mol_no_h)),
        "heavy_atoms": int(mol_no_h.GetNumHeavyAtoms()),
        "crystal_vina_inplace_kcal": score_inplace,
        "crystal_vina_local_opt_kcal": score_opt,
        "redock_vina_affinity_kcal": float(redock["best_affinity_kcal"]),
        "redock_heavy_rmsd_A": redock_rmsd,
        "crystal_interactions": crystal_inter,
        "redock_interactions": redock["best_interactions"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Oligo-Macs v2.0 benchmark on Revolution Medicines CypA : KRAS(G12V) (PDB 8TBM)"
    )
    parser.add_argument("--work-dir", type=Path, default=REPO_ROOT / "demo_cypa_kras")
    parser.add_argument("--exhaustiveness", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_dir = args.work_dir / "input"
    pdb_8tbm = ensure_8tbm_pdb(input_dir)
    zni_sdf = ensure_crystal_zni_sdf(input_dir)

    print("=" * 90)
    print("  OLIGO-MACS v2.0 | REVOLUTION MEDICINES CypA : KRAS(G12V) TRI-COMPLEX (PDB 8TBM, 1.57 A)")
    print("  Chains: KRAS(G12V) [Chain B] + Cyclophilin A [Chain C] | Reference: RMC-7977 (ZNI)")
    print("=" * 90)

    # 1. Prepare multi-chain pH 7.4 receptor once & run positive control RMC-7977
    rec_res = prepare_receptor(
        pdb_8tbm,
        out_dir=args.work_dir / "receptor",
        name="CypA_KRAS_G12V_8TBM",
        ph=7.4,
        protein_chains=("B", "C"),
        ligand_chain="C",
        ligand_resname="ZNI",
    )
    print(
        f"\n[CONTROL] Prepared pH 7.4 CypA+KRAS(G12V) interface receptor: "
        f"{rec_res['n_heavy_atoms']} heavy + {rec_res['n_hydrogens']} H atoms "
        f"({rec_res['elapsed_s']:.2f}s) | Pocket centroid = {np.round(rec_res['pocket_center'], 2)}"
    )

    ctrl = evaluate_crystal_control(rec_res, zni_sdf, exhaustiveness=args.exhaustiveness, seed=args.seed)
    ci = ctrl["crystal_interactions"]
    ri = ctrl["redock_interactions"]
    print(
        f"  ✓ RMC-7977 ({ctrl['formula']}, MW {ctrl['mw']:.1f} Da): "
        f"crystal Vina score = {ctrl['crystal_vina_inplace_kcal']:.2f} kcal/mol "
        f"(local opt = {ctrl['crystal_vina_local_opt_kcal']:.2f}) | "
        f"re-docked = {ctrl['redock_vina_affinity_kcal']:.2f} kcal/mol (RMSD = {ctrl['redock_heavy_rmsd_A']:.2f} A)"
    )
    print(
        f"  ✓ Crystal bridging contacts (<=4A): {ci['per_chain_contacts_le_4p0A']} | "
        f"H-bonds (<=3.5A): {ci['per_chain_hbonds_le_3p5A']}"
    )
    print(
        f"  ✓ Re-docked bridging contacts (<=4A): {ri['per_chain_contacts_le_4p0A']} | "
        f"H-bonds (<=3.5A): {ri['per_chain_hbonds_le_3p5A']}"
    )

    # 2. Screen three rationally selected de novo non-canonical macrocycles
    candidates: List[Dict[str, object]] = [
        {
            "label": "cand1_BEN2_PIP_VAL_PHE_AGLY",
            "seq": ["BEN2", "PIP", "VAL", "PHE", "AGLY"],
            "rationale": "Ortho-aromatic + CypA-binding L-pipecolic acid (PIP) + Val/Phe Switch I/II motif",
        },
        {
            "label": "cand2_BEN3_PRO_NMVAL_PHE_SAR",
            "seq": ["BEN3", "PRO", "NMVAL", "PHE", "SAR"],
            "rationale": "Meta-aromatic + Pro + N-methylated Val/Sar for membrane permeability",
        },
        {
            "label": "cand3_BEN3_PIP_VAL_NAP1_AGLY",
            "seq": ["BEN3", "PIP", "VAL", "NAP1", "AGLY"],
            "rationale": "Meta-aromatic + L-PIP + 1-naphthylalanine (NAP1) indole mimic for Tyr64/Phe60 pi-stack",
        },
    ]

    reports: Dict[str, dict] = {"control_RMC7977": ctrl, "candidates": {}}
    for cand in candidates:
        label = str(cand["label"])
        seq = list(cand["seq"])
        print(f"\n>>> Designing & screening {label}: cyclo[{' - '.join(seq)}]")
        print(f"    Rationale: {cand['rationale']}")
        rep = run_macrocycle_pipeline(
            seq=seq,
            target_pdb=pdb_8tbm,
            work_dir=args.work_dir / label,
            prefix=label,
            receptor_name="CypA_KRAS_G12V_8TBM",
            protein_chains=("B", "C"),
            ligand_chain="C",
            ligand_resname="ZNI",
            box_size=(20.0, 26.0, 18.0),
            closure_max_gap=1.5,
            num_ensemble_confs=50,
            max_ensemble_clusters=4,
            docking_engine="both",
            vina_exhaustiveness=args.exhaustiveness,
            run_openmm_refinement=True,
            openmm_max_iters=300,
            ph=7.4,
            seed=args.seed,
        )
        reports["candidates"][label] = rep

    # 3. Print Comparative Summary Table
    print("\n" + "=" * 112)
    print("  SUMMARY: CypA (Chain C) : KRAS G12V (Chain B) TRI-COMPLEX BENCHMARK (PDB 8TBM)")
    print("=" * 112)
    print(
        f"{'Compound':32s} | {'MW':6s} | {'Closure':9s} | {'Vina dG':9s} | {'dE_strain':9s} | "
        f"{'KRAS(B)/CypA(C) Contacts':24s} | {'Clashes':7s}"
    )
    print("-" * 112)
    print(
        f"{'RMC-7977 (8TBM crystal)':32s} | {ctrl['mw']:6.1f} | {'crystal':9s} | "
        f"{ctrl['redock_vina_affinity_kcal']:7.2f}   | {'ref':9s} | "
        f"B:{ri['per_chain_contacts_le_4p0A'].get('B',0):3d} / C:{ri['per_chain_contacts_le_4p0A'].get('C',0):3d} "
        f"(HB {ri['per_chain_hbonds_le_3p5A'].get('B',0)}/{ri['per_chain_hbonds_le_3p5A'].get('C',0)})   | "
        f"{ri['heavy_clashes_lt_2p5A']:7d}"
    )
    for label, rep in reports["candidates"].items():
        mw = rep["properties"]["mw"]
        gap = rep["phase3_closure"]["best_kabsch_gap_A"]
        vina_dg = rep["phase5_docking"]["vina"]["affinity_kcal"]
        strain = rep["phase5_openmm_refinement"]["bound_strain_kcal"]
        oi = rep["phase5_openmm_refinement"]["interactions"]
        cb = oi["per_chain_contacts_le_4p0A"].get("B", 0)
        cc = oi["per_chain_contacts_le_4p0A"].get("C", 0)
        hb_b = oi["per_chain_hbonds_le_3p5A"].get("B", 0)
        hb_c = oi["per_chain_hbonds_le_3p5A"].get("C", 0)
        clashes = oi["heavy_clashes_lt_2p5A"]
        print(
            f"{label:32s} | {mw:6.1f} | {gap:6.3f} A  | {vina_dg:7.2f}   | {strain:6.2f}    | "
            f"B:{cb:3d} / C:{cc:3d} (HB {hb_b}/{hb_c})   | {clashes:7d}"
        )
    print("=" * 112)

    summary_path = args.work_dir / "cypa_kras_g12v_benchmark_summary.json"
    with open(summary_path, "w") as f:
        json.dump(reports, f, indent=2)
    print(f"\n✓ Saved full benchmark report -> {summary_path}")


if __name__ == "__main__":
    main()
