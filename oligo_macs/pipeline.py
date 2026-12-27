"""Unified 5-phase Oligo-Macs macrocycle discovery, docking, and OpenMM refinement pipeline."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from rdkit import Chem

from oligo_macs.closure import classify_chemotype, find_macrocycle_closures
from oligo_macs.docking import (
    build_factorized_pocket_grid,
    dock_ensemble_numba_grid,
    dock_ensemble_vina,
    refine_complex_openmm,
    write_complex_pdb,
)
from oligo_macs.macrocycle import (
    build_macrocycle_smiles,
    generate_macrocycle_ensemble,
    stitch_closed_macrocycle_3d,
)
from oligo_macs.monomers import generate_monomer_ensemble
from oligo_macs.receptor import prepare_receptor


def export_spliced_chain_pdb(
    seq: Sequence[str],
    fragments: Sequence[np.ndarray],
    monomer_data: Dict[str, dict],
    out_pdb: Path,
) -> None:
    """Export Phase 3 spliced open fragments with real atom elements for visualization."""
    out_pdb = Path(out_pdb)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    elem_map = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I"}
    chains = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    atom_id = 1
    with open(out_pdb, "w") as f:
        for r_idx, (m, frag) in enumerate(zip(seq, fragments)):
            p = monomer_data[m]["params"]
            atoms = p["atoms"]
            ch = chains[r_idx % len(chains)]
            rn = m[:3].upper()
            for local_idx in p["residue_indices"]:
                pos = frag[local_idx]
                el = elem_map.get(int(atoms[local_idx]), "C")
                aname = f"{el}{local_idx}"[:4]
                f.write(
                    f"ATOM  {atom_id:5d} {aname:<4s} {rn:3s} {ch:1s}{r_idx + 1:4d}    "
                    f"{pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}  1.00 20.00          {el:>2s}\n"
                )
                atom_id += 1
            f.write("TER\n")
        f.write("END\n")


def run_macrocycle_pipeline(
    seq: Sequence[str],
    target_pdb: Path,
    work_dir: Path,
    *,
    prefix: str = "macrocycle",
    receptor_name: str = "MPro_target",
    protein_chains: Sequence[str] = ("A",),
    ligand_chain: Optional[str] = "B",
    ligand_resname: Optional[str] = None,
    fallback_center: Optional[Sequence[float]] = (-4.72, -21.99, -41.41),
    box_size: Sequence[float] = (20.0, 20.0, 20.0),
    monomer_step_deg: Optional[float] = None,
    closure_max_gap: float = 2.0,
    num_ensemble_confs: int = 50,
    max_ensemble_clusters: int = 8,
    docking_engine: str = "vina",  # "vina", "vinardo", "grid", or "both"
    vina_exhaustiveness: int = 8,
    run_openmm_refinement: bool = True,
    openmm_max_iters: int = 300,
    ph: float = 7.4,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, object]:
    """Run the modernized 5-phase Oligo-Macs workflow end-to-end."""
    t_all0 = time.perf_counter()
    seq = list(seq)
    work_dir = Path(work_dir)
    hdf5_dir = work_dir / "HDF5"
    inter_dir = work_dir / "intermediates"
    out_dir = work_dir / "output"
    for d in (hdf5_dir, inter_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    log("=" * 85)
    log(f"  OLIGO-MACS v2.0 | cyclo[{' - '.join(seq)}] -> {Path(target_pdb).name}")
    log("=" * 85)

    # ------------------------------------------------------------------
    # PHASE 1: Monomer Conformer Ensembles (single-FF reuse)
    # ------------------------------------------------------------------
    log("\n[PHASE 1] Generating Monomer Conformer Ensembles (MMFF94s single-FF reuse)...")
    unique_monomers = list(dict.fromkeys(seq))
    monomer_data: Dict[str, dict] = {}
    t_p1 = 0.0
    for m in unique_monomers:
        res = generate_monomer_ensemble(
            m,
            step_deg=monomer_step_deg,
            energy_window_kcal=15.0,
            seed=seed,
            save_hdf5=hdf5_dir / f"{m}.hdf5",
        )
        monomer_data[m] = res
        t_p1 += float(res["elapsed_s"])
        log(
            f"  ✓ {m:5s}: {len(res['xyzs']):4d}/{res['n_grid']:4d} low-E conformers "
            f"({res['elapsed_s'] * 1e3:5.1f} ms) -> {hdf5_dir / f'{m}.hdf5'}"
        )

    # ------------------------------------------------------------------
    # PHASE 2 & 3: Exact 9D SE(3) Meet-in-the-Middle Ring Closure
    # ------------------------------------------------------------------
    log(f"\n[PHASE 2-3] Exact 9D SE(3) Meet-in-the-Middle Ring Closure ({len(seq)}-mer)...")
    closure_res = find_macrocycle_closures(
        seq,
        monomer_data,
        max_gap=closure_max_gap,
        top_k=50,
        filter_clashes=True,
        min_heavy_dist=2.0,
    )
    best_hit = closure_res["best"]
    if best_hit is None:
        raise RuntimeError(
            f"No clash-free closures found for {'-'.join(seq)} within gap <= {closure_max_gap} A."
        )
    log(
        f"  ✓ Exhaustively searched {closure_res['total_space']:,d} {len(seq)}-tuples "
        f"in {closure_res['elapsed_s']:.3f}s (left={closure_res['left_chains']:,d}, "
        f"right={closure_res['right_chains']:,d})"
    )
    log(
        f"  ✓ Found {closure_res['total_hits_within_gap']:,d} geometric hits "
        f"({closure_res['clashes_rejected']} clashes rejected)"
    )
    log(
        f"  ✓ Best closure: indices={best_hit.indices} | "
        f"SE(3) gap={best_hit.se3_gap:.3f} A | exact Kabsch gap={best_hit.kabsch_gap:.3f} A"
    )

    spliced_pdb = inter_dir / f"step3_spliced_{prefix}_chain.pdb"
    export_spliced_chain_pdb(seq, best_hit.fragments, monomer_data, spliced_pdb)

    # ------------------------------------------------------------------
    # PHASE 4: True Cyclic SMILES, Phase 3->4 3D Stitching & Ensemble
    # ------------------------------------------------------------------
    log("\n[PHASE 4] Cyclic Graph Stitching, Chemotyping & Macrocycle Conformer Ensemble...")
    chemotype, offset = classify_chemotype(seq)
    true_smiles = build_macrocycle_smiles(seq)
    stitched_mol = stitch_closed_macrocycle_3d(seq, best_hit.fragments, monomer_data)
    ens_res = generate_macrocycle_ensemble(
        seq,
        stitched_mol=stitched_mol,
        num_confs=num_ensemble_confs,
        max_clusters=max_ensemble_clusters,
        seed=seed,
    )
    macro_mol = ens_res["mol"]
    mprops = ens_res["properties"]

    designed_sdf = out_dir / f"designed_{prefix}.sdf"
    designed_pdb = out_dir / f"designed_{prefix}.pdb"
    w = Chem.SDWriter(str(designed_sdf))
    for cid in range(macro_mol.GetNumConformers()):
        w.write(macro_mol, confId=cid)
    w.close()
    Chem.MolToPDBFile(macro_mol, str(designed_pdb), confId=0)

    log(f"  ✓ Canonical Chemotype: '{chemotype}' (Circular Offset = {offset})")
    log(f"  ✓ Programmatic SMILES: {true_smiles}")
    log(
        f"  ✓ Formula: {mprops['formula']} | MW: {mprops['mw']:.2f} Da | "
        f"Heavy: {mprops['heavy_atoms']} | MaxRing: {mprops['max_ring_size']} | "
        f"HBD/HBA: {mprops['hbd']}/{mprops['hba']} | TPSA: {mprops['tpsa']:.1f} A^2"
    )
    log(
        f"  ✓ Generated {ens_res['n_clusters']} distinct low-E macrocycle conformers "
        f"(min MMFF94s = {ens_res['min_mmff_energy']:.2f} kcal/mol, {ens_res['elapsed_s']:.2f}s)"
    )

    # ------------------------------------------------------------------
    # PHASE 5a: Receptor Preparation (PDBFixer + OpenMM pH 7.4)
    # ------------------------------------------------------------------
    log(f"\n[PHASE 5a] Receptor Preparation (PDBFixer + OpenMM pH {ph:.1f} protonation, chains={list(protein_chains)})...")
    rec_res = prepare_receptor(
        target_pdb,
        out_dir=work_dir / "receptor",
        name=receptor_name,
        ph=ph,
        protein_chains=protein_chains,
        ligand_chain=ligand_chain,
        ligand_resname=ligand_resname,
        fallback_center=np.asarray(fallback_center, dtype=np.float64) if fallback_center is not None else None,
    )
    log(
        f"  ✓ Prepared protonated receptor ({rec_res['n_heavy_atoms']} heavy + "
        f"{rec_res['n_hydrogens']} H atoms; {rec_res['n_pdbqt_atoms']} PDBQT atoms) "
        f"in {rec_res['elapsed_s']:.2f}s"
    )
    log(f"  ✓ Active Site Centroid: {np.round(rec_res['pocket_center'], 3)}")

    # ------------------------------------------------------------------
    # PHASE 5b: Open-Source Ensemble Docking (Vina / Numba Factorized Grid)
    # ------------------------------------------------------------------
    dock_results: Dict[str, dict] = {}
    primary_docked_mol = None

    if docking_engine in ("grid", "both"):
        log("\n[PHASE 5b-Grid] Numba Dense 3D Factorized Grid Pre-Screening...")
        grid_data = build_factorized_pocket_grid(
            rec_res["protonated_pdb"],
            rec_res["pocket_center"],
            grid_radius=max(box_size) * 0.6,
            grid_resl=0.5,
            save_npz=work_dir / f"{receptor_name}_factorized_grid.npz",
        )
        grid_dock = dock_ensemble_numba_grid(
            grid_data,
            rec_res["protonated_pdb"],
            macro_mol,
            num_particles=2000,
            num_rounds=15,
            seed=seed,
        )
        dock_results["grid"] = {
            "grid_build_s": grid_data["elapsed_s"],
            "grid_size_mb": grid_data["size_mb"],
            "score_kcal": grid_dock["best_score_kcal"],
            "poses_per_sec": grid_dock["poses_per_sec"],
            "interactions": grid_dock["best_interactions"],
            "elapsed_s": grid_dock["elapsed_s"],
        }
        primary_docked_mol = grid_dock["best_mol"]
        log(
            f"  ✓ Built exact 3D factorized grid ({grid_data['shape']}, {grid_data['size_mb']:.1f} MB) "
            f"in {grid_data['elapsed_s'] * 1e3:.1f} ms"
        )
        log(
            f"  ✓ Numba Grid Dock: {grid_dock['best_score_kcal']:.2f} kcal/mol "
            f"({grid_dock['poses_per_sec']:,.0f} poses/sec, {grid_dock['elapsed_s']:.2f}s)"
        )

    if docking_engine in ("vina", "vinardo", "both"):
        sf = "vinardo" if docking_engine == "vinardo" else "vina"
        log(f"\n[PHASE 5b-Vina] AutoDock Vina 1.2 ({sf}) Ensemble Docking ({macro_mol.GetNumConformers()} conformers)...")
        vina_dock = dock_ensemble_vina(
            rec_res["pdbqt_path"],
            rec_res["protonated_pdb"],
            macro_mol,
            rec_res["pocket_center"],
            box_size=box_size,
            scoring_function=sf,
            exhaustiveness=vina_exhaustiveness,
            n_poses_per_conf=3,
            rigid_macrocycles=True,
            seed=seed,
        )
        dock_results["vina"] = {
            "scoring_function": sf,
            "affinity_kcal": vina_dock["best_affinity_kcal"],
            "best_conf_id": vina_dock["best_conf_id"],
            "interactions": vina_dock["best_interactions"],
            "per_conformer": vina_dock["per_conformer"],
            "elapsed_s": vina_dock["elapsed_s"],
        }
        primary_docked_mol = vina_dock["best_mol"]
        bi = vina_dock["best_interactions"]
        log(
            f"  ✓ Best AutoDock Vina ({sf}) Affinity = {vina_dock['best_affinity_kcal']:.2f} kcal/mol "
            f"(conf #{vina_dock['best_conf_id']}, {vina_dock['elapsed_s']:.2f}s)"
        )
        log(
            f"  ✓ Pre-refinement geometry: min_heavy_dist={bi['min_heavy_dist_A']:.2f} A, "
            f"clashes(<2.5A)={bi['heavy_clashes_lt_2p5A']}, "
            f"contacts(<=4A)={bi['heavy_contacts_le_4p0A']}, "
            f"polar H-bond contacts(<=3.5A)={bi['polar_hbond_contacts_le_3p5A']}"
        )

    assert primary_docked_mol is not None

    # Save docked pose prior to OpenMM refinement
    docked_sdf = out_dir / f"docked_{prefix}_mpro.sdf"
    docked_pdb = out_dir / f"docked_{prefix}_mpro.pdb"
    complex_pdb = out_dir / f"docked_{prefix}_complex_mpro.pdb"

    final_mol = primary_docked_mol
    openmm_summary: Optional[dict] = None

    # ------------------------------------------------------------------
    # PHASE 5c: OpenMM Complex Physics Refinement (AMBER ff14SB + OpenFF Sage)
    # ------------------------------------------------------------------
    if run_openmm_refinement:
        log("\n[PHASE 5c] OpenMM All-Atom Complex Refinement (AMBER ff14SB + OpenFF Sage 2.2)...")
        omm_res = refine_complex_openmm(
            rec_res["protonated_pdb"],
            primary_docked_mol,
            out_refined_sdf=docked_sdf,
            out_refined_complex_pdb=complex_pdb,
            max_iterations=openmm_max_iters,
        )
        final_mol = omm_res["refined_mol"]
        Chem.MolToPDBFile(final_mol, str(docked_pdb), confId=0)
        oi = omm_res["interactions"]
        openmm_summary = {
            "complex_energy_init_kcal": omm_res["complex_energy_init_kcal"],
            "complex_energy_final_kcal": omm_res["complex_energy_final_kcal"],
            "bound_strain_kcal": omm_res["bound_strain_kcal"],
            "ligand_shift_rmsd_A": omm_res["ligand_shift_rmsd_A"],
            "charge_method": omm_res["charge_method"],
            "interactions": oi,
            "elapsed_s": omm_res["elapsed_s"],
        }
        log(
            f"  ✓ OpenMM Complex E: {omm_res['complex_energy_init_kcal']:.1f} -> "
            f"{omm_res['complex_energy_final_kcal']:.1f} kcal/mol ({omm_res['elapsed_s']:.2f}s)"
        )
        log(
            f"  ✓ Bound Strain dE_strain = {omm_res['bound_strain_kcal']:.2f} kcal/mol | "
            f"Ligand shift RMSD = {omm_res['ligand_shift_rmsd_A']:.2f} A | "
            f"Charges: {omm_res['charge_method']}"
        )
        log(
            f"  ✓ Post-OpenMM geometry: min_heavy_dist={oi['min_heavy_dist_A']:.2f} A, "
            f"clashes(<2.5A)={oi['heavy_clashes_lt_2p5A']}, "
            f"contacts(<=4A)={oi['heavy_contacts_le_4p0A']}, "
            f"polar H-bond contacts(<=3.5A)={oi['polar_hbond_contacts_le_3p5A']}"
        )
    else:
        w = Chem.SDWriter(str(docked_sdf))
        w.write(final_mol, confId=0)
        w.close()
        Chem.MolToPDBFile(final_mol, str(docked_pdb), confId=0)
        write_complex_pdb(rec_res["protonated_pdb"], final_mol, complex_pdb, conf_id=0)

    total_elapsed = time.perf_counter() - t_all0
    report = {
        "sequence": seq,
        "chemotype": chemotype,
        "circular_offset": offset,
        "smiles": true_smiles,
        "properties": mprops,
        "phase1_time_s": t_p1,
        "phase3_closure": {
            "total_space": closure_res["total_space"],
            "total_hits_within_gap": closure_res["total_hits_within_gap"],
            "clashes_rejected": closure_res["clashes_rejected"],
            "best_indices": list(best_hit.indices),
            "best_se3_gap_A": best_hit.se3_gap,
            "best_kabsch_gap_A": best_hit.kabsch_gap,
            "elapsed_s": closure_res["elapsed_s"],
        },
        "phase4_ensemble": {
            "n_embedded": ens_res["n_embedded"],
            "n_clusters": ens_res["n_clusters"],
            "min_mmff94s_kcal": ens_res["min_mmff_energy"],
            "elapsed_s": ens_res["elapsed_s"],
        },
        "phase5_receptor": {
            "ph": ph,
            "n_heavy_atoms": rec_res["n_heavy_atoms"],
            "n_hydrogens": rec_res["n_hydrogens"],
            "pocket_center": rec_res["pocket_center"].tolist(),
            "elapsed_s": rec_res["elapsed_s"],
        },
        "phase5_docking": dock_results,
        "phase5_openmm_refinement": openmm_summary,
        "total_elapsed_s": total_elapsed,
        "outputs": {
            "designed_sdf": str(designed_sdf),
            "designed_pdb": str(designed_pdb),
            "docked_sdf": str(docked_sdf),
            "docked_pdb": str(docked_pdb),
            "complex_pdb": str(complex_pdb),
        },
    }

    report_path = out_dir / f"{prefix}_pipeline_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    log(f"\n  ✓ Pipeline report -> {report_path}")
    log(f"  ✓ Total End-to-End Runtime: {total_elapsed:.2f}s")
    log("=" * 85)
    return report
