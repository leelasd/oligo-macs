"""Comprehensive pytest suite verifying Oligo-Macs v2.0 chemistry, algorithms, docking, and OpenMM."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

from oligo_macs.closure import (
    classify_chemotype,
    compute_stub_frames,
    find_macrocycle_closures,
    se3_inv,
)
from oligo_macs.docking import (
    build_factorized_pocket_grid,
    dock_ensemble_numba_grid,
    dock_ensemble_vina,
    refine_complex_openmm,
)
from oligo_macs.macrocycle import (
    build_macrocycle_smiles,
    generate_macrocycle_ensemble,
    relax_macrocycle_openmm,
    stitch_closed_macrocycle_3d,
)
from oligo_macs.monomers import BoltzmannAdaptiveSampler, generate_monomer_ensemble
from oligo_macs.receptor import prepare_receptor

REPO_ROOT = Path(__file__).resolve().parent.parent
MPRO_PDB = REPO_ROOT / "S1_scripts/scaffolding_loops_scripts/mpro_example/MPro_QF.pdb"


def test_programmatic_macrocycle_smiles_chemistry():
    """Verify exact cyclic oligoamide topology (fixes legacy GGLY/imide/urea SMILES bug)."""
    imide = Chem.MolFromSmarts("C(=O)NC(=O)")
    urea = Chem.MolFromSmarts("NC(=O)N")

    smi3 = build_macrocycle_smiles(["BEN2", "BGLY", "AGLY"])
    m3 = Chem.MolFromSmiles(smi3)
    assert rdMolDescriptors.CalcMolFormula(m3) == "C12H13N3O3"
    assert abs(Descriptors.MolWt(m3) - 247.25) < 0.05
    assert max(len(r) for r in m3.GetRingInfo().AtomRings()) == 11
    assert len(m3.GetSubstructMatches(imide)) == 0
    assert len(m3.GetSubstructMatches(urea)) == 0

    smi5 = build_macrocycle_smiles(["BEN2", "AGLY", "BGLY", "SAR", "AGLY"])
    m5 = Chem.MolFromSmiles(smi5)
    assert rdMolDescriptors.CalcMolFormula(m5) == "C17H21N5O5"
    assert abs(Descriptors.MolWt(m5) - 375.39) < 0.05
    assert max(len(r) for r in m5.GetRingInfo().AtomRings()) == 17
    assert len(m5.GetSubstructMatches(imide)) == 0
    assert len(m5.GetSubstructMatches(urea)) == 0


def test_se3_frames_and_analytical_inverse():
    rng = np.random.default_rng(7)
    p0 = rng.normal(size=(50, 3))
    p1 = rng.normal(size=(50, 3))
    p2 = rng.normal(size=(50, 3))
    T = compute_stub_frames(p0, p1, p2)
    R = T[:, :3, :3]
    dets = np.linalg.det(R)
    assert np.allclose(dets, 1.0, atol=1e-10)
    assert np.allclose(R @ np.swapaxes(R, -1, -2), np.eye(3)[None, ...], atol=1e-10)

    T_inv = se3_inv(T)
    assert np.allclose(T @ T_inv, np.eye(4)[None, ...], atol=1e-10)
    assert np.allclose(T_inv, np.linalg.inv(T), atol=1e-10)


def test_incremental_boltzmann_sampler():
    rng = np.random.default_rng(0)
    pts = rng.uniform(-180.0, 180.0, size=(30, 2))
    fn = lambda x: np.sum((x / 180.0) ** 2, axis=-1)
    sampler = BoltzmannAdaptiveSampler(fn, pts, fn(pts), kt=2.0)
    new_pts, new_vals = sampler.step(batch_size=5)
    assert len(new_pts) == 5
    assert len(sampler.points) == 35
    assert len(sampler.values) == 35


def test_3mer_closure_stitching_and_openmm_relax(tmp_path):
    seq = ["BEN2", "BGLY", "AGLY"]
    monomer_data = {m: generate_monomer_ensemble(m, step_deg=30.0) for m in seq}
    res = find_macrocycle_closures(seq, monomer_data, max_gap=2.0, top_k=10)
    assert res["best"] is not None
    assert res["best"].kabsch_gap < 2.0

    chemotype, _ = classify_chemotype(seq)
    assert chemotype == "acb"

    stitched = stitch_closed_macrocycle_3d(seq, res["best"].fragments, monomer_data)
    assert stitched.GetNumConformers() == 1
    assert Chem.MolToSmiles(Chem.RemoveHs(stitched)) == build_macrocycle_smiles(seq)

    omm = relax_macrocycle_openmm(stitched, conf_id=0, max_iterations=100)
    assert omm["final_energy_kcal"] <= omm["initial_energy_kcal"] + 1e-3


def test_receptor_factorized_3d_grid_vina_and_openmm_complex(tmp_path):
    rec = prepare_receptor(
        MPRO_PDB,
        out_dir=tmp_path / "rec",
        name="MPro_test",
        ph=7.4,
        protein_chain="A",
        ligand_chain="B",
    )
    assert rec["n_hydrogens"] > 2000
    assert rec["pdbqt_path"].exists()

    # Verify dense 3D grid has genuine z-axis variation (regression guard for legacy [:4] bug)
    grid = build_factorized_pocket_grid(rec["protonated_pdb"], rec["pocket_center"], grid_radius=8.0, grid_resl=1.0)
    lj_c = grid["grid_lj"][1]  # Carbon channel (nx, ny, nz)
    assert lj_c.ndim == 3
    assert np.std(lj_c[:, :, 0] - lj_c[:, :, -1]) > 0.01

    ens = generate_macrocycle_ensemble(["BEN2", "BGLY", "AGLY"], num_confs=12, max_clusters=3, seed=42)
    macro_mol = ens["mol"]

    grid_dock = dock_ensemble_numba_grid(grid, rec["protonated_pdb"], macro_mol, num_particles=200, num_rounds=5)
    assert grid_dock["best_mol"].GetNumConformers() == 1
    assert grid_dock["poses_per_sec"] > 5000.0

    vina_dock = dock_ensemble_vina(
        rec["pdbqt_path"],
        rec["protonated_pdb"],
        macro_mol,
        rec["pocket_center"],
        exhaustiveness=4,
        n_poses_per_conf=2,
        seed=42,
    )
    assert vina_dock["best_affinity_kcal"] < -4.0

    omm_complex = refine_complex_openmm(
        rec["protonated_pdb"],
        vina_dock["best_mol"],
        out_refined_sdf=tmp_path / "refined.sdf",
        out_refined_complex_pdb=tmp_path / "complex.pdb",
        max_iterations=100,
    )
    assert omm_complex["complex_energy_final_kcal"] <= omm_complex["complex_energy_init_kcal"]
    assert omm_complex["bound_strain_kcal"] >= 0.0
    assert omm_complex["interactions"]["heavy_clashes_lt_2p5A"] == 0
    assert (tmp_path / "complex.pdb").exists()


def test_chiral_macrocycle_and_multichain_interface(tmp_path):
    """Verify chiral cyclic imino monomers (PIP, VAL) and multi-chain PPI receptor prep (8TBM if present)."""
    seq = ["BEN2", "PIP", "VAL", "AGLY"]
    smi = build_macrocycle_smiles(seq)
    mol = Chem.MolFromSmiles(smi)
    assert mol is not None
    assert rdMolDescriptors.CalcMolFormula(mol) == "C20H26N4O4"

    # Test 4-mer closure & chiral 3D stitching
    monomer_data = {m: generate_monomer_ensemble(m) for m in seq}
    res = find_macrocycle_closures(seq, monomer_data, max_gap=2.0, top_k=5)
    assert res["best"] is not None
    stitched = stitch_closed_macrocycle_3d(seq, res["best"].fragments, monomer_data)
    assert stitched.GetNumConformers() == 1
    assert Chem.MolToSmiles(Chem.RemoveHs(stitched), isomericSmiles=False) == Chem.MolToSmiles(
        mol, isomericSmiles=False
    )

    # Multi-chain PPI interface test on Revolution Medicines 8TBM (KRAS G12V Chain B + CypA Chain C)
    pdb_8tbm = REPO_ROOT / "demo_cypa_kras/input/8TBM.pdb"
    if pdb_8tbm.exists():
        rec = prepare_receptor(
            pdb_8tbm,
            out_dir=tmp_path / "cypa_kras",
            name="CypA_KRAS_test",
            ph=7.4,
            protein_chains=("B", "C"),
            ligand_chain="C",
            ligand_resname="ZNI",
        )
        assert rec["n_heavy_atoms"] > 2500
        assert rec["n_hydrogens"] > 2500
        assert np.allclose(rec["pocket_center"], [2.86, -13.02, -32.06], atol=0.1)


def test_backbone_n_methylation_and_permeability_guardrails():
    """Verify selective backbone N-methylation (nme_mask) and bRo5 permeability guardrails."""
    from oligo_macs.permeability import PermeabilityGuardrails, evaluate_handbook_triage_calibrated
    from oligo_macs.screen import build_stereo_macrocycle_smiles, compute_bro5_properties

    seq = ["NAP2", "PPR", "NAP1", "OXO", "PRO"]
    inv = [0, 1, 1, 0, 0]

    smi_hbd2 = build_stereo_macrocycle_smiles(seq, invert_mask=inv, nme_mask=[0, 0, 0, 0, 0])
    smi_hbd1 = build_stereo_macrocycle_smiles(seq, invert_mask=inv, nme_mask=[0, 0, 1, 0, 0])
    smi_hbd0 = build_stereo_macrocycle_smiles(seq, invert_mask=inv, nme_mask=[1, 0, 1, 0, 0])

    p2 = compute_bro5_properties(smi_hbd2)
    p1 = compute_bro5_properties(smi_hbd1)
    p0 = compute_bro5_properties(smi_hbd0)
    assert p2["hbd"] == 2
    assert p1["hbd"] == 1
    assert p0["hbd"] == 0
    assert p2["n_plus_o"] == 11

    guard = PermeabilityGuardrails(max_hbd=2, max_clogp=5.48, max_n_plus_o=13, max_mw=900.0)
    ok_green, reasons_green, _ = guard.check(smi_hbd2, seq=seq)
    assert ok_green, f"Expected compliant low-HBD scaffold, got {reasons_green}"

    # Previous unconstrained high-HBD / high-cLogP scaffold must be cleanly rejected
    smi_red = build_stereo_macrocycle_smiles(["NAP2", "NAP1", "NAP2", "NAP1", "BGLY"], invert_mask=[0, 1, 0, 1, 0])
    ok_red, reasons_red, _ = guard.check(smi_red)
    assert not ok_red
    assert any("HBD=" in r for r in reasons_red)
    assert any("cLogP=" in r for r in reasons_red)

    # Calibrated traffic-light triage (MMFF -> AIMNet2-equivalent barrier scaling)
    cal = evaluate_handbook_triage_calibrated(
        {"clogp_2d": 4.65, "hbd_2d": 2, "n_plus_o": 11, "ph74_charge": 0},
        {"imm1_gb_pmf_barrier_kcal": 19.6, "imm1_gb_pmf_trap_kcal": 0.3, "hbd_q2B_max_min": 0.08, "imhb_tight_mem": 0.5},
        charge_mode_used="mmff",
    )
    assert cal["traffic_light_calibrated"] == "GREEN"
    assert cal["bar85_aimnet2_equiv_kcal"] < 10.0


