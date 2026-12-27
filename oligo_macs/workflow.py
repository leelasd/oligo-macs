"""Reusable multi-command CLI workflow for permeability-constrained macrocycle lead optimization.

Works on any protein or protein-protein interface target PDB/PDBQT + docking box:
  - ``audit``    : Score SMILES/JSON/SDF libraries with metadock 3D IMM1-GB physics + bRo5 triage.
  - ``evolve``   : Generate permeability-constrained SAR, D/L stereoisomer, and selective N-Me analogs
                   around seed scaffolds, dock in parallel with AutoDock Vina 1.2, and score top hits
                   with 3D IMM1-GB permeability physics.
  - ``validate`` : Rigorously validate top leads with full-exhaustiveness (exh=8) multi-conformer blind
                   Vina docking, OpenMM 10 A flexible-pocket refinement (AMBER ff14SB + OpenFF Sage 2.2
                   + NAGL AM1-BCC), aqueous (eps=78.5) conformational strain decomposition, interface
                   bridging audit, and 3D metadock permeability scoring.

All subcommands write structured JSON/SDF/PDB outputs to ``--output`` and print concise summaries.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from oligo_macs.docking import (
    analyze_pose_interactions,
    refine_complex_openmm,
)
from oligo_macs.permeability import PermeabilityGuardrails, score_permeability_batch
from oligo_macs.screen import (
    FastVinaScreener,
    build_stereo_macrocycle_smiles,
    compute_bro5_properties,
    embed_macrocycle_conformers_fast,
)

# ---------------------------------------------------------------------------
# Parallel Vina Docking Worker State
# ---------------------------------------------------------------------------
_W_SCREENER: Optional[FastVinaScreener] = None
_W_CFG: Dict[str, Any] = {}


def _init_dock_worker(cfg: Dict[str, Any]) -> None:
    global _W_SCREENER, _W_CFG
    _W_CFG = cfg
    _W_SCREENER = FastVinaScreener(
        receptor_pdbqt=Path(cfg["receptor_pdbqt"]),
        receptor_pdb=Path(cfg["receptor_pdb"]),
        pocket_center=cfg["box_center"],
        box_size=cfg["box_size"],
        scoring_function="vina",
        cpus=int(cfg["cpus_per_worker"]),
        seed=int(cfg["seed"]),
    )


def _dock_worker_task(cand: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    global _W_SCREENER, _W_CFG
    assert _W_SCREENER is not None
    ens = embed_macrocycle_conformers_fast(
        cand["smiles"],
        num_confs=int(_W_CFG["num_confs"]),
        max_clusters=int(_W_CFG["max_clusters"]),
        rmsd_cutoff=float(_W_CFG["rmsd_cutoff"]),
        energy_window_kcal=float(_W_CFG["energy_window"]),
        seed=int(_W_CFG["seed"]),
        timeout_s=int(_W_CFG["embed_timeout_s"]),
        num_threads=int(_W_CFG["cpus_per_worker"]),
    )
    if ens is None:
        return None
    mol, energies = ens
    dock = _W_SCREENER.dock_mol_ensemble(
        mol,
        exhaustiveness=int(_W_CFG["exhaustiveness"]),
        n_poses_per_conf=2,
        max_evals=int(_W_CFG["max_evals"]),
    )
    if dock is None:
        return None
    best_cid = int(dock["best_conf_id"])
    dmmff = float(energies[best_cid] - energies.min())
    inter = dock["interactions"]
    return {
        **cand,
        "vina_kcal": round(float(dock["affinity_kcal"]), 3),
        "inter_kcal": round(float(dock["inter_kcal"]), 3),
        "torsdof": int(dock["torsdof"]),
        "dmmff_kcal": round(dmmff, 2),
        "per_chain_contacts": inter["per_chain_contacts_le_4p0A"],
        "per_chain_hbonds": inter["per_chain_hbonds_le_3p5A"],
        "heavy_clashes": int(inter["heavy_clashes_lt_2p5A"]),
    }


def make_sequence_label(seq: Sequence[str], inv: Sequence[int], nme: Sequence[int]) -> str:
    parts = []
    for m, i, nm in zip(seq, inv, nme):
        tok = ("d" if i else "") + m
        if nm:
            tok = "NMe-" + tok
        parts.append(tok)
    return "-".join(parts)


# ---------------------------------------------------------------------------
# Subcommand 1: audit
# ---------------------------------------------------------------------------
def cmd_audit(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    items: List[Dict[str, str]] = []
    if in_path.suffix.lower() == ".json":
        data = json.loads(in_path.read_text())
        records = data if isinstance(data, list) else data.get("validated_champions", data.get("candidates", []))
        for idx, rec in enumerate(records):
            if "smiles" in rec:
                items.append({"id": str(rec.get("name", rec.get("id", f"mol_{idx+1}"))), "smiles": rec["smiles"]})
    elif in_path.suffix.lower() == ".sdf":
        suppl = Chem.SDMolSupplier(str(in_path), removeHs=True)
        for idx, m in enumerate(suppl):
            if m is None:
                continue
            mid = m.GetProp("_Name") if m.HasProp("_Name") and m.GetProp("_Name") else f"mol_{idx+1}"
            items.append({"id": mid, "smiles": Chem.MolToSmiles(m, isomericSmiles=True)})
    else:
        for idx, line in enumerate(in_path.read_text().splitlines()):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            smi = parts[0]
            mid = parts[1] if len(parts) > 1 else f"mol_{idx+1}"
            items.append({"id": mid, "smiles": smi})

    if not items:
        print("Error: no molecules found in input.", file=sys.stderr)
        return 1

    res = score_permeability_batch(
        items,
        charge_mode=args.charge_mode,
        n_confs=args.n_confs,
        n_workers=args.workers,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(f"Audited {len(res)} molecules -> {out_path}")
    return 0


# ---------------------------------------------------------------------------
# Subcommand 2: evolve
# ---------------------------------------------------------------------------
def generate_sar_expansion(
    seeds: Sequence[Dict[str, Any]],
    guardrails: PermeabilityGuardrails,
    turn_pool: Sequence[str],
    arom_turn_pool: Sequence[str],
    include_stereo_flips: bool = True,
    include_nme_variants: bool = True,
) -> List[Dict[str, Any]]:
    """Generate permeability-compliant SAR mutations, D/L stereoisomers, and N-Me analogs."""
    raw: List[Tuple[str, List[str], List[int], List[int]]] = []
    for seed in seeds:
        seq = list(seed["seq"])
        inv = list(seed.get("invert_mask", [0] * len(seq)))
        nme = list(seed.get("nme_mask", [0] * len(seq)))
        src = str(seed.get("name", make_sequence_label(seq, inv, nme)))

        # Keep seed itself
        raw.append((f"seed:{src}", seq, inv, nme))

        # 1. Single-residue D/L stereoisomer flips (32x metadock stereo cliff + groove chirality!)
        if include_stereo_flips:
            for i in range(len(seq)):
                inv2 = list(inv)
                inv2[i] = 1 - inv2[i]
                raw.append((f"stereo:{src}", seq, inv2, nme))
            # Pairwise flips on positions 1, 3, 4 (the 0-HBD turn/scaffold residues)
            for i in range(len(seq)):
                for j in range(i + 1, len(seq)):
                    if seq[i] not in ("NAP1", "NAP2") and seq[j] not in ("NAP1", "NAP2"):
                        inv2 = list(inv)
                        inv2[i] = 1 - inv2[i]
                        inv2[j] = 1 - inv2[j]
                        raw.append((f"stereo2:{src}", seq, inv2, nme))

        # 2. Selective backbone N-methylation on remaining HBD sites (HBD 2 -> 1 or 0!)
        if include_nme_variants:
            for i, m in enumerate(seq):
                if nme[i] == 0 and m in ("NAP1", "NAP2", "PHE", "B3PHE", "BEN3", "HUCP", "TZL", "OZL"):
                    nme2 = list(nme)
                    nme2[i] = 1
                    raw.append((f"nme1:{src}", seq, inv, nme2))
            # Double N-methylation (HBD -> 0!)
            hbd_pos = [i for i, m in enumerate(seq) if nme[i] == 0 and m in ("NAP1", "NAP2")]
            if len(hbd_pos) == 2:
                nme2 = list(nme)
                nme2[hbd_pos[0]] = 1
                nme2[hbd_pos[1]] = 1
                raw.append((f"nme0:{src}", seq, inv, nme2))

        # 3. Single-point mutations on non-NAP positions
        for i, m in enumerate(seq):
            if m in ("NAP1", "NAP2"):
                # Try NAP1 <-> NAP2 swap
                swap = "NAP1" if m == "NAP2" else "NAP2"
                seq2 = list(seq)
                seq2[i] = swap
                raw.append((f"nap_swap:{src}", seq2, inv, nme))
            elif m in ("PPR", "PPS", "TIC", "TIQ", "IDC", "NMBEN3", "NMBEN2", "NMPHE", "NMPHG", "PTANI"):
                for repl in arom_turn_pool:
                    if repl == m:
                        continue
                    seq2 = list(seq)
                    seq2[i] = repl
                    raw.append((f"arom_mut:{src}", seq2, inv, nme))
                    # Also try opposite stereocenter for chiral aryl turns
                    if repl in ("PPR", "PPS", "TIC", "TIQ", "IDC", "NMPHE", "NMPHG"):
                        inv2 = list(inv)
                        inv2[i] = 1 - inv2[i]
                        raw.append((f"arom_mut:{src}", seq2, inv2, nme))
            else:
                for repl in turn_pool:
                    if repl == m:
                        continue
                    seq2 = list(seq)
                    seq2[i] = repl
                    raw.append((f"turn_mut:{src}", seq2, inv, nme))

        # 4. Focused double-turn replacements on positions (3, 4) when pos 3/4 are compact turns
        if len(seq) == 5 and seq[0] in ("NAP1", "NAP2") and seq[2] in ("NAP1", "NAP2"):
            pair_turns = [
                ("FPR", "PRO"), ("FPS", "PRO"), ("FPR", "PIP"), ("THP", "PRO"),
                ("THP", "PIP"), ("OXO", "PIP"), ("OXO", "FPR"), ("OXO", "FPS"),
                ("OXO", "THP"), ("OXO", "SAR"), ("OXO", "AZE"), ("OXO", "NMALA"),
                ("OXO", "NMVAL"), ("PRO", "PIP"), ("PRO", "FPR"), ("PRO", "THP"),
                ("DHP", "PRO"), ("DHP", "PIP"), ("AZE", "PIP"), ("AZE", "PRO"),
                ("SAR", "PIP"), ("SAR", "FPR"), ("NMALA", "PRO"), ("BPRO", "OXO"),
                ("BPIP", "OXO"), ("PRR", "PRO"), ("PRR", "FPR"), ("FPR", "FPR"),
            ]
            for t4, t5 in pair_turns:
                seq2 = [seq[0], seq[1], seq[2], t4, t5]
                raw.append((f"pair_turn:{src}", seq2, inv, nme))
                # Also test N-Me of pos 0 or pos 2 on the cleanest low-N+O turns (HBD=1!)
                if include_nme_variants and t4 in ("FPR", "PRO", "THP", "OXO", "AZE") and t5 in ("PRO", "PIP", "SAR", "FPR"):
                    raw.append((f"pair_nme1:{src}", seq2, inv, [1, 0, 0, 0, 0]))
                    raw.append((f"pair_nme1:{src}", seq2, inv, [0, 0, 1, 0, 0]))

    cands: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for fam, seq, inv, nme in raw:
        try:
            smi = build_stereo_macrocycle_smiles(seq, invert_mask=inv, nme_mask=nme)
        except Exception:
            continue
        if smi in seen:
            continue
        seen.add(smi)
        ok, _reasons, props = guardrails.check(smi, seq=seq)
        if not ok:
            continue
        cands.append({
            "name": make_sequence_label(seq, inv, nme),
            "origin": fam,
            "seq": seq,
            "invert_mask": inv,
            "nme_mask": nme,
            "smiles": smi,
            "props": props,
        })
    return cands


def cmd_evolve(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    seeds_data = json.loads(Path(args.seeds).read_text())
    seeds = seeds_data if isinstance(seeds_data, list) else seeds_data["seeds"]

    guardrails = PermeabilityGuardrails(
        max_mw=args.max_mw,
        max_heavy_atoms=args.max_heavy,
        max_hbd=args.max_hbd,
        min_clogp=args.min_clogp,
        max_clogp=args.max_clogp,
        max_n_plus_o=args.max_no,
        min_ring_size=args.min_ring,
        max_ring_size=args.max_ring,
    )
    turn_pool = ["OXO", "FPR", "FPS", "PRO", "PIP", "THP", "AZE", "DHP", "SAR", "NMALA", "NMABU", "NMVAL", "PRR", "BPRO", "BPIP", "BAZE", "AMP"]
    arom_turn_pool = ["PPR", "PPS", "TIC", "TIQ", "IDC", "NMBEN3", "NMBEN2", "NMPHE", "NMPHG", "PTANI"]

    cands = generate_sar_expansion(
        seeds=seeds,
        guardrails=guardrails,
        turn_pool=turn_pool,
        arom_turn_pool=arom_turn_pool,
        include_stereo_flips=True,
        include_nme_variants=not args.no_nme,
    )
    if len(cands) > args.limit:
        # Prioritize diverse origin families + seed/stereo/nme/pair_turn coverage up to --limit
        by_cat: Dict[str, List[Dict[str, Any]]] = {}
        for c in cands:
            cat = c["origin"].split(":")[0]
            by_cat.setdefault(cat, []).append(c)
        selected: List[Dict[str, Any]] = []
        round_idx = 0
        while len(selected) < args.limit:
            added = False
            for cat in ("seed", "stereo", "nme1", "nme0", "pair_turn", "arom_mut", "turn_mut", "pair_nme1", "nap_swap", "stereo2"):
                bucket = by_cat.get(cat, [])
                if round_idx < len(bucket):
                    selected.append(bucket[round_idx])
                    added = True
                    if len(selected) >= args.limit:
                        break
            if not added:
                break
            round_idx += 1
        cands = selected

    print(f"Evolving {len(cands)} strictly compliant low-HBD candidates (HBD<={args.max_hbd}, cLogP<={args.max_clogp})...", flush=True)

    worker_cfg = {
        "receptor_pdbqt": str(args.receptor_pdbqt),
        "receptor_pdb": str(args.receptor_pdb),
        "box_center": [float(x) for x in args.box_center],
        "box_size": [float(x) for x in args.box_size],
        "cpus_per_worker": int(args.cpus_per_worker),
        "seed": int(args.seed),
        "num_confs": int(args.num_confs),
        "max_clusters": int(args.max_clusters),
        "rmsd_cutoff": 0.8,
        "energy_window": 8.0,
        "embed_timeout_s": 15,
        "exhaustiveness": int(args.exhaustiveness),
        "max_evals": int(args.max_evals),
    }

    results: List[Dict[str, Any]] = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=int(args.workers),
        mp_context=ctx,
        initializer=_init_dock_worker,
        initargs=(worker_cfg,),
    ) as ex:
        futs = {ex.submit(_dock_worker_task, c): c for c in cands}
        done = 0
        for fut in as_completed(futs):
            done += 1
            rec = fut.result()
            if rec is None:
                continue
            results.append(rec)
            p = rec["props"]
            if done % 10 == 0 or rec["vina_kcal"] <= -13.8:
                ch = rec["per_chain_contacts"]
                ch_str = "/".join(f"{k}:{v}" for k, v in sorted(ch.items()))
                print(
                    f"[{done:3d}/{len(cands)}] {rec['name']:40s} Vina={rec['vina_kcal']:6.2f} "
                    f"(inter={rec['inter_kcal']:6.2f}, T={rec['torsdof']}) "
                    f"HBD={p['hbd']} cLogP={p['clogp']:4.2f} N+O={p['n_plus_o']:2d} MW={p['mw']:5.1f} "
                    f"{ch_str} cl={rec['heavy_clashes']}",
                    flush=True,
                )

    results.sort(key=lambda r: r["vina_kcal"])

    # Score Top K with metadock 3D IMM1-GB physics
    top_k = min(int(args.perm_top_k), len(results))
    if top_k > 0:
        perm_map = score_permeability_batch(
            [{"id": r["name"], "smiles": r["smiles"]} for r in results[:top_k]],
            charge_mode="mmff",
            n_confs=8,
            n_workers=int(args.workers),
        )
        for r in results[:top_k]:
            if r["name"] in perm_map:
                r["metadock_permeability"] = perm_map[r["name"]]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "receptor_pdbqt": str(args.receptor_pdbqt),
        "box_center": worker_cfg["box_center"],
        "box_size": worker_cfg["box_size"],
        "guardrails": guardrails.__dict__,
        "n_screened": len(results),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "candidates": results,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Evolution complete ({len(results)} docked in {payload['elapsed_s']}s) -> {out_path}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Subcommand 3: validate
# ---------------------------------------------------------------------------
def _score_vina_post_openmm(
    receptor_pdbqt: Path,
    lig_mol: Chem.Mol,
    box_center: Sequence[float],
    box_size: Sequence[float],
) -> Tuple[float, float, float]:
    """Compute exact Vina inplace score, local-opt score, and local-opt inter score after OpenMM."""
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    from vina import Vina

    prep = MoleculePreparation(rigid_macrocycles=True)
    setup = prep.prepare(lig_mol)[0]
    pdbqt_str, is_ok, err = PDBQTWriterLegacy.write_string(setup)
    if not is_ok:
        raise RuntimeError(f"Meeko PDBQT error: {err}")

    padded_box = [b + 6.0 for b in box_size]
    v = Vina(sf_name="vina", cpu=4, seed=42, verbosity=0)
    v.set_receptor(str(receptor_pdbqt))
    v.compute_vina_maps(center=[float(x) for x in box_center], box_size=padded_box)
    v.set_ligand_from_string(pdbqt_str)
    e_inplace = v.score()
    e_opt = v.optimize()
    return float(e_inplace[0]), float(e_opt[0]), float(e_opt[1])


def _compute_openff_aqueous_strain(
    lig_mol: Chem.Mol,
    dielectric: float = 78.5,
    openff_forcefield: str = "openff_unconstrained-2.2.0.offxml",
) -> Dict[str, float]:
    """Compute same-forcefield OpenFF Sage 2.2 aqueous (eps=78.5) conformational strain energy."""
    import openmm
    from openmm import unit as omm_unit
    from openff.toolkit import ForceField as OFFForceField, Molecule as OFFMolecule

    off_mol = OFFMolecule.from_rdkit(lig_mol, allow_undefined_stereo=True)
    try:
        off_mol.assign_partial_charges(partial_charge_method="openff-gnn-am1bcc-0.1.0-rc.3.pt")
    except Exception:
        off_mol.assign_partial_charges(partial_charge_method="mmff94")

    ff = OFFForceField(openff_forcefield)
    sys_lig = ff.create_openmm_system(off_mol.to_topology(), charge_from_molecules=[off_mol])

    # Scale NonbondedForce partial charges by 1/sqrt(dielectric) to model aqueous dielectric screening
    inv_sqrt_eps = 1.0 / float(np.sqrt(dielectric))
    for force in sys_lig.getForces():
        if isinstance(force, openmm.NonbondedForce):
            for idx in range(force.getNumParticles()):
                q, sig, eps = force.getParticleParameters(idx)
                force.setParticleParameters(idx, q * inv_sqrt_eps, sig, eps)
            for idx in range(force.getNumExceptions()):
                p1, p2, qq, sig, eps = force.getExceptionParameters(idx)
                force.setExceptionParameters(idx, p1, p2, qq / dielectric, sig, eps)

    # Assign force groups for strain decomposition
    group_names: Dict[int, str] = {}
    for gi, force in enumerate(sys_lig.getForces()):
        force.setForceGroup(gi)
        group_names[gi] = force.__class__.__name__

    integrator = openmm.LangevinMiddleIntegrator(
        300.0 * omm_unit.kelvin, 1.0 / omm_unit.picosecond, 0.002 * omm_unit.picoseconds
    )
    platform = openmm.Platform.getPlatformByName("CPU")
    ctx = openmm.Context(sys_lig, integrator, platform)
    pos_A = lig_mol.GetConformer(0).GetPositions()
    ctx.setPositions((pos_A * 0.1) * omm_unit.nanometer)

    e_bound = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(omm_unit.kilocalories_per_mole)
    e_bound_grp = {
        group_names[gi]: ctx.getState(getEnergy=True, groups={gi}).getPotentialEnergy().value_in_unit(omm_unit.kilocalories_per_mole)
        for gi in group_names
    }
    openmm.LocalEnergyMinimizer.minimize(ctx, maxIterations=1000)
    e_free = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(omm_unit.kilocalories_per_mole)
    e_free_grp = {
        group_names[gi]: ctx.getState(getEnergy=True, groups={gi}).getPotentialEnergy().value_in_unit(omm_unit.kilocalories_per_mole)
        for gi in group_names
    }

    decomp = {k: round(float(e_bound_grp[k] - e_free_grp[k]), 2) for k in group_names.values()}
    return {
        "total_aqueous_strain_kcal": round(max(0.0, float(e_bound - e_free)), 2),
        "bond_kcal": decomp.get("HarmonicBondForce", 0.0),
        "angle_kcal": decomp.get("HarmonicAngleForce", 0.0),
        "torsion_kcal": decomp.get("PeriodicTorsionForce", 0.0),
        "nonbonded_kcal": decomp.get("NonbondedForce", 0.0),
    }


def cmd_validate(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    in_data = json.loads(Path(args.input).read_text())
    cands = in_data if isinstance(in_data, list) else in_data.get("candidates", [])
    cands = cands[: int(args.top_n)]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_pdbqt = Path(args.receptor_pdbqt)
    rec_pdb = Path(args.receptor_pdb)
    box_center = [float(x) for x in args.box_center]
    box_size = [float(x) for x in args.box_size]
    report_path = Path(args.output)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    screener = FastVinaScreener(
        receptor_pdbqt=rec_pdbqt,
        receptor_pdb=rec_pdb,
        pocket_center=box_center,
        box_size=box_size,
        scoring_function="vina",
        cpus=0,
        seed=42,
    )

    # Pre-score all selected leads with metadock 3D IMM1-GB physics (12 conformers for high precision)
    perm_map = score_permeability_batch(
        [{"id": c["name"], "smiles": c["smiles"]} for c in cands],
        charge_mode="mmff",
        n_confs=12,
        n_workers=4,
    )

    validated: List[Dict[str, Any]] = []
    for idx, c in enumerate(cands, 1):
        name = c["name"]
        smi = c["smiles"]
        docked_sdf = out_dir / f"{idx:02d}_{name}_blind_docked.sdf"
        refined_sdf = out_dir / f"{idx:02d}_{name}_openmm_refined.sdf"
        complex_pdb = out_dir / f"{idx:02d}_{name}_complex.pdb"
        print(f"\n=== Validating [{idx}/{len(cands)}]: {name} ===", flush=True)

        if args.resume and docked_sdf.is_file() and refined_sdf.is_file() and complex_pdb.is_file():
            print(f"  Resuming from existing refined SDF/PDB for {name}", flush=True)
            best_mol = Chem.SDMolSupplier(str(docked_sdf), removeHs=False)[0]
            ref_mol = Chem.SDMolSupplier(str(refined_sdf), removeHs=False)[0]
            blind_inplace, _, _ = _score_vina_post_openmm(rec_pdbqt, best_mol, box_center, box_size)
            blind_aff = blind_inplace
            blind_inter = blind_inplace
            torsdof = int(compute_bro5_properties(smi)["rot_bonds"])
            dmmff = 0.0
            ref_meta = {"resumed": True}
            inter_post = analyze_pose_interactions(rec_pdb, ref_mol, conf_id=0)
        else:
            if args.resume and docked_sdf.is_file():
                print(f"  Resuming from existing blind_docked SDF -> OpenMM 10A refinement", flush=True)
                best_mol = Chem.SDMolSupplier(str(docked_sdf), removeHs=False)[0]
                blind_aff, _, blind_inter = _score_vina_post_openmm(rec_pdbqt, best_mol, box_center, box_size)
                torsdof = int(compute_bro5_properties(smi)["rot_bonds"])
                dmmff = 0.0
            else:
                ens = embed_macrocycle_conformers_fast(
                    smi, num_confs=48, max_clusters=6, rmsd_cutoff=0.9, energy_window_kcal=8.0, seed=42, timeout_s=15
                )
                if ens is None:
                    print(f"  SKIP {name}: embedding failed.", flush=True)
                    continue
                mol_ens, energies = ens
                fold_scores: List[Tuple[float, int]] = []
                for cid in range(mol_ens.GetNumConformers()):
                    m_one = Chem.Mol(mol_ens)
                    m_one.RemoveAllConformers()
                    m_one.AddConformer(Chem.Conformer(mol_ens.GetConformer(cid)), assignId=True)
                    tr = screener.dock_mol_ensemble(m_one, exhaustiveness=4, n_poses_per_conf=1, max_evals=12000)
                    if tr is not None:
                        fold_scores.append((float(tr["affinity_kcal"]), cid))
                if not fold_scores:
                    print(f"  SKIP {name}: fold triage failed.", flush=True)
                    continue
                fold_scores.sort(key=lambda x: x[0])
                top_cids = [cid for _, cid in fold_scores[:1]]
                print(
                    f"  Stage A triage ({len(fold_scores)} folds): best={fold_scores[0][0]:.2f} kcal/mol "
                    f"-> exh={args.exhaustiveness} (max_evals={args.max_evals})",
                    flush=True,
                )
                mol_top = Chem.Mol(mol_ens)
                mol_top.RemoveAllConformers()
                for cid in top_cids:
                    mol_top.AddConformer(Chem.Conformer(mol_ens.GetConformer(cid)), assignId=True)

                dock = screener.dock_mol_ensemble(
                    mol_top,
                    exhaustiveness=int(args.exhaustiveness),
                    n_poses_per_conf=3,
                    max_evals=int(args.max_evals),
                )
                if dock is None:
                    print(f"  SKIP {name}: docking failed.", flush=True)
                    continue
                blind_aff = float(dock["affinity_kcal"])
                blind_inter = float(dock["inter_kcal"])
                torsdof = int(dock["torsdof"])
                best_mol = dock["best_mol"]
                best_cid = top_cids[int(dock["best_conf_id"])]
                dmmff = float(energies[best_cid] - energies.min())
                print(f"  Stage B blind exh={args.exhaustiveness}: {blind_aff:.2f} kcal/mol (T={torsdof}) -> OpenMM 10A refinement", flush=True)

                w = Chem.SDWriter(str(docked_sdf))
                w.write(best_mol)
                w.close()

            # 2. Standard 10 A flexible-pocket OpenMM refinement
            ref_res = refine_complex_openmm(
                receptor_pdb=rec_pdb,
                docked_mol=best_mol,
                out_refined_sdf=refined_sdf,
                out_refined_complex_pdb=complex_pdb,
                flexible_pocket_radius_nm=1.0,
            )
            ref_mol = ref_res["refined_mol"]
            inter_post = ref_res["interactions"]
            ref_meta = {
                "ligand_rmsd_A": round(float(ref_res["ligand_shift_rmsd_A"]), 3),
                "complex_energy_init_kcal": round(float(ref_res["complex_energy_init_kcal"]), 1),
                "complex_energy_final_kcal": round(float(ref_res["complex_energy_final_kcal"]), 1),
                "openmm_vacuum_strain_kcal": round(float(ref_res["bound_strain_kcal"]), 2),
                "charge_method": str(ref_res["charge_method"]),
            }

        # 3. Post-OpenMM Vina rescoring (in-place & local-opt)
        vina_inplace, vina_opt, vina_opt_inter = _score_vina_post_openmm(rec_pdbqt, ref_mol, box_center, box_size)

        # 4. Same-forcefield OpenFF Sage 2.2 aqueous (eps=78.5) conformational strain decomposition
        strain_decomp = _compute_openff_aqueous_strain(ref_mol, dielectric=78.5)
        aq_strain = float(strain_decomp["total_aqueous_strain_kcal"])

        props = compute_bro5_properties(smi)
        perm = perm_map.get(name, {})

        rec_out = {
            "rank": idx,
            "name": name,
            "origin": c.get("origin", ""),
            "seq": c.get("seq", []),
            "invert_mask": c.get("invert_mask", []),
            "nme_mask": c.get("nme_mask", []),
            "smiles": smi,
            "properties": props,
            "torsdof": torsdof,
            "dmmff_kcal": round(dmmff, 2),
            "vina_blind_exh8_kcal": round(blind_aff, 3),
            "vina_blind_inter_kcal": round(blind_inter, 3),
            "post_openmm_vina_inplace_kcal": round(vina_inplace, 3),
            "post_openmm_vina_opt_kcal": round(vina_opt, 3),
            "post_openmm_vina_opt_inter_kcal": round(vina_opt_inter, 3),
            "ligand_efficiency_blind": round(-blind_aff / props["heavy_atoms"], 4),
            "ligand_efficiency_opt": round(-vina_opt / props["heavy_atoms"], 4),
            "openmm_refinement": ref_meta,
            "aqueous_strain_kcal": aq_strain,
            "strain_decomp": strain_decomp,
            "contacts_le_4p0A": inter_post["per_chain_contacts_le_4p0A"],
            "hbonds_le_3p5A": inter_post["per_chain_hbonds_le_3p5A"],
            "heavy_clashes_lt_2p5A": int(inter_post["heavy_clashes_lt_2p5A"]),
            "metadock_permeability": perm,
            "docked_sdf": str(docked_sdf),
            "refined_sdf": str(refined_sdf),
            "complex_pdb": str(complex_pdb),
        }
        validated.append(rec_out)
        print(
            f"  DONE {name}: blind={rec_out['vina_blind_exh8_kcal']:.2f} | opt={vina_opt:.2f} "
            f"| aq_strain={aq_strain:.2f} (B={strain_decomp['bond_kcal']:.1f}/A={strain_decomp['angle_kcal']:.1f}/T={strain_decomp['torsion_kcal']:.1f}) "
            f"| HBD={props['hbd']} cLogP={props['clogp']:.2f} N+O={props['n_plus_o']} "
            f"Bar85M={perm.get('bar85_kcal')} (eq={perm.get('bar85_aimnet2_equiv_kcal')}, {perm.get('traffic_light_calibrated')}) "
            f"| cl={rec_out['heavy_clashes_lt_2p5A']} | contacts={rec_out['contacts_le_4p0A']}",
            flush=True,
        )

        # Incremental checkpoint write after every champion
        ranked = sorted(validated, key=lambda r: r["post_openmm_vina_opt_kcal"])
        for new_rank, r in enumerate(ranked, 1):
            r["rank"] = new_rank
        report_path.write_text(
            json.dumps(
                {
                    "target_receptor_pdb": str(rec_pdb),
                    "target_receptor_pdbqt": str(rec_pdbqt),
                    "docking_box_center": box_center,
                    "docking_box_size_A": box_size,
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                    "validated_champions": ranked,
                },
                indent=2,
            )
        )

    print(f"\nValidated {len(validated)} champions in {time.perf_counter() - t0:.1f}s -> {report_path}", flush=True)
    return 0


def restore_bioactive_stereochemistry(
    flat_smiles: str,
    template_mol: Optional[Chem.Mol] = None,
    max_isomers: int = 2,
) -> List[str]:
    """Restore conserved chiral centers from a crystal template via rdFMCS, or enumerate stereoisomers.

    Crucial when docking external libraries (e.g. SynthI) whose SMILES omit ``@``/``@@`` stereochemistry.
    """
    from rdkit.Chem import rdFMCS
    try:
        from rdkit.Chem.rdEnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
    except ImportError:
        from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

    mol = Chem.MolFromSmiles(flat_smiles)
    if mol is None:
        return []
    unassigned = [idx for idx, lbl in Chem.FindMolChiralCenters(mol, includeUnassigned=True) if lbl == "?"]
    if not unassigned:
        return [Chem.MolToSmiles(mol, isomericSmiles=True)]

    if template_mol is not None:
        mcs = rdFMCS.FindMCS([template_mol, mol], ringMatchesRingOnly=True, completeRingsOnly=False, timeout=2)
        if mcs.numAtoms >= 10:
            patt = Chem.MolFromSmarts(mcs.smartsString)
            t_match = template_mol.GetSubstructMatch(patt)
            m_match = mol.GetSubstructMatch(patt)
            if t_match and m_match:
                t_cip = dict(Chem.FindMolChiralCenters(template_mol, includeUnassigned=False))
                t_map = {m_idx: t_cip[t_idx] for t_idx, m_idx in zip(t_match, m_match) if t_idx in t_cip}
                if t_map:
                    opts = StereoEnumerationOptions(tryEmbedding=False, unique=True, maxIsomers=64)
                    isos = list(EnumerateStereoisomers(mol, options=opts))
                    kept = []
                    for iso in isos:
                        Chem.AssignStereochemistry(iso, force=True, cleanIt=True)
                        cip = dict(Chem.FindMolChiralCenters(iso, includeUnassigned=False))
                        if all(cip.get(idx) == lbl for idx, lbl in t_map.items()):
                            kept.append(Chem.MolToSmiles(iso, isomericSmiles=True))
                    if kept:
                        return kept[:max_isomers]

    opts = StereoEnumerationOptions(tryEmbedding=False, unique=True, maxIsomers=max_isomers)
    return [Chem.MolToSmiles(iso, isomericSmiles=True) for iso in EnumerateStereoisomers(mol, options=opts)]


def cmd_screen_csv(args: argparse.Namespace) -> int:
    """Screen any external CSV library (e.g. SynthI) with stereochemistry restoration, Vina, and metadock."""
    import csv

    t0 = time.perf_counter()
    in_path = Path(args.input)
    template_mol = None
    if args.stereo_template_sdf:
        tm = Chem.SDMolSupplier(str(args.stereo_template_sdf), removeHs=False)[0]
        if tm is not None:
            template_mol = Chem.RemoveHs(tm)
            Chem.AssignStereochemistryFrom3D(template_mol)

    cands: List[Dict[str, Any]] = []
    with open(in_path, newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            smi_raw = (row.get(args.smiles_col) or "").strip()
            if not smi_raw:
                continue
            cid = (row.get(args.id_col) or f"mol_{idx+1}").strip()
            isos = restore_bioactive_stereochemistry(
                smi_raw,
                template_mol=template_mol,
                max_isomers=int(args.max_stereo_isomers),
            )
            if not isos:
                continue
            for iso_i, iso_smi in enumerate(isos):
                props = compute_bro5_properties(iso_smi)
                name = cid if len(isos) == 1 else f"{cid}_iso{iso_i+1}"
                meta = {k: v for k, v in row.items() if k not in (args.smiles_col,)}
                cands.append({
                    "name": name,
                    "parent_id": cid,
                    "smiles": iso_smi,
                    "raw_smiles": smi_raw,
                    "props": props,
                    "meta": meta,
                })
            if len(cands) >= int(args.limit):
                cands = cands[: int(args.limit)]
                break

    print(f"Prepared {len(cands)} stereo-restored library entries from {in_path.name}...", flush=True)
    worker_cfg = {
        "receptor_pdbqt": str(args.receptor_pdbqt),
        "receptor_pdb": str(args.receptor_pdb),
        "box_center": [float(x) for x in args.box_center],
        "box_size": [float(x) for x in args.box_size],
        "cpus_per_worker": int(args.cpus_per_worker),
        "seed": int(args.seed),
        "num_confs": int(args.num_confs),
        "max_clusters": int(args.max_clusters),
        "rmsd_cutoff": 0.8,
        "energy_window": 8.0,
        "embed_timeout_s": 15,
        "exhaustiveness": int(args.exhaustiveness),
        "max_evals": int(args.max_evals),
    }

    raw_results: List[Dict[str, Any]] = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=int(args.workers),
        mp_context=ctx,
        initializer=_init_dock_worker,
        initargs=(worker_cfg,),
    ) as ex:
        futs = {ex.submit(_dock_worker_task, c): c for c in cands}
        done = 0
        for fut in as_completed(futs):
            done += 1
            rec = fut.result()
            if rec is None:
                continue
            p = rec["props"]
            rec["ligand_efficiency"] = round(-rec["vina_kcal"] / max(1, p["heavy_atoms"]), 4)
            raw_results.append(rec)
            if done % 10 == 0 or rec["vina_kcal"] <= -12.5:
                ch = rec["per_chain_contacts"]
                ch_str = "/".join(f"{k}:{v}" for k, v in sorted(ch.items()))
                m = rec.get("meta", {})
                tag = f"{m.get('core_family','')}|{m.get('peptide','')}" if m.get("core_family") else ""
                print(
                    f"[{done:3d}/{len(cands)}] {rec['name']:18s} {tag:38s} Vina={rec['vina_kcal']:6.2f} "
                    f"(LE={rec['ligand_efficiency']:.3f}, T={rec['torsdof']}) HBD={p['hbd']} "
                    f"cLogP={p['clogp']:4.2f} MW={p['mw']:5.1f} {ch_str} cl={rec['heavy_clashes']}",
                    flush=True,
                )
            if done % 10 == 0:
                Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                Path(args.output).write_text(json.dumps({"partial_count": done, "candidates": sorted(raw_results, key=lambda r: r["vina_kcal"])}, indent=2))

    # Deduplicate to best stereoisomer per parent_id
    best_by_parent: Dict[str, Dict[str, Any]] = {}
    for r in raw_results:
        pid = r["parent_id"]
        if pid not in best_by_parent or r["vina_kcal"] < best_by_parent[pid]["vina_kcal"]:
            best_by_parent[pid] = r
    results = sorted(best_by_parent.values(), key=lambda r: r["vina_kcal"])

    # Score Top K (by affinity + top by LE) with metadock 3D IMM1-GB physics
    top_k = min(int(args.perm_top_k), len(results))
    if top_k > 0:
        le_top = sorted(results, key=lambda r: -r["ligand_efficiency"])[:15]
        to_score_map = {r["name"]: r for r in results[:top_k]}
        for r in le_top:
            to_score_map.setdefault(r["name"], r)
        perm_map = score_permeability_batch(
            [{"id": r["name"], "smiles": r["smiles"]} for r in to_score_map.values()],
            charge_mode="mmff",
            n_confs=8,
            n_workers=int(args.workers),
        )
        for r in to_score_map.values():
            if r["name"] in perm_map:
                r["metadock_permeability"] = perm_map[r["name"]]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "input_csv": str(in_path),
        "receptor_pdbqt": str(args.receptor_pdbqt),
        "box_center": worker_cfg["box_center"],
        "box_size": worker_cfg["box_size"],
        "n_unique_parents": len(results),
        "n_stereo_docked": len(raw_results),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "candidates": results,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"CSV screen complete ({len(results)} unique designs docked in {payload['elapsed_s']}s) -> {out_path}", flush=True)
    return 0


def _template_embed_congeneric(
    smiles: str,
    template_mol_3d: Chem.Mol,
    seed: int = 42,
) -> Optional[Chem.Mol]:
    """Generate a bioactive-frame 3D pose for a congeneric macrocycle using rdFMCS + restrained MMFF94s.

    Works smoothly even when endocyclic ring size changes (e.g., 18-ring -> 17-ring turn hops)
    without hanging RDKit distance geometry: generates diverse ETKDGv3 conformers, aligns each
    by heavy-atom MCS to the 3D crystal reference, selects the lowest-RMSD bioactive ring fold,
    and runs a gentle tethered MMFF94s relaxation to snap conserved atoms onto the crystal frame.
    """
    from rdkit.Chem import rdFMCS, rdMolAlign

    mol_2d = Chem.MolFromSmiles(smiles)
    if mol_2d is None:
        return None
    mol = Chem.AddHs(mol_2d)

    # Match heavy-atom MCS between crystal reference (no H) and target (no H)
    ref_no_h = Chem.RemoveHs(template_mol_3d)
    mcs = rdFMCS.FindMCS(
        [ref_no_h, mol_2d],
        ringMatchesRingOnly=False,
        completeRingsOnly=False,
        atomCompare=rdFMCS.AtomCompare.CompareAnyHeavyAtom,
        bondCompare=rdFMCS.BondCompare.CompareAny,
        timeout=3,
    )
    if mcs.numAtoms < 12:
        return None
    patt = Chem.MolFromSmarts(mcs.smartsString)
    ref_match = ref_no_h.GetSubstructMatch(patt)
    tgt_match = mol_2d.GetSubstructMatch(patt)
    if not ref_match or not tgt_match:
        return None

    # Generate 40 diverse macrocycle folds and pick the closest match to the crystal bioactive fold
    ep = AllChem.ETKDGv3()
    ep.useMacrocycleTorsions = True
    ep.useRandomCoords = True
    ep.maxIterations = 100
    ep.numThreads = 0
    ep.randomSeed = seed
    if hasattr(ep, "timeout"):
        ep.timeout = 8
    cids = [c for c in AllChem.EmbedMultipleConfs(mol, numConfs=40, params=ep) if c >= 0]
    if not cids:
        return None
    AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=0, maxIters=150, mmffVariant="MMFF94s")

    # Map heavy-atom indices (mol has heavy atoms 0..n_heavy-1 identical to mol_2d)
    atom_map = list(zip(tgt_match, ref_match))
    best_cid = -1
    best_rmsd = float("inf")
    for conf in mol.GetConformers():
        cid = conf.GetId()
        rmsd = rdMolAlign.AlignMol(mol, ref_no_h, prbCid=cid, refCid=0, atomMap=atom_map)
        if rmsd < best_rmsd:
            best_rmsd = rmsd
            best_cid = cid

    single = Chem.Mol(mol)
    single.RemoveAllConformers()
    single.AddConformer(Chem.Conformer(mol.GetConformer(best_cid)), assignId=True)

    # Snap matched MCS heavy atoms directly to the crystal bioactive frame and relax unmapped atoms via restrained MMFF94s
    mp = AllChem.MMFFGetMoleculeProperties(single, mmffVariant="MMFF94s")
    if mp is not None:
        ref_conf = ref_no_h.GetConformer(0)
        s_conf = single.GetConformer(0)
        # Iteratively blend matched heavy atoms into exact crystal coordinates while relaxing bonds/angles/H
        for w_ref, max_disp, k_force in ((0.6, 0.30, 80.0), (0.9, 0.15, 150.0)):
            for t_idx, r_idx in atom_map:
                p_t = np.array(s_conf.GetAtomPosition(t_idx))
                p_r = np.array(ref_conf.GetAtomPosition(r_idx))
                p_new = (1.0 - w_ref) * p_t + w_ref * p_r
                s_conf.SetAtomPosition(t_idx, [float(p_new[0]), float(p_new[1]), float(p_new[2])])
            ff = AllChem.MMFFGetMoleculeForceField(single, mp, confId=0)
            for t_idx, _ in atom_map:
                ff.MMFFAddPositionConstraint(t_idx, max_disp, k_force)
            ff.Minimize(maxIts=300)
        rdMolAlign.AlignMol(single, ref_no_h, prbCid=0, refCid=0, atomMap=atom_map)
    return single


def cmd_validate_congeneric(args: argparse.Namespace) -> int:
    """Validate congeneric macrocycles via MCS template placement + OpenMM 10A refinement + Vina + metadock."""
    import csv

    t0 = time.perf_counter()
    in_path = Path(args.input)
    template_mol = Chem.SDMolSupplier(str(args.template_sdf), removeHs=False)[0]
    if template_mol is None:
        print(f"Error: failed to load template SDF {args.template_sdf}", file=sys.stderr)
        return 1
    template_no_h = Chem.RemoveHs(template_mol)
    Chem.AssignStereochemistryFrom3D(template_no_h)

    rows: List[Dict[str, Any]] = []
    if in_path.suffix.lower() == ".csv":
        with open(in_path, newline="") as f:
            for row in csv.DictReader(f):
                rows.append(row)
    else:
        data = json.loads(in_path.read_text())
        rows = data if isinstance(data, list) else data.get("candidates", [])
    rows = rows[: int(args.top_n)]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_pdbqt = Path(args.receptor_pdbqt)
    rec_pdb = Path(args.receptor_pdb)
    box_center = [float(x) for x in args.box_center]
    box_size = [float(x) for x in args.box_size]
    report_path = Path(args.output)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    # Restore stereochemistry first so metadock & 3D embedding use exact bioactive stereocenters
    prepped: List[Dict[str, Any]] = []
    for idx, r in enumerate(rows, 1):
        cid = str(r.get("id", r.get("parent_id", r.get("name", f"mol_{idx}"))))
        raw_smi = str(r.get("smiles", "")).strip()
        if not raw_smi:
            continue
        isos = restore_bioactive_stereochemistry(raw_smi, template_mol=template_no_h, max_isomers=1)
        iso_smi = isos[0] if isos else raw_smi
        prepped.append({"id": cid, "smiles": iso_smi, "raw_smiles": raw_smi, "meta": r})

    perm_map = score_permeability_batch(
        [{"id": p["id"], "smiles": p["smiles"]} for p in prepped],
        charge_mode="mmff",
        n_confs=12,
        n_workers=4,
    )

    validated: List[Dict[str, Any]] = []
    for idx, item in enumerate(prepped, 1):
        name = item["id"]
        smi = item["smiles"]
        meta = item["meta"]
        print(f"\n=== Template-Guided Validation [{idx}/{len(prepped)}]: {name} ({meta.get('core_family','')}|{meta.get('peptide','')}|{meta.get('cap','')}) ===", flush=True)

        placed = _template_embed_congeneric(smi, template_mol, seed=42)
        if placed is None:
            print(f"  SKIP {name}: MCS template placement failed.", flush=True)
            continue

        # Score pre-OpenMM template-aligned pose in Vina
        try:
            pre_inplace, pre_opt, _ = _score_vina_post_openmm(rec_pdbqt, placed, box_center, box_size)
        except Exception:
            pre_inplace, pre_opt = 0.0, 0.0
        torsdof = int(compute_bro5_properties(smi)["rot_bonds"])

        # Standard 10 A flexible-pocket OpenMM refinement directly from MCS template frame
        # (AMBER ff14SB + OpenFF Sage 2.2 + NAGL AM1-BCC relaxes both macrocycle ring & 10A pocket)
        refined_sdf = out_dir / f"{idx:02d}_{name}_openmm_refined.sdf"
        complex_pdb = out_dir / f"{idx:02d}_{name}_complex.pdb"
        ref_res = refine_complex_openmm(
            receptor_pdb=rec_pdb,
            docked_mol=placed,
            out_refined_sdf=refined_sdf,
            out_refined_complex_pdb=complex_pdb,
            flexible_pocket_radius_nm=1.0,
        )
        ref_mol = ref_res["refined_mol"]
        e_opt_pre = (pre_opt,)

        # Post-OpenMM Vina rescoring & same-forcefield OpenFF Sage 2.2 aqueous (eps=78.5) strain
        vina_inplace, vina_opt, vina_opt_inter = _score_vina_post_openmm(rec_pdbqt, ref_mol, box_center, box_size)
        strain_decomp = _compute_openff_aqueous_strain(ref_mol, dielectric=78.5)
        aq_strain = float(strain_decomp["total_aqueous_strain_kcal"])

        inter_post = ref_res["interactions"]
        props = compute_bro5_properties(smi)
        perm = perm_map.get(name, {})

        rec_out = {
            "rank": idx,
            "id": name,
            "track": meta.get("track", ""),
            "core_family": meta.get("core_family", ""),
            "core_name": meta.get("core_name", ""),
            "peptide": meta.get("peptide", ""),
            "cap": meta.get("cap", ""),
            "smiles": smi,
            "properties": props,
            "torsdof": torsdof,
            "pre_openmm_vina_opt_kcal": round(float(e_opt_pre[0]), 3),
            "post_openmm_vina_inplace_kcal": round(vina_inplace, 3),
            "post_openmm_vina_opt_kcal": round(vina_opt, 3),
            "post_openmm_vina_opt_inter_kcal": round(vina_opt_inter, 3),
            "ligand_efficiency_opt": round(-vina_opt / props["heavy_atoms"], 4),
            "openmm_refinement": {
                "ligand_rmsd_A": round(float(ref_res["ligand_shift_rmsd_A"]), 3),
                "complex_energy_init_kcal": round(float(ref_res["complex_energy_init_kcal"]), 1),
                "complex_energy_final_kcal": round(float(ref_res["complex_energy_final_kcal"]), 1),
                "charge_method": str(ref_res["charge_method"]),
            },
            "aqueous_strain_kcal": aq_strain,
            "strain_decomp": strain_decomp,
            "contacts_le_4p0A": inter_post["per_chain_contacts_le_4p0A"],
            "hbonds_le_3p5A": inter_post["per_chain_hbonds_le_3p5A"],
            "heavy_clashes_lt_2p5A": int(inter_post["heavy_clashes_lt_2p5A"]),
            "metadock_permeability": perm,
            "refined_sdf": str(refined_sdf),
            "complex_pdb": str(complex_pdb),
        }
        validated.append(rec_out)
        print(
            f"  DONE {name}: pre_opt={rec_out['pre_openmm_vina_opt_kcal']:.2f} | post_inplace={vina_inplace:.2f} | "
            f"post_opt={vina_opt:.2f} (LE={rec_out['ligand_efficiency_opt']:.3f}) | aq_strain={aq_strain:.2f} | "
            f"HBD={props['hbd']} cLogP={props['clogp']:.2f} N+O={props['n_plus_o']} "
            f"BarEq={perm.get('bar85_aimnet2_equiv_kcal')} ({perm.get('traffic_light_calibrated')}) | "
            f"cl={rec_out['heavy_clashes_lt_2p5A']} | B/C={rec_out['contacts_le_4p0A'].get('B',0)}/{rec_out['contacts_le_4p0A'].get('C',0)}",
            flush=True,
        )

        ranked = sorted(validated, key=lambda r: r["post_openmm_vina_opt_kcal"])
        for new_rank, r in enumerate(ranked, 1):
            r["rank"] = new_rank
        report_path.write_text(
            json.dumps(
                {
                    "template_sdf": str(args.template_sdf),
                    "target_receptor_pdb": str(rec_pdb),
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                    "validated_congeneric": ranked,
                },
                indent=2,
            )
        )

    print(f"\nTemplate-guided validation complete ({len(validated)} designs in {time.perf_counter() - t0:.1f}s) -> {report_path}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m oligo_macs.workflow",
        description="Reusable permeability-constrained macrocycle lead optimization & validation CLI.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # audit
    pa = sub.add_parser("audit", help="Run metadock 3D IMM1-GB permeability audit on SMILES/JSON/SDF.")
    pa.add_argument("--input", required=True, help="Input .json, .sdf, or .smi file.")
    pa.add_argument("--output", required=True, help="Output JSON report path.")
    pa.add_argument("--charge-mode", default="mmff", choices=["mmff", "aimnet2"])
    pa.add_argument("--n-confs", type=int, default=8)
    pa.add_argument("--workers", type=int, default=4)
    pa.set_defaults(func=cmd_audit)

    # screen-csv
    ps = sub.add_parser("screen-csv", help="Screen an external CSV library (e.g., SynthI) with stereo restore, Vina, and metadock.")
    ps.add_argument("--input", required=True, help="Input CSV file with SMILES.")
    ps.add_argument("--smiles-col", default="smiles")
    ps.add_argument("--id-col", default="id")
    ps.add_argument("--stereo-template-sdf", default=None, help="Optional reference crystal SDF for MCS stereochemistry restoration.")
    ps.add_argument("--max-stereo-isomers", type=int, default=1, help="Max residual stereoisomers per flat SMILES.")
    ps.add_argument("--receptor-pdb", required=True)
    ps.add_argument("--receptor-pdbqt", required=True)
    ps.add_argument("--box-center", nargs=3, type=float, required=True)
    ps.add_argument("--box-size", nargs=3, type=float, default=[20.0, 26.0, 18.0])
    ps.add_argument("--limit", type=int, required=True, help="Max total stereo-restored entries to dock.")
    ps.add_argument("--num-confs", type=int, default=16)
    ps.add_argument("--max-clusters", type=int, default=3)
    ps.add_argument("--exhaustiveness", type=int, default=4)
    ps.add_argument("--max-evals", type=int, default=15000)
    ps.add_argument("--workers", type=int, default=4)
    ps.add_argument("--cpus-per-worker", type=int, default=2)
    ps.add_argument("--perm-top-k", type=int, default=40)
    ps.add_argument("--seed", type=int, default=42)
    ps.add_argument("--output", required=True)
    ps.set_defaults(func=cmd_screen_csv)

    # validate-congeneric
    pvc = sub.add_parser("validate-congeneric", help="MCS template-guided 3D placement + OpenMM 10A + Vina + metadock for reference-derived macrocycles.")
    pvc.add_argument("--input", required=True, help="Input CSV or JSON of congeneric designs.")
    pvc.add_argument("--template-sdf", required=True, help="3D crystal ligand SDF in receptor frame (e.g., 8TBM RMC-7977).")
    pvc.add_argument("--receptor-pdb", required=True)
    pvc.add_argument("--receptor-pdbqt", required=True)
    pvc.add_argument("--box-center", nargs=3, type=float, required=True)
    pvc.add_argument("--box-size", nargs=3, type=float, default=[20.0, 26.0, 18.0])
    pvc.add_argument("--top-n", type=int, required=True)
    pvc.add_argument("--output-dir", required=True)
    pvc.add_argument("--output", required=True)
    pvc.set_defaults(func=cmd_validate_congeneric)

    # evolve
    pe = sub.add_parser("evolve", help="Run permeability-constrained SAR/stereo/N-Me evolution.")
    pe.add_argument("--seeds", required=True, help="JSON file of seed scaffolds (list or {'seeds': [...]}).")
    pe.add_argument("--receptor-pdb", required=True)
    pe.add_argument("--receptor-pdbqt", required=True)
    pe.add_argument("--box-center", nargs=3, type=float, required=True)
    pe.add_argument("--box-size", nargs=3, type=float, default=[20.0, 26.0, 18.0])
    pe.add_argument("--output", required=True)
    pe.add_argument("--limit", type=int, required=True, help="Maximum compliant candidates to dock.")
    pe.add_argument("--max-hbd", type=int, default=2)
    pe.add_argument("--max-clogp", type=float, default=5.48)
    pe.add_argument("--min-clogp", type=float, default=2.0)
    pe.add_argument("--max-no", type=int, default=13)
    pe.add_argument("--max-mw", type=float, default=900.0)
    pe.add_argument("--max-heavy", type=int, default=66)
    pe.add_argument("--min-ring", type=int, default=15)
    pe.add_argument("--max-ring", type=int, default=19)
    pe.add_argument("--no-nme", action="store_true", help="Disable backbone N-methylation expansion.")
    pe.add_argument("--num-confs", type=int, default=18)
    pe.add_argument("--max-clusters", type=int, default=3)
    pe.add_argument("--exhaustiveness", type=int, default=4)
    pe.add_argument("--max-evals", type=int, default=15000)
    pe.add_argument("--workers", type=int, default=4)
    pe.add_argument("--cpus-per-worker", type=int, default=2)
    pe.add_argument("--perm-top-k", type=int, default=30)
    pe.add_argument("--seed", type=int, default=42)
    pe.set_defaults(func=cmd_evolve)

    # validate
    pv = sub.add_parser("validate", help="Full exh=8 blind Vina + OpenMM + strain + metadock validation.")
    pv.add_argument("--input", required=True, help="Input candidates JSON (e.g., from evolve or screen-csv).")
    pv.add_argument("--receptor-pdb", required=True)
    pv.add_argument("--receptor-pdbqt", required=True)
    pv.add_argument("--box-center", nargs=3, type=float, required=True)
    pv.add_argument("--box-size", nargs=3, type=float, default=[20.0, 26.0, 18.0])
    pv.add_argument("--top-n", type=int, required=True, help="Number of top leads to validate.")
    pv.add_argument("--exhaustiveness", type=int, default=8)
    pv.add_argument("--max-evals", type=int, default=40000, help="Max Vina MC evaluations per run (0=unlimited).")
    pv.add_argument("--resume", action="store_true", help="Reuse existing docked/refined SDFs and checkpoint incrementally.")
    pv.add_argument("--output-dir", required=True, help="Directory for SDFs and complex PDBs.")
    pv.add_argument("--output", required=True, help="Output master validation JSON.")
    pv.set_defaults(func=cmd_validate)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
