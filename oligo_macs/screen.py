"""Combinatorial macrocycle library enumeration, stereochemical SAR expansion, and high-throughput Vina screening.

Designed for multi-stage de novo lead optimization against protein-protein interfaces
(e.g., CypA : KRAS(G12V) tri-complex, PDB 8TBM):
  - Circular-permutation-invariant sequence deduplication
  - Beyond-Rule-of-5 (bRo5) physicochemical filtering (MW, Heavy Atoms, HBD, cLogP, Ring Size)
  - Fast single-map AutoDock Vina 1.2 ensemble screening (reuses affinity grids across all ligands)
  - Evolutionary SAR mutation & D/L stereoisomer inversion around top hits
"""

from __future__ import annotations

import itertools
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolAlign, rdMolDescriptors

from oligo_macs.docking import analyze_pose_interactions
from oligo_macs.macrocycle import build_macrocycle_smiles


def canonical_cycle_key(seq: Sequence[str]) -> Tuple[str, ...]:
    """Return lexicographically smallest cyclic rotation of ``seq``."""
    s = tuple(seq)
    n = len(s)
    return min(s[i:] + s[:i] for i in range(n))


def invert_residue_chirality_in_smiles(res_smiles: str) -> str:
    """Swap ``@`` <-> ``@@`` stereocenters in a monomer ``residue_smiles`` to generate its D-enantiomer."""
    # Replace @@ with placeholder, then @ with @@, then placeholder with @
    s = res_smiles.replace("@@", "__DBL__")
    s = s.replace("@", "@@")
    s = s.replace("__DBL__", "@")
    return s


def n_methylate_residue_smiles(res_smiles: str) -> str:
    """Convert a secondary-amide monomer backbone ``N...`` into its N-methylated tertiary amide ``N(C)...``.

    Monomers that are already tertiary or cyclic imino acids (e.g., ``N1...``, ``N(C)...``,
    ``N(c1...)...``) are returned unchanged.
    """
    if res_smiles.startswith("N") and len(res_smiles) > 1 and res_smiles[1] not in ("(", "1", "2", "3", "4", "5"):
        return "N(C)" + res_smiles[1:]
    return res_smiles


def build_stereo_macrocycle_smiles(
    seq: Sequence[str],
    invert_mask: Optional[Sequence[bool]] = None,
    nme_mask: Optional[Sequence[bool]] = None,
) -> str:
    """Build canonical cyclic oligoamide SMILES with optional D-enantiomer inversion and backbone N-methylation."""
    from oligo_macs.monomers import residue_params

    if invert_mask is None and nme_mask is None:
        return build_macrocycle_smiles(seq)

    inv_list = list(invert_mask) if invert_mask is not None else [False] * len(seq)
    nme_list = list(nme_mask) if nme_mask is not None else [False] * len(seq)

    parts: List[str] = []
    for m, inv, nme in zip(seq, inv_list, nme_list):
        rsmi = residue_params[m]["residue_smiles"]
        if inv:
            rsmi = invert_residue_chirality_in_smiles(rsmi)
        if nme:
            rsmi = n_methylate_residue_smiles(rsmi)
        parts.append(rsmi)

    first = parts[0]
    last = parts[-1]
    raw_smiles = "N9" + first[1:] + "".join(parts[1:-1]) + last[:-5] + "C9(=O)"
    mol = Chem.MolFromSmiles(raw_smiles)
    if mol is None:
        raise ValueError(f"Invalid stereo macrocycle SMILES: {raw_smiles}")
    return Chem.MolToSmiles(mol)


def compute_bro5_properties(smiles: str) -> Dict[str, object]:
    """Compute bRo5 medicinal chemistry and permeability guardrail properties for a macrocycle SMILES."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    rings = [len(r) for r in mol.GetRingInfo().AtomRings()]
    n_plus_o = int(sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() in (7, 8)))
    return {
        "smiles": smiles,
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "mw": float(Descriptors.MolWt(mol)),
        "heavy_atoms": int(mol.GetNumHeavyAtoms()),
        "hbd": int(Descriptors.NumHDonors(mol)),
        "hba": int(Descriptors.NumHAcceptors(mol)),
        "n_plus_o": n_plus_o,
        "tpsa": float(Descriptors.TPSA(mol)),
        "clogp": float(Descriptors.MolLogP(mol)),
        "fsp3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
        "rot_bonds": int(Descriptors.NumRotatableBonds(mol)),
        "max_ring_size": max(rings) if rings else 0,
    }


def compute_pca_shape(mol: Chem.Mol, conf_id: int = 0) -> Tuple[float, float, float]:
    """Return sorted heavy-atom principal-axis spans (L1 >= L2 >= L3) in Angstroms."""
    conf = mol.GetConformer(conf_id)
    pts = np.array([conf.GetAtomPosition(a.GetIdx()) for a in mol.GetAtoms() if a.GetAtomicNum() > 1])
    pts = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts, full_matrices=False)
    proj = pts @ vt.T
    spans = np.sort(proj.max(axis=0) - proj.min(axis=0))[::-1]
    return float(spans[0]), float(spans[1]), float(spans[2])


def embed_macrocycle_conformers_fast(
    smiles: str,
    num_confs: int = 20,
    max_clusters: int = 3,
    rmsd_cutoff: float = 0.75,
    energy_window_kcal: float = 8.0,
    seed: int = 42,
    timeout_s: int = 10,
    num_threads: int = 0,
) -> Optional[Tuple[Chem.Mol, np.ndarray]]:
    """Fast multi-threaded ETKDGv3-macrocycle + MMFF94s ensemble generator."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    ep = AllChem.ETKDGv3()
    ep.useMacrocycleTorsions = True
    ep.useMacrocycle14config = True
    ep.useRandomCoords = True
    ep.maxIterations = 100
    ep.numThreads = int(num_threads)
    ep.randomSeed = seed
    if hasattr(ep, "timeout"):
        ep.timeout = int(timeout_s)
    cids = [c for c in AllChem.EmbedMultipleConfs(mol, numConfs=num_confs, params=ep) if c >= 0]
    if not cids:
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        ep2 = AllChem.ETKDGv3()
        ep2.useMacrocycleTorsions = False
        ep2.useRandomCoords = True
        ep2.maxIterations = 100
        ep2.numThreads = int(num_threads)
        ep2.randomSeed = seed + 101
        if hasattr(ep2, "timeout"):
            ep2.timeout = int(timeout_s)
        cids = [c for c in AllChem.EmbedMultipleConfs(mol, numConfs=num_confs, params=ep2) if c >= 0]
    if not cids or mol.GetNumConformers() == 0:
        return None
    cids = [conf.GetId() for conf in mol.GetConformers()]

    res = AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=int(num_threads), maxIters=300, mmffVariant="MMFF94s")
    energies = np.array([e for _conv, e in res], dtype=np.float64)
    valid_mask = np.isfinite(energies) & (energies < 1e6)
    if not np.any(valid_mask):
        return None

    order = np.argsort(energies)
    min_e = float(energies[order[0]])
    heavy_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    atom_map = [list(zip(heavy_idx, heavy_idx))]

    selected_cids: List[int] = []
    selected_e: List[float] = []
    for pos in order:
        e_val = float(energies[pos])
        if not np.isfinite(e_val) or e_val > 1e6:
            continue
        if e_val - min_e > energy_window_kcal and len(selected_cids) >= 1:
            break
        cid = cids[int(pos)]
        is_distinct = True
        for prev in selected_cids:
            if rdMolAlign.GetBestRMS(mol, mol, prbId=cid, refId=prev, map=atom_map) < rmsd_cutoff:
                is_distinct = False
                break
        if is_distinct:
            selected_cids.append(cid)
            selected_e.append(e_val)
            if len(selected_cids) >= max_clusters:
                break

    out = Chem.Mol(mol)
    out.RemoveAllConformers()
    for cid in selected_cids:
        out.AddConformer(mol.GetConformer(cid), assignId=True)
    return out, np.array(selected_e, dtype=np.float64)


class FastVinaScreener:
    """Reusable AutoDock Vina 1.2 screener that computes receptor affinity maps ONCE."""

    def __init__(
        self,
        receptor_pdbqt: Path,
        receptor_pdb: Path,
        pocket_center: Sequence[float],
        box_size: Sequence[float] = (20.0, 26.0, 18.0),
        scoring_function: str = "vina",
        cpus: int = 0,
        seed: int = 42,
    ) -> None:
        from meeko import MoleculePreparation
        from vina import Vina

        self.receptor_pdb = Path(receptor_pdb)
        self.receptor_pdbqt = Path(receptor_pdbqt)
        self.pocket_center = [float(c) for c in pocket_center]
        self.box_size = [float(b) for b in box_size]
        self.scoring_function = scoring_function
        self.cpus = cpus if cpus > 0 else (os.cpu_count() or 4)
        self.seed = seed

        self._vina = Vina(sf_name=scoring_function, cpu=self.cpus, seed=self.seed, verbosity=0)
        self._vina.set_receptor(str(self.receptor_pdbqt))
        self._vina.compute_vina_maps(center=self.pocket_center, box_size=self.box_size)
        self._prep_rigid = MoleculePreparation(rigid_macrocycles=True)
        self._prep_flex = MoleculePreparation(rigid_macrocycles=False)

    def dock_mol_ensemble(
        self,
        macro_mol: Chem.Mol,
        exhaustiveness: int = 4,
        n_poses_per_conf: int = 2,
        max_evals: int = 0,
        rigid_macrocycles: bool = True,
    ) -> Optional[Dict[str, object]]:
        """Dock all conformers of ``macro_mol`` reusing precomputed Vina affinity maps."""
        from meeko import PDBQTMolecule, PDBQTWriterLegacy, RDKitMolCreate

        t0 = time.perf_counter()
        prep = self._prep_rigid if rigid_macrocycles else self._prep_flex

        best_aff = float("inf")
        best_inter = float("inf")
        best_torsdof = -1
        best_mol: Optional[Chem.Mol] = None
        best_cid = -1

        for cid in range(macro_mol.GetNumConformers()):
            single = Chem.Mol(macro_mol)
            conf = Chem.Conformer(macro_mol.GetConformer(cid))
            single.RemoveAllConformers()
            single.AddConformer(conf, assignId=True)

            try:
                setup = prep.prepare(single)[0]
                pdbqt_str, is_ok, _err = PDBQTWriterLegacy.write_string(setup)
                if not is_ok:
                    continue
                tors_lines = [l for l in pdbqt_str.splitlines() if l.startswith("TORSDOF")]
                torsdof = int(tors_lines[0].split()[1]) if tors_lines else -1
                self._vina.set_ligand_from_string(pdbqt_str)
                self._vina.dock(exhaustiveness=exhaustiveness, n_poses=n_poses_per_conf, max_evals=max_evals)
                energies = self._vina.energies(n_poses=n_poses_per_conf)
                if len(energies) == 0:
                    continue
                aff = float(energies[0][0])
                if aff < best_aff:
                    pose_str = self._vina.poses(n_poses=1)
                    pmol = PDBQTMolecule(pose_str, skip_typing=True)
                    rdkit_mols = RDKitMolCreate.from_pdbqt_mol(pmol)
                    dmol = rdkit_mols[0]
                    if dmol.GetNumAtoms() < single.GetNumAtoms():
                        dmol = Chem.AddHs(dmol, addCoords=True)
                    best_aff = aff
                    best_inter = float(energies[0][1])
                    best_torsdof = torsdof
                    best_mol = dmol
                    best_cid = cid
            except Exception:
                continue

        if best_mol is None:
            return None

        inter = analyze_pose_interactions(self.receptor_pdb, best_mol, conf_id=0)
        return {
            "affinity_kcal": best_aff,
            "inter_kcal": best_inter,
            "torsdof": best_torsdof,
            "best_conf_id": best_cid,
            "best_mol": best_mol,
            "interactions": inter,
            "elapsed_s": time.perf_counter() - t0,
        }


def enumerate_combinatorial_library(
    slot_pools: Sequence[Sequence[str]],
    *,
    mw_range: Tuple[float, float] = (720.0, 900.0),
    heavy_range: Tuple[int, int] = (52, 66),
    max_hbd: int = 4,
    max_clogp: float = 7.2,
    ring_range: Tuple[int, int] = (16, 24),
    max_candidates: int = 60,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Enumerate diverse, deduplicated, bRo5-filtered macrocycle sequences from slot pools."""
    rng = np.random.default_rng(seed)
    all_combos = list(itertools.product(*slot_pools))
    rng.shuffle(all_combos)

    seen_cycles = set()
    seen_smiles = set()
    selected: List[Dict[str, object]] = []

    for seq in all_combos:
        ckey = canonical_cycle_key(seq)
        if ckey in seen_cycles:
            continue
        seen_cycles.add(ckey)

        # Avoid trivial triple repeats of the exact same monomer
        if any(seq.count(m) > 2 for m in set(seq)):
            continue

        try:
            smi = build_macrocycle_smiles(seq)
        except Exception:
            continue
        if smi in seen_smiles:
            continue

        props = compute_bro5_properties(smi)
        if not (mw_range[0] <= props["mw"] <= mw_range[1]):
            continue
        if not (heavy_range[0] <= props["heavy_atoms"] <= heavy_range[1]):
            continue
        if props["hbd"] > max_hbd:
            continue
        if props["clogp"] > max_clogp:
            continue
        if not (ring_range[0] <= props["max_ring_size"] <= ring_range[1]):
            continue

        seen_smiles.add(smi)
        selected.append({"seq": list(seq), "invert_mask": [False] * len(seq), "smiles": smi, "properties": props})
        if len(selected) >= max_candidates:
            break

    return selected
