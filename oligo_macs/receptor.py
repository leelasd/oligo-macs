"""Receptor cleaning, physiological pH protonation (PDBFixer + OpenMM), and AutoDock PDBQT export.

Fixes the unprotonated receptor issue in the legacy demos (where ``MPro_QF.pdb`` lines
``[:2403]`` contained 2,402 heavy atoms and 0 hydrogens) by preparing a clean, pH-protonated
protein structure with PDBFixer + OpenMM and generating AutoDock Vina-ready PDBQT files.
"""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from openmm import app
from pdbfixer import PDBFixer
from rdkit import Chem
from rdkit.Chem import rdPartialCharges


def extract_clean_protein_and_pocket_center(
    raw_pdb_path: Path,
    protein_chain: Optional[str] = "A",
    protein_chains: Optional[Sequence[str]] = None,
    ligand_chain: Optional[str] = "B",
    ligand_resname: Optional[str] = None,
) -> Tuple[str, Optional[np.ndarray]]:
    """Extract cleaned single- or multi-chain protein ATOM records and ligand pocket centroid.

    Handles:
    - Multi-chain protein-protein interfaces (e.g. ``protein_chains=("B", "C")`` for KRAS+CypA),
      emitting proper ``TER`` separators between distinct chains.
    - Alternate conformation filtering (retains ``altLoc`` in ``(' ', 'A')`` and clears the
      altLoc column so PDBFixer/OpenMM never see duplicate atoms).
    - Malformed PDB element columns (e.g. ``N1+``, ``O1-``) in Rosetta PDBs.
    - Pocket centroid detection from either a HETATM ``ligand_resname`` (e.g. ``"ZNI"``) or
      a peptide ``ligand_chain`` (e.g. ``"B"`` in ``MPro_QF.pdb``).
    """
    if protein_chains is not None:
        allowed_chains = set(protein_chains)
    elif protein_chain is not None:
        allowed_chains = {protein_chain}
    else:
        allowed_chains = None

    chain_records: Dict[str, List[str]] = {}
    chain_order: List[str] = []
    ligand_coords: List[List[float]] = []

    with open(raw_pdb_path, "r") as f:
        for line in f:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            altloc = line[16]
            if altloc not in (" ", "A"):
                continue

            chain_id = line[21]
            res_name = line[17:20].strip()

            # Check if this record belongs to the reference pocket ligand
            is_ref_ligand = False
            if ligand_resname is not None:
                if line.startswith("HETATM") and res_name == ligand_resname:
                    if ligand_chain is None or chain_id == ligand_chain:
                        is_ref_ligand = True
            elif ligand_chain is not None and chain_id == ligand_chain and (
                allowed_chains is None or chain_id not in allowed_chains
            ):
                is_ref_ligand = True

            if is_ref_ligand:
                ligand_coords.append(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])]
                )
                continue

            if line.startswith("ATOM  ") and (allowed_chains is None or chain_id in allowed_chains):
                elem = line[76:78].strip()
                if len(elem) > 1 and elem[-1] in "+-0123456789":
                    elem = elem[:-1].rstrip("+-0123456789") or elem[0]
                if not elem:
                    atom_name = line[12:16].strip()
                    elem = "".join(c for c in atom_name if c.isalpha())[:1]
                # Clear altLoc indicator (col 17) and normalize element (cols 77-78)
                fixed_line = (
                    line[:16]
                    + " "
                    + line[17:76]
                    + f"{elem:>2s}"
                    + (line[78:] if len(line) > 78 else "\n")
                )
                if not fixed_line.endswith("\n"):
                    fixed_line += "\n"
                if chain_id not in chain_records:
                    chain_records[chain_id] = []
                    chain_order.append(chain_id)
                chain_records[chain_id].append(fixed_line)

    protein_lines: List[str] = []
    for ch in chain_order:
        protein_lines.extend(chain_records[ch])
        protein_lines.append("TER\n")
    protein_lines.append("END\n")

    center = np.mean(ligand_coords, axis=0) if ligand_coords else None
    return "".join(protein_lines), center


def _ad4_atom_type(atom: Chem.Atom) -> str:
    """Assign standard AutoDock4 / AutoDock Vina atom type for a protein atom."""
    an = atom.GetAtomicNum()
    if an == 1:
        nbrs = atom.GetNeighbors()
        if nbrs and nbrs[0].GetAtomicNum() in (7, 8, 16):
            return "HD"
        return "H"
    if an == 6:
        return "A" if atom.GetIsAromatic() else "C"
    if an == 7:
        # Nitrogen is acceptor (NA) if it has a lone pair (not protonated NH3+/amide-only)
        total_h = atom.GetTotalNumHs(includeNeighbors=True)
        formal_q = atom.GetFormalCharge()
        if formal_q <= 0 and atom.GetTotalValence() <= 3 and total_h == 0 and atom.GetHybridization() == Chem.HybridizationType.SP2:
            return "NA"
        return "N"
    if an == 8:
        return "OA"
    if an == 16:
        return "SA" if atom.GetTotalNumHs(includeNeighbors=True) == 0 else "S"
    if an == 15:
        return "P"
    if an == 9:
        return "F"
    if an == 17:
        return "Cl"
    if an == 35:
        return "Br"
    if an == 53:
        return "I"
    return atom.GetSymbol()


def write_receptor_pdbqt(protonated_pdb_path: Path, out_pdbqt_path: Path) -> int:
    """Convert a protonated protein PDB into a clean AutoDock Vina receptor PDBQT.

    Keeps all heavy atoms and polar hydrogens (``HD``), merges nonpolar aliphatic/aromatic
    hydrogens' partial charges onto their parent carbon atoms (standard AutoDock4 united-atom
    convention expected by AutoDock Vina 1.2.x).
    """
    mol = Chem.MolFromPDBFile(str(protonated_pdb_path), removeHs=False, sanitize=False)
    if mol is None:
        raise RuntimeError(f"RDKit failed to load protonated receptor PDB: {protonated_pdb_path}")

    from rdkit import RDLogger

    # Assign bond/valence perception gently for Gasteiger charges
    RDLogger.DisableLog("rdApp.error")
    try:
        Chem.SanitizeMol(
            mol,
            sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE,
        )
    except Exception:
        mol.UpdatePropertyCache(strict=False)
    finally:
        RDLogger.EnableLog("rdApp.error")
    rdPartialCharges.ComputeGasteigerCharges(mol)

    charges = np.zeros(mol.GetNumAtoms(), dtype=np.float64)
    for i, a in enumerate(mol.GetAtoms()):
        try:
            q = float(a.GetProp("_GasteigerCharge"))
            charges[i] = 0.0 if (np.isnan(q) or np.isinf(q)) else q
        except Exception:
            charges[i] = 0.0

    # Merge nonpolar hydrogens onto parent heavy atoms
    keep_mask = np.ones(mol.GetNumAtoms(), dtype=bool)
    ad4_types: List[str] = []
    for i, a in enumerate(mol.GetAtoms()):
        t = _ad4_atom_type(a)
        ad4_types.append(t)
        if t == "H":  # nonpolar hydrogen -> fold charge into parent
            nbrs = a.GetNeighbors()
            if nbrs:
                charges[nbrs[0].GetIdx()] += charges[i]
            keep_mask[i] = False

    conf = mol.GetConformer(0)
    out_pdbqt_path = Path(out_pdbqt_path)
    out_pdbqt_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with open(out_pdbqt_path, "w") as f:
        for i, a in enumerate(mol.GetAtoms()):
            if not keep_mask[i]:
                continue
            written += 1
            info = a.GetPDBResidueInfo()
            pos = conf.GetAtomPosition(i)
            atom_name = info.GetName() if info else f"{a.GetSymbol():>2s}  "
            res_name = info.GetResidueName().strip() if info else "UNK"
            chain_id = info.GetChainId() if info else "A"
            res_num = info.GetResidueNumber() if info else 1
            q_val = charges[i]
            ad_t = ad4_types[i]
            # Strict AutoDock PDBQT column layout:
            # cols 1-6 ATOM, 7-11 serial, 13-16 name, 18-20 resName, 22 chain, 23-26 resSeq,
            # 31-54 x,y,z, 55-60 occ, 61-66 bfac, 71-76 charge, 78-79 AD4 type
            f.write(
                f"ATOM  {written:5d} {atom_name:<4s} {res_name:>3s} {chain_id:1s}{res_num:4d}    "
                f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}  1.00  0.00    {q_val:+6.3f} {ad_t:<2s}\n"
            )
        f.write("TER\n")
    return written


def prepare_receptor(
    raw_pdb_path: Path,
    out_dir: Path,
    name: str = "receptor",
    ph: float = 7.4,
    protein_chain: Optional[str] = "A",
    protein_chains: Optional[Sequence[str]] = None,
    ligand_chain: Optional[str] = "B",
    ligand_resname: Optional[str] = None,
    fallback_center: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Full receptor preparation: clean -> PDBFixer missing atoms & pH 7.4 hydrogens -> PDB & PDBQT."""
    t0 = time.perf_counter()
    raw_pdb_path = Path(raw_pdb_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clean_pdb_str, pocket_center = extract_clean_protein_and_pocket_center(
        raw_pdb_path,
        protein_chain=protein_chain,
        protein_chains=protein_chains,
        ligand_chain=ligand_chain,
        ligand_resname=ligand_resname,
    )
    if pocket_center is None:
        if fallback_center is None:
            raise ValueError("Could not determine pocket center from ligand chain and no fallback_center provided.")
        pocket_center = np.asarray(fallback_center, dtype=np.float64)

    # Run PDBFixer (OpenMM) to repair missing heavy atoms & protonate at physiological pH
    fixer = PDBFixer(pdbfile=io.StringIO(clean_pdb_str))
    fixer.findMissingResidues()
    fixer.missingResidues = {}  # do not model long missing termini loops
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(ph)

    protonated_pdb_path = out_dir / f"{name}_ph{ph:.1f}.pdb"
    with open(protonated_pdb_path, "w") as f:
        app.PDBFile.writeFile(fixer.topology, fixer.positions, f, keepIds=True)

    pdbqt_path = out_dir / f"{name}_ph{ph:.1f}.pdbqt"
    n_pdbqt_atoms = write_receptor_pdbqt(protonated_pdb_path, pdbqt_path)

    n_total_atoms = fixer.topology.getNumAtoms()
    n_hydrogens = sum(1 for a in fixer.topology.atoms() if a.element is not None and a.element.atomic_number == 1)

    return {
        "protonated_pdb": protonated_pdb_path,
        "pdbqt_path": pdbqt_path,
        "pocket_center": np.asarray(pocket_center, dtype=np.float64),
        "n_total_atoms": n_total_atoms,
        "n_heavy_atoms": n_total_atoms - n_hydrogens,
        "n_hydrogens": n_hydrogens,
        "n_pdbqt_atoms": n_pdbqt_atoms,
        "ph": ph,
        "elapsed_s": time.perf_counter() - t0,
    }
