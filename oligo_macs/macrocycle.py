"""Phase 4: Programmatic cyclic oligoamide construction, 3D stitching, conformer ensembles, and OpenMM/OpenFF Sage refinement.

Fixes two major defects in the legacy demo scripts:
1. Replaces buggy hardcoded SMILES (which mistakenly encoded GGLY instead of BGLY and
   inserted an extra imide/urea group) with programmatic SMILES construction directly
   from ``params.residue_params[m]["residue_smiles"]``.
2. Preserves the Phase 3 spliced 3D macrocycle geometry by stitching monomer core
   heavy-atom coordinates directly onto the cyclic RDKit graph before relaxation, AND
   builds an RMSD-diverse macrocycle conformer ensemble (ETKDGv3 macrocycle torsions +
   multi-threaded MMFF94s + optional OpenFF Sage 2.2.0 / OpenMM energy refinement).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolAlign, rdMolDescriptors
from rdkit.Geometry import Point3D

from oligo_macs.monomers import residue_params


def build_macrocycle_smiles(seq: Sequence[str]) -> str:
    """Programmatically construct canonical cyclic oligoamide SMILES from ``residue_params``.

    Every monomer's ``residue_smiles`` runs N-to-C (``N...C(=O)``). Joining them head-to-tail
    and closing ring digit ``9`` between residue 0's amide nitrogen and residue -1's carbonyl
    carbon produces the exact cyclic oligoamide with zero manual SMILES errors.
    """
    if len(seq) < 2:
        raise ValueError("Macrocycle sequence must contain at least 2 residues.")

    parts: List[str] = []
    for m in seq:
        if m not in residue_params:
            raise KeyError(f"Unknown monomer '{m}' in sequence.")
        parts.append(residue_params[m]["residue_smiles"])

    first = parts[0]
    last = parts[-1]
    if not first.startswith("N"):
        raise ValueError(f"Expected residue_smiles starting with 'N', got '{first}' for {seq[0]}")
    if not last.endswith("C(=O)"):
        raise ValueError(f"Expected residue_smiles ending with 'C(=O)', got '{last}' for {seq[-1]}")

    first_open = "N9" + first[1:]
    last_close = last[:-5] + "C9(=O)"
    raw_smiles = first_open + "".join(parts[1:-1]) + last_close

    mol = Chem.MolFromSmiles(raw_smiles)
    if mol is None:
        raise ValueError(f"Failed to parse constructed macrocycle SMILES: {raw_smiles}")
    return Chem.MolToSmiles(mol)


def stitch_closed_macrocycle_3d(
    seq: Sequence[str],
    fragments: Sequence[np.ndarray],
    monomer_data: Dict[str, dict],
    mmff_variant: str = "MMFF94s",
    relax_steps: int = 500,
) -> Chem.Mol:
    """Transfer Phase 3 spliced 3D coordinates directly into the true cyclic RDKit Mol.

    Builds the cyclic heavy-atom molecular graph directly from the monomer ``residue_indices``,
    ``atoms``, ``bonds``, and ``bond_types`` defined in ``params.py``, assigns the exact spliced
    3D coordinates from Phase 3, sanitizes, adds explicit hydrogens with 3D geometry, and runs
    restrained-then-unrestrained MMFF94s relaxation so the discovered backbone fold is preserved.
    """
    bond_type_map = {
        "SINGLE": Chem.BondType.SINGLE,
        "DOUBLE": Chem.BondType.DOUBLE,
        "TRIPLE": Chem.BondType.TRIPLE,
        "AROMATIC": Chem.BondType.AROMATIC,
    }

    rw = Chem.RWMol()
    global_coords: List[np.ndarray] = []
    # Track N-term atom (first residue atom) and C-term carbonyl C (last heavy atom before O) per residue
    res_nterm_idx: List[int] = []
    res_cterm_idx: List[int] = []

    for m, frag_xyz in zip(seq, fragments):
        p = monomer_data[m]["params"]
        atoms = p["atoms"]
        res_indices = [idx for idx in p["residue_indices"] if atoms[idx] > 1]  # heavy atoms only
        res_set = set(res_indices)

        local_to_global: Dict[int, int] = {}
        for local_idx in res_indices:
            atom = Chem.Atom(int(atoms[local_idx]))
            g_idx = rw.AddAtom(atom)
            local_to_global[local_idx] = g_idx
            global_coords.append(frag_xyz[local_idx])

        # Internal bonds within this residue's heavy atoms
        for (a, b), btype in zip(p["bonds"], p["bond_types"]):
            if a in res_set and b in res_set:
                rw.AddBond(local_to_global[a], local_to_global[b], bond_type_map[btype])

        # Identify N-term connection atom (in lower_connect_indices & res_set)
        # and C-term carbonyl carbon (in upper_connect_indices & res_set, atomic num 6)
        lower_in_res = [i for i in p["lower_connect_indices"] if i in res_set]
        upper_c_in_res = [i for i in p["upper_connect_indices"] if i in res_set and atoms[i] == 6]
        if not lower_in_res or not upper_c_in_res:
            raise RuntimeError(f"Could not determine amide connection atoms for monomer {m}")
        res_nterm_idx.append(local_to_global[lower_in_res[0]])
        res_cterm_idx.append(local_to_global[upper_c_in_res[0]])

    # Connect residue i C-term carbonyl C to residue (i+1) % n N-term nitrogen
    n_res = len(seq)
    for i in range(n_res):
        c_idx = res_cterm_idx[i]
        n_idx = res_nterm_idx[(i + 1) % n_res]
        rw.AddBond(c_idx, n_idx, Chem.BondType.SINGLE)

    mol_heavy = rw.GetMol()
    Chem.SanitizeMol(mol_heavy)

    # Verify stitched graph topology matches programmatic SMILES
    expected_mol = Chem.MolFromSmiles(build_macrocycle_smiles(seq))
    expected_conn = Chem.MolToSmiles(expected_mol, isomericSmiles=False)
    actual_conn = Chem.MolToSmiles(mol_heavy, isomericSmiles=False)
    if actual_conn != expected_conn:
        raise ValueError(
            f"Stitched 3D graph connectivity ({actual_conn}) does not match programmatic SMILES ({expected_conn})"
        )

    # Attach stitched 3D heavy-atom coordinates and perceive 3D stereochemistry
    conf = Chem.Conformer(mol_heavy.GetNumAtoms())
    for idx, pos in enumerate(global_coords):
        conf.SetAtomPosition(idx, Point3D(float(pos[0]), float(pos[1]), float(pos[2])))
    mol_heavy.AddConformer(conf, assignId=True)
    Chem.AssignStereochemistryFrom3D(mol_heavy)

    # Add explicit hydrogens preserving heavy-atom 3D positions
    mol = Chem.AddHs(mol_heavy, addCoords=True)

    # Stage 1: Relax hydrogens & closing amide bond while restraining heavy atoms near Phase 3 geometry
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant=mmff_variant)
    if props is not None:
        ff_rest = AllChem.MMFFGetMoleculeForceField(mol, props)
        if ff_rest is not None:
            for a in mol.GetAtoms():
                if a.GetAtomicNum() > 1:
                    ff_rest.MMFFAddPositionConstraint(a.GetIdx(), 0.25, 20.0)
            ff_rest.Minimize(maxIts=200)
        # Stage 2: Full unrestrained MMFF94s relaxation
        AllChem.MMFFOptimizeMolecule(mol, mmffVariant=mmff_variant, maxIters=relax_steps)

    return mol


def generate_macrocycle_ensemble(
    seq: Sequence[str],
    stitched_mol: Optional[Chem.Mol] = None,
    num_confs: int = 50,
    energy_window_kcal: float = 6.0,
    rmsd_cutoff: float = 0.5,
    max_clusters: int = 8,
    mmff_variant: str = "MMFF94s",
    seed: int = 42,
) -> Dict[str, object]:
    """Generate a diverse low-energy 3D conformer ensemble for a cyclic oligoamide.

    Combines the Phase 3 stitched conformer (if provided) with RDKit ETKDGv3 macrocycle
    conformers (``useMacrocycleTorsions=True``, ``useMacrocycle14config=True``), minimizes
    in parallel across all CPU cores with MMFF94s, and clusters by heavy-atom RMSD.
    """
    t0 = time.perf_counter()
    smiles = build_macrocycle_smiles(seq)

    if stitched_mol is not None:
        base_mol = Chem.Mol(stitched_mol)
        # Keep conformer 0 as the Phase 3 stitched geometry, then embed additional conformers
        mol_extra = Chem.AddHs(Chem.MolFromSmiles(smiles))
        # Match atom ordering from mol_extra onto base_mol
        match = base_mol.GetSubstructMatch(Chem.RemoveHs(mol_extra))
    else:
        base_mol = Chem.AddHs(Chem.MolFromSmiles(smiles))

    mol_ens = Chem.AddHs(Chem.MolFromSmiles(smiles))
    ep = AllChem.ETKDGv3()
    ep.useMacrocycleTorsions = True
    ep.useMacrocycle14config = True
    ep.numThreads = 0
    ep.randomSeed = seed
    cids = list(AllChem.EmbedMultipleConfs(mol_ens, numConfs=num_confs, params=ep))

    # Also inject the Phase 3 stitched conformer into the same atom ordering if provided
    stitched_cid = None
    if stitched_mol is not None:
        match_full = stitched_mol.GetSubstructMatch(mol_ens)
        if len(match_full) == mol_ens.GetNumAtoms():
            s_conf = Chem.Conformer(mol_ens.GetNumAtoms())
            src_conf = stitched_mol.GetConformer(0)
            for dst_idx, src_idx in enumerate(match_full):
                s_conf.SetAtomPosition(dst_idx, src_conf.GetAtomPosition(src_idx))
            stitched_cid = mol_ens.AddConformer(s_conf, assignId=True)
            cids.append(stitched_cid)

    res = AllChem.MMFFOptimizeMoleculeConfs(
        mol_ens, numThreads=0, maxIters=500, mmffVariant=mmff_variant
    )
    energies = np.array([e for _conv, e in res], dtype=np.float64)
    order = np.argsort(energies)
    min_e = float(energies[order[0]])

    heavy_idx = [a.GetIdx() for a in mol_ens.GetAtoms() if a.GetAtomicNum() > 1]
    atom_map = [list(zip(heavy_idx, heavy_idx))]

    selected_cids: List[int] = []
    selected_energies: List[float] = []
    for pos in order:
        cid = cids[int(pos)]
        e_val = float(energies[pos])
        if e_val - min_e > energy_window_kcal and len(selected_cids) >= 1:
            break
        is_distinct = True
        for prev_cid in selected_cids:
            rms = rdMolAlign.GetBestRMS(mol_ens, mol_ens, prbId=cid, refId=prev_cid, map=atom_map)
            if rms < rmsd_cutoff:
                is_distinct = False
                break
        if is_distinct:
            selected_cids.append(cid)
            selected_energies.append(e_val)
            if len(selected_cids) >= max_clusters:
                break

    # Build a clean RDKit Mol containing only the diverse low-energy conformers
    out_mol = Chem.Mol(mol_ens)
    out_mol.RemoveAllConformers()
    for cid in selected_cids:
        out_mol.AddConformer(mol_ens.GetConformer(cid), assignId=True)

    # Also compute molecular descriptors
    mol_no_h = Chem.RemoveHs(out_mol)
    props_dict = {
        "smiles": smiles,
        "formula": rdMolDescriptors.CalcMolFormula(mol_no_h),
        "mw": float(Descriptors.MolWt(mol_no_h)),
        "heavy_atoms": int(mol_no_h.GetNumHeavyAtoms()),
        "total_atoms": int(out_mol.GetNumAtoms()),
        "hbd": int(Descriptors.NumHDonors(mol_no_h)),
        "hba": int(Descriptors.NumHAcceptors(mol_no_h)),
        "tpsa": float(Descriptors.TPSA(mol_no_h)),
        "clogp": float(Descriptors.MolLogP(mol_no_h)),
        "max_ring_size": max((len(r) for r in mol_no_h.GetRingInfo().AtomRings()), default=0),
    }

    return {
        "mol": out_mol,
        "mmff_energies": np.array(selected_energies, dtype=np.float64),
        "min_mmff_energy": min_e,
        "n_embedded": len(cids),
        "n_clusters": len(selected_cids),
        "properties": props_dict,
        "elapsed_s": time.perf_counter() - t0,
    }


def relax_macrocycle_openmm(
    mol: Chem.Mol,
    conf_id: int = 0,
    forcefield_name: str = "openff_unconstrained-2.2.0.offxml",
    max_iterations: int = 500,
) -> Dict[str, object]:
    """Minimize a macrocycle conformer in OpenMM using OpenFF Sage 2.2.0.

    Returns initial/final potential energies (kcal/mol) and minimized coordinates (A).
    Uses OpenFF NAGL (or MMFF94 fallback) for fast, accurate partial charges.
    """
    import openmm
    import openmm.unit as omm_unit
    from openff.interchange import Interchange
    from openff.toolkit import ForceField as OFFForceField, Molecule as OFFMolecule

    t0 = time.perf_counter()
    single = Chem.Mol(mol)
    conf = Chem.Conformer(mol.GetConformer(conf_id))
    single.RemoveAllConformers()
    single.AddConformer(conf, assignId=True)

    off_mol = OFFMolecule.from_rdkit(single, allow_undefined_stereo=True)
    # Assign fast, reproducible partial charges (OpenFF NAGL AM1-BCC if available, else MMFF94)
    charge_method = "openff-gnn-am1bcc-0.1.0-rc.3.pt"
    try:
        off_mol.assign_partial_charges(partial_charge_method=charge_method)
    except Exception:
        charge_method = "mmff94"
        off_mol.assign_partial_charges(partial_charge_method=charge_method)

    ff = OFFForceField(forcefield_name)
    interchange = Interchange.from_smirnoff(
        force_field=ff,
        topology=off_mol.to_topology(),
        charge_from_molecules=[off_mol],
    )
    omm_system = interchange.to_openmm()
    integrator = openmm.LangevinMiddleIntegrator(
        300.0 * omm_unit.kelvin, 1.0 / omm_unit.picosecond, 0.002 * omm_unit.picoseconds
    )
    platform = openmm.Platform.getPlatformByName("CPU")
    context = openmm.Context(omm_system, integrator, platform)

    pos_nm = single.GetConformer(0).GetPositions() * 0.1  # Angstrom -> nm
    context.setPositions(pos_nm * omm_unit.nanometer)

    e_init = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
        omm_unit.kilocalories_per_mole
    )
    openmm.LocalEnergyMinimizer.minimize(context, maxIterations=max_iterations)
    state_final = context.getState(getEnergy=True, getPositions=True)
    e_final = state_final.getPotentialEnergy().value_in_unit(omm_unit.kilocalories_per_mole)
    final_xyz = state_final.getPositions(asNumpy=True).value_in_unit(omm_unit.angstrom)

    out_mol = Chem.Mol(single)
    out_conf = out_mol.GetConformer(0)
    for i, xyz in enumerate(final_xyz):
        out_conf.SetAtomPosition(i, Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2])))

    return {
        "mol": out_mol,
        "xyz": np.asarray(final_xyz, dtype=np.float64),
        "initial_energy_kcal": float(e_init),
        "final_energy_kcal": float(e_final),
        "charge_method": charge_method,
        "forcefield": forcefield_name,
        "elapsed_s": time.perf_counter() - t0,
    }
