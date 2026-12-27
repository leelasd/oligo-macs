"""Export intermediate structural artifacts (Step 1 conformers, Step 2 SE(3) frames, Step 3 spliced chain)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from oligo_macs.closure import compute_monomer_frames, find_macrocycle_closures
from oligo_macs.monomers import generate_monomer_ensemble, load_monomer_ensemble, residue_params
from oligo_macs.pipeline import export_spliced_chain_pdb


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate portable intermediate PDB/text snapshots for the Oligo-Macs 3-mer pipeline"
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=REPO_ROOT / "demo_pipeline",
        help="Pipeline directory containing HDF5/ and intermediates/",
    )
    args = parser.parse_args()

    hdf5_dir = args.work_dir / "HDF5"
    inter_dir = args.work_dir / "intermediates"
    inter_dir.mkdir(parents=True, exist_ok=True)

    seq = ["BEN2", "BGLY", "AGLY"]
    monomer_data = {}

    # 1. Step 1 monomer conformer multi-model PDBs
    for mname in seq:
        h5_path = hdf5_dir / f"{mname}.hdf5"
        if h5_path.exists():
            md = load_monomer_ensemble(mname, h5_path)
        else:
            md = generate_monomer_ensemble(mname, step_deg=30.0, save_hdf5=h5_path)
        monomer_data[mname] = md

        mol = Chem.AddHs(Chem.MolFromSmiles(residue_params[mname]["smiles"]))
        AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
        pdb_path = inter_dir / f"step1_{mname}_ensemble.pdb"
        with open(pdb_path, "w") as f:
            for model_idx in range(min(10, len(md["xyzs"]))):
                f.write(f"MODEL     {model_idx + 1:4d}\n")
                for a_idx, pos in enumerate(md["xyzs"][model_idx]):
                    elem = mol.GetAtomWithIdx(a_idx).GetSymbol()
                    f.write(
                        f"ATOM  {a_idx + 1:5d} {elem:<4s} {mname[:3]:3s} A   1    "
                        f"{pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}  1.00 {md['values'][model_idx]:5.2f}          {elem:>2s}\n"
                    )
                f.write("ENDMDL\n")
        print(f"Saved Step 1 conformer ensemble -> {pdb_path}")

    # 2. Step 2 SE(3) rigid-body transform report
    agly_frames = compute_monomer_frames(monomer_data["AGLY"]["xyzs"][:1], residue_params["AGLY"])
    lower_stub = agly_frames["L"][0]
    upper_stub = agly_frames["U"][0]
    rt_nc = agly_frames["RT_NC"][0]
    tf_path = inter_dir / "step2_6D_transform_sample.txt"
    with open(tf_path, "w") as f:
        f.write("=== STEP 2: SE(3) RIGID-BODY TRANSFORMATION MATRIX ===\n")
        f.write("Monomer: AGLY (Conformer 0)\n\n")
        f.write("N-terminal Coordinate Stub T_lower (4x4 Homogeneous Matrix):\n")
        f.write(str(np.round(lower_stub, 4)) + "\n\n")
        f.write("C-terminal Coordinate Stub T_upper (4x4 Homogeneous Matrix):\n")
        f.write(str(np.round(upper_stub, 4)) + "\n\n")
        f.write("Relative SE(3) Transformation RT_NC = T_lower^-1 @ T_upper:\n")
        f.write(str(np.round(rt_nc, 4)) + "\n\n")
        f.write(f"Cartesian Translation: [dx={rt_nc[0, 3]:.3f}, dy={rt_nc[1, 3]:.3f}, dz={rt_nc[2, 3]:.3f}] A\n")
        f.write(f"Span Distance: {np.linalg.norm(rt_nc[:3, 3]):.3f} A\n")
    print(f"Saved Step 2 SE(3) transform sample -> {tf_path}")

    # 3. Step 3 exact 9D Meet-in-the-Middle spliced chain PDB
    res = find_macrocycle_closures(seq, monomer_data, max_gap=2.0, top_k=10)
    best = res["best"]
    if best is None:
        raise RuntimeError("No 3-mer closures found for intermediate export.")
    spliced_pdb = inter_dir / "step3_spliced_3mer_ring_closure.pdb"
    export_spliced_chain_pdb(seq, best.fragments, monomer_data, spliced_pdb)
    print(f"Saved Step 3 spliced 3-mer closure (gap={best.kabsch_gap:.3f} A) -> {spliced_pdb}")


if __name__ == "__main__":
    main()
