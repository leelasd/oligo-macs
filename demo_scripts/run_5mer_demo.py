"""Modernized 5-mer macrocycle end-to-end demo: cyclo[BEN2 - AGLY - BGLY - SAR - AGLY] -> SARS-CoV-2 Mpro.

Exhaustively searches 100% of the full 5-mer conformer space (tens of billions of 5-tuples)
in seconds via exact 9D SE(3) Meet-in-the-Middle cKDTree (3+2), constructs the chemically
exact macrocycle with Phase 3->4 3D stitching, docks the conformer ensemble with AutoDock
Vina 1.2 (+ optional Numba factorized 3D grid), and refines the complex in OpenMM
(AMBER ff14SB + OpenFF Sage 2.2).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from oligo_macs.pipeline import run_macrocycle_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Oligo-Macs v2.0: 5-mer macrocycle (BEN2-AGLY-BGLY-SAR-AGLY) end-to-end pipeline"
    )
    parser.add_argument(
        "--seq",
        nargs="+",
        default=["BEN2", "AGLY", "BGLY", "SAR", "AGLY"],
        help="Monomer sequence (default: BEN2 AGLY BGLY SAR AGLY)",
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=REPO_ROOT / "S1_scripts/scaffolding_loops_scripts/mpro_example/MPro_QF.pdb",
        help="Target protein PDB path",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=REPO_ROOT / "demo_5mer",
        help="Working/output directory",
    )
    parser.add_argument(
        "--engine",
        choices=["vina", "vinardo", "grid", "both"],
        default="both",
        help="Docking engine (default: both Numba factorized grid + AutoDock Vina)",
    )
    parser.add_argument(
        "--exhaustiveness",
        type=int,
        default=8,
        help="AutoDock Vina exhaustiveness (default: 8)",
    )
    parser.add_argument(
        "--no-openmm",
        action="store_true",
        help="Skip OpenMM AMBER ff14SB + OpenFF Sage complex refinement",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_macrocycle_pipeline(
        seq=args.seq,
        target_pdb=args.target,
        work_dir=args.work_dir,
        prefix="5mer_macrocycle",
        monomer_step_deg=None,  # 30 deg for <=2 DOFs, 45 deg for >=3 DOFs
        closure_max_gap=1.2,
        docking_engine=args.engine,
        vina_exhaustiveness=args.exhaustiveness,
        run_openmm_refinement=not args.no_openmm,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
