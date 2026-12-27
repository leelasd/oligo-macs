"""Modernized 3-mer macrocycle end-to-end demo: cyclo[BEN2 - BGLY - AGLY] -> SARS-CoV-2 Mpro.

Fixes all legacy bugs (hardcoded paths, wrong GGLY/imide SMILES, unused 6D hashes,
discarded Phase 3 coordinates, [:4] 2D grid collapse bug, and unprotonated receptor)
and upgrades docking + physics to AutoDock Vina 1.2 + Numba factorized 3D grids +
OpenMM (AMBER ff14SB + OpenFF Sage 2.2) refinement.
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
        description="Oligo-Macs v2.0: 3-mer macrocycle (BEN2-BGLY-AGLY) end-to-end pipeline"
    )
    parser.add_argument(
        "--seq",
        nargs="+",
        default=["BEN2", "BGLY", "AGLY"],
        help="Monomer sequence (default: BEN2 BGLY AGLY)",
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
        default=REPO_ROOT / "demo_pipeline",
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
        prefix="macrocycle",
        monomer_step_deg=30.0,
        closure_max_gap=2.0,
        docking_engine=args.engine,
        vina_exhaustiveness=args.exhaustiveness,
        run_openmm_refinement=not args.no_openmm,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
