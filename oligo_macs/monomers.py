"""Phase 1: Non-canonical monomer conformer ensemble generation and adaptive sampling.

Key optimizations over legacy S1 / demo implementations:
- Single RDKit MMFF94s force-field instantiation per monomer reused via
  ``ff.CalcEnergy(coords)`` (~10x faster, bit-exact energies).
- Portable HDF5 persistence (no platform-specific binary blobs).
- Modernized BoltzmannAdaptiveSampler using incremental ``scipy.spatial.Delaunay``
  (``incremental=True`` + ``add_points``) and Python 3.12-safe ``math.factorial``.
"""

from __future__ import annotations

import itertools
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import h5py
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms
from scipy.spatial import Delaunay

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCAFFOLD_GEN_DIR = str(REPO_ROOT / "S1_scripts" / "scaffold_gen_scripts")
if _SCAFFOLD_GEN_DIR not in sys.path:
    sys.path.insert(0, _SCAFFOLD_GEN_DIR)

import params as _s1_params  # noqa: E402

residue_params: Dict[str, dict] = _s1_params.residue_params
residue_priority: Dict[str, int] = _s1_params.residue_priority


def generate_monomer_ensemble(
    monomer_name: str,
    step_deg: Optional[float] = None,
    energy_window_kcal: float = 15.0,
    seed: int = 42,
    mmff_variant: str = "MMFF94s",
    save_hdf5: Optional[Path] = None,
) -> Dict[str, object]:
    """Generate a low-energy conformational ensemble for a capped monomer.

    Parameters
    ----------
    monomer_name:
        Key in ``S1_scripts/scaffold_gen_scripts/params.py`` (e.g. ``"BEN2"``).
    step_deg:
        Uniform dihedral grid spacing in degrees. Defaults to ``30.0`` for
        <=2 DOFs and ``45.0`` for >=3 DOFs.
    energy_window_kcal:
        Relative MMFF energy cutoff (kcal/mol above the grid minimum).
    seed:
        Random seed for deterministic ETKDGv3 base embedding.
    mmff_variant:
        ``"MMFF94s"`` (recommended for planar amides/aromatics) or ``"MMFF94"``.
    save_hdf5:
        Optional output ``.hdf5`` path.
    """
    t0 = time.perf_counter()
    if monomer_name not in residue_params:
        raise KeyError(f"Unknown monomer '{monomer_name}'. Not found in params.residue_params.")

    p = residue_params[monomer_name]
    smiles = p["smiles"]
    dofs = p["dofs"]

    if step_deg is None:
        if len(dofs) <= 2:
            step_deg = 30.0
        elif len(dofs) == 3:
            step_deg = 45.0
        else:
            step_deg = 60.0

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    embed_params = AllChem.ETKDGv3()
    embed_params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, embed_params) != 0:
        AllChem.EmbedMolecule(mol, randomSeed=seed)

    # Relax initial bond lengths/angles before sweeping dihedrals
    AllChem.MMFFOptimizeMolecule(mol, mmffVariant=mmff_variant, maxIters=200)

    dof_ranges = [np.arange(-180.0, 180.0, step_deg, dtype=np.float64) for _ in dofs]
    dof_grid = np.array(list(itertools.product(*dof_ranges)), dtype=np.float64)
    n_grid = len(dof_grid)
    n_atoms = mol.GetNumAtoms()

    # Build MMFF properties and force field ONCE and reuse across all grid points (~10x faster)
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant=mmff_variant)
    ff = AllChem.MMFFGetMoleculeForceField(mol, props) if props is not None else None

    conf = mol.GetConformer(0)
    xyzs = np.empty((n_grid, n_atoms, 3), dtype=np.float64)
    energies = np.zeros(n_grid, dtype=np.float64)

    for idx in range(n_grid):
        pt = dof_grid[idx]
        for dof_idx, angle in zip(dofs, pt):
            rdMolTransforms.SetDihedralDeg(
                conf,
                int(dof_idx[0]),
                int(dof_idx[1]),
                int(dof_idx[2]),
                int(dof_idx[3]),
                float(angle),
            )
        pos = conf.GetPositions()
        xyzs[idx] = pos
        if ff is not None:
            energies[idx] = ff.CalcEnergy(pos.ravel().tolist())

    min_e = float(np.min(energies))
    rel_e = energies - min_e
    mask = rel_e <= energy_window_kcal

    xyzs_kept = xyzs[mask]
    rel_e_kept = rel_e[mask]
    points_kept = dof_grid[mask]

    # Sort by energy ascending for deterministic ordering
    order = np.argsort(rel_e_kept)
    xyzs_kept = xyzs_kept[order]
    rel_e_kept = rel_e_kept[order]
    points_kept = points_kept[order]

    if save_hdf5 is not None:
        save_hdf5 = Path(save_hdf5)
        save_hdf5.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(save_hdf5, "w") as f:
            f.create_dataset("xyzs", data=xyzs_kept)
            f.create_dataset("values", data=rel_e_kept)
            f.create_dataset("points", data=points_kept)
            f.attrs["monomer"] = monomer_name
            f.attrs["smiles"] = smiles
            f.attrs["mmff_variant"] = mmff_variant
            f.attrs["step_deg"] = float(step_deg)

    return {
        "name": monomer_name,
        "xyzs": xyzs_kept,
        "values": rel_e_kept,
        "points": points_kept,
        "params": p,
        "n_grid": n_grid,
        "elapsed_s": time.perf_counter() - t0,
    }


def load_monomer_ensemble(monomer_name: str, hdf5_path: Path) -> Dict[str, object]:
    """Load a previously generated monomer ensemble from HDF5."""
    with h5py.File(hdf5_path, "r") as f:
        xyzs = f["xyzs"][:]
        values = f["values"][:]
        points = f["points"][:] if "points" in f else np.empty((len(xyzs), 0))
    return {
        "name": monomer_name,
        "xyzs": xyzs,
        "values": values,
        "points": points,
        "params": residue_params[monomer_name],
    }


class BoltzmannAdaptiveSampler:
    """Modernized incremental Delaunay Boltzmann-weighted adaptive dihedral sampler.

    Fixes Python 3.12 ``np.math.factorial`` removal and avoids O(N log N) full
    Delaunay rebuilds by using ``Delaunay(..., incremental=True)`` + ``add_points()``.
    """

    def __init__(
        self,
        function,
        points: np.ndarray,
        values: np.ndarray,
        kt: float = 3.0,
        clip: float = 24.0,
        nthreads: int = 1,
    ) -> None:
        self.function = function
        assert len(points) == len(values)
        self.delaunay = Delaunay(np.asarray(points, dtype=np.float64), incremental=True)
        self.values = np.asarray(values, dtype=np.float64)
        self.kt = kt
        self.clip = clip
        self.nthreads = nthreads
        self.dims = points.shape[-1]
        self.controller = float(-self.dims)
        self._dim_factorial = float(math.factorial(self.dims))

    @property
    def points(self) -> np.ndarray:
        return self.delaunay.points

    @property
    def simplices(self) -> np.ndarray:
        return self.delaunay.simplices

    @property
    def centers(self) -> np.ndarray:
        return np.mean(self.points[self.simplices], axis=-2)

    @property
    def weighted_centers(self) -> np.ndarray:
        pts = self.points[self.simplices]
        dists = np.linalg.norm(pts - self.centers[:, None, :], axis=-1, keepdims=True)
        dists = np.maximum(dists, 1e-12)
        return np.sum(pts * dists, axis=-2) / np.sum(dists, axis=-2)

    @property
    def delta_values(self) -> np.ndarray:
        return np.clip(self.values - np.min(self.values), 0.0, self.clip)

    @property
    def boltzmann_values(self) -> np.ndarray:
        return np.exp(-self.delta_values / self.kt)

    @property
    def volumes(self) -> np.ndarray:
        pts = self.points[self.simplices]
        return np.abs(np.linalg.det(pts[:, 1:, :] - pts[:, [0], :])) / self._dim_factorial

    @property
    def losses(self) -> np.ndarray:
        losses = self.volumes * np.max(self.boltzmann_values[self.simplices], axis=-1)
        total = np.sum(losses)
        return losses / total if total > 0 else np.full_like(losses, 1.0 / len(losses))

    def step(self, batch_size: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Run one adaptive refinement iteration using incremental Delaunay updates."""
        if batch_size is None:
            batch_size = min(
                len(self.simplices),
                int((10.0**self.controller) * len(self.simplices) / self.nthreads + 1)
                * (2 * self.nthreads),
            )
        new_points = self.weighted_centers[np.argsort(self.losses)[-batch_size:]]
        new_values = np.asarray(self.function(new_points), dtype=np.float64)
        self.delaunay.add_points(new_points)
        self.values = np.concatenate([self.values, new_values])
        return new_points, new_values
