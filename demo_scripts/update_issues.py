import subprocess

issue_updates = [
    {
        "number": 1,
        "body": """## 📌 Overview & Problem Statement in `openmm-dock`
Currently in `openmm_dock/scoring.py` (lines 90–125), intermolecular polar interactions are computed using distance-dependent dielectric electrostatics or simplified scalar contact cutoffs:

```python
# Current openmm_dock/scoring.py approach (scalar nonbonded)
def create_rdock_nonbonded_forces(weights, dielectric_slope=2.0, ...):
    # E_polar = q1 * q2 / (dielectric_slope * r^2)
    polar_expr = "weights_polar * (q1 * q2) / (dielectric_slope * r * r)"
    ...
```

### Limitations:
- **Angle Blindness**: The current scoring term only penalizes distance $r$, ignoring the angle of approach. A donor-hydrogen pointing $90^\\circ$ away from a carbonyl oxygen receives the exact same score as a collinear, ideal hydrogen bond ($180^\\circ$).
- **False Positives**: Poses with buried polar groups in severely distorted, unphysical geometries are ranked as favorable minima, confounding PSO and GA search.

---

## 🔬 Reference Implementation from `oligo-macs`
In **Salveson et al., *Science* 2024** (`virtual_screening_scripts/vector_dock_align.py`, lines 122–152), the authors implemented a fully vectorized directional hydrogen bonding score based on unit vector dot products:

```python
# From oligo-macs: S1_scripts/virtual_screening_scripts/vector_dock_align.py
def normalize(a):
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    a /= n
    return n

def dot(a, b):
    return np.einsum('...ij,...ij->...i', a, b)

def hbond_inter(donor_xyzs, acceptor_xyzs):
    # ray_HO: Vector from donor hydrogen to acceptor oxygen
    ray_HO = acceptor_xyzs[..., None, :, 1, :] - donor_xyzs[..., :, None, 1, :]

    dist = normalize(ray_HO) - 2.00  # Target ideal distance = 2.0 Å
    dist[np.where(dist < 0)] *= 1.5   # Steric clash penalty for d < 2.0 Å
    dist_score = np.squeeze(np.clip(1 - (dist / 0.8)**2, 0.0, None), axis=-1)

    # Ray C=O acceptor vector alignment
    ray_CO = acceptor_xyzs[..., None, :, 1, :] - acceptor_xyzs[..., None, :, 0, :]
    normalize(ray_CO)

    # Ray N-H donor vector alignment
    ray_NH = donor_xyzs[..., None, :, 1, :] - donor_xyzs[..., None, :, 0, :]
    normalize(ray_NH)

    a_dirscore = np.clip(dot(ray_CO, ray_HO) * -1, 0.0, None)
    h_dirscore = np.clip(dot(np.swapaxes(ray_NH, -2, -3), ray_HO), 0.0, None)

    return -1 * dist_score * dist_score * a_dirscore * h_dirscore * h_dirscore
```

---

## 📐 Mathematical Formulation
For each donor ($D-H$) and acceptor ($A=C$) pair:
1. **Distance Factor**:
   $$S_{\\text{dist}} = \\text{clip}\\left(1 - \\left(\\frac{r_{HO} - 2.00\\,\\text{\\AA}}{0.80\\,\\text{\\AA}}\\right)^2, 0.0, 1.0\\right)$$
   *(If $r_{HO} < 2.00\\,\\text{\\AA}$, scale penalty by $1.5\\times$)*
2. **Acceptor Alignment**:
   $$S_{\\text{acc}} = \\text{clip}\\left(-\\vec{u}_{CO} \\cdot \\vec{u}_{HO}, 0.0, 1.0\\right)$$
3. **Donor Alignment**:
   $$S_{\\text{don}} = \\text{clip}\\left(\\vec{u}_{NH} \\cdot \\vec{u}_{HO}, 0.0, 1.0\\right)$$
4. **Total Directional Potential**:
   $$E_{\\text{hbond}} = -1.0 \\times S_{\\text{dist}}^2 \\times S_{\\text{acc}} \\times S_{\\text{don}}^2$$

---

## 🛠️ Proposed Implementation for `openmm-dock`
Add `VectorizedDirectionalHBondScorer` into `openmm_dock/scoring.py`:

```python
# Target implementation in openmm_dock/scoring.py
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple
from rdkit import Chem

@dataclass
class HBondFeatureIndices:
    donors: List[Tuple[int, int]]       # (Heavy_Atom_Idx, Hydrogen_Idx)
    acceptors: List[Tuple[int, int]]    # (Antecedent_Atom_Idx, Acceptor_Idx)

class VectorizedDirectionalHBondScorer:
    \"\"\"
    Evaluates directional H-bonding across batches of ligand poses (B, N, 3) in parallel.
    \"\"\"
    def __init__(self, receptor_mol: Chem.Mol, ligand_mol: Chem.Mol):
        self.rec_features = self._extract_features(receptor_mol)
        self.lig_features = self._extract_features(ligand_mol)
        
        conf = receptor_mol.GetConformer()
        self.rec_coords = np.array([conf.GetAtomPosition(i) for i in range(receptor_mol.GetNumAtoms())])
        
        self.rec_donors_xyz = np.array([[self.rec_coords[n], self.rec_coords[h]] 
                                        for n, h in self.rec_features.donors]) if self.rec_features.donors else np.empty((0, 2, 3))
        self.rec_acceptors_xyz = np.array([[self.rec_coords[c], self.rec_coords[o]] 
                                           for c, o in self.rec_features.acceptors]) if self.rec_features.acceptors else np.empty((0, 2, 3))

    def _extract_features(self, mol: Chem.Mol) -> HBondFeatureIndices:
        donors, acceptors = [], []
        for atom in mol.GetAtoms():
            if atom.GetSymbol() in ['N', 'O'] and atom.GetTotalNumHs() > 0:
                for neighbor in atom.GetNeighbors():
                    if neighbor.GetSymbol() == 'H':
                        donors.append((atom.GetIdx(), neighbor.GetIdx()))
            if atom.GetSymbol() in ['O', 'N'] and atom.GetFormalCharge() <= 0:
                for neighbor in atom.GetNeighbors():
                    if neighbor.GetSymbol() in ['C', 'P', 'S']:
                        acceptors.append((neighbor.GetIdx(), atom.GetIdx()))
                        break
        return HBondFeatureIndices(donors=donors, acceptors=acceptors)

    def score_pose_batch(self, lig_coords_batch: np.ndarray) -> np.ndarray:
        \"\"\"
        lig_coords_batch: (B, N_atoms, 3)
        Returns: (B,) array of H-bond energies in kcal/mol
        \"\"\"
        B = lig_coords_batch.shape[0]
        total_scores = np.zeros(B)
        
        # Ligand Donors -> Receptor Acceptors
        if len(self.lig_features.donors) > 0 and len(self.rec_features.acceptors) > 0:
            lig_donors = np.stack([lig_coords_batch[:, [d[0], d[1]], :] for d in self.lig_features.donors], axis=1)
            rec_acc = np.repeat(self.rec_acceptors_xyz[np.newaxis, ...], B, axis=0)
            total_scores += self._calculate_hbond(lig_donors, rec_acc).sum(axis=(1, 2))

        # Receptor Donors -> Ligand Acceptors
        if len(self.rec_features.donors) > 0 and len(self.lig_features.acceptors) > 0:
            lig_acc = np.stack([lig_coords_batch[:, [a[0], a[1]], :] for a in self.lig_features.acceptors], axis=1)
            rec_don = np.repeat(self.rec_donors_xyz[np.newaxis, ...], B, axis=0)
            total_scores += self._calculate_hbond(rec_don, lig_acc).sum(axis=(1, 2))

        return total_scores

    @staticmethod
    def _calculate_hbond(donors, acceptors):
        ray_HO = acceptors[:, None, :, 1, :] - donors[:, :, None, 1, :]
        dist = np.linalg.norm(ray_HO, axis=-1, keepdims=True)
        ray_HO_norm = ray_HO / np.maximum(dist, 1e-6)
        
        dist_err = np.squeeze(dist - 2.00, axis=-1)
        dist_err[dist_err < 0] *= 1.5
        dist_score = np.clip(1.0 - (dist_err / 0.8)**2, 0.0, 1.0)

        ray_CO = acceptors[:, None, :, 1, :] - acceptors[:, None, :, 0, :]
        ray_CO_norm = ray_CO / np.maximum(np.linalg.norm(ray_CO, axis=-1, keepdims=True), 1e-6)

        ray_NH = donors[:, :, None, 1, :] - donors[:, :, None, 0, :]
        ray_NH_norm = ray_NH / np.maximum(np.linalg.norm(ray_NH, axis=-1, keepdims=True), 1e-6)

        a_dir = np.clip(-np.sum(ray_CO_norm * ray_HO_norm, axis=-1), 0.0, 1.0)
        h_dir = np.clip(np.sum(ray_NH_norm * ray_HO_norm, axis=-1), 0.0, 1.0)

        return -1.0 * (dist_score**2) * a_dir * (h_dir**2)
```

---

## 🎯 Integration Points in `openmm-dock`
1. **`openmm_dock/scoring.py`**: Add `VectorizedDirectionalHBondScorer`.
2. **`openmm_dock/unified_kinematic_pso.py`**: Call `score_pose_batch()` to bias particle personal bests ($p_{\\text{best}}$).
3. **`openmm_dock/scoring_function.py`**: Expose directional H-bond term in final SDF output properties (`SCORE.INTER.HBOND_DIR`).

---

## ✅ Acceptance Criteria
- [ ] Unit tests checking linear ($180^\\circ$) vs perpendicular ($90^\\circ$) hydrogen bond scores (perpendicular must score 0.0).
- [ ] Benchmark: $< 1.5\\,\\text{ms}$ execution time for batch size $B = 1000$ poses.
- [ ] Test on `test_examples/score/` verifying improved rank correlation on crystal poses."""
    },
    {
        "number": 2,
        "body": """## 📌 Overview & Problem Statement in `openmm-dock`
In `openmm_dock/kinematics.py` (lines 48–75) and `openmm_dock/unified_kinematic_pso.py`, the kinematic optimizer explores all $k$ rotatable bonds simultaneously across $[-\\pi, \\pi]^k$:

```python
# Current openmm_dock/kinematics.py approach
def forward_kinematics(self, translation, quaternion, dihedrals):
    # All k dihedrals are applied without checking branch independence
    for j_idx, joint in enumerate(self.joints):
        angle_rad = float(dihedrals[j_idx])
        ...
```

### Limitations:
- **Combinatorial Explosion**: For a flexible molecule with $k = 15$ rotatable bonds, uniform sampling across $[-\\pi, \\pi]^{15}$ wastes $> 95\\%$ of evaluations on severely self-clashing conformations.
- **Unphysical Dihedrals**: $sp^3-sp^3$ bonds are rotated to eclipsed high-energy angles ($0^\\circ, 120^\\circ, 240^\\circ$) instead of staggered minima ($60^\\circ, 180^\\circ, 300^\\circ$).

---

## 🔬 Reference Implementation from `oligo-macs`
In **Salveson et al., *Science* 2024** (`virtual_screening_scripts/vector_dock_align.py`, lines 56–70 & 501–536), the authors:
1. Defined discrete chemical rotamer libraries mapped to atom hybridization pairs.
2. Grouped rotatable bonds into independent subtrees (**"islands"**).
3. Evaluated and filtered intra-molecular Lennard-Jones clashes on each island *independently*:

```python
# From oligo-macs: S1_scripts/virtual_screening_scripts/vector_dock_align.py
rotamer_dict = {
    (rdkit.Chem.rdchem.HybridizationType.SP3, rdkit.Chem.rdchem.HybridizationType.SP3): 
        [40.0, 50.0, 60.0, 70.0, 80.0, 160.0, 170.0, 180.0, 190.0, 200.0, 280.0, 290.0, 300.0, 310.0, 320.0],
    (rdkit.Chem.rdchem.HybridizationType.SP3, rdkit.Chem.rdchem.HybridizationType.SP2): 
        [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0, 330.0],
    (rdkit.Chem.rdchem.HybridizationType.SP2, rdkit.Chem.rdchem.HybridizationType.SP2): 
        [0.0, 180.0],
}

# Combinatorial search on independent islands
for island_r_deps in islands_r_deps:
    island_chis = np.array(list(itertools.product(*[rotamer_dict[...] for island_r_dep in deps[island_r_deps]])))
    dofs = np.repeat(dof[np.newaxis], len(island_chis), axis=0)
    dofs[:, island_r_deps, 2] = island_chis
    xyzs = NeRF(dofs, abcs=abcs, deps=deps)
    lj_energies = lennard_jones_intra(xyzs, mol_r0, mol_mask)
    island_chis = island_chis[lj_energies <= 10.0]  # Filter out clashing island rotamers
```

---

## 🛠️ Proposed Implementation for `openmm-dock`
Add `TorsionIslandDecomposer` into `openmm_dock/kinematics.py`:

```python
# Target implementation in openmm_dock/kinematics.py
import itertools
from typing import List, Dict
import numpy as np
from rdkit import Chem

DISCRETE_ROTAMER_LIBRARY = {
    (Chem.HybridizationType.SP3, Chem.HybridizationType.SP3): np.radians([60.0, 180.0, 300.0]),
    (Chem.HybridizationType.SP3, Chem.HybridizationType.SP2): np.radians(np.arange(0.0, 360.0, 30.0)),
    (Chem.HybridizationType.SP2, Chem.HybridizationType.SP3): np.radians(np.arange(0.0, 360.0, 30.0)),
    (Chem.HybridizationType.SP2, Chem.HybridizationType.SP2): np.radians([0.0, 180.0]),
}

class TorsionIslandDecomposer:
    \"\"\"
    Partitions rotatable joints into independent branches, filters out self-clashing branch states,
    and constructs clash-free initial swarm particles for PSO and GA search.
    \"\"\"
    def __init__(self, kinematic_tree: LigandKinematicTree):
        self.tree = kinematic_tree
        self.islands: List[List[int]] = self._partition_islands()

    def _partition_islands(self) -> List[List[int]]:
        islands = []
        visited = set()
        for j_idx, joint in enumerate(self.tree.joints):
            if j_idx in visited:
                continue
            island = [j_idx]
            visited.add(j_idx)
            for other_idx, other_joint in enumerate(self.tree.joints):
                if other_idx not in visited:
                    if set(joint.moving_atom_indices).intersection(set(other_joint.moving_atom_indices)):
                        island.append(other_idx)
                        visited.add(other_idx)
            islands.append(island)
        return islands

    def sample_clash_free_dihedrals(self, num_samples: int = 100) -> np.ndarray:
        valid_island_rotamers = []
        for island in self.islands:
            joint_rotamer_sets = []
            for j_idx in island:
                j = self.tree.joints[j_idx]
                h1 = self.tree.mol.GetAtomWithIdx(j.begin_atom_idx).GetHybridization()
                h2 = self.tree.mol.GetAtomWithIdx(j.end_atom_idx).GetHybridization()
                joint_rotamer_sets.append(
                    DISCRETE_ROTAMER_LIBRARY.get((h1, h2), np.radians([0, 60, 120, 180, 240, 300]))
                )
            
            combos = np.array(list(itertools.product(*joint_rotamer_sets)))
            if len(combos) > 2000:
                combos = combos[np.random.choice(len(combos), 2000, replace=False)]

            # Vectorized steric check on moving atoms
            valid_combos = []
            for combo in combos:
                test_dofs = np.zeros(self.tree.num_torsions)
                for idx_in_island, joint_idx in enumerate(island):
                    test_dofs[joint_idx] = combo[idx_in_island]
                
                xyz = self.tree.forward_kinematics(np.zeros(3), np.array([0, 0, 0, 1]), test_dofs)
                moving = self.tree.joints[island[0]].moving_atom_indices
                if len(moving) > 1:
                    sub_xyz = xyz[moving]
                    dists = np.linalg.norm(sub_xyz[:, None, :] - sub_xyz[None, :, :], axis=-1)
                    np.fill_diagonal(dists, 999.0)
                    if np.min(dists) > 1.2:
                        valid_combos.append(combo)
                else:
                    valid_combos.append(combo)

            valid_island_rotamers.append(np.array(valid_combos) if valid_combos else combos[:10])

        full_dofs = np.zeros((num_samples, self.tree.num_torsions))
        for s in range(num_samples):
            for island_idx, island in enumerate(self.islands):
                chosen_combo = valid_island_rotamers[island_idx][
                    np.random.randint(len(valid_island_rotamers[island_idx]))
                ]
                jitter = np.radians(np.random.uniform(-5.0, 5.0, size=len(island)))
                for idx_in_island, joint_idx in enumerate(island):
                    full_dofs[s, joint_idx] = chosen_combo[idx_in_island] + jitter[idx_in_island]

        return full_dofs
```

---

## 🎯 Integration Points in `openmm-dock`
1. **`openmm_dock/kinematics.py`**: Attach `TorsionIslandDecomposer` to `LigandKinematicTree`.
2. **`openmm_dock/unified_kinematic_pso.py`**: Use `sample_clash_free_dihedrals()` to initialize particle positions ($X_0$) and guide stochastic perturbations.

---

## ✅ Acceptance Criteria
- [ ] Partitions multi-branch ligands (e.g. Ritonavir, 18 rotatable bonds) into independent sub-trees correctly.
- [ ] $> 90\\%$ reduction in intra-molecular steric clash energy during PSO swarm initialization.
- [ ] Converges in $50\\%$ fewer PSO iterations on high-flexibility test cases."""
    },
    {
        "number": 3,
        "body": """## 📌 Overview & Problem Statement in `openmm-dock`
In `openmm_dock/gridding.py` (lines 50–90), grids are defined for OpenMM GPU evaluation using `Continuous3DFunction`. While fast on GPU for MD and L-BFGS, evaluating candidate poses during stochastic Python loops (GA generations, PSO velocity steps, Monte Carlo moves) incurs OpenMM Context overhead:

```python
# Current openmm_dock/gridding.py approach
class GridBox:
    def create_grid_force(self, ...):
        # OpenMM Continuous3DFunction evaluated on device
        f = mm.CustomCompoundBondForce(1, "grid_val(x1, y1, z1)")
        ...
```

### Bottleneck:
- Passing candidate coordinate arrays back and forth between Python and OpenMM Context limits Python search budgets to small population sizes ($N \\le 40$, iterations $\\le 30$).

---

## 🔬 Reference Implementation from `oligo-macs`
In **Salveson et al., *Science* 2024** (`virtual_screening_scripts/make_grid.py`, lines 70–78 and `vector_dock_align.py`, lines 635–641):
1. Features $(Z_{\\text{atom}}, q_{\\text{bin}}, x, y, z)$ are bit-packed into a single 64-bit integer (`int64`).
2. Values are stored in a sparse C++ hash table (`getpy.Dict`).
3. Entire candidate poses are scored using integer array slicing in host memory at $> 100{,}000\\,\\text{poses/sec}$:

```python
# From oligo-macs: S1_scripts/virtual_screening_scripts/make_grid.py
for q in np.linspace(-1.0, 1.0, num=21):
    # Bit pack 4x 16-bit integers into 1x 64-bit integer
    key = np.array([
        *np.array([an, np.around(q * 10)], dtype=np.int8).view(np.int16),
        *np.around(xyz * inv_grid_resolution)
    ], dtype=np.int16).view(np.int64)

    grid[key] = lj_value + es_value + sol_value

# Pose scoring in vector_dock_align.py
an_q = np.concatenate([
    np.repeat(mol_an[np.newaxis, :, np.newaxis], len(xyzs), axis=0),
    np.repeat(np.around(10.0 * mol_q[np.newaxis, :, np.newaxis]), len(xyzs), axis=0),
], axis=-1).astype(np.int8).view(np.int16)
grid_xyzs = np.squeeze(np.concatenate([an_q, np.around(xyzs * (1/GRID_RESOLUTION))], axis=-1).astype(np.int16).view(np.int64))
grid_scores = np.sum(grid[grid_xyzs], axis=-1)
```

---

## 🛠️ Proposed Implementation for `openmm-dock`
Add `HostSparseGrid` into `openmm_dock/gridding.py`:

```python
# Target implementation in openmm_dock/gridding.py
import numpy as np
from typing import Dict
from rdkit import Chem
from rdkit.Chem import rdPartialCharges

class HostSparseGrid:
    \"\"\"
    Ultra-fast host-side sparse potential grid using bit-packed 64-bit integer keys.
    \"\"\"
    def __init__(self, resolution_ang: float = 0.375):
        self.res = resolution_ang
        self.inv_res = 1.0 / resolution_ang
        self.grid_map: Dict[int, float] = {}
        self.r0_dict = {1: 1.00, 6: 1.85, 7: 1.75, 8: 1.60, 9: 1.40, 15: 1.90, 16: 2.00, 17: 1.70, 35: 1.85, 53: 1.98}

    def build_from_receptor(self, receptor_mol: Chem.Mol, center: np.ndarray, radius: float = 15.0):
        conf = receptor_mol.GetConformer()
        rec_xyz = np.array([conf.GetAtomPosition(i) for i in range(receptor_mol.GetNumAtoms())])
        
        rdPartialCharges.ComputeGasteigerCharges(receptor_mol)
        rec_q = np.array([float(a.GetProp('_GasteigerCharge')) if a.HasProp('_GasteigerCharge') else 0.0 
                          for a in receptor_mol.GetAtoms()])
        rec_r0 = np.array([self.r0_dict.get(a.GetAtomicNum(), 1.80) for a in receptor_mol.GetAtoms()])

        mask = np.linalg.norm(rec_xyz - center, axis=-1) <= (radius + 4.0)
        rec_xyz, rec_q, rec_r0 = rec_xyz[mask], rec_q[mask], rec_r0[mask]

        x = np.arange(center[0] - radius, center[0] + radius, self.res)
        y = np.arange(center[1] - radius, center[1] + radius, self.res)
        z = np.arange(center[2] - radius, center[2] + radius, self.res)
        grid_points = np.array(np.meshgrid(x, y, z)).T.reshape(-1, 3)
        grid_points = grid_points[np.linalg.norm(grid_points - center, axis=-1) <= radius]

        for pt in grid_points:
            r = np.linalg.norm(rec_xyz - pt, axis=-1)
            r = np.maximum(r, 0.5)
            
            for an, r0 in self.r0_dict.items():
                vdw = np.clip(np.sum(4.0 * (((r0 + rec_r0) / r)**12 - ((r0 + rec_r0) / r)**6)), -100.0, 100.0)
                for q_val in np.linspace(-1.0, 1.0, num=21):
                    es = np.clip(np.sum(10.0 * q_val * rec_q / r), -100.0, 100.0)
                    sol = np.clip(-2.5 + 5.0 * np.exp(-(2*q_val)**2) + 
                                  2.5 * np.sum((np.abs(q_val) + np.abs(rec_q) - 0.6) * np.exp(-(r - (r0 + rec_r0))**2)), -100.0, 100.0)
                    
                    key = self._encode_key(an, q_val, pt)
                    self.grid_map[key] = float(vdw + es + sol)

    def _encode_key(self, an: int, q: float, xyz: np.ndarray) -> int:
        q_bin = int(np.clip(np.around(q * 10), -10, 10))
        gx = int(np.around(xyz[0] * self.inv_res))
        gy = int(np.around(xyz[1] * self.inv_res))
        gz = int(np.around(xyz[2] * self.inv_res))
        packed = np.array([an & 0xFF | (q_bin & 0xFF) << 8, gx & 0xFFFF, gy & 0xFFFF, gz & 0xFFFF], dtype=np.uint16)
        return int(packed.view(np.int64)[0])

    def score_poses(self, batch_xyz: np.ndarray, atomic_numbers: np.ndarray, charges: np.ndarray) -> np.ndarray:
        B, N, _ = batch_xyz.shape
        scores = np.zeros(B)
        for b in range(B):
            total_e = 0.0
            for i in range(N):
                key = self._encode_key(int(atomic_numbers[i]), float(charges[i]), batch_xyz[b, i])
                total_e += self.grid_map.get(key, 50.0)
            scores[b] = total_e
        return scores
```

---

## 🎯 Integration Points in `openmm-dock`
1. **`openmm_dock/gridding.py`**: Export `HostSparseGrid`.
2. **`openmm_dock/global_blind_docking.py`**: Screen $100{,}000$ particles per step on host CPU before sending top 100 poses to OpenMM GPU context.

---

## ✅ Acceptance Criteria
- [ ] Throughput $> 50{,}000\\,\\text{pose evaluations/sec}$ on standard CPU.
- [ ] Correlation $r^2 > 0.90$ with full OpenMM `CustomNonbondedForce` interaction energy."""
    },
    {
        "number": 4,
        "body": """## 📌 Overview & Problem Statement in `openmm-dock`
In `openmm_dock/scoring.py` (lines 98–130), hydrophobic interactions rely on simplified contact terms (`GROUP_HYD`), while solvent effects require explicit waters (`solvent.py`). 

### Limitations:
- Explicit water sampling in docking is computationally heavy.
- Without a continuous implicit desolvation potential, docking places charged and polar functional groups in deep nonpolar pockets without incurring appropriate desolvation penalties.

---

## 🔬 Reference Implementation from `oligo-macs`
In **Salveson et al., *Science* 2024** (`virtual_screening_scripts/make_grid.py`, line 75), the authors formulate a continuous Gaussian desolvation energy:

```python
# From oligo-macs: S1_scripts/virtual_screening_scripts/make_grid.py
sol_value = np.clip(
    -2.5 + 5.0 * np.exp(-(2*q)**2) + 2.5 * np.sum((np.abs(q) + np.abs(pdb_q) - 0.6) * np.exp(-(r - (r0 + pdb_r0))**2)),
    -100.0, 100.0
)
```

---

## 📐 Mathematical Formulation
$$V_{\\text{sol}} = -2.5 + 5.0 e^{-(2q)^2} + 2.5 \\sum_{\\text{rec}} \\left( |q| + |q_{\\text{rec}}| - 0.6 \\right) e^{-\\left(r - (r_0 + r_{0,\\text{rec}})\\right)^2}$$

### Terms:
1. **$-2.5\\,\\text{kcal/mol}$**: Baseline free energy gain for burying nonpolar surface into a pocket.
2. **$+5.0 e^{-(2q)^2}$**: Desolvation penalty for removing a charged/polar atom from aqueous solvent.
3. **$2.5 (|q| + |q_{\\text{rec}}| - 0.6) e^{-(r - r_{\\text{vdw}})^2}$**: Rewards nonpolar-nonpolar contact ($|q| + |q_{\\text{rec}}| < 0.6$) and penalizes uncompensated polar burial.

---

## 🛠️ Proposed Implementation for `openmm-dock`
Add `create_gaussian_solvation_force()` in `openmm_dock/scoring.py`:

```python
# Target implementation in openmm_dock/scoring.py
import openmm as mm
from openmm import unit

def create_gaussian_solvation_force(
    cutoff_nm: float = 1.0,
    weight: float = 0.5
) -> mm.CustomNonbondedForce:
    \"\"\"
    Continuous Gaussian implicit solvation/desolvation potential for OpenMM.
    \"\"\"
    energy_expression = (
        f"{weight} * 2.5 * (abs(q1) + abs(q2) - 0.6) * exp(-100.0 * (r - (sig1 + sig2))^2)"
    )
    force = mm.CustomNonbondedForce(energy_expression)
    force.addPerParticleParameter("q")
    force.addPerParticleParameter("sig")
    force.setNonbondedMethod(mm.CustomNonbondedForce.CutoffNonPeriodic)
    force.setCutoffDistance(cutoff_nm * unit.nanometers)
    force.setForceGroup(GROUP_HYD)
    force.setName("GaussianSolvationForce")
    return force
```

---

## 🎯 Integration Points in `openmm-dock`
1. **`openmm_dock/scoring.py`**: Add `create_gaussian_solvation_force()`.
2. **`openmm_dock/gridding.py`**: Integrate the Gaussian term into `GridBox` and `HostSparseGrid`.

---

## ✅ Acceptance Criteria
- [ ] Verifies negative (favorable) energy for nonpolar contact (e.g. methane-methane) and positive penalty for burying polar groups without H-bond partners.
- [ ] Tested on `test_examples/solvent/` with improved pose separation between native binders and decoys."""
    },
    {
        "number": 5,
        "body": """## 📌 Overview & Problem Statement in `openmm-dock`
`openmm_dock/core.py` and `SDFParser` are designed for standard small molecules. When docking non-canonical peptides (cyclic peptides, macrocyclic oligoamides, peptoids, stapled peptides), the system lacks parameter definitions for non-standard amino acids, unnatural backbones, and circular permutations.

---

## 🔬 Reference Implementation from `oligo-macs`
In **Salveson et al., *Science* 2024** (`scaffold_gen_scripts/params.py` & `scaffolding_loops_scripts/NumPose.py`, lines 72–95):
- The authors curated an encyclopedia of hundreds of non-canonical monomers:
  - $\\alpha$-AAs, N-methylated AAs (`SAR`), D-enantiomers (`mALA`), AIB.
  - $\\beta$-AAs (`BGLY`, `B3ALA`), $\\beta$-prolines, cyclic $\\beta$-AAs (`ACPC`, `ACHC`).
  - $\\gamma$-, $\\delta$-, $\\varepsilon$-AAs (`GGLY`, `DGLY`, `EGLY`).
  - Aromatic linkers (ortho/meta/para aminobenzoic acids `BEN2`/`BEN3`/`BEN4`).
  - Heterocyclic connectors (oxazoles, thiazoles, click triazoles).

```python
# From oligo-macs: S1_scripts/scaffolding_loops_scripts/NumPose.py
residue_type_strides = {
    'G': 3,         # Alpha AA: N - CA - C
    'NMX': 3,       # Peptoid: N(R) - CA - C
    'B3G': 4,       # Beta AA: N - CA - CM - C
    'B3Z': 4,       # Beta peptoid
    'BEN2': 4,      # 2-aminobenzoic acid
    'BEN3': 5,      # 3-aminobenzoic acid
    'CLICK': 5,     # Triazole linker
}
```

---

## 🛠️ Proposed Implementation for `openmm-dock`
Create `openmm_dock/peptidomimetics.py`:

```python
# Target implementation in openmm_dock/peptidomimetics.py
from dataclasses import dataclass
from typing import List, Dict
from rdkit import Chem
from rdkit.Chem import AllChem

@dataclass
class NCAAMonomer:
    name: str
    smiles: str
    stride: int
    dofs: List[List[int]]
    lower_connect: List[int]
    upper_connect: List[int]

PEPTIDOMIMETIC_REGISTRY: Dict[str, NCAAMonomer] = {
    'ALA': NCAAMonomer('ALA', 'CC(=O)NC(C)C(=O)NC', stride=3, dofs=[[1,3,4,5], [3,4,5,7]], lower_connect=[1,2,3], upper_connect=[5,6,7]),
    'B3ALA': NCAAMonomer('B3ALA', 'CC(=O)NCCC(=O)NC', stride=4, dofs=[[1,3,4,5], [3,4,5,6], [4,5,6,8]], lower_connect=[1,2,3], upper_connect=[6,7,8]),
    'BEN2': NCAAMonomer('BEN2', 'CC(=O)Nc1ccccc1C(=O)NC', stride=4, dofs=[[1,3,4,5], [4,5,6,8]], lower_connect=[1,2,3], upper_connect=[6,7,8]),
    'SAR': NCAAMonomer('SAR', 'CC(=O)N(C)CC(=O)NC', stride=3, dofs=[[1,3,4,5], [3,4,5,7]], lower_connect=[1,2,3], upper_connect=[5,6,7]),
    'CLICK': NCAAMonomer('CLICK', 'CC(=O)NCc1cnnn1CC(=O)NC', stride=5, dofs=[[1,3,4,5], [3,4,5,6]], lower_connect=[1,2,3], upper_connect=[7,8,9]),
}

class PeptidomimeticMacrocycleBuilder:
    \"\"\"
    Builds cyclic oligoamides and stapled peptides from sequence strings with correct topologies.
    \"\"\"
    def __init__(self, sequence: List[str]):
        self.sequence = sequence
        self.monomers = [PEPTIDOMIMETIC_REGISTRY[s] for s in sequence]

    def build_cyclic_template(self) -> Chem.Mol:
        # Assembles monomers into closed macrocyclic 3D template with ETKDG
        full_smiles = \"\"
        # Connect upper to lower across sequence with cyclic head-to-tail closure
        ...
        mol = Chem.MolFromSmiles(full_smiles)
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
        return mol
```

---

## 🎯 Integration Points in `openmm-dock`
1. **`openmm_dock/core.py`**: Support non-canonical amino acid atom typing and connectivity.
2. **`openmm_dock/cli.py`**: Add command: `omm-dock macrocycle -seq "PRO-B3ALA-BEN2-SAR" -r target.pdb`.

---

## ✅ Acceptance Criteria
- [ ] Successfully parameterizes and embeds cyclic peptide scaffolds containing $\alpha/\beta/\text{aromatic}$ building blocks.
- [ ] Executes simulated annealing and kinematic docking on macrocyclic complexes without bond breaking."""
    },
    {
        "number": 6,
        "body": """## 📌 Overview & Problem Statement in `openmm-dock`
In `openmm_dock/bridged_docking.py`, guided ingress and fragment linking rely on continuous swarm-metadynamics. In fragment-based drug discovery (FBDD) or cyclic staple design, connecting two fragment hits across a binding pocket requires bridging a spatial gap. Continuous optimization often gets trapped in high-energy barriers.

---

## 🔬 Reference Implementation from `oligo-macs`
In **Salveson et al., *Science* 2024** (`scaffolding_loops_scripts/close_loops.py` lines 34–65 & `make_dimer_NC-CN_hash.py` lines 90–120):
1. Local orthonormal coordinate frames ($4 \\times 4$ homogeneous transformation matrices) are built at the two anchor attachment vectors using `homog.hstub`.
2. The relative 6D transformation $\\Delta T = T_1^{-1} T_2 \\in SE(3)$ is computed.
3. The transform is binned (Cartesian resolution $0.5\\,\\text{\\AA}$, angular resolution $10^\\circ$) into a 64-bit integer key.
4. Pre-equilibrated linker fragments that close the geometric gap are retrieved in $\\mathcal{O}(1)$ time.

```python
# From oligo-macs: S1_scripts/scaffolding_loops_scripts/close_loops.py
def close_loops(Ncoords, Ccoords, cart_resl=0.5, ori_resl=10.0, hash_location='./_hashtables/'):
    # 1. Compute relative 6D rigid-body transform
    N_stub = homog.hstub(Ncoords[:, 0], Ncoords[:, 1], Ncoords[:, 2])
    C_stub = homog.hstub(Ccoords[:, 0], Ccoords[:, 1], Ccoords[:, 2])
    rel_xform = np.matmul(homog.hinvert(N_stub), C_stub)

    # 2. Query precomputed SE(3) hash table
    hash_func = xbin.XformBinner(cart_resl=cart_resl, ori_resl=ori_resl)
    keys = hash_func.get_bin_index(rel_xform)

    # 3. Retrieve matching bridging fragment indices
    matching_loop_indices = NC_dict[keys]
    return matching_loop_indices
```

---

## 🛠️ Proposed Implementation for `openmm-dock`
Add `FragmentLinkerEngine` into `openmm_dock/bridged_docking.py`:

```python
# Target implementation in openmm_dock/bridged_docking.py
import numpy as np
from typing import List, Tuple
from rdkit import Chem
from scipy.spatial.transform import Rotation as R

class SE3TransformationHasher:
    \"\"\"
    Discretizes 6D SE(3) rigid-body transformations into 64-bit integer hash keys.
    \"\"\"
    def __init__(self, cart_resl_ang: float = 0.5, ori_resl_deg: float = 10.0):
        self.cart_resl = cart_resl_ang
        self.ori_resl_rad = np.radians(ori_resl_deg)

    def hash_transform(self, rotation_matrix: np.ndarray, translation_vector: np.ndarray) -> int:
        r = R.from_matrix(rotation_matrix)
        euler = r.as_euler('xyz')
        
        tx = int(np.around(translation_vector[0] / self.cart_resl))
        ty = int(np.around(translation_vector[1] / self.cart_resl))
        tz = int(np.around(translation_vector[2] / self.cart_resl))
        
        rx = int(np.around(euler[0] / self.ori_resl_rad))
        ry = int(np.around(euler[1] / self.ori_resl_rad))
        rz = int(np.around(euler[2] / self.ori_resl_rad))
        
        # Pack 6 discretized terms into 64-bit int
        return hash((tx, ty, tz, rx, ry, rz))

class FragmentLinkerEngine:
    \"\"\"
    Retrieves and splices bridging linkers between two docked fragment anchors in O(1) time.
    \"\"\"
    def __init__(self, linker_library_hash_path: str):
        self.hasher = SE3TransformationHasher()
        self.linker_db = {} # Pre-indexed {hash_key: [linker_conformers]}

    def find_bridging_linkers(
        self,
        anchor1_frame: np.ndarray, # 4x4 homogeneous matrix
        anchor2_frame: np.ndarray  # 4x4 homogeneous matrix
    ) -> List[np.ndarray]:
        # Compute relative SE(3) transform
        rel_transform = np.linalg.inv(anchor1_frame) @ anchor2_frame
        rot = rel_transform[:3, :3]
        trans = rel_transform[:3, 3]
        
        key = self.hasher.hash_transform(rot, trans)
        return self.linker_db.get(key, [])
```

---

## 🎯 Integration Points in `openmm-dock`
1. **`openmm_dock/bridged_docking.py`**: Add `FragmentLinkerEngine`.
2. **`openmm_dock/cli.py`**: Provide `omm-dock link -a1 frag1.sdf -a2 frag2.sdf -r pocket.pdb`.

---

## ✅ Acceptance Criteria
- [ ] Instantaneous $\\mathcal{O}(1)$ lookup ($< 5\\,\\text{ms}$) across a library of $50{,}000+$ linker conformers.
- [ ] Reconstructs bridged macrocyclic loops with $< 0.1\\,\\text{\\AA}$ RMSD closure error."""
    }
]

for item in issue_updates:
    num = item["number"]
    body = item["body"]
    print(f"Updating Issue #{num}...")
    res = subprocess.run(
        ["gh", "issue", "edit", str(num), "--repo", "leelasd/metadock", "--body", body],
        capture_output=True,
        text=True
    )
    if res.returncode == 0:
        print(f"  [SUCCESS] Updated Issue #{num}")
    else:
        print(f"  [ERROR] Issue #{num}: {res.stderr.strip()}")
