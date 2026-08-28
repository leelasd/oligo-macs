import subprocess

issues = [
    {
        "title": "Feat: Vectorized Directional Hydrogen-Bonding Scoring Function for Pose Filtering and Rescoring",
        "body": """## 📌 Overview & Motivation
Currently, `openmm_dock/scoring.py` evaluates intermolecular hydrogen bonding via scalar nonbonded distance/polar interactions and simple contact terms. This frequently leads to false-positive pose rankings where donor/acceptor atoms are close in distance but possess severely distorted, unphysical geometries (e.g. out-of-plane hydrogen bond angles).

## 🔬 Scientific Inspiration
Inspired by the vectorized scoring engine in **Salveson et al., *Science* 2024** (`vector_dock_align.py`, `hbond_inter`):
A directional vector dot-product scoring function that simultaneously penalizes distance deviations and angular misalignments across all ligand-receptor donor-acceptor pairs.

## 📐 Mathematical Formulation
For each donor ($D-H$) and acceptor ($A=C$) pair separated by distance $r_{HO} = \|\\vec{r}_A - \\vec{r}_H\|$:
1. **Distance Score**:
   $$S_{\\text{dist}} = \\text{clip}\\left(1 - \\left(\\frac{r_{HO} - 2.00\\,\\text{\\AA}}{0.80\\,\\text{\\AA}}\\right)^2, 0.0, 1.0\\right)$$
   *(Distance penalty scaled $1.5\\times$ for distances $< 2.0\\,\\text{\\AA}$ to model steric clash).*
2. **Acceptor Directional Angle**:
   $$S_{\\text{acc}} = \\text{clip}\\left(-\\vec{u}_{CO} \\cdot \\vec{u}_{HO}, 0.0, 1.0\\right)$$
3. **Donor Directional Angle**:
   $$S_{\\text{don}} = \\text{clip}\\left(\\vec{u}_{NH} \\cdot \\vec{u}_{HO}, 0.0, 1.0\\right)$$
4. **Composite H-Bond Potential**:
   $$E_{\\text{hbond}} = -1.0 \\times S_{\\text{dist}}^2 \\times S_{\\text{acc}} \\times S_{\\text{don}}^2$$

Vectorized using `np.einsum` across $(N_{\\text{poses}}, N_{\\text{donors}}, N_{\\text{acceptors}})$.

## 🎯 Proposed Implementation in `openmm-dock`
- **Target File**: `openmm_dock/scoring.py` & `openmm_dock/scoring_function.py`
- Add `VectorizedDirectionalHBondScorer` class.
- Provide fast `score_poses(poses_xyz: np.ndarray, receptor_xyz: np.ndarray)` method.
- Integrate as an active pose-filtering step in `UnifiedKinematicPSOEngine` and `GeneticAlgorithmOptimizer` to cull non-directional poses before expensive L-BFGS refinement.

## ✅ Acceptance Criteria
- Unit tests validating ideal vs distorted H-bond geometries ($180^\\circ$ vs $90^\\circ$ donor angles).
- Benchmark showing runtime $< 1\\,\\text{ms}$ for 1000 candidate poses.
- Integration test with `test_examples/` verifying crystal pose recovery on polar binding sites.
"""
    },
    {
        "title": "Feat: Torsion Island Decomposition & Hybridization-Aware Rotamer Libraries for Kinematic Search",
        "body": """## 📌 Overview & Motivation
In `openmm_dock/kinematics.py` and `openmm_dock/unified_kinematic_pso.py`, kinematic exploration operates across all $k$ rotatable bonds simultaneously in an unconstrained continuous search space $\\mathbb{R}^{6+k}$. For flexible ligands or macrocycles ($k > 10$), PSO and GA search suffer from combinatorial explosion and waste significant sampling budget exploring self-clashing internal conformers.

## 🔬 Scientific Inspiration
Inspired by **Salveson et al., *Science* 2024** (`vector_dock_align.py` lines 501–536):
1. Decomposing the ligand torsion tree into independent subgraphs (**"torsion islands"**).
2. Sampling discrete rotamers derived from chemical hybridization rules.
3. Pre-filtering intra-island Lennard-Jones clashes *before* full pose assembly.

## 📐 Algorithmic Design
1. **Hybridization-Aware Rotamer Prior**:
   - $sp^3-sp^3$: Staggered conformers $[60^\\circ, 180^\\circ, 300^\\circ]$ (with $\\pm 10^\\circ, 20^\\circ$ shake).
   - $sp^3-sp^2$: 12-fold $[0^\\circ, 30^\\circ, 60^\\circ, \\dots, 330^\\circ]$.
   - $sp^2-sp^2$: Planar $[0^\\circ, 180^\\circ]$.
2. **Torsion Island Partitioning**:
   - Split the kinematic joint tree into connected branches separated by rigid cores or rings.
   - For each island, generate candidate rotamer combinations (capped at e.g. 5,000).
   - Run fast vectorized intra-molecular Lennard-Jones screening:
     $$E_{\\text{intra-LJ}} = \\sum_{i < j} \\left[ \\left(\\frac{r_{0,i} + r_{0,j}}{r_{ij}}\\right)^{12} - \\left(\\frac{r_{0,i} + r_{0,j}}{r_{ij}}\\right)^6 \\right]$$
   - Keep only clash-free island states ($E_{\\text{intra-LJ}} \\le 10.0\\,\\text{kcal/mol}$).
3. **Kinematic Initialization**:
   - Initialize PSO/GA particles by sampling from valid, clash-free island combinations rather than uniform random angles across $[-\\pi, \\pi]^k$.

## 🎯 Proposed Implementation in `openmm-dock`
- **Target File**: `openmm_dock/kinematics.py` & `openmm_dock/unified_kinematic_pso.py`
- Add `TorsionIslandDecomposer` and `HybridizationRotamerSampler` classes.
- Update `LigandKinematicTree` to annotate joint hybridization types and branch dependencies.

## ✅ Acceptance Criteria
- Unit tests verifying correct island partitioning on branched drug-like molecules (e.g. Ritonavir, Gleevec).
- Zero self-clashing starting conformers in PSO initialization.
- Reduction in PSO iterations needed to converge to crystal-like ligand conformations.
"""
    },
    {
        "title": "Feat: Host-Side Sparse Bit-Packed 64-Bit Potential Grid for Ultra-Fast Search Pre-Screening",
        "body": """## 📌 Overview & Motivation
`openmm_dock/gridding.py` implements 3D potential grids using OpenMM's `Continuous3DFunction` and `CustomCompoundBondForce` on the GPU. While efficient during OpenMM force evaluations, running high-throughput stochastic search loops (such as PSO, GA, or Monte Carlo) in Python still requires interacting with OpenMM Context state management. A lightweight, host-side sparse grid evaluator enables evaluating $100{,}000+$ candidate poses per second directly in NumPy/C++ before dispatching top candidates to OpenMM for GPU Simulated Annealing and L-BFGS refinement.

## 🔬 Scientific Inspiration
Inspired by **Salveson et al., *Science* 2024** (`make_grid.py` & `vector_dock_align.py`):
1. Packing $(Z_{\\text{atom}}, q_{\\text{bin}}, x, y, z)$ into a single 64-bit integer key (`int64`).
2. Storing potential values in a compact sparse hash table (`getpy.Dict` or C++ flat hash map).
3. Querying entire ligand configurations via vectorized integer index slicing.

## 📐 Bit-Packing & Grid Specification
- **Key Encoding (64-bit int)**:
  - Byte 0: Atomic number $Z \\in [1, 53]$ (`int8`)
  - Byte 1: Quantized partial charge $q \\times 10 \\in [-10, 10]$ (`int8`)
  - Bytes 2–3: $X_{\\text{voxel}} = \\lfloor x / \\Delta \\rfloor$ (`int16`)
  - Bytes 4–5: $Y_{\\text{voxel}} = \\lfloor y / \\Delta \\rfloor$ (`int16`)
  - Bytes 6–7: $Z_{\\text{voxel}} = \\lfloor z / \\Delta \\rfloor$ (`int16`)
- **Voxel Energy**:
  $$V(\\text{key}) = V_{\\text{LJ}}(r) + V_{\\text{ES}}(r, q) + V_{\\text{solv}}(r, q)$$
- **Evaluation**:
  $$\\text{Score}(\\text{pose}) = \\sum_{i=1}^{N_{\\text{atoms}}} \\text{Grid}[\\text{key}_i]$$

## 🎯 Proposed Implementation in `openmm-dock`
- **Target File**: `openmm_dock/gridding.py`
- Add `HostSparseGrid` class with methods `build_from_receptor(receptor_mol, origin, radius, resolution)` and `score_conformations(xyz_batch: np.ndarray, atom_types: np.ndarray, charges: np.ndarray) -> np.ndarray`.
- Add serialization/deserialization (`.grid` binary dumps).
- Integrate as Stage 0 filter in `openmm_dock/global_blind_docking.py` and `openmm_dock/unified_kinematic_pso.py`.

## ✅ Acceptance Criteria
- Throughput benchmark $> 50{,}000$ conformation evaluations per second on a single CPU core.
- Memory footprint $< 50\\,\\text{MB}$ for a standard $25\\,\\text{\\AA}$ binding pocket grid at $0.375\\,\\text{\\AA}$ resolution.
- Pose scores correlate ($r^2 > 0.90$) with OpenMM `CustomNonbondedForce` full-receptor interaction energies.
"""
    },
    {
        "title": "Feat: Gaussian Hydrophobic Solvation & Desolvation Penalty Term for Grid and Force Scoring",
        "body": """## 📌 Overview & Motivation
Accurately modeling the balance between hydrophobic surface burial and the energetic penalty of desolvating buried polar groups is critical for distinguishing true binders from false-positive decoy poses. Currently, `openmm_dock/scoring.py` uses simplified contact-based hydrophobicity or requires explicit water molecules (`solvent.py`). A continuous implicit solvation/desolvation potential allows accurate desolvation scoring without the computational cost of explicit water simulations.

## 🔬 Scientific Inspiration
Inspired by the continuous Gaussian desolvation formulation in **Salveson et al., *Science* 2024** (`make_grid.py` line 75):

## 📐 Mathematical Formulation
$$V_{\\text{sol}} = \\text{clip}\\left( -2.5 + 5.0 e^{-(2q)^2} + 2.5 \\sum_{\\text{rec}} \\left( |q| + |q_{\\text{rec}}| - 0.6 \\right) e^{-\\left(r - (r_{0} + r_{0,\\text{rec}})\\right)^2}, -100.0, 100.0 \\right)$$

### Physical Interpretation:
1. **Baseline Hydrophobic Gain**: $-2.5\\,\\text{kcal/mol}$ reward for burying nonpolar surface.
2. **Polar Penalty**: $+5.0 e^{-(2q)^2}$ penalizes transferring charged/polar atoms from solvent into the pocket.
3. **Contact Desolvation**: $2.5 (|q| + |q_{\\text{rec}}| - 0.6) e^{-(r - r_{\\text{vdw}})^2}$ penalizes polar-polar clash and uncompensated charge burial while rewarding close hydrophobic-hydrophobic contacts when $|q| + |q_{\\text{rec}}| < 0.6$.

## 🎯 Proposed Implementation in `openmm-dock`
- **Target Files**: `openmm_dock/scoring.py` and `openmm_dock/gridding.py`
- Add `create_gaussian_solvation_force()` as an OpenMM `CustomNonbondedForce` assigned to `GROUP_HYD`.
- Include the term in `GridBox` precomputations in `openmm_dock/gridding.py`.
- Expose weighting parameter in `ScoreWeights.hydrophobic`.

## ✅ Acceptance Criteria
- Regression tests validating that burial of hydrophobic groups (e.g. phenyl, methyl) produces negative (favorable) $\\Delta G$, while uncompensated burial of charged groups (e.g. carboxylate, ammonium) produces positive (unfavorable) penalties.
- Benchmarked on standard hydrophobic vs polar benchmark complexes from `test_examples/`.
"""
    },
    {
        "title": "Feat: Non-Canonical Amino Acid (NCAA) & Peptidomimetic Topology Registry for Macrocycle Docking",
        "body": """## 📌 Overview & Motivation
`openmm_dock/core.py` and `openmm_dock/SDFParser` parameterize ligands using standard small-molecule Sybyl/RDKit atom types. However, designing and docking peptidomimetics, macrocyclic oligoamides, peptoids, and stapled peptides requires explicit handling of non-canonical amino acids (NCAAs), non-standard backbone strides (e.g. $\\beta$-, $\\gamma$-, $\\delta$-amino acids, aromatic spacers), and cyclic linkages.

## 🔬 Scientific Inspiration
Inspired by the monomer parameterization encyclopedia in **Salveson et al., *Science* 2024** (`params.py` and `base_residues.py`):
- Topological definitions for hundreds of non-canonical monomers:
  - $\\alpha$-amino acid derivatives (N-methylated, D-enantiomers, AIB, cyclopropyl/cyclopentyl derivatives).
  - $\\beta$-amino acids (`BGLY`, $\\beta$-proline, cyclic $\\beta$-residues `ACPC`, `ACHC`).
  - $\\gamma$-, $\\delta$-, $\\varepsilon$-amino acids (`GGLY`, `DGLY`, `EGLY`).
  - Aromatic and heterocyclic spacers (ortho/meta/para aminobenzoic acids `BEN2`/`BEN3`/`BEN4`, `AMBEN`, oxazoles, thiazoles, 1,2,3-triazoles).

## 📐 Proposed Architecture in `openmm-dock`
1. **`PeptidomimeticTopologyRegistry`**:
   - Store canonicalized monomer parameter dictionaries (SMILES, atom types, degrees of freedom, backbone connection indices, partial charges).
2. **Macrocycle & Peptoid Builder**:
   - Enable reading sequence strings (e.g. `[PRO, B3ALA, BEN2, SAR]`) and constructing un-distorted 3D templates with cyclic closure constraints.
3. **Backbone Stride Indexer**:
   - Dynamically compute backbone stride offsets ($3$ atoms for $\\alpha$, $4$ for $\\beta$, $5$ for $\\gamma$, etc.) for custom internal kinematic chains.

## 🎯 Proposed Implementation in `openmm-dock`
- **Target Files**: `openmm_dock/core.py`, `openmm_dock/peptidomimetics.py` (new), `openmm_dock/inverse_kinematics.py`
- Add monomer parameter registry loaded from JSON/YAML or Python dicts.
- Provide helper CLI: `omm-dock macrocycle --sequence "PRO-B3ALA-BEN2-SAR" --target pocket.pdb`.

## ✅ Acceptance Criteria
- Parsing and 3D template generation for $\\alpha$/$\\beta$/aromatic hybrid macrocycles without valence or planarity distortions.
- Successful docking and simulated annealing relaxation of cyclic peptide binders in `test_examples/`.
"""
    },
    {
        "title": "Feat: SE(3) Rigid-Body 6D Transformation Hashing for Fast Bridged Docking and Fragment Linking",
        "body": """## 📌 Overview & Motivation
`openmm_dock/bridged_docking.py` currently uses continuous swarm-metadynamics to discover ingress pathways and guide ligands into binding pockets. For fragment-based drug discovery (FBDD) and linker design—such as joining two docked fragment hits across a pocket or designing a cyclic bridging staple—continuous optimization can easily get trapped in high-energy barriers. A discrete 6D spatial hash lookup can identify valid bridging conformers in $\\mathcal{O}(1)$ time.

## 🔬 Scientific Inspiration
Inspired by the $SE(3)$ spatial hashing architecture in **Salveson et al., *Science* 2024** (`close_loops.py`, `make_monomer_NC-CN_hash.py`, and `homog`/`xbin`):
1. Defining local orthonormal coordinate frames at the termini of two fragment anchors using homogeneous coordinates ($4 \\times 4$ matrices).
2. Computing the relative 6D rigid-body transformation ($N \\to C$ and $C \\to N$).
3. Discretizing translation ($\\text{cart\\_resl} \\approx 0.5\\,\\text{\\AA}$) and rotation ($\\text{ori\\_resl} \\approx 10^\\circ$) into a 64-bit integer hash table to instantly query compatible pre-equilibrated bridging linkers.

## 📐 Algorithmic Design
1. **Frame Extraction**:
   - For anchor 1 ($N$-terminus or exit vector 1) and anchor 2 ($C$-terminus or exit vector 2), construct coordinate stubs:
     $$T_1 = \\text{hstub}(A_1, B_1, C_1), \\quad T_2 = \\text{hstub}(A_2, B_2, C_2)$$
2. **Relative Transform Calculation**:
   $$\\Delta T = T_1^{-1} \\cdot T_2 \\in SE(3)$$
3. **6D Hash Binner**:
   - Bin $(\\Delta R, \\Delta \\vec{t})$ into 64-bit hash keys via `xbin.XformBinner`.
4. **Bridge Retrieval & Splicing**:
   - Query pre-built linker libraries in $\\mathcal{O}(1)$ time.
   - Splice matching linker conformations onto the docked anchors using NeRF forward kinematics.

## 🎯 Proposed Implementation in `openmm-dock`
- **Target Files**: `openmm_dock/bridged_docking.py` & `openmm_dock/fragment_linker.py` (new)
- Add `SE3TransformationHasher` and `FragmentLinkerEngine`.
- Integrate with existing Stage 2 kinematic induced-fit relaxation.

## ✅ Acceptance Criteria
- Unit tests verifying exact reconstruction of bridged loops from relative transform queries.
- Benchmark demonstrating $\\mathcal{O}(1)$ lookup times ($< 5\\,\\text{ms}$) across a library of $100{,}000+$ linker conformers.
- End-to-end demo linking two fragment hits in a test pocket.
"""
    }
]

for idx, issue in enumerate(issues, 1):
    print(f"Creating Issue {idx}: {issue['title']}...")
    res = subprocess.run(
        ["gh", "issue", "create", "--repo", "leelasd/metadock", "--title", issue["title"], "--body", issue["body"]],
        capture_output=True,
        text=True
    )
    if res.returncode == 0:
        print(f"  [SUCCESS] {res.stdout.strip()}")
    else:
        print(f"  [ERROR] {res.stderr.strip()}")
