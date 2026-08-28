# Oligo-Macs: Expansive Discovery of Chemically Diverse Structured Macrocyclic Oligoamides

Computational platform and reproducible pipelines for the de novo design, 6D spatial transformation hashing, conformational sampling, and virtual screening of structured, non-canonical macrocyclic oligoamides.

Based on the research paper:
> **"Expansive discovery of chemically diverse structured macrocyclic oligoamides"**  
> *Science* (2024), DOI: [10.1126/science.adk1687](https://doi.org/10.1126/science.adk1687)  
> Institute for Protein Design / Baker Lab, University of Washington.

---

## 🌟 Overview & Architecture

Designing structured, membrane-permeable macrocycles de novo using hundreds of non-canonical chemical building blocks requires overcoming the combinatorial explosion of internal degrees of freedom and cyclic closure constraints. This repository solves this via:

1. **Massive Non-Canonical Chemical Encyclopedia (`S1_scripts/scaffold_gen_scripts/params.py`)**: Topologies and internal DOFs for hundreds of unnatural building blocks ($\alpha$-, $\beta$-, $\gamma$-, $\delta$-amino acids, cyclic $\beta$-residues, aromatic linkers `BEN2`/`BEN3`/`BEN4`, peptoids `SAR`, and heterocycles).
2. **$\mathcal{O}(1)$ 6D Spatial Transformation Hashing ($SE(3)$)**: Converts $4 \times 4$ homogeneous coordinate stubs into 64-bit integer hash tables (`getpy.Dict`), enabling instant ring closure lookups and staple queries.
3. **Canonical Chemotype Clustering (`coarse_cluster.py` & `analyze_macrocycle_torsions.py`)**: Circular permutation-invariant HDBSCAN clustering to extract rigid backbone exemplars.
4. **Vectorized Potential Grid Screening (`make_grid.py` & `vector_dock_align.py`)**: Slices 3D interaction potential grids (Lennard-Jones + Coulomb + Gaussian desolvation) bit-packed into 64-bit integers on CPU host memory at $> 100{,}000\text{ poses/sec}$.

---

## 📁 Repository Structure

```text
oligo-macs/
├── S1_scripts/                          # Core scientific scripts from Science (2024)
│   ├── scaffold_gen_scripts/            # Monomer sampling, SE(3) hashing, ring assembly & clustering
│   ├── scaffolding_loops_scripts/       # Target loop cyclization and stapling (e.g. Mpro complex)
│   └── virtual_screening_scripts/       # 3D grid precomputation & vectorized Monte Carlo docking
├── demo_scripts/                        # Executable end-to-end demonstration scripts
│   ├── run_end_to_end_demo.py           # 3-mer macrocycle (BEN2-BGLY-AGLY) complete pipeline
│   ├── run_5mer_demo.py                 # 5-mer macrocycle (BEN2-AGLY-BGLY-SAR-AGLY) complete pipeline
│   ├── dock_mpro_cleft.py               # Precision swarm docking into SARS-CoV-2 Mpro cleft
│   └── generate_intermediates.py        # Multi-model PDB generator for intermediate states
├── demo_pipeline/                       # Generated 3-mer artifacts, grids, and docked complexes
└── demo_5mer/                           # Generated 5-mer artifacts, ensembles, and docked complexes
```

---

## 🚀 Quickstart & Running Demos

### 1. Environment Setup
```bash
# Clone the repository
git clone https://github.com/leelasd/oligo-macs.git
cd oligo-macs

# Create and activate Python 3.10 virtual environment
python3.10 -m venv .venv
source .venv/bin/activate

# Install required dependencies
pip install numpy scipy rdkit numba h5py ase torch matplotlib seaborn tqdm
```

### 2. Run the 3-Mer Macrocycle Pipeline Demo
Assembles a `cyclo[BEN2 - BGLY - AGLY]` macrocyclic oligoamide and docks it into SARS-CoV-2 Main Protease ($M^{\text{pro}}$):
```bash
python demo_scripts/run_end_to_end_demo.py
```

### 3. Run the 5-Mer Macrocycle Pipeline Demo
Assembles a `cyclo[BEN2 - AGLY - BGLY - SAR - AGLY]` hybrid macrocycle (Aromatic - $\alpha$ - $\beta$ - Peptoid - $\alpha$) and docks it into the Mpro catalytic cleft:
```bash
python demo_scripts/run_5mer_demo.py
```

---

## 🔬 Demonstration Outputs

- **3-Mer Scaffold**: `demo_pipeline/output/designed_macrocycle.pdb` (Chemotype: `'acb'`)
- **5-Mer Scaffold**: `demo_5mer/output/designed_5mer_macrocycle.pdb` (Chemotype: `'aacab'`, MW: $432.44\text{ g/mol}$)
- **Target Active Site Grid**: `demo_pipeline/mpro_active_site.grid` (16,119 voxels)
- **Docked Complexes**:
  - `demo_pipeline/output/docked_macrocycle_mpro.pdb` ($\Delta E = -35.80\text{ kcal/mol}$)
  - `demo_5mer/output/docked_5mer_complex_mpro.pdb` ($\Delta E = -44.10\text{ kcal/mol}$)

---

## 📄 License & Citation

If you use this code or methodology in your research, please cite:
```bibtex
@article{salveson2024expansive,
  title={Expansive discovery of chemically diverse structured macrocyclic oligoamides},
  author={Salveson, Patrick J. and et al.},
  journal={Science},
  volume={385},
  number={6706},
  doi={10.1126/science.adk1687},
  year={2024}
}
```
