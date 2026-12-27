# Oligo-Macs v2.0: Expansive Discovery of Chemically Diverse Structured Macrocyclic Oligoamides

Modernized, Python 3.10–3.12+ computational platform for the *de novo* design, exact $SE(3)$ meet-in-the-middle ring closure, multi-conformer macrocycle ensemble generation, open-source virtual screening (**AutoDock Vina 1.2 + Meeko** and **Numba-JIT factorized 3D potential grids**), and all-atom **OpenMM (AMBER ff14SB + OpenFF Sage 2.2)** physics refinement of non-canonical macrocyclic oligoamides.

Based on the research paper:
> **"Expansive discovery of chemically diverse structured macrocyclic oligoamides"**  
> *Science* (2024), DOI: [10.1126/science.adk1687](https://doi.org/10.1126/science.adk1687)  
> Institute for Protein Design / Baker Lab, University of Washington.

---

## 🌟 v2.0 Architecture & Upgrades

1. **Fast Non-Canonical Monomer Ensemble Generation ([`oligo_macs/monomers.py`](oligo_macs/monomers.py))**:
   - Uses the full chemical encyclopedia from `S1_scripts/scaffold_gen_scripts/params.py` ($\alpha$-, $\beta$-, $\gamma$-, $\delta$-amino acids, aromatic linkers `BEN2`/`BEN3`/`BEN4`, peptoids `SAR`, heterocycles).
   - Reuses a single RDKit `MMFF94s` force field across dihedral sweeps (~10× speedup, bit-exact energies) and provides an incremental `Delaunay(incremental=True)` `BoltzmannAdaptiveSampler`.
2. **Exact 9D $SE(3)$ Meet-in-the-Middle Ring Closure ([`oligo_macs/closure.py`](oligo_macs/closure.py))**:
   - Replaces legacy Python $\le 3.9$-locked `getpy`/`homog`/`xbin` dependencies with pure NumPy/SciPy $SE(3)$ frame algebra (`compute_stub_frames`, analytical `se3_inv`) and exact 9D `cKDTree` range search:
     $$\|M_{n,\text{upper}}^{\text{aligned}} - M_{1,\text{lower}}\|_F \equiv \|P_{\text{left}} - Q_{\text{right}}\|_{\mathbb{R}^9}$$
   - Achieves **100% exact recall** (zero 6D bin-boundary misses), **>3,600× speedup** on 3-mers (~0.10 s for 2.74M triples), and exhaustive **100% full-space search** of 5-mers (~3.8 s for 5.27B 5-tuples) with vectorized intramolecular steric clash filtering.
3. **Programmatic Cyclic Chemistry & 3D Stitching ([`oligo_macs/macrocycle.py`](oligo_macs/macrocycle.py))**:
   - Programmatically constructs chemically exact cyclic oligoamide SMILES directly from `residue_params[m]["residue_smiles"]` (fixing legacy hardcoded GGLY/imide/urea SMILES bugs).
   - Transfers Phase 3 spliced heavy-atom 3D coordinates directly onto the cyclic RDKit graph and builds RMSD-clustered macrocycle ensembles (`ETKDGv3` with `useMacrocycleTorsions=True`, `useMacrocycle14config=True`, multi-threaded `MMFF94s`).
4. **Physiological pH Receptor Preparation ([`oligo_macs/receptor.py`](oligo_macs/receptor.py))**:
   - Repairs missing heavy atoms and protonates target protein PDBs at pH 7.4 via **PDBFixer + OpenMM**, exporting clean protonated `.pdb` and AutoDock Vina `.pdbqt` structures.
5. **Dual Open-Source Docking + OpenMM Complex Refinement ([`oligo_macs/docking.py`](oligo_macs/docking.py))**:
   - **AutoDock Vina 1.2 + Meeko (`vina` / `vinardo`)**: Multi-conformer ensemble docking directly into the protonated target pocket.
   - **Numba-JIT Dense Factorized 3D Grid Screener**: Contiguous `float32` 3D/4D grids (fixing the legacy `[:4]` 2D z-slice collapse bug) with algebraic charge factorization (LJ + exact continuous Gasteiger electrostatics + Gaussian desolvation in 28 grids instead of 189), Shoemake uniform $SO(3)$ quaternion sampling, trilinear interpolation (**~1–3M poses/sec** on CPU), and 6-DOF Powell refinement.
   - **OpenMM All-Atom Refinement**: Merges **AMBER ff14SB** (receptor, 10 Å flexible pocket shell) + **OpenFF Sage 2.2** (non-canonical macrocycle with OpenFF NAGL AM1-BCC charges) to eliminate steric clashes and compute bound conformational strain ($\Delta E_{\text{strain}}$).

---

## 📁 Repository Structure

```text
oligo-macs/
├── pyproject.toml                       # Modern Python 3.10–3.12+ packaging & dependencies
├── oligo_macs/                          # Upgraded core Python package
│   ├── monomers.py                      # Phase 1: Single-FF conformer sweeps & incremental Delaunay sampler
│   ├── closure.py                       # Phase 2–3: Pure NumPy SE(3) frames & exact 9D Meet-in-the-Middle cKDTree
│   ├── macrocycle.py                    # Phase 4: Programmatic SMILES, Phase 3->4 3D stitching, OpenMM/Sage relax
│   ├── receptor.py                      # PDBFixer + OpenMM pH 7.4 receptor protonation & PDBQT export
│   ├── docking.py                       # Phase 5: AutoDock Vina 1.2 + Numba 3D factorized grids + OpenMM complex refinement
│   ├── screen.py                        # Combinatorial enumeration, D/L stereo SAR, backbone N-Me (nme_mask) & fast Vina
│   ├── permeability.py                  # bRo5 permeability guardrails & leelasd/metadock 3D IMM1-GB physics integration
│   ├── workflow.py                      # Reusable multi-command CLI (audit, evolve, validate) for any target PDB
│   └── pipeline.py                      # Unified 5-phase end-to-end orchestrator
├── demo_scripts/                        # Portable CLI demonstration scripts
│   ├── run_end_to_end_demo.py           # 3-mer cyclo[BEN2-BGLY-AGLY] -> Mpro pipeline
│   ├── run_5mer_demo.py                 # 5-mer cyclo[BEN2-AGLY-BGLY-SAR-AGLY] -> Mpro pipeline
│   ├── run_cypa_kras_g12v_demo.py       # CypA : KRAS(G12V) (PDB 8TBM) benchmark vs RMC-7977
│   ├── run_cypa_kras_combinatorial_screen.py  # Multi-stage combinatorial SAR optimization on 8TBM
│   ├── dock_mpro_cleft.py               # Standalone Vina/Numba + OpenMM docking CLI
│   └── generate_intermediates.py        # Portable intermediate PDB/SE(3) exporter
├── tests/                               # Pytest verification suite (7/7 passing)
│   └── test_oligo_macs.py
├── S1_scripts/                          # Original Science (2024) supplementary scripts (with NumPy 2.x/Delaunay fixes)
├── demo_pipeline/                       # Verified 3-mer artifacts, receptor, reports, and OpenMM complexes
├── demo_5mer/                           # Verified 5-mer artifacts, ensembles, reports, and OpenMM complexes
└── demo_cypa_kras/                      # Verified CypA:KRAS(G12V) 8TBM benchmark, low-HBD GREEN champions & figures
```

---

## 🚀 Quickstart

### 1. Environment Setup (Python 3.10–3.12+)
```bash
git clone https://github.com/leelasd/oligo-macs.git
cd oligo-macs

# Using uv (recommended) or python3 -m venv
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

### 2. Run the 3-Mer & 5-Mer $M^{\text{pro}}$ Pipeline Demos
```bash
python demo_scripts/run_end_to_end_demo.py
python demo_scripts/run_5mer_demo.py
```

### 3. Reusable Permeability-Constrained Optimization CLI (`oligo_macs.workflow`)
Works on any target protein or PPI complex PDB/PDBQT + docking box, enforcing strict `leelasd/metadock` bRo5 permeability guardrails (`HBD ≤ 2`, `cLogP ≤ 5.48`, `N+O ≤ 13`, `MW ≤ 900 Da`, zero PAHs) alongside 3D `IMM1-GB` bilayer desolvation physics:
```bash
# 1. Audit any SDF / SMILES / JSON library with metadock 3D IMM1-GB physics
python -m oligo_macs.workflow audit \
  --input demo_cypa_kras/combinatorial_screen/combinatorial_optimization_report.json \
  --output permeability_audit.json

# 2. Evolve low-HBD SAR, D/L stereoisomer, and selective N-Me analogs in parallel
python -m oligo_macs.workflow evolve \
  --seeds demo_cypa_kras/combinatorial_screen/permeable_round2/seeds.json \
  --receptor-pdb demo_cypa_kras/receptor/CypA_KRAS_G12V_8TBM_ph7.4.pdb \
  --receptor-pdbqt demo_cypa_kras/receptor/CypA_KRAS_G12V_8TBM_ph7.4.pdbqt \
  --box-center 2.856 -13.017 -32.059 --limit 80 --max-hbd 2 --max-clogp 5.45 \
  --output round2_results.json

# 3. Validate top GREEN leads (exh=8 blind Vina + OpenMM 10 A refinement + OpenFF aqueous strain + metadock)
python -m oligo_macs.workflow validate \
  --input demo_cypa_kras/combinatorial_screen/permeable_validated/validation_shortlist.json \
  --receptor-pdb demo_cypa_kras/receptor/CypA_KRAS_G12V_8TBM_ph7.4.pdb \
  --receptor-pdbqt demo_cypa_kras/receptor/CypA_KRAS_G12V_8TBM_ph7.4.pdbqt \
  --box-center 2.856 -13.017 -32.059 --top-n 10 --exhaustiveness 8 --resume \
  --output-dir validated_structures --output permeable_champions_report.json
# 4. Screen & template-validate any external enumerated CSV library (e.g., SynthI 1,680 KRAS macrocycles)
python -m oligo_macs.workflow screen-csv \
  --input demo_cypa_kras/synthi_evaluation/synthi_eval_panel.csv \
  --stereo-template-sdf demo_cypa_kras/input/8TBM_ZNI_chainC.sdf \
  --receptor-pdb demo_cypa_kras/receptor/CypA_KRAS_G12V_8TBM_ph7.4.pdb \
  --receptor-pdbqt demo_cypa_kras/receptor/CypA_KRAS_G12V_8TBM_ph7.4.pdbqt \
  --box-center 2.856 -13.017 -32.059 --limit 80 --output synthi_screen.json

python -m oligo_macs.workflow validate-congeneric \
  --input demo_cypa_kras/synthi_evaluation/synthi_congeneric_12.csv \
  --template-sdf demo_cypa_kras/input/8TBM_ZNI_chainC.sdf \
  --receptor-pdb demo_cypa_kras/receptor/CypA_KRAS_G12V_8TBM_ph7.4.pdb \
  --receptor-pdbqt demo_cypa_kras/receptor/CypA_KRAS_G12V_8TBM_ph7.4.pdbqt \
  --box-center 2.856 -13.017 -32.059 --top-n 12 \
  --output-dir synthi_validated --output synthi_congeneric_report.json
```

### 4. Standalone Docking & Verification Tests
```bash
# Dock any macrocycle SDF ensemble into Mpro with Vina + OpenMM
python demo_scripts/dock_mpro_cleft.py --ligand demo_pipeline/output/designed_macrocycle.sdf

# Run automated test suite (7/7 tests)
pytest -v tests/test_oligo_macs.py
```

---

## 🔬 Verified Demonstration Outputs

![Permeability-Constrained CypA:KRAS(G12V) Macrocycle Optimization](demo_cypa_kras/figures/fig5_permeability_pareto_and_3d_lead.png)
![SynthI × Oligo-Macs × MetaDock Benchmark](demo_cypa_kras/figures/fig6_synthi_vs_oligomacs_benchmark.png)

| Pipeline / Target | Sequence / Design | Permeability (`HBD` / `cLogP` / `N+O` / `metadock`) | AutoDock Vina 1.2 Affinity | OpenMM Aqueous Strain ($\varepsilon=78.5$) | Clashes |
|---|---|---|---|---|---|
| **3-Mer ($M^{\text{pro}}$)** (`demo_pipeline/`) | `cyclo[BEN2-BGLY-AGLY]` (`247.25 Da`, `'acb'`) | `2.74M` triples in `0.10 s` (gap `0.588 Å`) | **`-7.37 kcal/mol`** | **`1.74 kcal/mol`** | **0** |
| **5-Mer ($M^{\text{pro}}$)** (`demo_5mer/`) | `cyclo[BEN2-AGLY-BGLY-SAR-AGLY]` (`375.39 Da`) | `5.27B` 5-tuples in `3.76 s` (gap `0.239 Å`) | **`-8.90 kcal/mol`** | **`7.51 kcal/mol`** | **0** |
| **CypA : KRAS(G12V) Control** (`8TBM`) | **RMC-7977** (`ZNI`, `865.1 Da`, 62 hvy) | **`HBD=2`**, `cLogP=5.38`, `N+O=14`, `Bar85_AIM=9.04` (**`GREEN`**) | **`-15.01`** xtal / **`-15.40`** opt / **`-15.71`** redock (`0.34 Å`) | `14.09 kcal/mol` | **0** |
| **SynthI Positive Control (`MC_1441`)** | **RMC-6236** (`Indole\|Piperazic\|2-Me-cPr`, `811 Da`) | `HBD=2`, `cLogP=5.61`, `N+O=13`, `Bar85_eq=9.26` (`RED` trap) | **`-14.32`** inplace / **`-14.72`** opt (`LE=0.254`; B:53/C:78) | **`13.94 kcal/mol`** | **0** |
| **SynthI Synergy #1 (`MC_1511`)** | `7-Azaindole \| Nipecotic (18-ring) \| Oxabicyclo` | **`HBD=1`**, **`cLogP=4.98`**, `N+O=14`, **`Bar85_eq=8.50`** (**`GREEN`**) | **`-14.56`** inplace / **`-14.82`** opt (`LE=0.247`; B:56/C:72) | **`5.49 kcal/mol`** | **0** |
| **SynthI LE/Perm #1 (`MC_1599`)** | `Benzothiophene \| L-Azetidine (17-ring) \| Oxabicyclo` | **`HBD=1`**, **`cLogP=5.19`**, **`N+O=12`**, **`Bar85_eq=7.83`** (**`GREEN`**) | **`-14.41`** inplace / **`-14.68`** opt (**`LE=0.262`**; B:53/C:67) | **`10.04 kcal/mol`** | **0** |
| **SynthI Affinity #1 (`MC_1501`)** | `7-Azaindole \| Piperazic (18-ring) \| Oxabicyclo` | **`HBD=2`**, **`cLogP=4.24`**, `N+O=15`, `Bar85_eq=9.36` (**`GREEN`**) | **`-14.91`** inplace / **`-15.19`** opt (`LE=0.253`; B:57/C:78) | **`7.02 kcal/mol`** | **0** |
| **De Novo Oligo-Macs GREEN #1** | `cyclo[NAP2-dPPR-dNAP1-OXO-PRO]` (`775.9 Da`, 58 hvy) | **`HBD=2`**, **`cLogP=4.65`**, **`N+O=11`**, `Bar85_eq=10.33` (**`GREEN`**) | **`-14.65`** blind `exh=8` / **`-15.72`** opt (**`LE=0.271`**; B:53/C:58) | `25.74 kcal/mol` | **0** |
| **De Novo Oligo-Macs GREEN #2** | `cyclo[NAP2-dPPR-NAP1-OXO-PRO]` *(stereo cliff)* | **`HBD=2`**, **`cLogP=4.65`**, **`N+O=11`**, **`Bar85_eq=8.44`** (**`GREEN`**) | **`-12.19`** blind / **`-14.64`** opt (B:72/C:71) | `29.03 kcal/mol` | **0** |
| **De Novo Oligo-Macs GREEN #3** | `cyclo[NAP2-dPPR-dNAP1-OXO-FPR]` (`793.9 Da`) | **`HBD=2`**, **`cLogP=4.60`**, **`N+O=11`**, `Bar85_eq=10.01` (**`GREEN`**) | **`-11.25`** blind / **`-14.16`** opt (B:62/C:58) | **`16.64 kcal/mol`** | **0** |
| **De Novo Oligo-Macs GREEN #4** | `cyclo[dNAP2-dTIC-dNAP1-IDC-SAR]` (`769.9 Da`) | **`HBD=2`**, **`cLogP=5.13`**, **`N+O=10`**, **`Bar85_eq=7.87`** (**`GREEN`**) | **`-11.96`** blind / **`-13.91`** opt (`T=4`; B:39/C:54) | `30.12 kcal/mol` | **0** |

---

## 📄 Licenses & Citations

- **Original Science (2024) methodology (`S1_scripts/`)**: BSD License (University of Washington).
- **Open-source physics & docking frameworks**: AutoDock Vina (Apache 2.0), Meeko (LGPL-2.1), OpenMM & PDBFixer (MIT/LGPL), OpenFF Sage & Toolkit/Interchange (MIT), RDKit (BSD-3-Clause).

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
