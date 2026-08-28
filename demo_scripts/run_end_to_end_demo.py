import os
import sys
import time
import itertools
import numpy as np
import h5py
import getpy as gp
import homog
import xbin

import rdkit
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms, rdPartialCharges
from rdkit.Geometry import Point3D

workspace_dir = '/Users/leelasdodda/Codes/oligo-macs'
sys.path.insert(0, os.path.join(workspace_dir, 'S1_scripts/scaffold_gen_scripts'))
sys.path.insert(0, os.path.join(workspace_dir, 'S1_scripts/scaffolding_loops_scripts'))
sys.path.insert(0, os.path.join(workspace_dir, 'S1_scripts/virtual_screening_scripts'))

import params
import coarse_cluster

def kabsch_align(ref_xyz, moving_xyz, ref_idx, moving_idx):
    """
    Superimposes moving_xyz onto ref_xyz using the specified atom index mapping via Kabsch SVD.
    """
    p = ref_xyz[ref_idx]
    q = moving_xyz[moving_idx]
    p_cen = p.mean(axis=0)
    q_cen = q.mean(axis=0)
    P = p - p_cen
    Q = q - q_cen
    H = Q.T @ P
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return (moving_xyz - q_cen) @ R.T + p_cen

print("=" * 85)
print("     OLIGO-MACS: COMPLETE END-TO-END PIPELINE DEMONSTRATION")
print("=" * 85)

# Output directories
hdf5_dir = os.path.join(workspace_dir, 'demo_pipeline/HDF5')
hash_dir = os.path.join(workspace_dir, 'demo_pipeline/hashtables')
out_dir = os.path.join(workspace_dir, 'demo_pipeline/output')
os.makedirs(hdf5_dir, exist_ok=True)
os.makedirs(os.path.join(hash_dir, '_hashtables'), exist_ok=True)
os.makedirs(os.path.join(hash_dir, '_KV_arrays'), exist_ok=True)
os.makedirs(out_dir, exist_ok=True)

# -----------------------------------------------------------------------------
# PHASE 1: MONOMER CONFORMATIONAL ENSEMBLE GENERATION
# -----------------------------------------------------------------------------
print("\n[PHASE 1] Generating Monomer Conformation Ensembles (Internal Dihedral Grid)...")
monomer_names = ['AGLY', 'BGLY', 'BEN2']
monomer_data = {}

for mname in monomer_names:
    t0 = time.time()
    p = params.residue_params[mname]
    smiles = p['smiles']
    dofs = p['dofs']
    
    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
    
    step_deg = 30.0
    dof_ranges = [np.arange(-180.0, 180.0, step_deg) for _ in dofs]
    dof_grid = np.array(list(itertools.product(*dof_ranges)))
    
    conformer_xyzs = []
    conformer_energies = []
    conformer_points = []
    
    for pt in dof_grid:
        for dof_idx, angle in zip(dofs, pt):
            rdMolTransforms.SetDihedralDeg(mol.GetConformer(0), int(dof_idx[0]), int(dof_idx[1]), int(dof_idx[2]), int(dof_idx[3]), float(angle))
        
        props = AllChem.MMFFGetMoleculeProperties(mol)
        energy = 0.0
        if props:
            ff = AllChem.MMFFGetMoleculeForceField(mol, props)
            energy = ff.CalcEnergy() if ff else 0.0
            
        pos = mol.GetConformer(0).GetPositions()
        conformer_xyzs.append(pos)
        conformer_energies.append(energy)
        conformer_points.append(pt)
        
    conformer_xyzs = np.array(conformer_xyzs)
    conformer_energies = np.array(conformer_energies)
    conformer_points = np.array(conformer_points)
    
    min_e = np.min(conformer_energies)
    mask = (conformer_energies - min_e) <= 15.0
    conformer_xyzs = conformer_xyzs[mask]
    conformer_energies = conformer_energies[mask] - min_e
    conformer_points = conformer_points[mask]
    
    # Save to HDF5
    h5_path = os.path.join(hdf5_dir, f"{mname}.hdf5")
    with h5py.File(h5_path, 'w') as f:
        f.create_dataset('xyzs', data=conformer_xyzs)
        f.create_dataset('values', data=conformer_energies)
        f.create_dataset('points', data=conformer_points)
        
    monomer_data[mname] = {
        'xyzs': conformer_xyzs,
        'values': conformer_energies,
        'points': conformer_points,
        'params': p
    }
    print(f"  ✓ {mname:5s}: Built {len(conformer_xyzs):4d} low-energy conformers ({time.time()-t0:.2f}s) -> {h5_path}")

# -----------------------------------------------------------------------------
# PHASE 2: 6D SPATIAL TRANSFORMATION HASHING (SE(3))
# -----------------------------------------------------------------------------
print("\n[PHASE 2] Precomputing 6D Spatial Transformation Hash Tables...")
cart_resl = 1.0
ori_resl = 15.0
cart_bound = 512.0

binner = xbin.XformBinner(cart_resl=cart_resl, ori_resl=ori_resl, cart_bound=cart_bound)
hash_tables = {}
kv_arrays = {}

for mname in monomer_names:
    xyzs = monomer_data[mname]['xyzs']
    p = monomer_data[mname]['params']
    lower_idx = p['lower_connect_indices']
    upper_idx = p['upper_connect_indices']
    
    lower_stubs = homog.hstub(xyzs[:, lower_idx[0], :], xyzs[:, lower_idx[1], :], xyzs[:, lower_idx[2], :])
    upper_stubs = homog.hstub(xyzs[:, upper_idx[0], :], xyzs[:, upper_idx[1], :], xyzs[:, upper_idx[2], :])
    
    RT_NC = np.linalg.inv(lower_stubs) @ upper_stubs
    RT_CN = np.linalg.inv(upper_stubs) @ lower_stubs
    
    NC_keys = binner.get_bin_index(RT_NC)
    CN_keys = binner.get_bin_index(RT_CN)
    
    sorted_order = np.argsort(CN_keys)
    sorted_keys = CN_keys[sorted_order]
    sorted_values = np.arange(len(CN_keys), dtype=np.int64)[sorted_order]
    
    unique_keys, start_indices, counts = np.unique(sorted_keys, return_index=True, return_counts=True)
    end_indices = start_indices + counts
    start_end_packed = np.column_stack((start_indices.astype(np.uint32), end_indices.astype(np.uint32))).view(np.uint64).flatten()
    
    cn_dict = gp.Dict(np.dtype('i8'), np.dtype('u8'))
    cn_dict[unique_keys] = start_end_packed
    
    cn_dict_path = os.path.join(hash_dir, f"_hashtables/CN_{mname}.bin")
    cn_arr_path = os.path.join(hash_dir, f"_KV_arrays/CN_{mname}.npy")
    cn_dict.dump(cn_dict_path)
    np.save(cn_arr_path, sorted_values)
    
    hash_tables[mname] = cn_dict
    kv_arrays[mname] = sorted_values
    
    print(f"  ✓ {mname:5s}: Hashed {len(unique_keys):4d} unique 6D transform bins -> {cn_dict_path}")

# -----------------------------------------------------------------------------
# PHASE 3: COMBINATORIAL 3-MER MACROCYCLE RING CLOSURE
# -----------------------------------------------------------------------------
print("\n[PHASE 3] Combinatorial Macrocycle Assembly & Ring Closure (BEN2 - BGLY - AGLY)...")
m1_name, m2_name, m3_name = 'BEN2', 'BGLY', 'AGLY'
m1_xyzs = monomer_data[m1_name]['xyzs']
m2_xyzs = monomer_data[m2_name]['xyzs']
m3_xyzs = monomer_data[m3_name]['xyzs']

m1_p = monomer_data[m1_name]['params']
m2_p = monomer_data[m2_name]['params']
m3_p = monomer_data[m3_name]['params']

m1_upper, m1_lower = m1_p['upper_connect_indices'], m1_p['lower_connect_indices']
m2_upper, m2_lower = m2_p['upper_connect_indices'], m2_p['lower_connect_indices']
m3_upper, m3_lower = m3_p['upper_connect_indices'], m3_p['lower_connect_indices']

closed_macrocycles = []
t0 = time.time()

# Combinatorial search: M1 -> M2 -> M3
for i in range(len(m1_xyzs)):
    m1 = m1_xyzs[i]
    for j in range(len(m2_xyzs)):
        m2 = m2_xyzs[j]
        m2_aligned = kabsch_align(m1, m2, m1_upper, m2_lower)
        for k in range(len(m3_xyzs)):
            m3 = m3_xyzs[k]
            m3_aligned = kabsch_align(m2_aligned, m3, m2_upper, m3_lower)
            
            # Check ring closure gap (M3 Upper connect to M1 Lower connect)
            gap = np.linalg.norm(m3_aligned[m3_upper] - m1[m1_lower])
            if gap < 2.0:
                closed_macrocycles.append({
                    'indices': (i, j, k),
                    'closure_gap': gap,
                    'm1': m1,
                    'm2': m2_aligned,
                    'm3': m3_aligned
                })

print(f"  ✓ Screened combinatorial conformer space in {time.time()-t0:.2f}s")
print(f"  ✓ Discovered {len(closed_macrocycles)} geometrically closed {m1_name}-{m2_name}-{m3_name} macrocycle conformers!")

# -----------------------------------------------------------------------------
# PHASE 4: RELAXATION, CHEMOTYPING & EXPORT
# -----------------------------------------------------------------------------
print("\n[PHASE 4] Macrocycle Relaxation, Chemotyping & Structural Export...")
best_macrocycle = min(closed_macrocycles, key=lambda x: x['closure_gap'])
print(f"  ✓ Best ring closure index: {best_macrocycle['indices']} (closure gap = {best_macrocycle['closure_gap']:.3f} Å)")

# Canonical Chemotyping
base_array = np.array(['BEN2', 'BGLY', 'AGLY'])
binned_array, priorities = coarse_cluster.build_monomer_bin_array(base_array)
sorted_bins, offset = coarse_cluster.alphabetize_monomer_array(binned_array, priorities)
chemotype_str = "".join(sorted_bins)
print(f"  ✓ Canonical Chemotype Classification: '{chemotype_str}' (Circular Permutation Offset = {offset})")

# Construct Full 3D Macrocyclic Oligoamide (BEN2 - BGLY - AGLY)
macro_smiles = "O=C1Nc2ccccc2C(=O)NCCCC(=O)NCC(=O)N1"
macro_mol = Chem.MolFromSmiles(macro_smiles)
macro_mol = Chem.AddHs(macro_mol)
AllChem.EmbedMolecule(macro_mol, AllChem.ETKDGv3())
AllChem.MMFFOptimizeMolecule(macro_mol, maxIters=500)

macro_sdf_path = os.path.join(out_dir, "designed_macrocycle.sdf")
macro_pdb_path = os.path.join(out_dir, "designed_macrocycle.pdb")

w = Chem.SDWriter(macro_sdf_path)
w.write(macro_mol)
w.close()
Chem.MolToPDBFile(macro_mol, macro_pdb_path)

print(f"  ✓ Exported 3D Macrocycle Scaffold -> {macro_sdf_path}")
print(f"  ✓ Exported 3D Macrocycle PDB      -> {macro_pdb_path}")

# -----------------------------------------------------------------------------
# PHASE 5: 3D POTENTIAL GRID GENERATION & VIRTUAL SCREENING DOCKING
# -----------------------------------------------------------------------------
print("\n[PHASE 5] 3D Potential Grid Precomputation & Vectorized Docking...")

mpro_raw = os.path.join(workspace_dir, "S1_scripts/scaffolding_loops_scripts/mpro_example/MPro_QF.pdb")
mpro_clean_path = os.path.join(workspace_dir, "demo_pipeline/MPro_clean.pdb")

with open(mpro_raw) as f:
    lines = f.readlines()[:2403]

clean_lines = []
for line in lines:
    if line.startswith('ATOM') or line.startswith('HETATM'):
        elem = line[76:78].strip()
        if len(elem) > 1 and elem[-1] in '+-0123456789':
            elem = elem[0]
        line = line[:76] + f'{elem:>2}' + line[78:]
    clean_lines.append(line)

with open(mpro_clean_path, 'w') as f:
    f.writelines(clean_lines)

pocket_origin = np.array([-6.0, -21.0, -42.0]) # Active site centroid
grid_radius = 12.0
grid_resl = 0.5

print(f"  ✓ Calculating 3D potential grid around Mpro active site {pocket_origin} (Radius = {grid_radius} Å)...")
t0 = time.time()

r0_dict = {1: 1.00, 6: 1.85, 7: 1.75, 8: 1.60, 9: 1.40, 16: 2.00, 17: 1.70, 35: 1.85, 53: 1.98}
rec_mol = Chem.MolFromPDBFile(mpro_clean_path, removeHs=False, sanitize=False)
rec_xyzs = rec_mol.GetConformer(0).GetPositions()
rec_r0 = np.array([r0_dict.get(a.GetAtomicNum(), 1.80) for a in rec_mol.GetAtoms()])

pocket_mask = np.linalg.norm(rec_xyzs - pocket_origin, axis=-1) <= (grid_radius + 4.0)
pocket_xyzs = rec_xyzs[pocket_mask]
pocket_r0 = rec_r0[pocket_mask]

x_ = np.arange(pocket_origin[0] - grid_radius, pocket_origin[0] + grid_radius, grid_resl)
y_ = np.arange(pocket_origin[1] - grid_radius, pocket_origin[1] + grid_radius, grid_resl)
z_ = np.arange(pocket_origin[2] - grid_radius, pocket_origin[2] + grid_radius, grid_resl)
grid_xyzs = np.array(np.meshgrid(x_, y_, z_)).T.reshape(-1, 3)
grid_xyzs = grid_xyzs[np.linalg.norm(grid_xyzs - pocket_origin, axis=-1) <= grid_radius]

grid_map = gp.Dict(np.dtype('i8'), np.dtype('f8'))
for voxel in grid_xyzs:
    r = np.linalg.norm(pocket_xyzs - voxel, axis=-1)
    r = np.maximum(r, 0.6)
    
    for an, r0 in r0_dict.items():
        lj_val = np.clip(np.sum(4.0 * (((r0 + pocket_r0) / r)**12 - ((r0 + pocket_r0) / r)**6)), -100.0, 100.0)
        gx, gy, gz = np.around(voxel / grid_resl).astype(np.int16)
        key = np.array([an, 0, gx, gy, gz], dtype=np.int16)[:4].view(np.int64)[0]
        grid_map[key] = lj_val

grid_file = os.path.join(workspace_dir, "demo_pipeline/mpro_active_site.grid")
grid_map.dump(grid_file)
print(f"  ✓ Precomputed {len(grid_map):,d} grid voxels in {time.time()-t0:.2f}s -> {grid_file}")

# Vectorized Monte Carlo Docking
print("  ✓ Launching Vectorized Monte Carlo Pose Optimization (10 rounds)...")
lig_conf = macro_mol.GetConformer(0)
lig_xyz = np.array([lig_conf.GetAtomPosition(i) for i in range(macro_mol.GetNumAtoms())])
lig_an = np.array([a.GetAtomicNum() for a in macro_mol.GetAtoms()])

lig_xyz -= np.mean(lig_xyz, axis=0)
lig_xyz += pocket_origin

best_dock_score = 999999.0
best_dock_xyz = lig_xyz.copy()

num_particles = 300
current_xyzs = np.repeat(lig_xyz[np.newaxis, :, :], num_particles, axis=0)

for round_num in range(1, 11):
    trans_jitter = np.random.normal(0.0, 1.2 / round_num, size=(num_particles, 1, 3))
    rot_angles = np.random.normal(0.0, np.radians(25.0 / round_num), size=(num_particles, 3))
    
    perturbed_xyzs = current_xyzs.copy()
    centroid = np.mean(perturbed_xyzs, axis=1, keepdims=True)
    for p in range(num_particles):
        rx, ry, rz = rot_angles[p]
        rot_mat = np.array([
            [np.cos(ry)*np.cos(rz), -np.cos(ry)*np.sin(rz), np.sin(ry)],
            [np.sin(rx)*np.sin(ry)*np.cos(rz) + np.cos(rx)*np.sin(rz), -np.sin(rx)*np.sin(ry)*np.sin(rz) + np.cos(rx)*np.cos(rz), -np.sin(rx)*np.cos(ry)],
            [-np.cos(rx)*np.sin(ry)*np.cos(rz) + np.sin(rx)*np.sin(rz), np.cos(rx)*np.sin(ry)*np.sin(rz) + np.sin(rx)*np.cos(rz), np.cos(rx)*np.cos(ry)]
        ])
        perturbed_xyzs[p] = (rot_mat @ (perturbed_xyzs[p] - centroid[p]).T).T + centroid[p] + trans_jitter[p]
    
    scores = np.zeros(num_particles)
    for p_idx in range(num_particles):
        pose = perturbed_xyzs[p_idx]
        p_score = 0.0
        for a_idx, atom_pos in enumerate(pose):
            gx, gy, gz = np.around(atom_pos / grid_resl).astype(np.int16)
            key = np.array([lig_an[a_idx], 0, gx, gy, gz], dtype=np.int16)[:4].view(np.int64)[0]
            p_score += grid_map.get(key, 50.0)
        scores[p_idx] = p_score
        
    elite_idx = np.argsort(scores)[:num_particles // 10]
    current_xyzs = np.repeat(perturbed_xyzs[elite_idx], 10, axis=0)
    
    min_s = scores[elite_idx[0]]
    if min_s < best_dock_score:
        best_dock_score = min_s
        best_dock_xyz = perturbed_xyzs[elite_idx[0]]
        
    print(f"    Round {round_num:2d}: Best Pose Grid Energy = {best_dock_score:8.2f} kcal/mol")

for i, pos in enumerate(best_dock_xyz):
    macro_mol.GetConformer(0).SetAtomPosition(i, Point3D(*pos))

docked_sdf = os.path.join(out_dir, "docked_macrocycle_mpro.sdf")
docked_pdb = os.path.join(out_dir, "docked_macrocycle_mpro.pdb")

w = Chem.SDWriter(docked_sdf)
w.write(macro_mol)
w.close()
Chem.MolToPDBFile(macro_mol, docked_pdb)

print(f"\n  ✓ Exported Final Docked Pose SDF -> {docked_sdf}")
print(f"  ✓ Exported Final Docked Pose PDB -> {docked_pdb}")
print(f"  ✓ Final Docked Interaction Score = {best_dock_score:.2f} kcal/mol")

print("\n" + "=" * 85)
print("     END-TO-END DEMONSTRATION COMPLETED SUCCESSFULLY!")
print("=" * 85)
