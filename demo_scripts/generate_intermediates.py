import os
import sys
import numpy as np
import h5py
import getpy as gp
import homog
import xbin

import rdkit
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms
from rdkit.Geometry import Point3D

workspace_dir = '/Users/leelasdodda/Codes/oligo-macs'
sys.path.insert(0, os.path.join(workspace_dir, 'S1_scripts/scaffold_gen_scripts'))
sys.path.insert(0, os.path.join(workspace_dir, 'S1_scripts/scaffolding_loops_scripts'))

import params
import coarse_cluster

def kabsch_align(ref_xyz, moving_xyz, ref_idx, moving_idx):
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

inter_dir = os.path.join(workspace_dir, 'demo_pipeline/intermediates')
os.makedirs(inter_dir, exist_ok=True)

# -----------------------------------------------------------------------------
# 1. STEP 1 INTERMEDIATES: Monomer Conformer Variations
# -----------------------------------------------------------------------------
for mname in ['AGLY', 'BGLY', 'BEN2']:
    with h5py.File(f'demo_pipeline/HDF5/{mname}.hdf5', 'r') as f:
        xyzs = f['xyzs'][:]
        energies = f['values'][:]
    
    p = params.residue_params[mname]
    mol = Chem.MolFromSmiles(p['smiles'])
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol)
    
    # Save top 10 conformers into a multi-model PDB
    pdb_path = os.path.join(inter_dir, f"step1_{mname}_ensemble.pdb")
    with open(pdb_path, 'w') as f:
        for model_idx in range(min(10, len(xyzs))):
            f.write(f"MODEL     {model_idx + 1:4d}\n")
            for a_idx, pos in enumerate(xyzs[model_idx]):
                atom = mol.GetAtomWithIdx(a_idx)
                elem = atom.GetSymbol()
                f.write(f"ATOM  {a_idx+1:5d} {elem:<4s} {mname[:3]:3s} A   1    {pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}  1.00 {energies[model_idx]:5.2f}          {elem:>2s}\n")
            f.write("ENDMDL\n")
    print(f"Saved Step 1 multi-model conformer ensemble -> {pdb_path}")

# -----------------------------------------------------------------------------
# 2. STEP 2 INTERMEDIATES: 6D SE(3) Transform Data
# -----------------------------------------------------------------------------
with h5py.File('demo_pipeline/HDF5/AGLY.hdf5', 'r') as f:
    agly_xyz = f['xyzs'][0] # first conformer
p_agly = params.residue_params['AGLY']
lower_idx = p_agly['lower_connect_indices']
upper_idx = p_agly['upper_connect_indices']

lower_stub = homog.hstub(agly_xyz[lower_idx[0]:lower_idx[0]+1], agly_xyz[lower_idx[1]:lower_idx[1]+1], agly_xyz[lower_idx[2]:lower_idx[2]+1])[0]
upper_stub = homog.hstub(agly_xyz[upper_idx[0]:upper_idx[0]+1], agly_xyz[upper_idx[1]:upper_idx[1]+1], agly_xyz[upper_idx[2]:upper_idx[2]+1])[0]
rt_nc = np.linalg.inv(lower_stub) @ upper_stub

binner = xbin.XformBinner(cart_resl=1.0, ori_resl=15.0, cart_bound=512.0)
bin_key = binner.get_bin_index(rt_nc[np.newaxis, ...])[0]

with open(os.path.join(inter_dir, "step2_6D_transform_sample.txt"), 'w') as f:
    f.write("=== STEP 2: 6D RIGID BODY TRANSFORMATION MATRIX & HASH ===\n")
    f.write(f"Monomer: AGLY (Conformer 0)\n\n")
    f.write("N-terminal Coordinate Stub T_lower (4x4 Homogeneous Matrix):\n")
    f.write(str(np.round(lower_stub, 4)) + "\n\n")
    f.write("C-terminal Coordinate Stub T_upper (4x4 Homogeneous Matrix):\n")
    f.write(str(np.round(upper_stub, 4)) + "\n\n")
    f.write("Relative 6D Transformation Matrix RT_NC = (T_lower^-1 @ T_upper):\n")
    f.write(str(np.round(rt_nc, 4)) + "\n\n")
    f.write(f"Cartesian Translation Vector: [dx={rt_nc[0,3]:.3f}, dy={rt_nc[1,3]:.3f}, dz={rt_nc[2,3]:.3f}] Angstroms\n")
    f.write(f"Span Distance: {np.linalg.norm(rt_nc[:3, 3]):.3f} Angstroms\n")
    f.write(f"Discretized 64-bit Hash Key: {bin_key} (Stored in getpy.Dict)\n")

# -----------------------------------------------------------------------------
# 3. STEP 3 INTERMEDIATES: 3-Mer Splicing & Ring Closure
# -----------------------------------------------------------------------------
with h5py.File('demo_pipeline/HDF5/AGLY.hdf5', 'r') as f: agly_xyz = f['xyzs'][:]
with h5py.File('demo_pipeline/HDF5/BGLY.hdf5', 'r') as f: bgly_xyz = f['xyzs'][:]
with h5py.File('demo_pipeline/HDF5/BEN2.hdf5', 'r') as f: ben2_xyz = f['xyzs'][:]

p_ben2 = params.residue_params['BEN2']
p_bgly = params.residue_params['BGLY']
p_agly = params.residue_params['AGLY']

# Best closure: BEN2 conf 21, BGLY conf 497, AGLY conf 104
m1 = ben2_xyz[21]
m2 = bgly_xyz[497]
m3 = agly_xyz[104]

m2_aligned = kabsch_align(m1, m2, p_ben2['upper_connect_indices'], p_bgly['lower_connect_indices'])
m3_aligned = kabsch_align(m2_aligned, m3, p_bgly['upper_connect_indices'], p_agly['lower_connect_indices'])

closure_gap = np.linalg.norm(m3_aligned[p_agly['upper_connect_indices']] - m1[p_ben2['lower_connect_indices']])

# Export open spliced fragments
open_chain_pdb = os.path.join(inter_dir, "step3_spliced_3mer_ring_closure.pdb")
with open(open_chain_pdb, 'w') as f:
    atom_id = 1
    # Residue 1: BEN2
    for pos in m1:
        f.write(f"ATOM  {atom_id:5d}  CA  BEN A   1    {pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}  1.00 10.00           C\n")
        atom_id += 1
    f.write("TER\n")
    # Residue 2: BGLY
    for pos in m2_aligned:
        f.write(f"ATOM  {atom_id:5d}  CA  BGL B   2    {pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}  1.00 20.00           C\n")
        atom_id += 1
    f.write("TER\n")
    # Residue 3: AGLY
    for pos in m3_aligned:
        f.write(f"ATOM  {atom_id:5d}  CA  AGL C   3    {pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}  1.00 30.00           C\n")
        atom_id += 1
    f.write("END\n")

# -----------------------------------------------------------------------------
# 4. STEP 5 INTERMEDIATES: The 300 Swarm Poses at Rounds 0, 5, and 10
# -----------------------------------------------------------------------------
pocket_origin = np.array([-6.0, -21.0, -42.0])
grid_resl = 0.5
grid_file = os.path.join(workspace_dir, "demo_pipeline/mpro_active_site.grid")
grid_map = gp.Dict(np.dtype('i8'), np.dtype('f8'))
grid_map.load(grid_file)

macro_mol = Chem.MolFromMolFile("demo_pipeline/output/designed_macrocycle.sdf", removeHs=False)
lig_conf = macro_mol.GetConformer(0)
lig_xyz = np.array([lig_conf.GetAtomPosition(i) for i in range(macro_mol.GetNumAtoms())])
lig_an = np.array([a.GetAtomicNum() for a in macro_mol.GetAtoms()])

# Center into pocket
lig_xyz -= np.mean(lig_xyz, axis=0)
lig_xyz += pocket_origin

num_particles = 300
current_xyzs = np.repeat(lig_xyz[np.newaxis, :, :], num_particles, axis=0)

# Save Round 0 (Initial random swarm cloud in pocket)
# Add initial random dispersal (+- 3.5 A, +- 180 deg)
init_trans = np.random.uniform(-3.5, 3.5, size=(num_particles, 1, 3))
init_rot = np.random.uniform(-np.pi, np.pi, size=(num_particles, 3))
round_0_poses = np.zeros_like(current_xyzs)
for p in range(num_particles):
    rx, ry, rz = init_rot[p]
    rot_mat = np.array([
        [np.cos(ry)*np.cos(rz), -np.cos(ry)*np.sin(rz), np.sin(ry)],
        [np.sin(rx)*np.sin(ry)*np.cos(rz) + np.cos(rx)*np.sin(rz), -np.sin(rx)*np.sin(ry)*np.sin(rz) + np.cos(rx)*np.cos(rz), -np.sin(rx)*np.cos(ry)],
        [-np.cos(rx)*np.sin(ry)*np.cos(rz) + np.sin(rx)*np.sin(rz), np.cos(rx)*np.sin(ry)*np.sin(rz) + np.sin(rx)*np.cos(rz), np.cos(rx)*np.cos(ry)]
    ])
    round_0_poses[p] = (rot_mat @ (current_xyzs[p] - pocket_origin).T).T + pocket_origin + init_trans[p]

current_xyzs = round_0_poses.copy()

def save_swarm_pdb(poses, filename):
    with open(filename, 'w') as f:
        for p_idx in range(len(poses)):
            f.write(f"MODEL     {p_idx + 1:4d}\n")
            for a_idx, pos in enumerate(poses[p_idx]):
                atom = macro_mol.GetAtomWithIdx(a_idx)
                elem = atom.GetSymbol()
                f.write(f"ATOM  {a_idx+1:5d} {elem:<4s} MAC X   1    {pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}  1.00 50.00          {elem:>2s}\n")
            f.write("ENDMDL\n")

save_swarm_pdb(round_0_poses, os.path.join(inter_dir, "step5_swarm_round_0_initial.pdb"))

# Run optimization to round 5 and round 10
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
    
    if round_num == 5:
        save_swarm_pdb(current_xyzs, os.path.join(inter_dir, "step5_swarm_round_5_converging.pdb"))
    if round_num == 10:
        save_swarm_pdb(current_xyzs, os.path.join(inter_dir, "step5_swarm_round_10_converged.pdb"))

# Create full complex PDB: Mpro target protein + final docked macrocycle
with open("demo_pipeline/MPro_clean.pdb") as f:
    mpro_lines = [l for l in f.readlines() if l.startswith("ATOM") or l.startswith("HETATM")]

complex_pdb = os.path.join(inter_dir, "step5_docked_complex_mpro_with_macrocycle.pdb")
with open(complex_pdb, 'w') as f:
    f.writelines(mpro_lines)
    f.write("TER\n")
    best_pose = current_xyzs[0]
    for a_idx, pos in enumerate(best_pose):
        atom = macro_mol.GetAtomWithIdx(a_idx)
        elem = atom.GetSymbol()
        f.write(f"HETATM{2500+a_idx:5d} {elem:<4s} MAC Z 999    {pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}  1.00 20.00          {elem:>2s}\n")
    f.write("END\n")

print(f"Saved full docked complex PDB -> {complex_pdb}")
