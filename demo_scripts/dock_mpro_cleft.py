import os
import sys
import numpy as np
import h5py
import getpy as gp
import rdkit
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

workspace_dir = '/Users/leelasdodda/Codes/oligo-macs'
inter_dir = os.path.join(workspace_dir, 'demo_pipeline/intermediates')
out_dir = os.path.join(workspace_dir, 'demo_pipeline/output')

# 1. Target PDB info
mpro_raw = os.path.join(workspace_dir, "S1_scripts/scaffolding_loops_scripts/mpro_example/MPro_QF.pdb")
with open(mpro_raw) as f:
    lines = f.readlines()

# Protein lines (Chain A, residues 1-304, lines 1 to 2403)
protein_lines = lines[:2403]
clean_protein_lines = []
for line in protein_lines:
    if line.startswith('ATOM') or line.startswith('HETATM'):
        elem = line[76:78].strip()
        if len(elem) > 1 and elem[-1] in '+-0123456789':
            elem = elem[0]
        line = line[:76] + f'{elem:>2}' + line[78:]
    clean_protein_lines.append(line)

# Substrate QF coordinates (Chain B)
qf_coords = []
for l in lines[2403:]:
    if l.startswith('ATOM') and l[21] == 'B':
        qf_coords.append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
qf_center = np.mean(qf_coords, axis=0) # [-4.72, -21.99, -41.41]
print(f"Exact Mpro Substrate (QF) Active Site Centroid: {np.round(qf_center, 3)}")

# 2. Extract pocket atoms within 10.0 A of the active site centroid
rec_atoms = []
rec_xyzs = []
rec_r0 = []
r0_dict = {1: 1.00, 6: 1.85, 7: 1.75, 8: 1.60, 9: 1.40, 16: 2.00}

for l in clean_protein_lines:
    if l.startswith('ATOM'):
        pos = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
        if np.linalg.norm(pos - qf_center) <= 10.0:
            elem = l[76:78].strip().upper()
            an = {'H':1, 'C':6, 'N':7, 'O':8, 'S':16}.get(elem, 6)
            rec_atoms.append(an)
            rec_xyzs.append(pos)
            rec_r0.append(r0_dict.get(an, 1.80))

rec_xyzs = np.array(rec_xyzs)
rec_r0 = np.array(rec_r0)
print(f"Number of active site pocket atoms within 10.0 A: {len(rec_xyzs)}")

# 3. Load Macrocycle
macro_mol = Chem.MolFromMolFile(os.path.join(out_dir, "designed_macrocycle.sdf"), removeHs=False)
lig_conf = macro_mol.GetConformer(0)
lig_xyz = np.array([lig_conf.GetAtomPosition(i) for i in range(macro_mol.GetNumAtoms())])
lig_an = np.array([a.GetAtomicNum() for a in macro_mol.GetAtoms()])
lig_r0 = np.array([r0_dict.get(an, 1.80) for an in lig_an])

# Center macrocycle directly on the QF substrate centroid
lig_xyz -= np.mean(lig_xyz, axis=0)
lig_xyz += qf_center

# 4. Lennard-Jones Energy Evaluation Function (Standard 12-6 with attractive well)
def evaluate_interaction_energy(pose_xyz):
    # pose_xyz: (N_lig, 3)
    # rec_xyzs: (N_rec, 3)
    dists = np.linalg.norm(pose_xyz[:, None, :] - rec_xyzs[None, :, :], axis=-1) # (N_lig, N_rec)
    r_sum = lig_r0[:, None] + rec_r0[None, :] # vdW radii sum
    
    # Avoid zero division
    dists = np.maximum(dists, 0.8)
    ratio = r_sum / dists
    
    # Standard Lennard-Jones: 4 * eps * [ (r0/r)^12 - (r0/r)^6 ]
    # eps ~ 0.15 kcal/mol
    lj_matrix = 0.15 * (ratio**12 - 2.0 * ratio**6)
    
    # Clip extreme clashes for gradient stability
    lj_matrix = np.clip(lj_matrix, -1.0, 50.0)
    
    # Distance restraint to keep centroid inside the pocket cleft (< 3.0 A from QF center)
    pose_cen = np.mean(pose_xyz, axis=0)
    cleft_dist = np.linalg.norm(pose_cen - qf_center)
    restraint = 10.0 * max(0.0, cleft_dist - 2.5)**2
    
    return np.sum(lj_matrix) + restraint

# 5. Vectorized Monte Carlo Swarm Search in Catalytic Cleft
num_particles = 300
num_rounds = 20

# Initialize particles clustered inside the active site
current_poses = np.repeat(lig_xyz[np.newaxis, :, :], num_particles, axis=0)

# Random initial orientations inside pocket
for p in range(num_particles):
    rot_angles = np.random.uniform(-np.pi, np.pi, size=3)
    rx, ry, rz = rot_angles
    rot_mat = np.array([
        [np.cos(ry)*np.cos(rz), -np.cos(ry)*np.sin(rz), np.sin(ry)],
        [np.sin(rx)*np.sin(ry)*np.cos(rz) + np.cos(rx)*np.sin(rz), -np.sin(rx)*np.sin(ry)*np.sin(rz) + np.cos(rx)*np.cos(rz), -np.sin(rx)*np.cos(ry)],
        [-np.cos(rx)*np.sin(ry)*np.cos(rz) + np.sin(rx)*np.sin(rz), np.cos(rx)*np.sin(ry)*np.sin(rz) + np.sin(rx)*np.cos(rz), np.cos(rx)*np.cos(ry)]
    ])
    trans = np.random.normal(0.0, 1.2, size=(1, 3))
    current_poses[p] = (rot_mat @ (current_poses[p] - qf_center).T).T + qf_center + trans

print("\nStarting Swarm Monte Carlo Optimization inside Mpro Catalytic Cleft...")

best_overall_score = 99999.0
best_overall_pose = None

for r in range(1, num_rounds + 1):
    temp = 1.0 / r
    scores = np.zeros(num_particles)
    
    for p in range(num_particles):
        scores[p] = evaluate_interaction_energy(current_poses[p])
        
    elite_idx = np.argsort(scores)[:num_particles // 10]
    best_r_score = scores[elite_idx[0]]
    
    if best_r_score < best_overall_score:
        best_overall_score = best_r_score
        best_overall_pose = current_poses[elite_idx[0]].copy()
        
    print(f"  Round {r:2d}: Best Pocket Interaction Energy = {best_overall_score:7.2f} kcal/mol (Centroid dist to QF = {np.linalg.norm(np.mean(best_overall_pose, axis=0) - qf_center):.2f} A)")
    
    # Perturb elite poses for next round
    current_poses = np.repeat(current_poses[elite_idx], 10, axis=0)
    for p in range(num_particles):
        rot_angles = np.random.normal(0.0, np.radians(20.0 * temp), size=3)
        rx, ry, rz = rot_angles
        rot_mat = np.array([
            [np.cos(ry)*np.cos(rz), -np.cos(ry)*np.sin(rz), np.sin(ry)],
            [np.sin(rx)*np.sin(ry)*np.cos(rz) + np.cos(rx)*np.sin(rz), -np.sin(rx)*np.sin(ry)*np.sin(rz) + np.cos(rx)*np.cos(rz), -np.sin(rx)*np.cos(ry)],
            [-np.cos(rx)*np.sin(ry)*np.cos(rz) + np.sin(rx)*np.sin(rz), np.cos(rx)*np.sin(ry)*np.sin(rz) + np.sin(rx)*np.cos(rz), np.cos(rx)*np.cos(ry)]
        ])
        trans = np.random.normal(0.0, 0.8 * temp, size=(1, 3))
        cen = np.mean(current_poses[p], axis=0)
        current_poses[p] = (rot_mat @ (current_poses[p] - cen).T).T + cen + trans

# 6. Save docked macrocycle
for i, pos in enumerate(best_overall_pose):
    macro_mol.GetConformer(0).SetAtomPosition(i, Point3D(*pos))

docked_sdf = os.path.join(out_dir, "docked_macrocycle_mpro.sdf")
docked_pdb = os.path.join(out_dir, "docked_macrocycle_mpro.pdb")
complex_pdb = os.path.join(inter_dir, "step5_docked_complex_mpro_with_macrocycle.pdb")

w = Chem.SDWriter(docked_sdf)
w.write(macro_mol)
w.close()
Chem.MolToPDBFile(macro_mol, docked_pdb)

with open(complex_pdb, 'w') as f:
    f.writelines(clean_protein_lines)
    f.write("TER\n")
    for a_idx, pos in enumerate(best_overall_pose):
        atom = macro_mol.GetAtomWithIdx(a_idx)
        elem = atom.GetSymbol()
        f.write(f"HETATM{2500+a_idx:5d} {elem:<4s} MAC Z 999    {pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}  1.00 20.00          {elem:>2s}\n")
    f.write("END\n")

print(f"\n✓ Successfully docked macrocycle into Mpro catalytic pocket!")
print(f"✓ Saved docked complex -> {complex_pdb}")
print(f"✓ Final Centroid: {np.round(np.mean(best_overall_pose, axis=0), 3)} (within {np.linalg.norm(np.mean(best_overall_pose, axis=0) - qf_center):.2f} A of substrate QF)")
