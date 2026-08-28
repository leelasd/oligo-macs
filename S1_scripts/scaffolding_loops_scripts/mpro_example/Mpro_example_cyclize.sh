#!/bin/bash
#SBATCH -p medium
#SBATCH --mem=64g
#SBATCH -o run_cylizer.log

### This is an example bash script to run the cyclize stapler
### PYTHON is needed for a packages that are installed
### STAPLER is needed becuase there are imports from within that directory
PYTHON=/home/psalveso/miniconda3/envs/frag_hash/bin/python
STAPLER=/home/psalveso/git_repositories/macrocyclizer/run_cyclize_stapler_NCAA.py
FINALLINE=2403

# change these as needed
# DUMPSIZE needs to be num_subdirs in OUTPUT + 1. these should run from [0, DUMSIZE+1)
SCAFFOLDS=./_inputs/MPro/
OUTPUT=/net/scratch/psalveso/GALIGANDDOCK/Mpro/3rd_try/
# Hbonded
HASH=/net/scratch/psalveso/ncaa_hash_output/dimer_hashtables/hbond_4kcal_1A_15deg/
CART=1.0
ORI=15.0
DUMPSIZE=21

PHI=44.0
${PYTHON} ${STAPLER} \
-grid_clash_threshold 5 \
-phi ${PHI} \
-final_target_line ${FINALLINE} \
-scaffold_dir ${SCAFFOLDS} \
-chemical ${1}-${2} \
-hash_path ${HASH} \
-cart_resl ${CART} \
-ori_resl ${ORI} \
-output_dir ${OUTPUT} \
-subdirs ${DUMPSIZE} \
-size 2mers
