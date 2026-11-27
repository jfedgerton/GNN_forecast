#!/bin/bash
# STAGE 1 of the 2026-11-27 rerun. DO NOT RUN without Jared's go-ahead.
# Inputs patch -> before-validation; inputs patch -> new encoder ->
# after-validation; walk-forward + baselines; planted-edge SBM.
# Stops here so Jared can review the two gates (validation, baselines)
# before stage 2. Submits with --dependency=afterok; cancels nothing.
set -euo pipefail
cd /storage/group/LiberalArts/default/jfe4_collab/GNN_forecast
# The venv lives on scratch, which is purged after ~30 days unused.
test -x /scratch/jfe4/GNN_forecast/.venv/bin/python || { echo "venv missing on scratch; rebuild before submitting"; exit 1; }
mkdir -p logs
j00=$(sbatch --parsable hpc/v4/00_patch_inputs.sh)
j01=$(sbatch --parsable --dependency=afterok:$j00 hpc/v4/01_validate_before.sh)
j02=$(sbatch --parsable --dependency=afterok:$j00 hpc/v4/02_diagnostic.sh)
j03=$(sbatch --parsable --dependency=afterok:$j02 hpc/v4/03_validate_after.sh)
j04=$(sbatch --parsable --dependency=afterok:$j00 hpc/v4/04_walk_forward.sh)
j05=$(sbatch --parsable hpc/v4/05_planted_edge.sh)
echo "stage1 jobs: patch=$j00 before=$j01 diag=$j02 after=$j03 walkfwd=$j04 planted=$j05"
