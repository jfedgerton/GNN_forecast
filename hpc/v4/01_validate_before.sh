#!/bin/bash
#SBATCH --job-name=gnn_01_val_before
#SBATCH --account=jfe4_cr_default
#SBATCH --partition=basic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_01_val_before_%j.out
#SBATCH --error=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_01_val_before_%j.err
# Part of the 2026-11-27 fix rerun. Writes only to outputs_v4/ (and, for
# 00_patch_inputs, adds two alliance CSVs + fills lat/lon with a backup).
set -euo pipefail
cd /storage/group/LiberalArts/default/jfe4_collab/GNN_forecast
mkdir -p logs outputs_v4
set +u; source hpc/activate.sh; set -u
python -c 'import torch, networkx, scipy, pandas' || { echo 'missing python deps in venv'; exit 1; }
export PYTHONHASHSEED=123
export PYTHONPATH=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/src:${PYTHONPATH:-}
echo "Start: $(date)  commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
# "Before" face-validity score of the May 2026 encoder, rebuilt the
# pre-fix way (one-way edges, duplicated alliance layer, lat/lon = 0).
python scripts/17_validate_embeddedness.py \
    --encoder outputs/diagnostic_v3/diagnostic_v3_encoder.pt \
    --legacy-graph \
    --out-dir outputs_v4/embeddedness_validation_before
echo "Done: $(date)"
