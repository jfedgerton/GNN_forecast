#!/bin/bash
#SBATCH --job-name=gnn_09_forecast
#SBATCH --account=jfe4_cr_default
#SBATCH --partition=basic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_09_forecast_%j.out
#SBATCH --error=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_09_forecast_%j.err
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
python scripts/15_run_edge_forecast.py --encoder outputs_v4/diagnostic_v3/diagnostic_v3_encoder.pt --gru outputs_v4/forecast/gru_weights.pt \
    --forecast-until 2040 --out-dir outputs_v4/forecast
python scripts/13_run_joint_intervention.py --encoder outputs_v4/diagnostic_v3/diagnostic_v3_encoder.pt --out-dir outputs_v4/joint_intervention
echo "Done: $(date)"
