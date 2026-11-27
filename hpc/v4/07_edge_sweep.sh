#!/bin/bash
#SBATCH --job-name=gnn_07_sweep
#SBATCH --account=jfe4_cr_default
#SBATCH --partition=basic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_07_sweep_%j.out
#SBATCH --error=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_07_sweep_%j.err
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
python scripts/12_run_multi_focal_edge_sweep.py --encoder outputs_v4/diagnostic_v3/diagnostic_v3_encoder.pt --mode dyad --out-dir outputs_v4/multi_focal_edge
python scripts/12_run_multi_focal_edge_sweep.py --encoder outputs_v4/diagnostic_v3/diagnostic_v3_encoder.pt --mode partner_k \
    --symmetric-n-edges 5 --out-dir outputs_v4/multi_focal_edge_partner_k
echo "Done: $(date)"
