#!/bin/bash
#SBATCH --job-name=gnn_04_walkfwd
#SBATCH --account=jfe4_cr_default
#SBATCH --partition=basic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_04_walkfwd_%j.out
#SBATCH --error=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_04_walkfwd_%j.err
# Part of the 2026-11-27 fix rerun. Writes only to outputs_v4/ (and, for
# 00_patch_inputs, adds two alliance CSVs + fills lat/lon with a backup).
set -euo pipefail
cd /storage/group/LiberalArts/default/jfe4_collab/GNN_forecast
mkdir -p logs outputs_v4
source hpc/activate.sh
export PYTHONHASHSEED=123
export PYTHONPATH=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/src:${PYTHONPATH:-}
echo "Start: $(date)  commit: $(git rev-parse --short HEAD)"
python scripts/08_run_walk_forward.py \
    --split-years 1985 1990 1995 2000 2005 --horizons 5 10 15 20 \
    --encoder-epochs 200 --gru-epochs 200 --out-dir outputs_v4/walk_forward
# GATE: GNN vs persistence / degree / common-neighbour baselines, same AUC sample
python scripts/08b_walk_forward_baselines.py \
    --split-years 1985 1990 1995 2000 2005 --horizons 5 10 15 20 \
    --gnn-backtest outputs_v4/walk_forward/walk_forward_backtest.csv --out-dir outputs_v4/walk_forward
echo "Done: $(date)"
