#!/bin/bash
#SBATCH --job-name=gnn_08b_ens_agg
#SBATCH --account=jfe4_cr_default
#SBATCH --partition=basic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_08b_ens_agg_%j.out
#SBATCH --error=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_08b_ens_agg_%j.err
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
for RS in seed years; do
  python scripts/14_run_ensemble_uq.py --n-members 10 --aggregate-only \
      --resample "$RS" --mode dyad --min-partner-degree 20 --fdr-q 0.05 \
      --out-dir "outputs_v4/uncertainty_${RS}"
done
echo "Done: $(date)"
