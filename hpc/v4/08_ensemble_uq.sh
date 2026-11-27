#!/bin/bash
#SBATCH --job-name=gnn_08_ensemble
#SBATCH --account=jfe4_cr_default
#SBATCH --partition=basic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-9
#SBATCH --output=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_08_ensemble_%A_%a.out
#SBATCH --error=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_08_ensemble_%A_%a.err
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
# One member per array task, two uncertainty sources (seed-stable and
# year-bootstrap). Aggregation runs in 08b_ensemble_aggregate.sh.
for RS in seed years; do
  python scripts/14_run_ensemble_uq.py --n-members 10 --member-ids "$SLURM_ARRAY_TASK_ID" \
      --resample "$RS" --num-epochs 200 --mode dyad --min-partner-degree 20 \
      --out-dir "outputs_v4/uncertainty_${RS}"
done
echo "Done: $(date)"
