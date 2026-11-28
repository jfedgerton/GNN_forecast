#!/bin/bash
#SBATCH --job-name=gnn_14_conflict_feat
#SBATCH --account=jfe4_cr_default
#SBATCH --partition=basic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --array=0-2
#SBATCH --output=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_14_conflict_feat_%A_%a.out
#SBATCH --error=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_14_conflict_feat_%A_%a.err
# Conflict forecast step 2 (Jared 2026-11-28): per-split encoder + GRU trained
# only on years <= split, then dyadic embedding features. Array: 1990, 1995, 2000.
set -euo pipefail
cd /storage/group/LiberalArts/default/jfe4_collab/GNN_forecast
mkdir -p logs outputs_v4/conflict_forecast
set +u; source hpc/activate.sh; set -u
export PYTHONHASHSEED=123
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export PYTHONPATH=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/src:${PYTHONPATH:-}
SPLITS=(1990 1995 2000)
S=${SPLITS[$SLURM_ARRAY_TASK_ID]}
echo "Start: $(date)  split $S  commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
python scripts/25_conflict_embedding_features.py --split "$S" --horizons 5,10 --lookback 20 \
    --encoder-epochs 200 --gru-epochs 200 --out-dir outputs_v4/conflict_forecast
echo "Done: $(date)"
