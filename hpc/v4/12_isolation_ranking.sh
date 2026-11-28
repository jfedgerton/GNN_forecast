#!/bin/bash
#SBATCH --job-name=gnn_12_iso_rank
#SBATCH --account=jfe4_cr_default
#SBATCH --partition=basic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-9
#SBATCH --output=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_12_iso_rank_%A_%a.out
#SBATCH --error=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_12_iso_rank_%A_%a.err
# Isolation ranking sweep, one ensemble member per array task, for both
# uncertainty sources. Uses the member encoders written by 08_ensemble_uq.sh
# (outputs_v4/uncertainty_{seed,years}/encoder_member{i}_seed{123+i}.pt);
# trains each member's GRU here with the member seed.
set -euo pipefail
cd /storage/group/LiberalArts/default/jfe4_collab/GNN_forecast
mkdir -p logs outputs_v4
set +u; source hpc/activate.sh; set -u
python -c 'import torch, networkx, scipy, pandas, matplotlib' || { echo 'missing python deps in venv'; exit 1; }
export PYTHONHASHSEED=123
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export PYTHONPATH=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/src:${PYTHONPATH:-}
echo "Start: $(date)  commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
I=$SLURM_ARRAY_TASK_ID
S=$((123 + I))
for RS in seed years; do
  ENC="outputs_v4/uncertainty_${RS}/encoder_member${I}_seed${S}.pt"
  test -f "$ENC" || { echo "MISSING $ENC"; exit 1; }
  python scripts/18_run_isolation_ranking.py --encoder "$ENC" --gru-seed "$S" --gru-epochs 200 \
      --focal 2,365,710,750 --windows 0,2,4 --horizons 1,2,3,5,7,10 \
      --n-shared 500 --n-random 500 --candidate-seed 123 --threads 4 \
      --tag "member${I}" --out-dir "outputs_v4/isolation_${RS}"
done
echo "Done: $(date)"
