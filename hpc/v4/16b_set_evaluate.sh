#!/bin/bash
#SBATCH --account=jfe4_cr_default
#SBATCH --partition=basic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=gnn_16b_set_eval
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-9
#SBATCH --output=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_16b_set_eval_%A_%a.out
#SBATCH --error=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_16b_set_eval_%A_%a.err
# Set-level interventions, step 2: blocs, matched random sets (200 per bloc,
# 50 with interactions) and the greedy sets from 16, on every member.
# NOT submitted.
set -euo pipefail
cd /storage/group/LiberalArts/default/jfe4_collab/GNN_forecast
mkdir -p logs outputs_v4/set_interventions
set +u; source hpc/activate.sh; set -u
export PYTHONHASHSEED=123
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export PYTHONPATH=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/src:${PYTHONPATH:-}
echo "Start: $(date)  commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
I=$SLURM_ARRAY_TASK_ID
S=$((123 + I))
ENC="outputs_v4/uncertainty_seed/encoder_member${I}_seed${S}.pt"
test -f "$ENC" || { echo "MISSING $ENC"; exit 1; }
G=outputs_v4/set_interventions/greedy_sets.csv
GA=""; test -f "$G" && GA="--greedy-sets $G"
python scripts/27_set_interventions.py --mode evaluate --encoder "$ENC" --gru-seed "$S" \
    --horizons 0,1,5,10 --window 0 --n-random 200 --n-random-interaction 50 $GA \
    --focal 2,365,710,750 --tag "member${I}" --out-dir outputs_v4/set_interventions
echo "Done: $(date)"
