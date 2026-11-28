#!/bin/bash
#SBATCH --account=jfe4_cr_default
#SBATCH --partition=basic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=gnn_16_set_select
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_16_set_select_%j.out
#SBATCH --error=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_16_set_select_%j.err
# Set-level interventions, step 1: greedy selection on member 0 (seed
# resample) from the top 200 single ties of the ranking (needs 12b output).
# NOT submitted; runs only after the GPT-audit fixes and the go/no-go run.
set -euo pipefail
cd /storage/group/LiberalArts/default/jfe4_collab/GNN_forecast
mkdir -p logs outputs_v4/set_interventions
set +u; source hpc/activate.sh; set -u
export PYTHONHASHSEED=123
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export PYTHONPATH=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/src:${PYTHONPATH:-}
echo "Start: $(date)  commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
RANK=outputs_v4/isolation_seed/isolation_ranking_summary.csv.gz
ENC=outputs_v4/uncertainty_seed/encoder_member0_seed123.pt
test -f "$RANK" || { echo "MISSING $RANK (run 12/12b first)"; exit 1; }
python scripts/27_set_interventions.py --mode select --encoder "$ENC" --gru-seed 123 \
    --ranking "$RANK" --pool 200 --k-max 10 --select-horizon 5 --window 0 \
    --focal 2,365,710,750 --tag member0 --out-dir outputs_v4/set_interventions
echo "Done: $(date)"
