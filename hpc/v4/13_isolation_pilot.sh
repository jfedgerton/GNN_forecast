#!/bin/bash
#SBATCH --job-name=gnn_13_iso_pilot
#SBATCH --account=jfe4_cr_default
#SBATCH --partition=basic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=18:00:00
#SBATCH --output=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_13_iso_pilot_%j.out
#SBATCH --error=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_13_iso_pilot_%j.err
# Pilot sanity checks for the isolation ranking (Jared 2026-11-28): do big
# edits to USA/RUS/CHN/IND's own ties move embeddedness the expected way on
# every measure, monotonically? Needs only the stage-1 encoder; trains a
# GRU here (seed 123). Writes only to outputs_v4/isolation_pilot.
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
ENC=outputs_v4/diagnostic_v3/diagnostic_v3_encoder.pt
test -f "$ENC" || { echo "MISSING $ENC (run 02_diagnostic first)"; exit 1; }
python scripts/21_pilot_isolation_sanity.py --encoder "$ENC" --gru-seed 123 --gru-epochs 200 \
    --focal 2,365,710,750 --windows 0,4 --horizons 0,1,5,10 --n-draws 10 \
    --tag main --out-dir outputs_v4/isolation_pilot
echo "Done: $(date)"
