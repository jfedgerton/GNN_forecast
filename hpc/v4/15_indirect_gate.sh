#!/bin/bash
#SBATCH --job-name=gnn_15_indirect_gate
#SBATCH --account=jfe4_cr_default
#SBATCH --partition=basic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --array=0-5
#SBATCH --output=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_15_indirect_gate_%A_%a.out
#SBATCH --error=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_15_indirect_gate_%A_%a.err
# Pre-registered indirect-effects gate (docs/INDIRECT_GATE_PREREG.md + amendment).
# 6 array tasks x 5 reps = reps 0-29 (seeds 123-152). Aggregate afterwards with
#   python scripts/23_run_indirect_gate.py --aggregate-only --out-dir outputs_v4/indirect_gate
set -euo pipefail
cd /storage/group/LiberalArts/default/jfe4_collab/GNN_forecast
mkdir -p logs outputs_v4/indirect_gate
set +u; source hpc/activate.sh; set -u
export PYTHONHASHSEED=123
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export PYTHONPATH=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/src:${PYTHONPATH:-}
K=$SLURM_ARRAY_TASK_ID
REPS=$(seq -s, $((K*5)) $((K*5+4)))
echo "Start: $(date)  reps $REPS  commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
python scripts/23_run_indirect_gate.py --rep-ids "$REPS" --out-dir outputs_v4/indirect_gate
echo "Done: $(date)"
