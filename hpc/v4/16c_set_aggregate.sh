#!/bin/bash
#SBATCH --account=jfe4_cr_default
#SBATCH --partition=basic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=gnn_16c_set_agg
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_16c_set_agg_%j.out
#SBATCH --error=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_16c_set_agg_%j.err
# Set-level interventions, step 3: ensemble summary (member0 chose the
# greedy sets, so it is left out of the greedy *_eval columns). NOT submitted.
set -euo pipefail
cd /storage/group/LiberalArts/default/jfe4_collab/GNN_forecast
mkdir -p logs outputs_v4/set_interventions
set +u; source hpc/activate.sh; set -u
export PYTHONHASHSEED=123
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export PYTHONPATH=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/src:${PYTHONPATH:-}
echo "Start: $(date)  commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
python scripts/28_aggregate_set_interventions.py --in-dir outputs_v4/set_interventions \
    --n-members 10 --selected-on member0 --min-members 5
echo "Done: $(date)"
