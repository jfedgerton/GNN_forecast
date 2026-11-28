#!/bin/bash
#SBATCH --job-name=gnn_12b_iso_agg
#SBATCH --account=jfe4_cr_default
#SBATCH --partition=basic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_12b_iso_agg_%j.out
#SBATCH --error=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_12b_iso_agg_%j.err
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
for RS in seed years; do
  python scripts/19_aggregate_isolation_ranking.py --in-dir "outputs_v4/isolation_${RS}" \
      --resample "$RS" --n-members 10 --rank-horizons 5,10 --primary-i 4 --top-k 20 \
      --fdr-q 0.05 --cow-membership data/processed/cow_state_membership.csv
done
echo "Done: $(date)"
