#!/bin/bash
#SBATCH --job-name=gnn_14b_conflict_models
#SBATCH --account=jfe4_cr_default
#SBATCH --partition=basic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_14b_conflict_models_%j.out
#SBATCH --error=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_14b_conflict_models_%j.err
# Conflict forecast steps 1 and 3: export MID dyads (peacesciencer) and fit
# M0-M3 out of sample. Run after 14_conflict_features (afterok).
set -euo pipefail
cd /storage/group/LiberalArts/default/jfe4_collab/GNN_forecast
module load r/4.2.1
test -f data/processed/conflict_dyads.csv || Rscript scripts/24_export_conflict_dyads.R
CONFLICT_DIR=outputs_v4/conflict_forecast Rscript scripts/26_conflict_forecast_models.R 1990,1995,2000 5,10
echo "Done: $(date)"
