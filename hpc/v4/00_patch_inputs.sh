#!/bin/bash
#SBATCH --job-name=gnn_00_patch
#SBATCH --account=jfe4_cr_default
#SBATCH --partition=basic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_00_patch_%j.out
#SBATCH --error=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/logs/v4_00_patch_%j.err
# Part of the 2026-11-27 fix rerun. Writes only to outputs_v4/ (and, for
# 00_patch_inputs, adds two alliance CSVs + fills lat/lon with a backup).
set -euo pipefail
cd /storage/group/LiberalArts/default/jfe4_collab/GNN_forecast
mkdir -p logs outputs_v4
set +u; source hpc/activate.sh; set -u
export PYTHONHASHSEED=123
export PYTHONPATH=/storage/group/LiberalArts/default/jfe4_collab/GNN_forecast/src:${PYTHONPATH:-}
echo "Start: $(date)  commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
# R: activate.sh loads r/4.3.1, whose library has no peacesciencer on Roar
# (job 57770678 failed on this, 2026-11-28). peacesciencer 1.2.0 and the
# tidyverse packages are in the r/4.2.1 user library, so switch for this job.
module load r/4.2.1
# Prechecks (re-audit): R packages new enough for cow_capitals stdate/enddate
Rscript -e 'stopifnot(packageVersion("peacesciencer") >= "1.2.0"); library(tidyr); library(dplyr); library(readr); print(max(peacesciencer::cow_capitals$enddate, na.rm = TRUE))'
# Inspect an existing backup before trusting it (Round-1 02b wrote before backing up)
if [ -f data/processed/node_features_pre_latlon.csv ]; then
  echo "NOTE: node_features_pre_latlon.csv already exists; it is kept. Confirm it is the original."
fi
# Fill lat/lon in node_features.csv (backup -> node_features_pre_latlon.csv)
Rscript scripts/02b_patch_capital_coords.R data/processed/node_features.csv
# Write the two separate ATOP alliance layers (03 never ran with them on Roar)
Rscript scripts/03b_export_alliance_layers.R
ls -l data/processed/layer_defensive_alliances.csv data/processed/layer_offensive_alliances.csv
echo "Done: $(date)"
