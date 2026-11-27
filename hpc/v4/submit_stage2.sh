#!/bin/bash
# STAGE 2 of the 2026-11-27 rerun. Run only after Jared signs off on the
# stage-1 gates. Needs outputs_v4/diagnostic_v3/diagnostic_v3_encoder.pt.
set -euo pipefail
cd /storage/group/LiberalArts/default/jfe4_collab/GNN_forecast
# Prechecks: inputs patched and stage-1 gate outputs exist (Jared reviews
# their PASS/FAIL before running this script).
for f in data/processed/layer_defensive_alliances.csv \
         data/processed/layer_offensive_alliances.csv \
         outputs_v4/diagnostic_v3/diagnostic_v3_encoder.pt \
         outputs_v4/embeddedness_validation/validation_verdict.csv \
         outputs_v4/walk_forward/walk_forward_gnn_vs_primary.csv \
         outputs_v4/regime_shock_simulation/edge_recovery_gate.csv; do
  test -f "$f" || { echo "MISSING: $f (stage 1 incomplete)"; exit 1; }
done
j06=$(sbatch --parsable hpc/v4/06_train_gru.sh)
j07=$(sbatch --parsable hpc/v4/07_edge_sweep.sh)
j08a=$(sbatch --parsable hpc/v4/08_ensemble_uq.sh)
j08=$(sbatch --parsable --dependency=afterok:$j08a hpc/v4/08b_ensemble_aggregate.sh)
j09=$(sbatch --parsable --dependency=afterok:$j06 hpc/v4/09_forecast_joint.sh)
j10=$(sbatch --parsable --dependency=afterok:$j07:$j08:$j09 hpc/v4/10_figures.sh)
echo "stage2 jobs: gru=$j06 sweep=$j07 ensemble_array=$j08a ensemble_agg=$j08 forecast=$j09 figures=$j10"
