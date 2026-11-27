#!/bin/bash
# STAGE 2 of the 2026-11-27 rerun. Run only after Jared signs off on the
# stage-1 gates. Needs outputs_v4/diagnostic_v3/diagnostic_v3_encoder.pt.
set -euo pipefail
cd /storage/group/LiberalArts/default/jfe4_collab/GNN_forecast
test -f outputs_v4/diagnostic_v3/diagnostic_v3_encoder.pt
j06=$(sbatch --parsable hpc/v4/06_train_gru.sh)
j07=$(sbatch --parsable hpc/v4/07_edge_sweep.sh)
j08=$(sbatch --parsable hpc/v4/08_ensemble_uq.sh)
j09=$(sbatch --parsable --dependency=afterok:$j06 hpc/v4/09_forecast_joint.sh)
j10=$(sbatch --parsable --dependency=afterok:$j07:$j08:$j09 hpc/v4/10_figures.sh)
echo "stage2 jobs: gru=$j06 sweep=$j07 ensemble=$j08 forecast=$j09 figures=$j10"
