#!/bin/bash
# STAGE 3 (2026-11-28): isolation ranking. Needs the stage-2 ensemble
# encoders. Usage:
#   bash hpc/v4/submit_stage3.sh            # encoders already on disk
#   bash hpc/v4/submit_stage3.sh <jobid>    # wait for the stage-2 ensemble array (afterok)
# Submits with --dependency=afterok; cancels nothing.
set -euo pipefail
cd /storage/group/LiberalArts/default/jfe4_collab/GNN_forecast
test -x /scratch/jfe4/GNN_forecast/.venv/bin/python || { echo "venv missing on scratch; rebuild before submitting"; exit 1; }
mkdir -p logs
DEP=""
if [ "${1:-}" != "" ]; then
  DEP="--dependency=afterok:$1"
else
  for RS in seed years; do for I in $(seq 0 9); do
    f="outputs_v4/uncertainty_${RS}/encoder_member${I}_seed$((123 + I)).pt"
    test -f "$f" || { echo "MISSING: $f (run stage 2 first or pass its ensemble job id)"; exit 1; }
  done; done
fi
# gate (11) is submitted by submit_pilot.sh
j12=$(sbatch --parsable $DEP hpc/v4/12_isolation_ranking.sh)
j12b=$(sbatch --parsable --dependency=afterok:$j12 hpc/v4/12b_isolation_aggregate.sh)
echo "stage3 jobs: ranking_array=$j12 aggregate=$j12b"
