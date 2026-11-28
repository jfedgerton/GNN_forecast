#!/bin/bash
# Isolation pilot + pre-registered isolation gate, run alongside stage 1.
# Usage:
#   bash hpc/v4/submit_pilot.sh            # stage-1 encoder already on disk
#   bash hpc/v4/submit_pilot.sh <jobid>    # wait for 02_diagnostic (afterok)
# Submits with --dependency=afterok; cancels nothing.
set -euo pipefail
cd /storage/group/LiberalArts/default/jfe4_collab/GNN_forecast
test -x /scratch/jfe4/GNN_forecast/.venv/bin/python || { echo "venv missing on scratch; rebuild before submitting"; exit 1; }
mkdir -p logs
if [ "${1:-}" != "" ]; then
  j13=$(sbatch --parsable --dependency=afterok:$1 hpc/v4/13_isolation_pilot.sh)
else
  test -f outputs_v4/diagnostic_v3/diagnostic_v3_encoder.pt || { echo "MISSING encoder; pass the 02_diagnostic job id"; exit 1; }
  j13=$(sbatch --parsable hpc/v4/13_isolation_pilot.sh)
fi
j11=$(sbatch --parsable hpc/v4/11_isolation_gate.sh)
echo "pilot jobs: pilot=$j13 gate=$j11"
