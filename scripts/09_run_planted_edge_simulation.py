#!/usr/bin/env python3
"""Planted-edge SBM validation for the R-GCN edge-intervention pipeline.

Runs n_replicates each of {planted, null} on a synthetic 3-block, 3-layer
multiplex SBM. Both conditions hold ONE layer-0 dyad between focal A
(ccode 2) and a block-2 partner. "planted": that dyad has weight 12
(default; same total weight as the old 12 duplicate edges). "null": the
same dyad with weight 1, an ordinary tie. Recovery test (fixed
2026-11-27): remove each of focal A's ties one at a time and ask where
the planted dyad ranks by |wedge| (delta_A - delta_B). The old test
removed the partner's first k edge columns, which were not the planted
ones.

Mirror of the planted-feature-shock SBM but for edge interventions.

Outputs:
  outputs/regime_shock_simulation/edge_recovery_summary.csv
  outputs/regime_shock_simulation/edge_recovery_per_replicate.csv

Usage:
    PYTHONPATH=src python scripts/run_planted_edge_simulation.py \\
        --n-replicates 10 --n-planted-edges 12 \\
        --out-dir outputs/regime_shock_simulation
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gnn_forecast.simulation_v3 import run_planted_edge_study

SEED = 123


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-replicates", type=int, default=10)
    ap.add_argument("--n-planted-edges", type=int, default=12,
                    help="Planted dyad weight if --planted-weight is unset "
                         "(kept for compatibility; one dyad is planted).")
    ap.add_argument("--planted-weight", type=float, default=None)
    ap.add_argument("--num-epochs", type=int, default=50)
    ap.add_argument("--symmetric-n-edges", type=int, default=5)
    ap.add_argument("--out-dir", default="outputs/regime_shock_simulation")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Planted-edge SBM validation: {args.n_replicates} replicates each "
          f"of {{planted, null}}, n_planted_edges = {args.n_planted_edges}")

    df = run_planted_edge_study(
        n_replicates=args.n_replicates,
        n_planted_edges=args.n_planted_edges,
        num_epochs=args.num_epochs,
        symmetric_n_edges=args.symmetric_n_edges,
        planted_weight=args.planted_weight,
    )

    per_rep_path = out_dir / "edge_recovery_per_replicate.csv"
    df.to_csv(per_rep_path, index=False)
    print(f"\nWrote {per_rep_path}")

    summary_rows = []
    for scenario in ("planted", "null"):
        sub = df[df["scenario"] == scenario]
        summary_rows.append({
            "scenario": scenario,
            "n_replicates": len(sub),
            "median_rank_centroid": float(sub["rank_centroid"].median()),
            "median_rank_cosine": float(sub["rank_cosine"].median()),
            "frac_in_top_10_centroid": float(sub["in_top_10_centroid"].mean()),
            "frac_in_top_10_cosine": float(sub["in_top_10_cosine"].mean()),
            "mean_n_candidates": float(sub["n_candidates"].mean()),
            "frac_in_top_3_centroid": float(sub["in_top_3_centroid"].mean()),
            "frac_rank_1_centroid": float((sub["rank_centroid"] == 1).mean()),
            "mean_rank_pct_centroid": float(sub["rank_pct_centroid"].mean()),
            "median_rank_by_delta_a": float(sub["rank_by_delta_a"].median()),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_path = out_dir / "edge_recovery_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Wrote {summary_path}\n")
    print(summary_df.to_string(index=False))

    planted = summary_df[summary_df["scenario"] == "planted"].iloc[0]
    null = summary_df[summary_df["scenario"] == "null"].iloc[0]
    print("\n=== VERDICT ===")
    print(f"  planted top-10 rate: {planted['frac_in_top_10_centroid']*100:.0f}%")
    print(f"  null top-10 rate:    {null['frac_in_top_10_centroid']*100:.0f}%")
    print(f"  planted median rank: {planted['median_rank_centroid']:.0f} of "
          f"{planted['mean_n_candidates']:.0f}")
    print(f"  null median rank:    {null['median_rank_centroid']:.0f}")
    # Fix 2026-11-27: candidates are now only focal A's own ties (~20-25
    # in the default SBM), so top-10 is too loose. Gate on top-3 for the
    # planted run and on the null's mean rank percentile being near 0.5
    # (an ordinary tie should rank roughly uniformly).
    print(f"  planted top-3 rate:  {planted['frac_in_top_3_centroid']*100:.0f}%")
    print(f"  null mean rank pct:  {null['mean_rank_pct_centroid']:.2f}")
    if planted["frac_in_top_3_centroid"] >= 0.7 \
       and 0.3 <= null["mean_rank_pct_centroid"] <= 0.7:
        print("  PASS: dyad-toggle sweep recovers the planted tie.")
    else:
        print("  WEAK: investigate before claiming validation.")

if __name__ == "__main__":
    main()
