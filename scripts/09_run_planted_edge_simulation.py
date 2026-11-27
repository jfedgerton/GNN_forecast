#!/usr/bin/env python3
"""Planted-bridge SBM validation for the edge-intervention pipeline.

Redesigned 2026-11-27 after the audit (see simulation_v3.
generate_sbm_with_planted_edge). Binary layers, weights all 1:
  planted: tie A-P is A's ONLY route into cluster C (P is C's hub).
  null:    A also has n_redundant direct ties into C, so A-P is ordinary.
Each replicate removes every one of A's (and B's) ties one at a time and
ranks A-P by ||dz_A|| (headline), |delta centroid_A| and |wedge A-B|.
Two model-free scores: 2-hop reach loss (unique access, the plant's
definition) and the L1 change in the GCN receptive field (degree-driven).

Pre-set gates (written to edge_recovery_gate.csv):
  G1 planted: Wilson 95% lower bound of P(A-P in top 3 by ||dz_A||) >= 0.5
  G2 null:    KS test of A-P's rank percentile vs Uniform(0,1), p > 0.05
  G0 design validity: median ground-truth rank of A-P in planted <= 3
     by 2-hop reach loss (construction check; if it fails, G1 is moot)
Reported, not gated: GT agreement (Spearman), mirror B-Q rank and sign,
shared-partner symmetry.

Outputs (in --out-dir):
  edge_recovery_per_replicate.csv, edge_recovery_summary.csv,
  edge_recovery_gate.csv

Usage:
    PYTHONPATH=src python scripts/09_run_planted_edge_simulation.py \\
        --n-replicates 30 --out-dir outputs/regime_shock_simulation
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import kstest

from gnn_forecast.simulation_v3 import run_planted_edge_study

SEED = 123


def wilson_lower(k: int, n: int, z: float = 1.959964) -> float:
    if n == 0:
        return float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((centre - half) / den)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-replicates", type=int, default=30)
    ap.add_argument("--num-epochs", type=int, default=50)
    ap.add_argument("--n-redundant", type=int, default=4)
    ap.add_argument("--out-dir", default="outputs/regime_shock_simulation")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Planted-bridge SBM: {args.n_replicates} replicates each of "
          f"planted/null, n_redundant={args.n_redundant}")
    df = run_planted_edge_study(n_replicates=args.n_replicates,
                                num_epochs=args.num_epochs,
                                n_redundant=args.n_redundant, base_seed=SEED)
    df.to_csv(out_dir / "edge_recovery_per_replicate.csv", index=False)

    summary = []
    for scen in ("planted", "null"):
        sub = df[df["scenario"] == scen]
        summary.append({
            "scenario": scen,
            "n_replicates": len(sub),
            "median_n_candidates": float(sub["n_candidates"].median()),
            "median_rank_move": float(sub["rank_move"].median()),
            "median_rank_centroid": float(sub["rank_centroid"].median()),
            "median_rank_wedge": float(sub["rank_wedge"].median()),
            "median_rank_gt": float(sub["rank_gt"].median()),
            "frac_top3_move": float(sub["in_top_3_move"].mean()),
            "frac_top3_centroid": float(sub["in_top_3_centroid"].mean()),
            "median_rank_pct_move": float(sub["rank_pct_move"].median()),
            "median_rank_gt_rf": float(sub["rank_gt_rf"].median()),
            "median_spearman_move_gt": float(sub["spearman_move_gt"].median()),
            "median_spearman_move_gt_rf": float(sub["spearman_move_gt_rf"].median()),
            "frac_top3_mirror_move": float((sub["mirror_rank_move"] <= 3).mean()),
            "frac_mirror_sign_flip": float(sub["mirror_sign_flip"].mean()),
            "median_shared_wedge_ratio": float(sub["shared_wedge_ratio"].median()),
        })
    summary = pd.DataFrame(summary)
    summary.to_csv(out_dir / "edge_recovery_summary.csv", index=False)
    print(summary.T.to_string())

    pl = df[df["scenario"] == "planted"]
    nu = df[df["scenario"] == "null"]
    k = int(pl["in_top_3_move"].sum())
    g1_lb = wilson_lower(k, len(pl))
    ks_p = float(kstest(nu["rank_pct_move"], "uniform").pvalue) if len(nu) > 1 else float("nan")
    g0 = float(pl["rank_gt"].median())
    gate = pd.DataFrame([
        {"gate": "G0_design_planted_median_gt_rank", "value": g0, "threshold": 3,
         "pass": bool(g0 <= 3), "detail": "2-hop reach loss"},
        {"gate": "G1_planted_top3_wilson_lb", "value": g1_lb, "threshold": 0.5,
         "pass": bool(g1_lb >= 0.5), "detail": f"{k}/{len(pl)} in top 3"},
        {"gate": "G2_null_rank_pct_ks_uniform_p", "value": ks_p, "threshold": 0.05,
         "pass": bool(ks_p > 0.05), "detail": f"n={len(nu)}"},
    ])
    gate.to_csv(out_dir / "edge_recovery_gate.csv", index=False)
    print(gate.to_string(index=False))
    print("OVERALL:", "PASS" if gate["pass"].all() else "FAIL")


if __name__ == "__main__":
    main()
