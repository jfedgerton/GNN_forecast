#!/usr/bin/env python3
"""Ensemble UQ + bootstrap CIs (paper §5.4).

Train M=10 R-GCN encoders with seeds 123-132, run multi_focal_edge_sweep
on each, and summarise the across-seed spread of every cell.

Fix 2026-11-27:
  * Sweep uses dyad-toggle mode by default (--mode partner_k for the
    random-target robustness check).
  * The 2.5/97.5 percentiles over 10 seeds are an ENSEMBLE SPREAD, not a
    bootstrap CI (with 10 draws they are close to min/max). Columns are
    kept under their old names for figure code, and a one-sample t-test
    across seeds plus a Benjamini-Hochberg FDR adjustment over all cells
    is added (sig_fdr_*).
  * The old log printed len(top)=20 as if it were the significant count;
    the true count (560 of 6360 in the May run) is now printed and saved.
  * Wedges (delta_a - delta_b) are now aggregated across seeds too; the
    old file aggregated per-focal deltas and called them wedges.
  * Partner degree counts each undirected dyad once (edges are mirrored).

Outputs:
  outputs/uncertainty/ensemble_seed{S}_sweep.csv     (per-seed long-form)
  outputs/uncertainty/bootstrap_counterfactual_cis.csv  (per cell mean/lo/hi/sig)
  outputs/uncertainty/top_significant_wedges.csv    (top-K significant wedges)
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from gnn_forecast.diagnostic_v3 import (
    discover_sparse_layers, build_sparse_dataset,
    run_v3_diagnostic, STRATEGIC_LAYER_PATTERNS,
)
from gnn_forecast.heterogeneous_model import (
    HeterogeneousEncoder, HeterogeneousEncoderConfig,
)
from gnn_forecast.node_features import load_node_features
from gnn_forecast.edge_intervention import (
    multi_focal_edge_sweep, pairwise_wedges, unique_dyad_degree,
)
from scipy import stats
from gnn_forecast.counterfactual import FOUR_FOCAL_CCODES

SEED = 123


def filter_layer_to_cow(df: pd.DataFrame, cow_set: set) -> pd.DataFrame:
    src_in = [(int(c), int(y)) in cow_set for c, y in zip(df["source_ccode"], df["year"])]
    tgt_in = [(int(c), int(y)) in cow_set for c, y in zip(df["target_ccode"], df["year"])]
    keep = pd.Series(src_in) & pd.Series(tgt_in)
    return df[keep.values].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--cow-membership", default="data/processed/cow_state_membership.csv")
    ap.add_argument("--node-features", default="data/processed/node_features.csv")
    ap.add_argument("--start-year", type=int, default=1948)
    ap.add_argument("--end-year", type=int, default=2016)
    ap.add_argument("--n-members", type=int, default=10)
    ap.add_argument("--num-epochs", type=int, default=200)
    ap.add_argument("--symmetric-n-edges", type=int, default=5)
    ap.add_argument("--min-partner-degree", type=int, default=20,
                    help=("Drop partners with total cross-layer degree below this "
                          "threshold in the focal year. Filters out Pacific micro-"
                          "states and other low-degree nodes whose 'add'-edge "
                          "perturbations produce sparse-layer artifacts rather "
                          "than substantively meaningful counterfactuals."))
    ap.add_argument("--mode", choices=["dyad", "partner_k"], default="dyad")
    ap.add_argument("--fdr-q", type=float, default=0.05)
    ap.add_argument("--out-dir", default="outputs/uncertainty")
    args = ap.parse_args()

    torch.manual_seed(SEED); np.random.seed(SEED)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    cow = pd.read_csv(args.cow_membership)
    cow["ccode"] = cow["ccode"].astype(int); cow["year"] = cow["year"].astype(int)
    cow_set = set(zip(cow["ccode"], cow["year"]))
    layer_dfs = discover_sparse_layers(Path(args.data_dir))
    cow_filtered = {}
    for name, df in layer_dfs.items():
        df_cow = filter_layer_to_cow(df, cow_set)
        years_in_range = df_cow[
            (df_cow["year"] >= args.start_year)
            & (df_cow["year"] <= args.end_year)
        ].copy()
        cow_filtered[name] = years_in_range

    dataset = build_sparse_dataset(
        cow_filtered, year_range=(args.start_year, args.end_year),
    )
    feat_set = load_node_features(
        Path(args.node_features), dataset.ccode_to_idx, dataset.years,
    )
    print(f"Dataset: {len(dataset.years)} years, {dataset.num_nodes} nodes, "
          f"{len(dataset.layer_names)} layers")

    focal_ccodes = [cc for cc in FOUR_FOCAL_CCODES if cc in dataset.ccode_to_idx]
    print(f"Ensemble: {args.n_members} encoders, focal_ccodes={focal_ccodes}")

    # ---------- substantive-partner filter ----------
    # Partners with very low total degree (e.g. Pacific micro-states with 0
    # ties in any layer) produce sparse-layer 'add'-edge artifacts: adding
    # one tie to an unanchored node creates a large embedding shift simply
    # because the encoder had no information to anchor that node before. We
    # restrict the perturbation candidate set to partners with at least
    # --min-partner-degree total ties across all layers in the focal year.
    focal_year = dataset.years[-1]
    snap = dataset.snapshots[focal_year]
    idx_to_ccode = {v: k for k, v in dataset.ccode_to_idx.items()}
    degree_total = {cc: 0 for cc in dataset.ccode_to_idx.keys()}
    for layer_name, ei in snap.edge_indices.items():
        if not snap.layer_mask.get(layer_name, False):
            continue
        deg = unique_dyad_degree(ei, dataset.num_nodes)
        for n_idx, d in enumerate(deg):
            degree_total[idx_to_ccode[n_idx]] += int(d)
    focal_set = set(focal_ccodes)
    all_partners = [cc for cc in dataset.ccode_to_idx.keys() if cc not in focal_set]
    filtered_partners = sorted([
        cc for cc in all_partners
        if degree_total[cc] >= args.min_partner_degree
    ])
    dropped = sorted([
        cc for cc in all_partners
        if degree_total[cc] < args.min_partner_degree
    ])
    print(f"Partner filter: {len(filtered_partners)} of {len(all_partners)} "
          f"partners kept (min_partner_degree={args.min_partner_degree}, "
          f"focal_year={focal_year})")
    print(f"  Dropped {len(dropped)} low-degree partners (e.g. "
          f"{', '.join(str(c) for c in dropped[:8])}{'...' if len(dropped) > 8 else ''})")
    # Persist the filter audit so the paper can cite it
    pd.DataFrame([
        {"ccode": cc, "total_degree_focal_year": degree_total[cc],
         "kept": int(cc in filtered_partners)}
        for cc in all_partners
    ]).to_csv(out_dir / "partner_degree_filter.csv", index=False)

    seeds = list(range(SEED, SEED + args.n_members))
    per_seed_sweeps: List[pd.DataFrame] = []

    for i, seed in enumerate(seeds):
        print(f"\n=== Ensemble member {i+1}/{args.n_members} (seed={seed}) ===")
        torch.manual_seed(seed); np.random.seed(seed)
        # Train encoder
        encoder_state_path = str(out_dir / f"encoder_seed{seed}.pt")
        result = run_v3_diagnostic(
            dataset, feat_set.by_year, feat_set.num_features,
            num_epochs=args.num_epochs, seed=seed,
            encoder_state_path=encoder_state_path,
        )
        # Reload encoder weights from saved best-epoch state
        payload = torch.load(encoder_state_path, map_location="cpu", weights_only=False)
        cfg = HeterogeneousEncoderConfig(**payload["encoder_config"])
        encoder = HeterogeneousEncoder(payload["num_nodes"], cfg)
        encoder.load_state_dict(payload["encoder_state_dict"])
        encoder.eval()
        # Run multi-focal sweep
        long_df = multi_focal_edge_sweep(
            encoder=encoder, dataset=dataset, feat_set=feat_set,
            focal_ccodes=focal_ccodes,
            partner_ccodes=filtered_partners,
            symmetric_n_edges=args.symmetric_n_edges,
            progress_every=10_000,
            mode=args.mode,
            seed=seed,
        )
        long_df["seed"] = seed
        long_df["best_link_auc"] = result.best_link_auc
        per_seed_path = out_dir / f"ensemble_seed{seed}_sweep.csv"
        long_df.to_csv(per_seed_path, index=False)
        print(f"  wrote {per_seed_path} ({len(long_df)} rows, best_auc={result.best_link_auc:.4f})")
        per_seed_sweeps.append(long_df)

    # Combine across seeds, aggregate per (partner, layer, op, focal)
    print(f"\n=== Aggregating ensemble ({len(per_seed_sweeps)} members) ===")
    combined = pd.concat(per_seed_sweeps, ignore_index=True)
    group_cols = ["toggle_focal_ccode", "partner_ccode", "layer_name",
                  "operation", "focal_ccode"]

    def _summarise(df: pd.DataFrame, keys: List[str], cols: List[str]) -> pd.DataFrame:
        g = df.groupby(keys)
        out = g.size().rename("n_seeds").to_frame()
        for c in cols:
            x = g[c]
            out[f"{c}_mean"] = x.mean()
            out[f"{c}_sd"] = x.std(ddof=1)
            out[f"{c}_lo"] = x.quantile(0.025)
            out[f"{c}_hi"] = x.quantile(0.975)
            # one-sample t-test of mean == 0 across seeds (seed = unit)
            se = out[f"{c}_sd"] / np.sqrt(out["n_seeds"])
            t = out[f"{c}_mean"] / se.replace(0, np.nan)
            p = 2 * stats.t.sf(np.abs(t), df=out["n_seeds"] - 1)
            out[f"{c}_p"] = np.where(np.isnan(p), 1.0, p)
        return out.reset_index()

    def _bh(p: np.ndarray, q: float) -> np.ndarray:
        """Benjamini-Hochberg: boolean reject vector at FDR q."""
        p = np.asarray(p, dtype=float)
        m = len(p)
        if m == 0:
            return np.zeros(0, dtype=bool)
        order = np.argsort(p)
        thresh = q * (np.arange(1, m + 1) / m)
        passed = p[order] <= thresh
        k = np.max(np.nonzero(passed)[0]) + 1 if passed.any() else 0
        reject = np.zeros(m, dtype=bool)
        reject[order[:k]] = True
        return reject

    agg = _summarise(combined, group_cols, ["delta_centroid", "delta_cosine"])
    # Old column names kept so figure code keeps working.
    agg["wedge_significant_centroid"] = (
        (agg["delta_centroid_lo"] > 0) | (agg["delta_centroid_hi"] < 0)
    ).astype(int)
    agg["wedge_significant_cosine"] = (
        (agg["delta_cosine_lo"] > 0) | (agg["delta_cosine_hi"] < 0)
    ).astype(int)
    agg["sig_fdr_centroid"] = _bh(agg["delta_centroid_p"].values, args.fdr_q).astype(int)
    agg["sig_fdr_cosine"] = _bh(agg["delta_cosine_p"].values, args.fdr_q).astype(int)
    cis_path = out_dir / "bootstrap_counterfactual_cis.csv"
    agg.to_csv(cis_path, index=False)
    print(f"Wrote {cis_path}")

    n_cells = len(agg)
    n_spread = int(agg["wedge_significant_centroid"].sum())
    n_fdr = int(agg["sig_fdr_centroid"].sum())
    print(f"Per-focal delta cells: {n_cells}; spread excludes 0: {n_spread}; "
          f"BH-FDR q={args.fdr_q}: {n_fdr}")

    # True wedges, per seed then aggregated.
    wedge_frames = []
    for seed_val, sdf in combined.groupby("seed"):
        w = pairwise_wedges(sdf, metric="delta_centroid")
        w["seed"] = seed_val
        wedge_frames.append(w)
    wedges = pd.concat(wedge_frames, ignore_index=True)
    wkeys = ["toggle_focal_ccode", "partner_ccode", "layer_name", "operation",
             "focal_a_ccode", "focal_b_ccode"]
    wagg = _summarise(wedges, wkeys, ["wedge"])
    # keep one ordering per unordered pair for the FDR family
    wagg = wagg[wagg["focal_a_ccode"] < wagg["focal_b_ccode"]].reset_index(drop=True)
    wagg["sig_fdr_wedge"] = _bh(wagg["wedge_p"].values, args.fdr_q).astype(int)
    wagg_path = out_dir / "ensemble_wedges_centroid.csv"
    wagg.to_csv(wagg_path, index=False)
    n_w = len(wagg); n_wf = int(wagg["sig_fdr_wedge"].sum())
    print(f"Wrote {wagg_path}: {n_w} wedge cells, BH-FDR significant: {n_wf}")

    pd.DataFrame([{
        "mode": args.mode, "n_members": len(per_seed_sweeps),
        "n_delta_cells": n_cells, "n_delta_spread_excl0": n_spread,
        "n_delta_fdr": n_fdr, "n_wedge_cells": n_w, "n_wedge_fdr": n_wf,
        "fdr_q": args.fdr_q,
    }]).to_csv(out_dir / "significance_counts.csv", index=False)

    # Top-20 FDR-significant wedges (sorted by |mean|)
    sig = wagg[wagg["sig_fdr_wedge"] == 1].copy()
    sig["abs_mean"] = sig["wedge_mean"].abs()
    top = sig.sort_values("abs_mean", ascending=False).head(20)
    top_path = out_dir / "top_significant_wedges.csv"
    top.to_csv(top_path, index=False)
    print(f"Wrote {top_path}: top {len(top)} of {n_wf} FDR-significant wedge cells "
          f"({n_w} tested)")

if __name__ == "__main__":
    main()
