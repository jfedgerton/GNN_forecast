#!/usr/bin/env python3
"""Walk-forward NAIVE BASELINES on the exact splits and AUC sample as 08.

Added 2026-11-27. The GNN walk-forward AUCs in 08 have no reference
point. A forecast of year t+h ties from year t is only interesting if it
beats simply carrying the year-t network forward. This script scores
cheap baselines with the SAME positives/negatives that
stratified_link_auc draws in 08 (same seed, same target edge list), so
rows here and in 08 are directly comparable.

Baselines (all computed from data observed at or before split_year):
  persistence      1 if the dyad is tied in ANY layer at split_year, else 0
  layer_count      number of layers in which the dyad is tied at split_year
  recency_5y       share of the last 5 years (split-4..split) with any tie
  degree_product   deg_i * deg_j at split_year (preferential attachment)
  common_nbrs      common neighbours at split_year (merged graph)
  random           uniform random scores (seed 123), sanity check ~0.5

Not included (flagged): an AME walk-forward forecast. 10_run_ame_baseline.R
fits one AME on the full panel; a fair AME forecast needs a refit per
split. Deferred until these baselines are in.

Output: <out-dir>/walk_forward_baselines.csv
        <out-dir>/walk_forward_baselines_summary.csv  (mean AUC by horizon)
If --gnn-backtest is given, also writes walk_forward_gnn_vs_baselines.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gnn_forecast.diagnostic_v3 import (
    discover_sparse_layers, build_sparse_dataset, _merge_edge_indices,
    stratified_link_auc_from_scores,
)

SEED = 123


def filter_layer_to_cow(df: pd.DataFrame, cow_set: set) -> pd.DataFrame:
    src_in = [(int(c), int(y)) in cow_set for c, y in zip(df["source_ccode"], df["year"])]
    tgt_in = [(int(c), int(y)) in cow_set for c, y in zip(df["target_ccode"], df["year"])]
    keep = pd.Series(src_in) & pd.Series(tgt_in)
    return df[keep.values].reset_index(drop=True)


def adjacency_any(snap, n: int) -> np.ndarray:
    a = np.zeros((n, n), dtype=np.float64)
    for ln, ok in snap.layer_mask.items():
        if not ok:
            continue
        ei = snap.edge_indices[ln].numpy()
        if ei.size:
            a[ei[0], ei[1]] = 1.0
    a = np.maximum(a, a.T)
    np.fill_diagonal(a, 0.0)
    return a


def adjacency_count(snap, n: int) -> np.ndarray:
    c = np.zeros((n, n), dtype=np.float64)
    for ln, ok in snap.layer_mask.items():
        if not ok:
            continue
        ei = snap.edge_indices[ln].numpy()
        if ei.size:
            layer = np.zeros((n, n), dtype=np.float64)
            layer[ei[0], ei[1]] = 1.0
            c += np.maximum(layer, layer.T)
    np.fill_diagonal(c, 0.0)
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--cow-membership", default="data/processed/cow_state_membership.csv")
    ap.add_argument("--start-year", type=int, default=1948)
    ap.add_argument("--end-year", type=int, default=2016)
    ap.add_argument("--split-years", nargs="+", type=int,
                    default=[1985, 1990, 1995, 2000, 2005])
    ap.add_argument("--horizons", nargs="+", type=int, default=[5, 10, 15, 20])
    ap.add_argument("--gnn-backtest", default=None,
                    help="Optional walk_forward_backtest.csv from script 08 to merge.")
    ap.add_argument("--out-dir", default="outputs_v4/walk_forward")
    args = ap.parse_args()

    np.random.seed(SEED); torch.manual_seed(SEED)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    cow = pd.read_csv(args.cow_membership)
    cow["ccode"] = cow["ccode"].astype(int); cow["year"] = cow["year"].astype(int)
    cow_set = set(zip(cow["ccode"], cow["year"]))
    layer_dfs = discover_sparse_layers(Path(args.data_dir))
    cow_filtered = {}
    for name, df in layer_dfs.items():
        df_cow = filter_layer_to_cow(df, cow_set)
        cow_filtered[name] = df_cow[(df_cow["year"] >= args.start_year)
                                    & (df_cow["year"] <= args.end_year)].copy()
    ds = build_sparse_dataset(cow_filtered, year_range=(args.start_year, args.end_year))
    n = ds.num_nodes
    print(f"Dataset: {len(ds.years)} years, {n} nodes, layers={ds.layer_names}")

    rng = np.random.default_rng(SEED)
    rows = []
    for split in args.split_years:
        if split not in ds.snapshots:
            print(f"  SKIP split {split}: not in dataset years")
            continue
        snap_t = ds.snapshots[split]
        a_any = adjacency_any(snap_t, n)
        a_cnt = adjacency_count(snap_t, n)
        recent = [y for y in range(split - 4, split + 1) if y in ds.snapshots]
        rec = sum(adjacency_any(ds.snapshots[y], n) for y in recent) / max(len(recent), 1)
        deg = a_any.sum(axis=1)
        dprod = np.outer(deg, deg)
        cn = a_any @ a_any
        rand = rng.random((n, n)); rand = (rand + rand.T) / 2
        scores = {
            "persistence": a_any, "layer_count": a_cnt, "recency_5y": rec,
            "degree_product": dprod, "common_nbrs": cn, "random": rand,
        }
        for h in args.horizons:
            ty = split + h
            if ty not in ds.snapshots:
                continue
            target = _merge_edge_indices(ds.snapshots[ty], torch.device("cpu"))
            if target.numel() == 0:
                continue
            for name, S in scores.items():
                auc = stratified_link_auc_from_scores(
                    torch.from_numpy(S), target, n,
                )
                rows.append({"split_year": split, "horizon": h, "target_year": ty,
                             "baseline": name, "link_pred_auc": auc,
                             "n_target_edges": int(target.size(1))})
            print(f"  split {split} h={h}: " + ", ".join(
                f"{r['baseline']}={r['link_pred_auc']:.3f}"
                for r in rows if r["split_year"] == split and r["horizon"] == h))

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "walk_forward_baselines.csv", index=False)
    summ = df.groupby(["baseline", "horizon"])["link_pred_auc"].mean().unstack("horizon")
    summ.to_csv(out_dir / "walk_forward_baselines_summary.csv")
    print("\nMean AUC by horizon:\n" + summ.round(3).to_string())

    if args.gnn_backtest:
        gnn = pd.read_csv(args.gnn_backtest)[["split_year", "horizon", "link_pred_auc"]]
        gnn = gnn.rename(columns={"link_pred_auc": "gnn_auc"})
        wide = df.pivot_table(index=["split_year", "horizon"], columns="baseline",
                              values="link_pred_auc").reset_index()
        comp = gnn.merge(wide, on=["split_year", "horizon"], how="inner")
        comp["gnn_minus_persistence"] = comp["gnn_auc"] - comp["persistence"]
        comp["gnn_minus_best_baseline"] = comp["gnn_auc"] - comp[
            [c for c in scores if c != "random"]].max(axis=1)
        comp.to_csv(out_dir / "walk_forward_gnn_vs_baselines.csv", index=False)
        print("\nGNN minus best non-random baseline, by horizon:")
        print(comp.groupby("horizon")["gnn_minus_best_baseline"].mean().round(3).to_string())


if __name__ == "__main__":
    main()
