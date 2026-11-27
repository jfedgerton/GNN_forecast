#!/usr/bin/env python3
"""Ensemble uncertainty for the edge-intervention sweep (paper section 5.4).

Train M encoders (seeds 123..123+M-1), run multi_focal_edge_sweep on each,
and summarise every cell across members.

Two uncertainty sources (choose with --resample):
  seed  (default): members differ only in the training seed. This is
        SEED-STABILITY, not sampling uncertainty: a cell that is "stable"
        replicates across random initialisations of the same data.
  years: each member also trains on a bootstrap resample of the training
        years (drawn with replacement; the last year is always kept since
        it is the checkpoint-selection and sweep year). This adds data
        uncertainty at the year level.

Statistics per cell (across members): mean, sd, 2.5/97.5% member quantiles
(an ensemble spread, close to min/max for M=10, not a CI), and a
one-sample t-test of mean == 0. Cells with sd below --sd-tol are flagged
`degenerate` (no test; p set to NaN, not 1). Multiple testing:
Benjamini-Hochberg within families (operation x whether the wedge involves
a toggled endpoint), plus Benjamini-Yekutieli as a sensitivity check.

SLURM array use:
  --member-ids 0,1,2      train and sweep only those members
  --aggregate-only        skip training; read ensemble_member*_sweep.csv

Outputs (in --out-dir):
  ensemble_member{i}_seed{S}_sweep.csv  per-member long form
  ensemble_delta_summary.csv            per-focal delta cells
  ensemble_wedges_centroid.csv          wedge cells (focal_a < focal_b)
  significance_counts.csv               counts by family
  top_stable_wedges.csv (seed) or top_sig_wedges.csv (years)
  partner_degree_filter.csv             partner filter audit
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


def summarise_cells(df: pd.DataFrame, keys: List[str], cols: List[str],
                    sd_tol: float = 1e-10, bootstrap: bool = False) -> pd.DataFrame:
    """Across-member summary per cell. n counts non-missing values.

    bootstrap=False (seed mode): one-sample t on mean/(sd/sqrt(n)); this
      measures STABILITY across initialisations, not sampling inference.
    bootstrap=True (year mode): each member is one bootstrap replicate, so
      sd itself estimates the standard error; mean/sd referred to t(n-1).
      (Dividing by sqrt(n) again would shrink the SE as members are added.)
    """
    g = df.groupby(keys)
    out = pd.DataFrame(index=g.size().index)
    for c in cols:
        x = g[c]
        n = x.count()
        out[f"{c}_n"] = n
        out[f"{c}_mean"] = x.mean()
        out[f"{c}_sd"] = x.std(ddof=1)
        out[f"{c}_lo"] = x.quantile(0.025)
        out[f"{c}_hi"] = x.quantile(0.975)
        degen = (out[f"{c}_sd"].fillna(0) < sd_tol) | (n < 2)
        if bootstrap:
            # t with n-1 df rather than normal: with ~10 replicates the sd
            # is itself noisy, so this is the conservative choice.
            z = out[f"{c}_mean"] / out[f"{c}_sd"].where(~degen)
            out[f"{c}_p"] = 2 * stats.t.sf(np.abs(z), df=(n - 1).clip(lower=1))
        else:
            se = out[f"{c}_sd"] / np.sqrt(n)
            t = out[f"{c}_mean"] / se.where(~degen)
            out[f"{c}_p"] = 2 * stats.t.sf(np.abs(t), df=(n - 1).clip(lower=1))
        out[f"{c}_degenerate"] = degen.astype(int)
    return out.reset_index()


def bh_reject(p: np.ndarray, q: float, dependence: str = "bh") -> np.ndarray:
    """Benjamini-Hochberg ('bh') or Benjamini-Yekutieli ('by') rejections.
    NaN p-values (degenerate cells) are never rejected and do not count
    toward m."""
    p = np.asarray(p, dtype=float)
    reject = np.zeros(len(p), dtype=bool)
    ok = np.flatnonzero(~np.isnan(p))
    m = len(ok)
    if m == 0:
        return reject
    c_m = np.sum(1.0 / np.arange(1, m + 1)) if dependence == "by" else 1.0
    order = ok[np.argsort(p[ok])]
    passed = p[order] <= q * np.arange(1, m + 1) / (m * c_m)
    if passed.any():
        k = np.max(np.nonzero(passed)[0]) + 1
        reject[order[:k]] = True
    return reject


def fdr_by_family(df: pd.DataFrame, pcol: str, family_cols: List[str],
                  q: float, dependence: str = "bh") -> np.ndarray:
    out = np.zeros(len(df), dtype=int)
    for _, idx in df.groupby(family_cols).indices.items():
        out[idx] = bh_reject(df[pcol].to_numpy()[idx], q, dependence).astype(int)
    return out


def filter_layer_to_cow(df: pd.DataFrame, cow_set: set) -> pd.DataFrame:
    from gnn_forecast.diagnostic_v3 import filter_layer_to_cow as _f
    return _f(df, cow_set)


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
    ap.add_argument("--resample", choices=["seed", "years"], default="seed")
    ap.add_argument("--sd-tol", type=float, default=1e-10)
    ap.add_argument("--member-ids", default=None,
                    help="comma-separated member indices to run (SLURM array)")
    ap.add_argument("--aggregate-only", action="store_true")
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
        cow_set=cow_set,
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
    member_ids = (list(range(args.n_members)) if args.member_ids is None
                  else [int(x) for x in args.member_ids.split(",")])

    if not args.aggregate_only:
        for i in member_ids:
            seed = seeds[i]
            print(f"\n=== Ensemble member {i} (seed={seed}, resample={args.resample}) ===")
            torch.manual_seed(seed); np.random.seed(seed)
            train_years = None
            if args.resample == "years":
                rng = np.random.default_rng([SEED, i])
                pool = dataset.years[:-1]
                train_years = sorted(rng.choice(pool, size=len(pool), replace=True).tolist()
                                     + [dataset.years[-1]])
            encoder_state_path = str(out_dir / f"encoder_member{i}_seed{seed}.pt")
            result = run_v3_diagnostic(
                dataset, feat_set.by_year, feat_set.num_features,
                num_epochs=args.num_epochs, seed=seed,
                encoder_state_path=encoder_state_path, train_years=train_years,
            )
            payload = torch.load(encoder_state_path, map_location="cpu", weights_only=False)
            cfg = HeterogeneousEncoderConfig(**payload["encoder_config"])
            encoder = HeterogeneousEncoder(payload["num_nodes"], cfg)
            encoder.load_state_dict(payload["encoder_state_dict"])
            encoder.eval()
            long_df = multi_focal_edge_sweep(
                encoder=encoder, dataset=dataset, feat_set=feat_set,
                focal_ccodes=focal_ccodes, partner_ccodes=filtered_partners,
                symmetric_n_edges=args.symmetric_n_edges, progress_every=10_000,
                mode=args.mode, seed=seed,
            )
            long_df["member"] = i
            long_df["seed"] = seed
            long_df["resample"] = args.resample
            long_df["n_unique_train_years"] = (len(set(train_years)) if train_years
                                               else len(dataset.years))
            long_df["best_link_auc"] = result.best_link_auc
            p = out_dir / f"ensemble_member{i}_seed{seed}_sweep.csv"
            long_df.to_csv(p, index=False)
            print(f"  wrote {p} ({len(long_df)} rows, held-out AUC={result.best_link_auc:.4f})")
        if args.member_ids is not None:
            print("Member subset done; run with --aggregate-only after all members finish.")
            return

    files = sorted(out_dir.glob("ensemble_member*_sweep.csv"))
    if not files:
        raise SystemExit(f"No ensemble_member*_sweep.csv in {out_dir}")
    per_seed_sweeps = [pd.read_csv(f) for f in files]
    modes = {m for d in per_seed_sweeps for m in d.get("resample", pd.Series(["?"])).unique()}
    if len(modes) > 1:
        raise SystemExit(f"Mixed resample modes in {out_dir}: {modes}")
    if len(per_seed_sweeps) != args.n_members:
        raise SystemExit(f"Found {len(per_seed_sweeps)} member files in {out_dir}, expected "
                         f"{args.n_members}; remove stale files or fix --n-members.")

    print(f"\n=== Aggregating ensemble ({len(per_seed_sweeps)} members) ===")
    combined = pd.concat(per_seed_sweeps, ignore_index=True)
    combined["focal_is_endpoint"] = combined.get(
        "focal_is_endpoint", (combined["focal_ccode"] == combined["toggle_focal_ccode"]).astype(int))
    group_cols = ["toggle_focal_ccode", "partner_ccode", "layer_name",
                  "operation", "focal_ccode", "focal_is_endpoint"]
    mode = next(iter(modes))
    boot = mode == "years"
    agg = summarise_cells(combined, group_cols, ["delta_centroid", "delta_cosine"],
                          args.sd_tol, bootstrap=boot)
    fam = ["operation", "focal_is_endpoint"]
    for c in ("delta_centroid", "delta_cosine"):
        agg[f"spread_excl0_{c}"] = ((agg[f"{c}_lo"] > 0) | (agg[f"{c}_hi"] < 0)).astype(int)
        agg[f"sig_fdr_{c}"] = fdr_by_family(agg, f"{c}_p", fam, args.fdr_q, "bh")
        agg[f"sig_by_{c}"] = fdr_by_family(agg, f"{c}_p", fam, args.fdr_q, "by")
    agg.to_csv(out_dir / "ensemble_delta_summary.csv", index=False)

    wedge_frames = []
    for member, sdf in combined.groupby("member"):
        w = pairwise_wedges(sdf, metric="delta_centroid")
        w["member"] = member
        wedge_frames.append(w)
    wedges = pd.concat(wedge_frames, ignore_index=True)
    wkeys = ["toggle_focal_ccode", "partner_ccode", "layer_name", "operation",
             "focal_a_ccode", "focal_b_ccode", "wedge_involves_endpoint"]
    wagg = summarise_cells(wedges, wkeys, ["wedge"], args.sd_tol, bootstrap=boot)
    wagg = wagg[wagg["focal_a_ccode"] < wagg["focal_b_ccode"]].reset_index(drop=True)
    wfam = ["operation", "wedge_involves_endpoint"]
    wagg["sig_fdr_wedge"] = fdr_by_family(wagg, "wedge_p", wfam, args.fdr_q, "bh")
    wagg["sig_by_wedge"] = fdr_by_family(wagg, "wedge_p", wfam, args.fdr_q, "by")
    wagg.to_csv(out_dir / "ensemble_wedges_centroid.csv", index=False)

    counts = []
    for (op, ep), sub in wagg.groupby(wfam):
        counts.append({"table": "wedge", "operation": op, "involves_endpoint": int(ep),
                       "n_cells": len(sub), "n_degenerate": int(sub["wedge_degenerate"].sum()),
                       "n_fdr_bh": int(sub["sig_fdr_wedge"].sum()),
                       "n_fdr_by": int(sub["sig_by_wedge"].sum())})
    for (op, ep), sub in agg.groupby(fam):
        counts.append({"table": "delta_centroid", "operation": op, "involves_endpoint": int(ep),
                       "n_cells": len(sub), "n_degenerate": int(sub["delta_centroid_degenerate"].sum()),
                       "n_fdr_bh": int(sub["sig_fdr_delta_centroid"].sum()),
                       "n_fdr_by": int(sub["sig_by_delta_centroid"].sum())})
    counts = pd.DataFrame(counts)
    counts["resample"] = mode
    counts["inference"] = ("bootstrap mean/sd ~ t(n-1) (sd = SE)" if boot
                           else "seed stability t (not sampling inference)")
    counts["n_members"] = len(per_seed_sweeps)
    counts["fdr_q"] = args.fdr_q
    counts.to_csv(out_dir / "significance_counts.csv", index=False)
    print(counts.to_string(index=False))

    sig = wagg[wagg["sig_fdr_wedge"] == 1].copy()
    sig["abs_mean"] = sig["wedge_mean"].abs()
    top = sig.sort_values("abs_mean", ascending=False).head(20)
    # Seed mode measures stability, not inference: label columns/files so.
    label = "stable" if not boot else "sig"
    if not boot:
        ren = lambda d: d.rename(columns=lambda c: c.replace("sig_fdr_", "stable_fdr_")
                                 .replace("sig_by_", "stable_by_"))
        agg, wagg, top = ren(agg), ren(wagg), ren(top)
        agg.to_csv(out_dir / "ensemble_delta_summary.csv", index=False)
        wagg.to_csv(out_dir / "ensemble_wedges_centroid.csv", index=False)
    top.to_csv(out_dir / f"top_{label}_wedges.csv", index=False)
    print(f"Wrote top {len(top)} of {len(sig)} FDR-significant wedge cells "
          f"({len(wagg)} tested, {len(per_seed_sweeps)} members, resample={next(iter(modes))})")


if __name__ == "__main__":
    main()
