#!/usr/bin/env python3
"""Validate embeddedness as an OUTCOME against states known to be central.

Added 2026-11-27 (Jared's design); revised after audit. Question: do the
states the R-GCN embedding marks as "embedded" match the states IR
scholars treat as central? If not, knockout effects on embeddedness are
uninterpretable.

Embeddedness scores per state-year (from a trained encoder):
  neg_centroid          -distance to the MEMBERS-ONLY centroid (the pipeline's
                        definition after the 2026-11-27 fix). PRIMARY, fixed in
                        advance.
  neg_centroid_allnodes -distance to the all-node centroid (pre-fix pipeline)
  pos_centroid          +distance (reverse direction; diagnostic only, NOT a
                        second chance to pass)
  mean_cosine           mean cosine similarity to other members

Benchmarks (COW members only): major_power (hard-coded COW majors), cinc,
deg_any, eigenvector (giant component; 0 off it), pagerank, betweenness,
deg_<layer>, optional diplomatic (--diplomatic-csv ccode,year,value).

Per year: Spearman rho; PARTIAL Spearman controlling for the model's own
inputs (cinc, lp_gdp, lp_pop, milex_log) and deg_any (rank-transform, OLS
residualise, correlate residuals); top-k overlap with k = min(k, n);
major_recall_at_k (NaN if no majors); AUC for major-power status.
Pooled major-power AUC uses within-year percentile ranks, with a
state-cluster bootstrap CI (1000 resamples, seed 123).

Pre-registered rule for neg_centroid (written to validation_verdict.csv):
  C1  pooled major-power AUC > 0.70 and its 95% CI lower bound > 0.50
      (CI: state-cluster bootstrap; majors are the same few states yearly)
  C2  median partial rho with eigenvector > 0.20, CI excludes 0
  C3  median partial rho with betweenness > 0.20, CI excludes 0
      (C2/C3 CIs: moving-block bootstrap over years, block length 10)
  Reported, not gated: C1 after removing the within-year cinc rank (cinc is
  a model input, so C1 alone can pass by encoding cinc).
  PASS = C1 and C2 and C3.

Outputs (<out-dir>):
  embeddedness_state_year.csv, validation_by_year.csv,
  validation_summary.csv, validation_verdict.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, rankdata

from gnn_forecast.diagnostic_v3 import discover_sparse_layers, build_sparse_dataset
from gnn_forecast.heterogeneous_model import HeterogeneousEncoder, HeterogeneousEncoderConfig
from gnn_forecast.node_features import load_node_features

SEED = 123

# COW major powers (Correlates of War State System Membership v2016,
# majors.csv). Periods are inclusive. Pre-1948 entries kept for
# completeness even though the panel starts in 1948.
COW_MAJORS = {
    2:   [(1898, 2100)],                              # USA
    200: [(1816, 2100)],                              # United Kingdom
    220: [(1816, 1940), (1945, 2100)],                # France
    255: [(1816, 1918), (1925, 1945), (1991, 2100)],  # Germany
    300: [(1816, 1918)],                              # Austria-Hungary
    325: [(1860, 1943)],                              # Italy
    365: [(1816, 1917), (1922, 2100)],                # Russia / USSR
    710: [(1950, 2100)],                              # China
    740: [(1895, 1945), (1991, 2100)],                # Japan
}


def is_major(ccode: int, year: int) -> int:
    return int(any(a <= year <= b for a, b in COW_MAJORS.get(int(ccode), [])))


def filter_layer_to_cow(df: pd.DataFrame, cow_set: set) -> pd.DataFrame:
    from gnn_forecast.diagnostic_v3 import filter_layer_to_cow as _f
    return _f(df, cow_set)


def auc_binary(score: np.ndarray, label: np.ndarray) -> float:
    pos = label == 1
    n_p, n_n = int(pos.sum()), int((~pos).sum())
    if n_p == 0 or n_n == 0:
        return float("nan")
    r = rankdata(score, method="average")
    return float((r[pos].sum() - n_p * (n_p + 1) / 2) / (n_p * n_n))


def top_k_overlap(a: pd.Series, b: pd.Series, k: int) -> float:
    k = min(k, len(a))
    if k == 0:
        return float("nan")
    return len(set(a.nlargest(k).index) & set(b.nlargest(k).index)) / k


PARTIAL_CONTROLS = ["cinc", "lp_gdp", "lp_pop", "milex_log", "deg_any"]
N_BOOT = 1000


def partial_spearman(df: pd.DataFrame, x: str, y: str, controls: list) -> float:
    """Spearman partial correlation of x and y given controls (rank-based:
    rank all, residualise x and y on the ranked controls by OLS)."""
    ctl = [c for c in controls if c not in (x, y)]
    d = df[[x, y] + ctl].dropna()
    if len(d) < len(ctl) + 5 or d[x].nunique() < 2 or d[y].nunique() < 2:
        return float("nan")
    r = d.rank()
    Z = np.column_stack([np.ones(len(r))] + [r[c].to_numpy() for c in ctl])
    def _res(v):
        beta, *_ = np.linalg.lstsq(Z, v, rcond=None)
        return v - Z @ beta
    ex, ey = _res(r[x].to_numpy()), _res(r[y].to_numpy())
    if ex.std() == 0 or ey.std() == 0:
        return float("nan")
    return float(np.corrcoef(ex, ey)[0, 1])


BLOCK_LEN = 10   # years per block for the moving-block bootstrap


MIN_BLOCKS = 3   # need at least this many non-overlapping blocks for a CI


def year_block_ci(by_year_vals: pd.Series, stat=np.nanmedian, seed: int = SEED,
                  block_len: int = BLOCK_LEN):
    """Moving-block bootstrap over CALENDAR years.

    The series is reindexed to every calendar year between its first and
    last year, so a missing year stays a gap (NaN) inside a block instead
    of making years on either side of it adjacent. Returns (nan, nan) when
    the span holds fewer than MIN_BLOCKS non-overlapping blocks: with one
    possible block every resample is the original series and the CI has
    zero width (GPT audit P2-5)."""
    v = by_year_vals.dropna()
    if v.empty:
        return float("nan"), float("nan")
    idx = v.index.astype(int)
    full = by_year_vals.reindex(range(int(idx.min()), int(idx.max()) + 1)).to_numpy(dtype=float)
    n = len(full)
    if n < MIN_BLOCKS * block_len or np.isfinite(full).sum() < 3:
        return float("nan"), float("nan")
    starts = np.arange(n - block_len + 1)
    k = int(np.ceil(n / block_len))
    rng = np.random.default_rng(seed)
    bs = []
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-gap resamples -> NaN
        for _ in range(N_BOOT):
            sel = np.concatenate([np.arange(st, st + block_len) for st in rng.choice(starts, k)])[:n]
            bs.append(stat(full[sel]))
    return float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--cow-membership", default="data/processed/cow_state_membership.csv")
    ap.add_argument("--node-features", default="data/processed/node_features.csv")
    ap.add_argument("--diplomatic-csv", default=None)
    ap.add_argument("--start-year", type=int, default=1948)
    ap.add_argument("--end-year", type=int, default=2016)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--legacy-graph", action="store_true",
                    help="Rebuild the graph the PRE-FIX way (one-way edges, both "
                         "alliance layers from the combined file) to score a May 2026 "
                         "encoder as a 'before' baseline.")
    ap.add_argument("--out-dir", default="outputs_v4/embeddedness_validation")
    args = ap.parse_args()

    torch.manual_seed(SEED); np.random.seed(SEED)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    cow = pd.read_csv(args.cow_membership)
    cow["ccode"] = cow["ccode"].astype(int); cow["year"] = cow["year"].astype(int)
    cow_set = set(zip(cow["ccode"], cow["year"]))

    payload = torch.load(args.encoder, map_location="cpu", weights_only=False)
    layer_names = payload.get("layer_names")
    layer_dfs = discover_sparse_layers(Path(args.data_dir), requested=layer_names,
                                       legacy_alliance_file=args.legacy_graph)
    if args.legacy_graph:
        print("LEGACY GRAPH MODE: one-way edges; both alliance layers read from "
              "layer_alliances_defensive_offensive_undirected.csv; lat/lon zeroed.")
        for name, df in layer_dfs.items():
            print(f"  {name}: {len(df)} rows")
    cow_filtered = {}
    for name, df in layer_dfs.items():
        d = filter_layer_to_cow(df, cow_set)
        cow_filtered[name] = d[(d["year"] >= args.start_year) & (d["year"] <= args.end_year)].copy()
    ds = build_sparse_dataset(cow_filtered, year_range=(args.start_year, args.end_year),
                              symmetrize=not args.legacy_graph, cow_set=cow_set,
                              include_all_members=not args.legacy_graph)
    if payload.get("ccode_to_idx") and payload["ccode_to_idx"] != ds.ccode_to_idx:
        raise ValueError("Encoder node index does not match the rebuilt dataset; "
                         "rebuild with the same data and year range used in training.")

    cfg = HeterogeneousEncoderConfig(**payload["encoder_config"])
    raw = pd.read_csv(args.node_features)
    feat = load_node_features(Path(args.node_features), ds.ccode_to_idx, ds.years)
    if args.legacy_graph:
        # The May 2026 encoders saw lat/lon as all-NaN, which the loader
        # z-scored to a constant 0. Reproduce that input exactly.
        for col in ("lat", "lon"):
            if col in feat.feature_names:
                j = feat.feature_names.index(col)
                for y in feat.by_year:
                    feat.by_year[y][:, j] = 0.0
    if feat.num_features != cfg.raw_feat_dim:
        raise ValueError(f"encoder expects {cfg.raw_feat_dim} features, got {feat.num_features}")
    enc = HeterogeneousEncoder(payload["num_nodes"], cfg)
    enc.load_state_dict(payload["encoder_state_dict"]); enc.eval()

    raw["ccode"] = raw["ccode"].astype(int); raw["year"] = raw["year"].astype(int)
    raw_idx = raw.set_index(["ccode", "year"])
    ctl_cols = [c for c in ("cinc", "lp_gdp", "lp_pop", "milex_log") if c in raw.columns]
    missing_ctl = sorted(set(("cinc", "lp_gdp", "lp_pop", "milex_log")) - set(ctl_cols))
    if missing_ctl:
        print(f"WARNING: partial-correlation controls missing from node features: {missing_ctl}")
    dip = None
    if args.diplomatic_csv:
        d = pd.read_csv(args.diplomatic_csv)
        dip = d.set_index(["ccode", "year"])["value"]

    idx_to_cc = ds.idx_to_ccode
    rows = []
    for y in ds.years:
        snap = ds.snapshots[y]
        with torch.no_grad():
            z = enc(feat.by_year[y], snap.edge_indices, snap.edge_weights, snap.layer_mask)
        members = [i for i in range(ds.num_nodes) if (idx_to_cc[i], y) in cow_set]
        zm = z[members]
        # Members-only centroid, as the pipeline now computes it.
        cd = torch.linalg.vector_norm(z - zm.mean(0, keepdim=True), dim=1).numpy()
        cd_all = torch.linalg.vector_norm(z - z.mean(0, keepdim=True), dim=1).numpy()
        u = z / torch.linalg.vector_norm(z, dim=1, keepdim=True).clamp_min(1e-8)
        um = u[members]
        cos = (um @ um.T).numpy(); np.fill_diagonal(cos, 0.0)
        mcos = dict(zip(members, cos.sum(1) / max(len(members) - 1, 1)))

        G = nx.Graph(); G.add_nodes_from(range(ds.num_nodes))
        layer_deg = {}
        for ln in ds.layer_names:
            ld = np.zeros(ds.num_nodes)
            if snap.layer_mask.get(ln, False):
                ei = snap.edge_indices[ln].numpy()
                Gl = nx.Graph(); Gl.add_nodes_from(range(ds.num_nodes))
                Gl.add_edges_from((a, b) for a, b in zip(ei[0].tolist(), ei[1].tolist()) if a != b)
                G.add_edges_from(Gl.edges())
                ld = np.array([Gl.degree(i) for i in range(ds.num_nodes)], dtype=float)
            layer_deg[ln] = ld
        H = G.subgraph(members).copy()
        eig, btw, pr = {}, {}, {}
        if H.number_of_edges():
            giant = H.subgraph(max(nx.connected_components(H), key=len)).copy()
            try:
                eig = nx.eigenvector_centrality_numpy(giant)
            except Exception as e:
                print(f"  {y}: eigenvector failed ({e}); NaN")
            btw = nx.betweenness_centrality(H)
            pr = nx.pagerank(H)
        for i in members:
            cc = idx_to_cc[i]
            r = {"ccode": cc, "year": y,
                 "centroid_distance": float(cd[i]),
                 "neg_centroid": -float(cd[i]), "pos_centroid": float(cd[i]),
                 "neg_centroid_allnodes": -float(cd_all[i]),
                 "mean_cosine": float(mcos[i]),
                 "major_power": is_major(cc, y),
                 "deg_any": float(H.degree(i)),
                 "eigenvector": float(eig.get(i, 0.0)) if eig else np.nan,
                 "pagerank": float(pr.get(i, np.nan)),
                 "betweenness": float(btw.get(i, np.nan))}
            for c in ctl_cols:
                r[c] = float(raw_idx[c].get((cc, y), np.nan))
            if "cinc" not in r:
                r["cinc"] = np.nan
            for ln, ld in layer_deg.items():
                r[f"deg_{ln}"] = float(ld[i])
            if dip is not None:
                r["diplomatic"] = float(dip.get((cc, y), np.nan))
            rows.append(r)

    sy = pd.DataFrame(rows)
    sy.to_csv(out_dir / "embeddedness_state_year.csv", index=False)

    scores = ["neg_centroid", "neg_centroid_allnodes", "pos_centroid", "mean_cosine"]
    benches = ["cinc", "deg_any", "eigenvector", "pagerank", "betweenness"] + \
              [f"deg_{ln}" for ln in ds.layer_names] + \
              (["diplomatic"] if dip is not None else [])
    controls = [c for c in PARTIAL_CONTROLS if c in sy.columns and sy[c].notna().any()]
    dropped_ctl = sorted(set(PARTIAL_CONTROLS) - set(controls))
    if dropped_ctl:
        print(f"WARNING: partial controls unavailable and dropped: {dropped_ctl}")
    by_year = []
    for y, g in sy.groupby("year"):
        g = g.set_index("ccode")
        n_major = int(g["major_power"].sum())
        for s_ in scores:
            k = min(args.top_k, len(g))
            rec = {"year": y, "score": s_, "n_states": len(g), "n_major": n_major,
                   "auc_major_power": auc_binary(g[s_].values, g["major_power"].values),
                   "major_recall_at_k": (len(set(g[s_].nlargest(k).index)
                                             & set(g.index[g["major_power"] == 1])) / n_major
                                         if n_major > 0 else np.nan)}
            for b_ in benches:
                ok = g[[s_, b_]].dropna()
                if len(ok) >= 5 and ok[b_].nunique() > 1 and ok[s_].nunique() > 1:
                    rec[f"rho_{b_}"] = float(spearmanr(ok[s_], ok[b_]).statistic)
                    rec[f"top{args.top_k}_overlap_{b_}"] = top_k_overlap(ok[s_], ok[b_], args.top_k)
                else:
                    rec[f"rho_{b_}"] = np.nan
                    rec[f"top{args.top_k}_overlap_{b_}"] = np.nan
                if b_ not in controls:
                    rec[f"prho_{b_}"] = partial_spearman(g, s_, b_, controls)
            by_year.append(rec)
    by_year = pd.DataFrame(by_year)
    by_year.to_csv(out_dir / "validation_by_year.csv", index=False)

    metric_cols = [c for c in by_year.columns
                   if c.startswith(("rho_", "prho_", "top", "auc_", "major_recall"))]
    summ = by_year.groupby("score")[metric_cols].median().T
    rho_cols = [c for c in metric_cols if c.startswith(("rho_", "prho_"))]
    share_pos = by_year.groupby("score")[rho_cols].agg(
        lambda d: float((d.dropna() > 0).mean()) if d.notna().any() else np.nan).T
    share_pos.index = [f"share_years_pos_{c}" for c in share_pos.index]

    # Pooled major-power AUC on within-year percentile ranks, with a
    # STATE-cluster bootstrap: the positives are the same handful of states
    # every year, so states (not years) are the effective units.
    sy2 = sy.copy()
    pooled = {}
    states = np.array(sorted(sy2["ccode"].unique()))
    rng = np.random.default_rng(SEED)
    boot_states = [states[rng.integers(0, len(states), len(states))] for _ in range(N_BOOT)]
    by_state = {cc: g.index.to_numpy() for cc, g in sy2.groupby("ccode")}
    # cinc-adjusted score: within-year rank residual of the score on cinc rank
    for s_ in scores:
        sy2[f"pct_{s_}"] = sy2.groupby("year")[s_].rank(pct=True)
        if "cinc" in sy2 and sy2["cinc"].notna().any():
            sy2["_cr"] = sy2.groupby("year")["cinc"].rank(pct=True)
            def _resid(g):
                ok = g[[f"pct_{s_}", "_cr"]].dropna()
                r = pd.Series(np.nan, index=g.index)
                if len(ok) > 3:
                    beta = np.polyfit(ok["_cr"], ok[f"pct_{s_}"], 1)
                    r.loc[ok.index] = ok[f"pct_{s_}"] - np.polyval(beta, ok["_cr"])
                return r
            sy2[f"adj_{s_}"] = sy2.groupby("year", group_keys=False).apply(_resid)
        else:
            sy2[f"adj_{s_}"] = np.nan
    for s_ in scores:
        col = f"pct_{s_}"
        est = auc_binary(sy2[col].values, sy2["major_power"].values)
        bs = []
        for st in boot_states:
            idx = np.concatenate([by_state[c] for c in st])
            d = sy2.loc[idx]
            bs.append(auc_binary(d[col].values, d["major_power"].values))
        bs = np.array(bs, dtype=float)
        ok = sy2[f"adj_{s_}"].notna()
        adj = (auc_binary(sy2.loc[ok, f"adj_{s_}"].values, sy2.loc[ok, "major_power"].values)
               if ok.any() else float("nan"))
        pooled[s_] = (est, float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5)), adj)
    pooled_df = pd.DataFrame({s_: {"pooled_auc_major": v[0], "pooled_auc_major_lo": v[1],
                                   "pooled_auc_major_hi": v[2],
                                   "pooled_auc_major_cinc_adjusted": v[3]}
                              for s_, v in pooled.items()})
    out = pd.concat([summ, share_pos, pooled_df])
    out.to_csv(out_dir / "validation_summary.csv")
    print("\nMedian across years (rows = metric, cols = embeddedness score):")
    print(out.round(3).to_string())

    # Pre-registered verdict for the primary score.
    prim = by_year[by_year["score"] == "neg_centroid"]
    auc, lo, hi, auc_adj = pooled["neg_centroid"]
    verdict = [{"criterion": "C1_pooled_major_auc", "estimate": auc, "ci_lo": lo, "ci_hi": hi,
                "rule": "estimate > 0.70 and ci_lo > 0.50",
                "pass": bool(auc > 0.70 and lo > 0.50)}]
    for cname, col in (("C2_partial_rho_eigenvector", "prho_eigenvector"),
                       ("C3_partial_rho_betweenness", "prho_betweenness")):
        v = prim.set_index("year")[col] if col in prim else pd.Series(dtype=float)
        med = float(v.median()) if v.notna().any() else float("nan")
        clo, chi = year_block_ci(v)
        enough = np.isfinite(clo) and np.isfinite(chi)
        verdict.append({"criterion": cname, "estimate": med, "ci_lo": clo, "ci_hi": chi,
                        "rule": ("median > 0.20 and CI excludes 0" if enough else
                                 f"INSUFFICIENT: fewer than {MIN_BLOCKS} blocks of {BLOCK_LEN} years"),
                        "pass": bool(enough and med > 0.20 and (clo > 0 or chi < 0))})
    verdict = pd.DataFrame(verdict)
    overall = bool(verdict["pass"].all())
    verdict = pd.concat([verdict, pd.DataFrame([{
        "criterion": "OVERALL", "estimate": np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
        "rule": "C1 and C2 and C3 (score = neg_centroid, fixed in advance)",
        "pass": overall},
        {"criterion": "reported_C1_cinc_adjusted_auc", "estimate": auc_adj, "ci_lo": np.nan,
         "ci_hi": np.nan, "rule": "not gated; AUC after removing within-year cinc rank",
         "pass": np.nan}])], ignore_index=True)
    verdict["partial_controls"] = ",".join(controls)
    verdict.to_csv(out_dir / "validation_verdict.csv", index=False)
    print("\nPre-registered verdict (neg_centroid):")
    print(verdict.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
