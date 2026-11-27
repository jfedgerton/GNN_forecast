#!/usr/bin/env python3
"""Validate embeddedness as an OUTCOME against states known to be central.

Added 2026-11-27 (Jared's design). Question: do the states the R-GCN
embedding marks as "embedded" match the states IR scholars treat as
central? If not, knockout effects on embeddedness are uninterpretable.

Embeddedness scores per state-year (from a trained encoder):
  neg_centroid   = -centroid_distance   (hypothesis: closer to centroid = embedded;
                                         this is the paper's definition)
  pos_centroid   = +centroid_distance   (reverse direction, reported as a diagnostic,
                                         NOT as a second chance to pass)
  mean_cosine    = mean cosine similarity to all other states

Benchmarks per state-year:
  major_power    COW major-power status (hard-coded below)
  cinc           raw CINC from node_features.csv
  deg_any, eigenvector, betweenness   networkx on the merged (any-layer) graph
  deg_<layer>    degree in each layer
  diplomatic     optional, --diplomatic-csv with columns ccode, year, value
                 (e.g. COW Diplomatic Exchange in-degree). Not bundled.

Evaluation is restricted to COW system members in that year.
Per year: Spearman rho of each score with each continuous benchmark;
top-10 overlap with the top-10 by each benchmark; AUC of each score for
major-power status.

Outputs (<out-dir>):
  embeddedness_state_year.csv     scores + benchmarks per state-year
  validation_by_year.csv          rho / overlap / AUC per year
  validation_summary.csv          medians across years + share of years rho > 0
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
    src_in = [(int(c), int(y)) in cow_set for c, y in zip(df["source_ccode"], df["year"])]
    tgt_in = [(int(c), int(y)) in cow_set for c, y in zip(df["target_ccode"], df["year"])]
    keep = pd.Series(src_in) & pd.Series(tgt_in)
    return df[keep.values].reset_index(drop=True)


def auc_binary(score: np.ndarray, label: np.ndarray) -> float:
    pos = label == 1
    n_p, n_n = int(pos.sum()), int((~pos).sum())
    if n_p == 0 or n_n == 0:
        return float("nan")
    r = rankdata(score, method="average")
    return float((r[pos].sum() - n_p * (n_p + 1) / 2) / (n_p * n_n))


def top_k_overlap(a: pd.Series, b: pd.Series, k: int) -> float:
    ta = set(a.nlargest(k).index)
    tb = set(b.nlargest(k).index)
    return len(ta & tb) / k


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
    cow_filtered = {}
    for name, df in layer_dfs.items():
        d = filter_layer_to_cow(df, cow_set)
        cow_filtered[name] = d[(d["year"] >= args.start_year) & (d["year"] <= args.end_year)].copy()
    ds = build_sparse_dataset(cow_filtered, year_range=(args.start_year, args.end_year),
                              symmetrize=not args.legacy_graph)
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
    cinc = raw.set_index(["ccode", "year"])["cinc"] if "cinc" in raw.columns else None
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
        # Centroid over ALL nodes, exactly as edge_intervention computes it.
        cd = torch.linalg.vector_norm(z - z.mean(0, keepdim=True), dim=1).numpy()
        u = z / torch.linalg.vector_norm(z, dim=1, keepdim=True).clamp_min(1e-8)
        cos = (u @ u.T).numpy(); np.fill_diagonal(cos, 0.0)
        mcos = cos.sum(1) / (z.shape[0] - 1)

        G = nx.Graph(); G.add_nodes_from(range(ds.num_nodes))
        layer_deg = {}
        for ln in ds.layer_names:
            ld = np.zeros(ds.num_nodes)
            if snap.layer_mask.get(ln, False):
                ei = snap.edge_indices[ln].numpy()
                Gl = nx.Graph(); Gl.add_nodes_from(range(ds.num_nodes))
                Gl.add_edges_from(zip(ei[0].tolist(), ei[1].tolist()))
                G.add_edges_from(Gl.edges())
                ld = np.array([Gl.degree(i) for i in range(ds.num_nodes)], dtype=float)
            layer_deg[ln] = ld
        members = [i for i in range(ds.num_nodes) if (idx_to_cc[i], y) in cow_set]
        H = G.subgraph(members).copy()
        try:
            eig = nx.eigenvector_centrality_numpy(H) if H.number_of_edges() else {}
        except Exception:
            eig = {}
        btw = nx.betweenness_centrality(H) if H.number_of_edges() else {}
        for i in members:
            cc = idx_to_cc[i]
            r = {"ccode": cc, "year": y,
                 "centroid_distance": float(cd[i]),
                 "neg_centroid": -float(cd[i]), "pos_centroid": float(cd[i]),
                 "mean_cosine": float(mcos[i]),
                 "major_power": is_major(cc, y),
                 "cinc": float(cinc.get((cc, y), np.nan)) if cinc is not None else np.nan,
                 "deg_any": float(H.degree(i)),
                 "eigenvector": float(eig.get(i, np.nan)),
                 "betweenness": float(btw.get(i, np.nan))}
            for ln, ld in layer_deg.items():
                r[f"deg_{ln}"] = float(ld[i])
            if dip is not None:
                r["diplomatic"] = float(dip.get((cc, y), np.nan))
            rows.append(r)

    sy = pd.DataFrame(rows)
    sy.to_csv(out_dir / "embeddedness_state_year.csv", index=False)

    scores = ["neg_centroid", "pos_centroid", "mean_cosine"]
    benches = ["cinc", "deg_any", "eigenvector", "betweenness"] + \
              [f"deg_{ln}" for ln in ds.layer_names] + \
              (["diplomatic"] if dip is not None else [])
    by_year = []
    for y, g in sy.groupby("year"):
        g = g.set_index("ccode")
        for s in scores:
            rec = {"year": y, "score": s, "n_states": len(g),
                   "auc_major_power": auc_binary(g[s].values, g["major_power"].values),
                   "top_k_overlap_major": (len(set(g[s].nlargest(args.top_k).index)
                                               & set(g.index[g["major_power"] == 1]))
                                           / max(int(g["major_power"].sum()), 1))}
            for b in benches:
                ok = g[[s, b]].dropna()
                if len(ok) >= 5 and ok[b].nunique() > 1:
                    rec[f"rho_{b}"] = float(spearmanr(ok[s], ok[b]).statistic)
                    rec[f"top{args.top_k}_overlap_{b}"] = top_k_overlap(ok[s], ok[b], args.top_k)
                else:
                    rec[f"rho_{b}"] = np.nan
                    rec[f"top{args.top_k}_overlap_{b}"] = np.nan
            by_year.append(rec)
    by_year = pd.DataFrame(by_year)
    by_year.to_csv(out_dir / "validation_by_year.csv", index=False)

    metric_cols = [c for c in by_year.columns if c.startswith(("rho_", "top", "auc_"))]
    summ = by_year.groupby("score")[metric_cols].median().T
    share_pos = by_year.groupby("score")[[c for c in metric_cols if c.startswith("rho_")]] \
        .apply(lambda d: (d > 0).mean()).T
    share_pos.index = [f"share_years_pos_{c}" for c in share_pos.index]
    out = pd.concat([summ, share_pos])
    out.to_csv(out_dir / "validation_summary.csv")
    print("\nMedian across years (rows = metric, cols = embeddedness score):")
    print(out.round(3).to_string())
    print("\nReading guide: the paper's definition is neg_centroid. It passes face "
          "validity only if its rho with CINC and centralities is positive in most years "
          "and auc_major_power is well above 0.5. pos_centroid is shown to reveal a "
          "reversed scale; a better pos_centroid result means the definition, not the "
          "data, needs rethinking.")


if __name__ == "__main__":
    main()
