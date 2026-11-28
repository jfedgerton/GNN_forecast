#!/usr/bin/env python3
"""Set-level interventions (Jared, 2026-11-28), one ensemble member per call.

Two modes (gnn_forecast.set_interventions):
  --mode select     greedy forward selection per focal state on THIS member,
                    from the top --pool single ties of script 19's ranking;
                    writes greedy_sets.csv (run once, on member 0)
  --mode evaluate   evaluates the blocs, matched random sets and (if
                    --greedy-sets is given) the greedy sets on THIS member,
                    with set-vs-sum-of-singles interactions; writes
                    {tag}_set_effects.csv.gz

Selection and evaluation are split so the greedy sets' reported effects come
from members other than the one that chose them (script 28 reports both).

Outputs (--out-dir): greedy_sets.csv | {tag}_set_effects.csv.gz,
{tag}_set_definitions.csv
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gnn_forecast.diagnostic_v3 import (build_sparse_dataset, discover_sparse_layers,
                                        filter_layer_to_cow)
from gnn_forecast.feature_intervention import encode_history
from gnn_forecast.forecast_v3 import EmbeddingGRU, train_gru
from gnn_forecast.heterogeneous_model import HeterogeneousEncoder, HeterogeneousEncoderConfig
from gnn_forecast.node_features import load_node_features
from gnn_forecast.set_interventions import (BLOCS, bloc_edits, evaluate_sets, greedy_select,
                                            matched_random_sets, pool_from_ranking)

SEED = 123
TIE_MEASURES = ["neg_p_partners", "neg_exp_degree", "neg_exp_deg_pct", "neg_eig_cal", "neg_p_majors"]


def load_member(args):
    cow = pd.read_csv(args.cow_membership)
    cow_set = set(zip(cow["ccode"].astype(int), cow["year"].astype(int)))
    filt = {}
    for name, df in discover_sparse_layers(Path(args.data_dir)).items():
        d = filter_layer_to_cow(df, cow_set); attrs = dict(d.attrs)
        d = d[(d["year"] >= args.start_year) & (d["year"] <= args.end_year)].copy()
        d.attrs.update(attrs); filt[name] = d
    ds = build_sparse_dataset(filt, year_range=(args.start_year, args.end_year), cow_set=cow_set)
    feats = load_node_features(Path(args.node_features), ds.ccode_to_idx, ds.years)
    ep = torch.load(args.encoder, map_location="cpu", weights_only=False)
    enc = HeterogeneousEncoder(ep["num_nodes"], HeterogeneousEncoderConfig(**ep["encoder_config"]))
    enc.load_state_dict(ep["encoder_state_dict"]); enc.eval()
    if ep["num_nodes"] != ds.num_nodes:
        raise SystemExit(f"encoder has {ep['num_nodes']} nodes, dataset {ds.num_nodes}")
    if ep.get("ccode_to_idx") and {int(k): int(v) for k, v in ep["ccode_to_idx"].items()} != ds.ccode_to_idx:
        raise SystemExit("encoder node index (ccode_to_idx) differs from the dataset's")
    if args.gru:
        gp = torch.load(args.gru, map_location="cpu", weights_only=False)
        gru = EmbeddingGRU(emb_dim=gp["emb_dim"], hidden_dim=gp["hidden_dim"])
        gru.load_state_dict(gp["gru_state_dict"]); seq_len = int(gp["seq_len"])
    else:
        seq_len = 5
        gru, _ = train_gru(encode_history(enc, ds, feats.by_year), seq_len=seq_len,
                           num_epochs=args.gru_epochs, seed=args.gru_seed, verbose=False)
    return ds, feats, enc, gru.eval(), seq_len


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["select", "evaluate"], required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--gru", default=None)
    ap.add_argument("--gru-seed", type=int, default=SEED)
    ap.add_argument("--gru-epochs", type=int, default=200)
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--cow-membership", default="data/processed/cow_state_membership.csv")
    ap.add_argument("--node-features", default="data/processed/node_features.csv")
    ap.add_argument("--start-year", type=int, default=1948)
    ap.add_argument("--end-year", type=int, default=2016)
    ap.add_argument("--focal", default="2,365,710,750")
    ap.add_argument("--horizons", default="0,1,5,10")
    ap.add_argument("--window", type=int, default=0)
    # select
    ap.add_argument("--ranking", default=None, help="script 19 isolation_ranking_summary.csv.gz")
    ap.add_argument("--pool", type=int, default=200)
    ap.add_argument("--k-max", type=int, default=10)
    ap.add_argument("--select-horizon", type=int, default=5)
    ap.add_argument("--select-stat", default="neg_p_partners")
    # evaluate
    ap.add_argument("--n-random", type=int, default=200)
    ap.add_argument("--n-random-interaction", type=int, default=50,
                    help="random draws per bloc that also get single-tie interactions")
    ap.add_argument("--greedy-sets", default=None, help="greedy_sets.csv from --mode select")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--tag", default="member0")
    ap.add_argument("--calibration", choices=["oos", "per_horizon"], default="oos",
                    help="oos (default): refit encoder + GRU at origins t-k (GPT audit fix); "
                         "per_horizon: legacy, final models reused (NOT out of sample)")
    ap.add_argument("--oos-origins", default="15,10,5", help="origins as years back from t")
    ap.add_argument("--origin-encoder-epochs", type=int, default=200)
    ap.add_argument("--out-dir", default="outputs/set_interventions")
    args = ap.parse_args()
    n = args.threads or (int(os.environ["OMP_NUM_THREADS"]) if os.environ.get("OMP_NUM_THREADS") else None)
    if n:
        torch.set_num_threads(n)
    torch.manual_seed(SEED); np.random.seed(SEED)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    ds, feats, enc, gru, seq_len = load_member(args)
    focal = [int(x) for x in args.focal.split(",")]
    fidx = [ds.ccode_to_idx[c] for c in focal if c in ds.ccode_to_idx]
    cache: dict = {}
    if args.calibration == "oos":
        from gnn_forecast.oos_real import oos_calibrations_real
        hz_all = sorted({*[int(x) for x in args.horizons.split(",")], args.select_horizon} - {0})
        cache["oos_cals"], oos_rep = oos_calibrations_real(
            ds, Path(args.node_features), hz_all,
            origins_back=[int(x) for x in args.oos_origins.split(",")], seq_len=seq_len,
            encoder_epochs=args.origin_encoder_epochs, gru_epochs=args.gru_epochs, seed=args.gru_seed)
        oos_rep.to_csv(out / f"{args.tag}_{args.mode}_oos_calibration.csv", index=False)

    if args.mode == "select":
        if not args.ranking:
            raise SystemExit("--mode select needs --ranking (script 19 summary)")
        summ = pd.read_csv(args.ranking)
        paths = []
        for f in focal:
            pool = pool_from_ranking(summ, ds, f, top=args.pool, horizon=args.select_horizon,
                                     window_i=args.window)
            print(f"focal {f}: pool {len(pool)}", flush=True)
            p = greedy_select(enc, gru, ds, feats.by_year, pool, f, seq_len, k_max=args.k_max,
                              horizon=args.select_horizon, stat=args.select_stat,
                              window_i=args.window, tie_cache=cache)
            p["selected_on"] = args.tag
            paths.append(p)
        g = pd.concat(paths, ignore_index=True)
        idx_cc = {v: k for k, v in ds.ccode_to_idx.items()}
        g["a_ccode"] = g.a_idx.map(idx_cc); g["b_ccode"] = g.b_idx.map(idx_cc)
        g.to_csv(out / "greedy_sets.csv", index=False)
        print(g.to_string(index=False))
        return

    sets, defs, null_notes = [], [], []
    for b in BLOCS:
        ed = bloc_edits(ds, b, window_max=args.window)
        if not ed:
            print(f"bloc {b.name}: no edits at t (skipped)", flush=True)
            continue
        sets.append({"set_id": b.name, "kind": "bloc", "edits": ed})
        relaxed = []
        try:
            rs, relaxed = matched_random_sets(ds, ed, fidx, args.n_random, seed=SEED,
                                              window_max=args.window)
        except ValueError as e:
            print(f"bloc {b.name}: no matched null ({e})", flush=True); rs = []
        if relaxed:
            print(f"bloc {b.name}: null matched on (layer, op) only for {relaxed}", flush=True)
        null_notes.append({"set_id": b.name, "n_random": len(rs),
                           "relaxed_cells": ";".join(f"{c[0]}/{c[1]}/{'focal' if c[2] else 'other'}"
                                                     for c in relaxed)})
        for d_, r in enumerate(rs):
            sets.append({"set_id": f"{b.name}__rand{d_:03d}", "kind": "random", "draw": d_,
                         "edits": r, "interaction": d_ < args.n_random_interaction})
        print(f"bloc {b.name}: {len(ed)} edits, {len(rs)} random sets", flush=True)
    if args.greedy_sets:
        g = pd.read_csv(args.greedy_sets)
        idx = ds.ccode_to_idx
        for f, gg in g.groupby("focal_ccode"):
            gg = gg.sort_values("step")
            ed = [(r.layer, min(idx[r.a_ccode], idx[r.b_ccode]), max(idx[r.a_ccode], idx[r.b_ccode]), r.op)
                  for r in gg.itertuples()]
            for k in range(1, len(ed) + 1):          # every prefix of the greedy path
                sets.append({"set_id": f"greedy_{f}_k{k}", "kind": "greedy", "edits": ed[:k],
                             "interaction": k == len(ed)})
    for s in sets:
        for ln, a, b, op in s["edits"]:
            defs.append({"set_id": s["set_id"], "kind": s["kind"], "layer": ln, "a_idx": a,
                         "b_idx": b, "op": op})
    pd.DataFrame(defs).to_csv(out / f"{args.tag}_set_definitions.csv", index=False)
    pd.DataFrame(null_notes).to_csv(out / f"{args.tag}_null_matching.csv", index=False)
    hz = [int(x) for x in args.horizons.split(",")]
    res = evaluate_sets(enc, gru, ds, feats.by_year, sets, focal, seq_len, horizons=hz,
                        window_i=args.window, tie_cache=cache, measures=TIE_MEASURES)
    res["member"] = args.tag
    res.to_csv(out / f"{args.tag}_set_effects.csv.gz", index=False)
    print(f"wrote {len(res):,} rows ({len(sets)} sets)")


if __name__ == "__main__":
    main()
