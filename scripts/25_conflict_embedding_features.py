#!/usr/bin/env python3
"""Conflict forecast, step 2 (Jared, 2026-11-28): dyadic embedding features
for one walk-forward split, from an encoder and GRU trained ONLY on years
<= split (leakage rule 1).

For every year y in [split - lookback, split] and every member dyad
(ccode1 < ccode2) at y:
  dot_obs, dist_obs        z_i . z_j and ||z_i - z_j|| of the OBSERVED
                           encoded embeddings at y            (model M1)
  dot_fc_h, dist_fc_h      the same, averaged over the GRU forecast years
                           y+1..y+h, rolled out from the window ending at y
                           (model M2), for each h in --horizons
Rows with y = split are the test rows; earlier rows train the logits in
script 26. Note: the GRU is trained on years <= split, so for training rows
its forecasts of y+1..y+h are in-sample (mild optimism for M2's
coefficients; the test rows are clean).

Outputs (--out-dir): emb_features_split{split}.csv.gz,
encoder_split{split}.pt, gru_split{split}.pt
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gnn_forecast.diagnostic_v3 import (build_sparse_dataset, discover_sparse_layers,
                                        filter_layer_to_cow, member_indices,
                                        train_encoder_heldout)
from gnn_forecast.feature_intervention import encode_history
from gnn_forecast.forecast_v3 import train_gru
from gnn_forecast.isolation_ranking import rollout_batched
from gnn_forecast.node_features import load_node_features

SEED = 123


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=int, required=True)
    ap.add_argument("--horizons", default="5,10")
    ap.add_argument("--lookback", type=int, default=20)
    ap.add_argument("--encoder-epochs", type=int, default=200)
    ap.add_argument("--gru-epochs", type=int, default=200)
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--cow-membership", default="data/processed/cow_state_membership.csv")
    ap.add_argument("--node-features", default="data/processed/node_features.csv")
    ap.add_argument("--start-year", type=int, default=1948)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out-dir", default="outputs/conflict_forecast")
    args = ap.parse_args()
    n = args.threads or (int(os.environ["OMP_NUM_THREADS"]) if os.environ.get("OMP_NUM_THREADS") else None)
    if n:
        torch.set_num_threads(n)
    torch.manual_seed(SEED); np.random.seed(SEED)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    hz = [int(x) for x in args.horizons.split(",")]
    s = args.split

    cow = pd.read_csv(args.cow_membership)
    cow_set = set(zip(cow["ccode"].astype(int), cow["year"].astype(int)))
    filt = {}
    for name, df in discover_sparse_layers(Path(args.data_dir)).items():
        d = filter_layer_to_cow(df, cow_set); attrs = dict(d.attrs)
        d = d[(d["year"] >= args.start_year) & (d["year"] <= s)].copy()   # nothing after the split
        d.attrs.update(attrs); filt[name] = d
    ds = build_sparse_dataset(filt, year_range=(args.start_year, s), cow_set=cow_set)
    if max(ds.years) != s:
        raise SystemExit(f"dataset ends at {max(ds.years)}, expected split {s}")
    feats = load_node_features(Path(args.node_features), ds.ccode_to_idx, ds.years)

    res = train_encoder_heldout(ds, feats.by_year, feats.num_features,
                                num_epochs=args.encoder_epochs, seed=SEED, verbose=True)
    enc = res["encoder"].eval()
    emb = encode_history(enc, ds, feats.by_year)
    gru, _ = train_gru(emb, seq_len=5, num_epochs=args.gru_epochs, seed=SEED, verbose=False)
    gru.eval()
    torch.save({"encoder_state_dict": enc.state_dict(), "encoder_config": vars(res["enc_cfg"]),
                "num_nodes": ds.num_nodes, "ccode_to_idx": ds.ccode_to_idx, "split": s,
                "best_auc": res["best_auc"]}, out / f"encoder_split{s}.pt")
    torch.save({"gru_state_dict": gru.state_dict(), "split": s}, out / f"gru_split{s}.pt")

    idx_to_cc = {v: k for k, v in ds.ccode_to_idx.items()}
    H = max(hz)
    parts = []
    for y in range(s - args.lookback, s + 1):
        win_years = list(range(y - 4, y + 1))
        if any(w not in emb for w in win_years):
            continue
        win = torch.stack([emb[w] for w in win_years], 0)
        roll = rollout_batched(gru, win.unsqueeze(0), H)[0]             # [H, N, D]
        mem = np.asarray(sorted(member_indices(ds, y)))
        iu = np.triu_indices(len(mem), 1)
        cc = np.array([idx_to_cc[i] for i in mem])
        a, b = cc[iu[0]], cc[iu[1]]
        swap = a > b
        c1, c2 = np.where(swap, b, a), np.where(swap, a, b)
        z = emb[y][mem].double()
        row = {"year": y, "ccode1": c1, "ccode2": c2,
               "dot_obs": (z @ z.T).numpy()[iu],
               "dist_obs": torch.cdist(z, z).numpy()[iu]}
        for h in hz:
            zf = roll[:h][:, mem].double()                               # [h, M, D]
            row[f"dot_fc_h{h}"] = (zf @ zf.transpose(1, 2)).mean(0).numpy()[iu]
            row[f"dist_fc_h{h}"] = torch.cdist(zf, zf).mean(0).numpy()[iu]
        parts.append(pd.DataFrame(row))
        print(f"  year {y}: {len(iu[0])} dyads", flush=True)
    feat = pd.concat(parts, ignore_index=True)
    feat["split"] = s
    feat.to_csv(out / f"emb_features_split{s}.csv.gz", index=False)
    print(f"wrote {len(feat):,} rows (split {s}, encoder held-out AUC {res['best_auc']:.3f})")


if __name__ == "__main__":
    main()
