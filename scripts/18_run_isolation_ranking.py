#!/usr/bin/env python3
"""Isolation ranking sweep for one encoder + GRU (one ensemble member).

Scores every candidate tie addition / deletion (see
gnn_forecast.isolation_ranking) for each focal state (default USA, RUS,
CHN, IND), toggled over windows t-i..t (default i = 0, 2, 4), at forecast
horizons t+h. Positive delta_cd = the focal state is MORE ISOLATED.

If --gru is not given, a GRU is trained on this encoder's embedding
history with --gru-seed (used for ensemble members, where each member has
its own encoder). For years-bootstrap members the encoder saw resampled
years, but the GRU is trained on the full contiguous embedding history,
since it needs consecutive-year sequences.

Outputs (in --out-dir, file stem = --tag):
  {tag}_candidates.csv      candidate table (identical across members)
  {tag}_sweep_long.csv.gz   candidate x i x focal x horizon deltas
  {tag}_audit.csv           years changed / skipped per candidate x i
  {tag}_layer_coverage.csv  which layers have data at t (others have no candidates)
  {tag}_run_info.json       timing and settings
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gnn_forecast.diagnostic_v3 import (
    discover_sparse_layers, build_sparse_dataset, filter_layer_to_cow,
)
from gnn_forecast.feature_intervention import encode_history
from gnn_forecast.forecast_v3 import EmbeddingGRU, train_gru
from gnn_forecast.heterogeneous_model import (
    HeterogeneousEncoder, HeterogeneousEncoderConfig,
)
from gnn_forecast.isolation_ranking import (
    SweepConfig, build_candidates, layer_coverage, run_isolation_sweep,
)
from gnn_forecast.node_features import load_node_features

SEED = 123


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--gru", default=None, help="GRU weights; if omitted, train one.")
    ap.add_argument("--gru-seed", type=int, default=SEED)
    ap.add_argument("--gru-epochs", type=int, default=200)
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--cow-membership", default="data/processed/cow_state_membership.csv")
    ap.add_argument("--node-features", default="data/processed/node_features.csv")
    ap.add_argument("--start-year", type=int, default=1948)
    ap.add_argument("--end-year", type=int, default=2016)
    ap.add_argument("--focal", default="2,365,710,750")
    ap.add_argument("--windows", default="0,2,4")
    ap.add_argument("--horizons", default="1,2,3,5,7,10")
    ap.add_argument("--n-shared", type=int, default=500)
    ap.add_argument("--n-random", type=int, default=500)
    ap.add_argument("--candidate-seed", type=int, default=SEED,
                    help="Keep fixed across members so candidates match.")
    ap.add_argument("--max-candidates", type=int, default=None,
                    help="Smoke/timing only: first N candidates.")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--tag", default="member")
    ap.add_argument("--calibration", choices=["oos", "per_horizon"], default="oos",
                    help="oos (default): refit encoder + GRU at origins t-k (GPT audit fix); "
                         "per_horizon: legacy, final models reused (NOT out of sample)")
    ap.add_argument("--oos-origins", default="15,10,5", help="origins as years back from t")
    ap.add_argument("--origin-encoder-epochs", type=int, default=200)
    ap.add_argument("--out-dir", default="outputs/isolation_ranking")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(SEED); np.random.seed(SEED)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    cow = pd.read_csv(args.cow_membership)
    cow_set = set(zip(cow["ccode"].astype(int), cow["year"].astype(int)))
    layer_dfs = discover_sparse_layers(Path(args.data_dir))
    filt = {}
    for name, df in layer_dfs.items():
        d = filter_layer_to_cow(df, cow_set)
        attrs = dict(d.attrs)
        d = d[(d["year"] >= args.start_year) & (d["year"] <= args.end_year)].copy()
        d.attrs.update(attrs)
        filt[name] = d
    dataset = build_sparse_dataset(filt, year_range=(args.start_year, args.end_year),
                                   cow_set=cow_set)
    feats = load_node_features(Path(args.node_features), dataset.ccode_to_idx, dataset.years)

    enc_payload = torch.load(args.encoder, map_location="cpu", weights_only=False)
    enc_cfg = HeterogeneousEncoderConfig(**enc_payload["encoder_config"])
    encoder = HeterogeneousEncoder(enc_payload["num_nodes"], enc_cfg)
    encoder.load_state_dict(enc_payload["encoder_state_dict"]); encoder.eval()
    if enc_payload["num_nodes"] != dataset.num_nodes:
        raise SystemExit(f"encoder has {enc_payload['num_nodes']} nodes, dataset has "
                         f"{dataset.num_nodes}; build the dataset with the same inputs")
    if enc_payload.get("ccode_to_idx") and {int(k): int(v) for k, v in enc_payload["ccode_to_idx"].items()} != dataset.ccode_to_idx:
        raise SystemExit("encoder node index (ccode_to_idx) differs from the dataset's")

    if args.gru:
        gp = torch.load(args.gru, map_location="cpu", weights_only=False)
        gru = EmbeddingGRU(emb_dim=gp["emb_dim"], hidden_dim=gp["hidden_dim"])
        gru.load_state_dict(gp["gru_state_dict"]); seq_len = int(gp["seq_len"])
        gru_source = args.gru
    else:
        seq_len = 5
        emb = encode_history(encoder, dataset, feats.by_year)
        gru, hist = train_gru(emb, seq_len=seq_len, num_epochs=args.gru_epochs,
                              seed=args.gru_seed, verbose=False)
        torch.save({"gru_state_dict": gru.state_dict(), "emb_dim": gru.emb_dim,
                    "hidden_dim": gru.gru.hidden_size, "seq_len": seq_len,
                    "seed": args.gru_seed, "best_val": hist["best_val"]},
                   out / f"{args.tag}_gru.pt")
        gru_source = f"trained here (seed {args.gru_seed}, best val {hist['best_val'][0]:.5f})"
    gru.eval()

    focal = tuple(int(x) for x in args.focal.split(","))
    cfg = SweepConfig(focal_ccodes=focal,
                      windows=tuple(int(x) for x in args.windows.split(",")),
                      horizons=tuple(int(x) for x in args.horizons.split(",")),
                      batch_size=args.batch_size, calibration=args.calibration)
    cand = build_candidates(dataset, focal, n_shared_per_layer=args.n_shared,
                            n_random_per_layer=args.n_random, seed=args.candidate_seed)
    cand.to_csv(out / f"{args.tag}_candidates.csv", index=False)
    cov = layer_coverage(dataset, seq_len)
    cov.to_csv(out / f"{args.tag}_layer_coverage.csv", index=False)
    dropped = cov[~cov["in_ranking"]]
    if len(dropped):
        print("  NOTE layers with no data at t are NOT in the ranking: "
              + ", ".join(f"{r.layer} (last year {r.last_observed_year})" for r in dropped.itertuples()))
    print(f"Candidates: {len(cand)} "
          f"({(cand.op == 'remove').sum()} removals, {(cand.op == 'add').sum()} additions; "
          f"frames {cand.frame.value_counts().to_dict()})")
    if args.max_candidates:
        cand = cand.head(args.max_candidates)
    t1 = time.time()
    oos = None
    if args.calibration == "oos":
        from gnn_forecast.oos_real import oos_calibrations_real
        th = [h for h in cfg.horizons if h in cfg.tie_horizons]
        oos, oos_rep = oos_calibrations_real(
            dataset, Path(args.node_features), th,
            origins_back=[int(x) for x in args.oos_origins.split(",")], seq_len=seq_len,
            encoder_epochs=args.origin_encoder_epochs, gru_epochs=args.gru_epochs, seed=args.gru_seed)
        oos_rep.to_csv(out / f"{args.tag}_oos_calibration.csv", index=False)
    long, audit = run_isolation_sweep(encoder, gru, dataset, feats.by_year, cand,
                                      seq_len=seq_len, config=cfg, oos_calibrations=oos)
    t2 = time.time()
    long.to_csv(out / f"{args.tag}_sweep_long.csv.gz", index=False)
    audit.to_csv(out / f"{args.tag}_audit.csv", index=False)
    info = {"tag": args.tag, "encoder": args.encoder, "gru": gru_source,
            "last_year": dataset.years[-1], "n_candidates": int(len(cand)),
            "n_rows": int(len(long)), "seconds_setup": round(t1 - t0, 1),
            "seconds_sweep": round(t2 - t1, 1),
            "seconds_per_candidate": round((t2 - t1) / max(len(cand), 1), 4),
            "torch_threads": torch.get_num_threads(), "settings": vars(args)}
    (out / f"{args.tag}_run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps({k: v for k, v in info.items() if k != "settings"}, indent=2))


if __name__ == "__main__":
    main()
