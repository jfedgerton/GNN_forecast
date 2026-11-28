#!/usr/bin/env python3
"""Pilot: do large edits to a focal state's own ties move its embeddedness
in the expected direction, on every measure, monotonically?

Run before the full isolation ranking (scripts 18-19). See
gnn_forecast.isolation_pilot for the measures (all oriented so POSITIVE =
MORE ISOLATED) and the edit rules.

Expected signs for the edited focal state:
  remove_all / remove_frac  -> delta > 0 (more isolated)
  add_random / add_hubs     -> delta < 0 (more embedded)

Checks per focal x measure x horizon (reported, not a pass/fail gate;
Jared reviews them before the full run):
  sign_remove_all_layers   sign of removing every own tie in every layer
  sign_add_hubs_max        sign of adding ties to the top-degree members
  mean_add_random_max      mean over draws, largest add count
  rho_remove_dose          Spearman(q, delta) over remove_frac draws (+ expected)
  rho_add_dose             Spearman(n, delta) over add_random draws (- expected)
  flip_remove / flip_add   mean delta at some dose has the opposite sign
                           to the largest dose (non-monotone)
  artifact_flag            cd says LESS isolated after removing all ties
                           while the majority of the other measures say MORE

Outputs (in --out-dir, one set per encoder tag):
  {tag}_pilot_deltas.csv, {tag}_pilot_baseline.csv, {tag}_pilot_checks.csv,
  {tag}_pilot_agreement.csv, fig_pilot_dose_{tag}_{focal}.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gnn_forecast.diagnostic_v3 import (
    discover_sparse_layers, build_sparse_dataset, filter_layer_to_cow,
)
from gnn_forecast.feature_intervention import encode_history
from gnn_forecast.forecast_v3 import EmbeddingGRU, train_gru
from gnn_forecast.heterogeneous_model import HeterogeneousEncoder, HeterogeneousEncoderConfig
from gnn_forecast.isolation_pilot import MEASURES, build_pilot_scenarios, run_pilot_scenarios
from gnn_forecast.node_features import load_node_features

SEED = 123
FOCAL_NAMES = {2: "USA", 365: "Russia", 710: "China", 750: "India"}
EXPECT = {"remove_all": 1, "remove_frac": 1, "add_random": -1, "add_hubs": -1}


def main() -> None:
    ap = argparse.ArgumentParser()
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
    ap.add_argument("--window-i", type=int, default=4)
    ap.add_argument("--horizons", default="0,1,5,10")
    ap.add_argument("--n-draws", type=int, default=10)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--out-dir", default="outputs/isolation_pilot")
    args = ap.parse_args()
    torch.manual_seed(SEED); np.random.seed(SEED)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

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
    if args.gru:
        gp = torch.load(args.gru, map_location="cpu", weights_only=False)
        gru = EmbeddingGRU(emb_dim=gp["emb_dim"], hidden_dim=gp["hidden_dim"])
        gru.load_state_dict(gp["gru_state_dict"]); seq_len = int(gp["seq_len"])
    else:
        seq_len = 5
        gru, _ = train_gru(encode_history(enc, ds, feats.by_year), seq_len=seq_len,
                           num_epochs=args.gru_epochs, seed=args.gru_seed, verbose=False)
    gru.eval()

    focal = [int(x) for x in args.focal.split(",")]
    hz = [int(x) for x in args.horizons.split(",")]
    scen = build_pilot_scenarios(ds, focal, n_draws=args.n_draws, seed=SEED)
    print(f"{len(scen)} pilot scenarios")
    deltas, base = run_pilot_scenarios(enc, gru, ds, feats.by_year, scen, focal, seq_len,
                                       window_i=args.window_i, horizons=hz)
    deltas = deltas.merge(base[["horizon", "focal_ccode", "measure", "member_sd"]],
                          on=["horizon", "focal_ccode", "measure"])
    deltas["delta_sd"] = deltas["delta"] / deltas["member_sd"]
    deltas.to_csv(out / f"{args.tag}_pilot_deltas.csv", index=False)
    base.to_csv(out / f"{args.tag}_pilot_baseline.csv", index=False)

    own = deltas[deltas["edited_focal"] == deltas["focal_ccode"]]
    checks = []
    for (fc, m, h), d in own.groupby(["focal_ccode", "measure", "horizon"]):
        ra = d[(d.kind == "remove_all") & (d.layer == "all")]["delta"]
        rf = d[d.kind == "remove_frac"]
        ar = d[d.kind == "add_random"]
        ah = d[d.kind == "add_hubs"]
        mr = rf.groupby("q")["delta"].mean(); ma = ar.groupby("q")["delta"].mean()
        row = {"focal_ccode": fc, "focal": FOCAL_NAMES.get(fc, fc), "measure": m, "horizon": h,
               "sign_remove_all_layers": float(np.sign(ra.iloc[0])) if len(ra) else np.nan,
               "delta_sd_remove_all_layers": float(d[(d.kind == "remove_all") & (d.layer == "all")]["delta_sd"].iloc[0]) if len(ra) else np.nan,
               "sign_add_hubs_max": float(np.sign(ah[ah.q == ah.q.max()]["delta"].iloc[0])) if len(ah) else np.nan,
               "mean_add_random_max": float(ma.iloc[-1]) if len(ma) else np.nan,
               "rho_remove_dose": stats.spearmanr(rf.q, rf.delta)[0] if rf.q.nunique() > 1 else np.nan,
               "rho_add_dose": stats.spearmanr(ar.q, ar.delta)[0] if ar.q.nunique() > 1 else np.nan,
               "flip_remove": bool(len(mr) and (np.sign(mr) != np.sign(mr.iloc[-1])).any()),
               "flip_add": bool(len(ma) and (np.sign(ma) != np.sign(ma.iloc[-1])).any())}
        row["expected_signs"] = bool(row["sign_remove_all_layers"] == 1
                                     and row["sign_add_hubs_max"] == -1
                                     and row["mean_add_random_max"] < 0)
        checks.append(row)
    checks = pd.DataFrame(checks)
    # artifact flag: cd says less isolated after removing everything, others say more
    flags = []
    for (fc, h), d in checks.groupby(["focal_ccode", "horizon"]):
        cd = d[d.measure == "cd"]["sign_remove_all_layers"].iloc[0]
        oth = d[d.measure != "cd"]["sign_remove_all_layers"]
        flags.append({"focal_ccode": fc, "horizon": h,
                      "artifact_flag": bool(cd < 0 and (oth > 0).mean() > 0.5)})
    checks = checks.merge(pd.DataFrame(flags), on=["focal_ccode", "horizon"])
    checks.to_csv(out / f"{args.tag}_pilot_checks.csv", index=False)

    agree = []
    for h, d in own.groupby("horizon"):
        w = d.pivot_table(index=["label", "focal_ccode"], columns="measure", values="delta")
        for m in MEASURES:
            if m == "cd" or m not in w:
                continue
            ok = w[["cd", m]].dropna()
            agree.append({"horizon": h, "measure": m, "n_scenarios": len(ok),
                          "spearman_with_cd": stats.spearmanr(ok["cd"], ok[m])[0],
                          "sign_agreement": float((np.sign(ok["cd"]) == np.sign(ok[m])).mean())})
    agree = pd.DataFrame(agree)
    agree.to_csv(out / f"{args.tag}_pilot_agreement.csv", index=False)

    for fc in focal:
        d = own[own.focal_ccode == fc]
        if d.empty:
            continue
        fig, axes = plt.subplots(2, len(MEASURES), figsize=(3.2 * len(MEASURES), 6.5),
                                 constrained_layout=True)
        for c, m in enumerate(MEASURES):
            for r, (kind, xl) in enumerate([("remove_frac", "Share of own ties removed"),
                                            ("add_random", "New random ties added")]):
                ax = axes[r, c]
                for h in hz:
                    s = d[(d.kind == kind) & (d.measure == m) & (d.horizon == h)]
                    g = s.groupby("q")["delta_sd"].agg(["mean", "std"]).reset_index()
                    ax.errorbar(g["q"], g["mean"], yerr=g["std"].fillna(0), marker="o",
                                capsize=2, label=f"h={h}")
                ax.axhline(0, color="black", lw=0.8)
                ax.set_title(m, fontsize=9); ax.set_xlabel(xl, fontsize=8)
                if c == 0:
                    ax.set_ylabel("Δ (member SD units)\npositive = more isolated", fontsize=8)
        axes[0, -1].legend(fontsize=7)
        fig.suptitle(f"{FOCAL_NAMES.get(fc, fc)}: dose response by embeddedness measure "
                     f"(window i={args.window_i}; bars = SD over random draws)", fontsize=10)
        fig.savefig(out / f"fig_pilot_dose_{args.tag}_{FOCAL_NAMES.get(fc, fc)}.png", dpi=200)
        plt.close(fig)

    pd.set_option("display.width", 200)
    print(base[base.horizon == 0].pivot_table(index="focal_ccode", columns="measure",
                                               values="pctile_among_members").round(1))
    print(checks[["focal", "measure", "horizon", "sign_remove_all_layers", "sign_add_hubs_max",
                  "mean_add_random_max", "rho_remove_dose", "rho_add_dose", "flip_remove",
                  "flip_add", "expected_signs", "artifact_flag"]].to_string(index=False))
    print(agree.to_string(index=False))


if __name__ == "__main__":
    main()
