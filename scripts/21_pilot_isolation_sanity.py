#!/usr/bin/env python3
"""Pilot: do edits to a focal state's own ties move its embeddedness in
the expected direction, on every measure, monotonically, and at the
single-tie scale the ranking uses?

Run before the full isolation ranking (scripts 18-19). See
gnn_forecast.isolation_pilot for the measures (all oriented so POSITIVE =
MORE ISOLATED, except the diagnostic "norm") and the edit rules.

Ground truth is the edit itself:
  remove_all / remove_frac / remove_single -> delta > 0 (more isolated)
  add_random / add_hubs / add_single       -> delta < 0 (more embedded)

The headline artifact test (Jared's concern that unique states look MORE
embedded after losing ties) is in {tag}_pilot_artifact_summary.csv:
  cd_artifact_remove_all            cd falls after removing EVERY own tie
  cd_share_single_remove_wrong_sign share of single own-tie deletions that
                                    lower cd (the ranking's unit)
  cd_fixed_centroid_remove_all      same edit, distance to the BASELINE
                                    centroid (focal movement only)
  norm_remove_all                   change in ||z_f|| (hub shrinkage)
  normfree_agree_remove_all         neg_cos and neg_knn (norm-free) agree
The other measures share one embedding and are correlated, so agreement
among them is not independent evidence. Reported, not a pass/fail gate;
Jared reviews before the full run. Deltas are also scaled by the
cross-member SD at the encoded year t (delta_sd_t), so shrinkage at long
horizons is visible.

Outputs (in --out-dir): {tag}_pilot_deltas.csv, {tag}_pilot_baseline.csv,
{tag}_pilot_checks.csv, {tag}_pilot_artifact_summary.csv,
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
from gnn_forecast.isolation_pilot import (
    ISOLATION_MEASURES, MEASURES, build_pilot_scenarios, run_pilot_scenarios,
)
from gnn_forecast.node_features import load_node_features

SEED = 123
FOCAL_NAMES = {2: "USA", 365: "Russia", 710: "China", 750: "India"}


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
    ap.add_argument("--windows", default="0,4")
    ap.add_argument("--horizons", default="0,1,5,10")
    ap.add_argument("--n-draws", type=int, default=10)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--threads", type=int, default=None,
                    help="torch threads (default: OMP_NUM_THREADS or torch default)")
    ap.add_argument("--calibration", choices=["oos", "per_horizon"], default="oos",
                    help="oos (default): refit encoder + GRU at origins t-k (GPT audit fix); "
                         "per_horizon: legacy, final models reused (NOT out of sample)")
    ap.add_argument("--oos-origins", default="15,10,5", help="origins as years back from t")
    ap.add_argument("--origin-encoder-epochs", type=int, default=200)
    ap.add_argument("--out-dir", default="outputs/isolation_pilot")
    args = ap.parse_args()
    import os
    import torch as _t
    _n = args.threads or (int(os.environ["OMP_NUM_THREADS"]) if os.environ.get("OMP_NUM_THREADS") else None)
    if _n:
        _t.set_num_threads(_n)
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
    gru.eval()

    focal = [int(x) for x in args.focal.split(",")]
    hz = sorted({0, *[int(x) for x in args.horizons.split(",")]})
    wins = [int(x) for x in args.windows.split(",")]
    scen = build_pilot_scenarios(ds, focal, n_draws=args.n_draws, seed=SEED)
    print(f"{len(scen)} pilot scenarios x {len(wins)} windows")
    parts, base = [], None
    cache = {}
    if args.calibration == "oos":
        from gnn_forecast.oos_real import oos_calibrations_real
        cache["oos_cals"], oos_rep = oos_calibrations_real(
            ds, Path(args.node_features), [h for h in hz if h > 0],
            origins_back=[int(x) for x in args.oos_origins.split(",")], seq_len=seq_len,
            encoder_epochs=args.origin_encoder_epochs, gru_epochs=args.gru_epochs, seed=args.gru_seed)
        oos_rep.to_csv(out / f"{args.tag}_oos_calibration.csv", index=False)
    for wi in wins:
        d, b = run_pilot_scenarios(enc, gru, ds, feats.by_year, scen, focal, seq_len, tie_cache=cache,
                                   window_i=wi, horizons=hz)
        parts.append(d); base = b
    deltas = pd.concat(parts, ignore_index=True)
    # Fixed scale: cross-member SD of each measure in the encoded year t (h=0),
    # so GRU contraction at longer horizons stays visible.
    sd0 = base[base.horizon == 0][["focal_ccode", "measure", "member_sd"]] \
        .rename(columns={"member_sd": "member_sd_t"})
    deltas = deltas.merge(sd0, on=["focal_ccode", "measure"])
    deltas["delta_sd_t"] = deltas["delta"] / deltas["member_sd_t"]
    deltas.to_csv(out / f"{args.tag}_pilot_deltas.csv", index=False)
    base.to_csv(out / f"{args.tag}_pilot_baseline.csv", index=False)

    own = deltas[deltas["edited_focal"] == deltas["focal_ccode"]]

    def dose(dd, kind):
        x = dd[dd.kind == kind]
        means = x.groupby("q")["delta"].mean()
        rho = stats.spearmanr(x.q, x.delta)[0] if x.q.nunique() > 1 else np.nan
        rho_m = stats.spearmanr(means.index, means.values)[0] if len(means) > 2 else np.nan
        flip = bool(len(means) and (np.sign(means) != np.sign(means.iloc[-1])).any())
        peak = bool(len(means) and means.abs().iloc[-1] < means.abs().max() - 1e-12)
        return means, rho, rho_m, flip, peak

    checks = []
    for (fc, m, h, wi), d in own.groupby(["focal_ccode", "measure", "horizon", "i"]):
        ra = d[(d.kind == "remove_all") & (d.layer == "all")]
        ah = d[d.kind == "add_hubs"]
        mr, rr, rrm, fr, pr = dose(d, "remove_frac")
        ma, ra_, ram, fa, pa = dose(d, "add_random")
        rs = d[d.kind == "remove_single"]["delta"]; as_ = d[d.kind == "add_single"]["delta"]
        row = {"focal_ccode": fc, "focal": FOCAL_NAMES.get(fc, fc), "measure": m,
               "horizon": h, "i": wi,
               "delta_remove_all_layers": float(ra["delta"].iloc[0]) if len(ra) else np.nan,
               "delta_sd_t_remove_all_layers": float(ra["delta_sd_t"].iloc[0]) if len(ra) else np.nan,
               "delta_add_hubs_max": float(ah[ah.q == ah.q.max()]["delta"].iloc[0]) if len(ah) else np.nan,
               "mean_add_random_max": float(ma.iloc[-1]) if len(ma) else np.nan,
               "rho_remove_dose": rr, "rho_remove_dose_means": rrm,
               "flip_remove": fr, "peak_before_max_remove": pr,
               "rho_add_dose": ra_, "rho_add_dose_means": ram,
               "flip_add": fa, "peak_before_max_add": pa,
               "n_single_remove": int(len(rs)),
               "share_single_remove_wrong_sign": float((rs < 0).mean()) if len(rs) else np.nan,
               "n_single_add": int(len(as_)),
               "share_single_add_wrong_sign": float((as_ > 0).mean()) if len(as_) else np.nan}
        if m != "norm":
            row["expected_signs"] = bool(row["delta_remove_all_layers"] > 0
                                         and row["delta_add_hubs_max"] < 0
                                         and row["mean_add_random_max"] < 0)
        checks.append(row)
    checks = pd.DataFrame(checks)
    checks.to_csv(out / f"{args.tag}_pilot_checks.csv", index=False)

    # Redesign part 2: tie-probability outcomes (neg_*; positive = more
    # isolated). Spillover only: the toggled dyads are dropped from both arms,
    # so remove_all leaves no partner and p_partners is NaN there by design;
    # remove_half (q = 0.5, mean over draws) is the partner-based check.
    # expected_sign_* is NaN (not False) when the delta is NaN.
    tm = deltas[deltas.measure.str.startswith("neg_p_") | deltas.measure.isin(
        ["neg_exp_degree", "neg_exp_deg_pct", "neg_eig_cal"])]
    tsum = []
    for (fc, m, h, wi), d in tm[tm.edited_focal == tm.focal_ccode].groupby(
            ["focal_ccode", "measure", "horizon", "i"]):
        ra = d[(d.kind == "remove_all") & (d.layer == "all")]
        ah = d[d.kind == "add_hubs"]; ahm = ah[ah.q == ah.q.max()] if len(ah) else ah
        rs = d[d.kind == "remove_single"]; as_ = d[d.kind == "add_single"]
        row = {"focal": FOCAL_NAMES.get(fc, fc), "measure": m, "horizon": h, "i": wi}
        rh = d[(d.kind == "remove_frac") & (d.q == 0.5)]
        for nm, x in (("remove_all", ra), ("remove_half", rh), ("add_hubs_max", ahm)):
            for c in ("delta", "delta_heur", "excess_heur"):
                row[f"{nm}_{c}"] = float(x[c].mean()) if len(x) and x[c].notna().any() else np.nan
            row[f"{nm}_n_partners_left"] = float(x["n_partners_left"].mean()) if len(x) else np.nan

        def _sign(v, positive):
            return np.nan if pd.isna(v) else float(v > 0 if positive else v < 0)
        row["expected_sign_remove_all"] = _sign(row["remove_all_delta"], True)
        row["expected_sign_remove_half"] = _sign(row["remove_half_delta"], True)
        row["expected_sign_add_hubs"] = _sign(row["add_hubs_max_delta"], False)
        for nm, x, bad in (("single_remove", rs, lambda v: v < 0), ("single_add", as_, lambda v: v > 0)):
            row[f"n_{nm}"] = len(x)
            for c in ("delta", "excess_heur"):
                v = x[c].dropna()
                row[f"{nm}_wrong_sign_{c}"] = float(bad(v).mean()) if len(v) else np.nan
            row[f"{nm}_median_abs_delta"] = float(x["delta"].abs().median()) if len(x) else np.nan
        for kind in ("bystander_closure", "bystander_two_step", "bystander_far"):
            b = tm[(tm.kind == kind) & (tm.edited_focal == fc) & (tm.focal_ccode == fc)
                   & (tm.measure == m) & (tm.horizon == h) & (tm.i == wi)]
            row[f"{kind}_mean_delta"] = float(b["delta"].mean()) if len(b) else np.nan
            row[f"{kind}_mean_excess_heur"] = float(b["excess_heur"].mean()) if len(b) else np.nan
            row[f"{kind}_n_edits"] = float(b["n_edits"].mean()) if len(b) else np.nan
        tsum.append(row)
    tsum = pd.DataFrame(tsum)
    tsum.to_csv(out / f"{args.tag}_pilot_tie_summary.csv", index=False)

    # The direct artifact test: the edit is the ground truth. Removing every
    # own tie must not make the state look MORE embedded on cd.
    art = []
    for (fc, h, wi), d in checks.groupby(["focal_ccode", "horizon", "i"]):
        g = d.set_index("measure")
        art.append({
            "focal": FOCAL_NAMES.get(fc, fc), "horizon": h, "i": wi,
            "cd_remove_all": g.loc["cd", "delta_remove_all_layers"],
            "cd_fixed_centroid_remove_all": g.loc["cd_fixed_centroid", "delta_remove_all_layers"],
            "neg_cos_remove_all": g.loc["neg_cos", "delta_remove_all_layers"],
            "neg_knn_remove_all": g.loc["neg_knn", "delta_remove_all_layers"],
            "norm_remove_all": g.loc["norm", "delta_remove_all_layers"],
            "cd_artifact_remove_all": bool(g.loc["cd", "delta_remove_all_layers"] < 0),
            "cd_share_single_remove_wrong_sign": g.loc["cd", "share_single_remove_wrong_sign"],
            "cd_share_single_add_wrong_sign": g.loc["cd", "share_single_add_wrong_sign"],
            "cd_flip_or_peak_remove": bool(g.loc["cd", "flip_remove"] or g.loc["cd", "peak_before_max_remove"]),
            "cd_flip_or_peak_add": bool(g.loc["cd", "flip_add"] or g.loc["cd", "peak_before_max_add"]),
            "normfree_agree_remove_all": bool(g.loc["neg_cos", "delta_remove_all_layers"] > 0
                                              and g.loc["neg_knn", "delta_remove_all_layers"] > 0),
        })
    art = pd.DataFrame(art)
    art.to_csv(out / f"{args.tag}_pilot_artifact_summary.csv", index=False)

    agree = []
    for (h, wi), d in own.groupby(["horizon", "i"]):
        w = d.pivot_table(index=["label", "focal_ccode"], columns="measure", values="delta")
        for m in ISOLATION_MEASURES:
            if m == "cd" or m not in w:
                continue
            ok = w[["cd", m]].dropna()
            agree.append({"horizon": h, "i": wi, "measure": m, "n_scenarios": len(ok),
                          "spearman_with_cd": stats.spearmanr(ok["cd"], ok[m])[0],
                          "sign_agreement": float((np.sign(ok["cd"]) == np.sign(ok[m])).mean())})
    agree = pd.DataFrame(agree)
    agree.to_csv(out / f"{args.tag}_pilot_agreement.csv", index=False)

    wplot = max(wins)
    for fc in focal:
        d = own[(own.focal_ccode == fc) & (own.i == wplot)]
        if d.empty:
            continue
        fig, axes = plt.subplots(2, len(MEASURES), figsize=(3.0 * len(MEASURES), 6.5),
                                 constrained_layout=True)
        for c, m in enumerate(MEASURES):
            for r, (kind, xl) in enumerate([("remove_frac", "Share of own\nties removed"),
                                            ("add_random", "New random\nties added")]):
                ax = axes[r, c]
                for h in hz:
                    s_ = d[(d.kind == kind) & (d.measure == m) & (d.horizon == h)]
                    g = s_.groupby("q")["delta_sd_t"].agg(["mean", "std"]).reset_index()
                    ax.errorbar(g["q"], g["mean"], yerr=g["std"].fillna(0), marker="o",
                                capsize=2, label=f"h={h}")
                ax.axhline(0, color="black", lw=0.8)
                ax.set_title(m, fontsize=9); ax.set_xlabel(xl, fontsize=8)
                if c == 0:
                    ax.set_ylabel("Δ (member SD at t)\npositive = more isolated", fontsize=8)
        axes[0, -1].legend(fontsize=7)
        fig.suptitle(f"{FOCAL_NAMES.get(fc, fc)}: dose response by measure (window i={wplot}; "
                     f"bars = SD over random draws; 'norm' is a diagnostic, not isolation)",
                     fontsize=10)
        fig.savefig(out / f"fig_pilot_dose_{args.tag}_{FOCAL_NAMES.get(fc, fc)}.png", dpi=200)
        plt.close(fig)

    pd.set_option("display.width", 220)
    print("Baseline percentile among members (100 = most isolated), encoded year t:")
    print(base[base.horizon == 0].pivot_table(index="focal_ccode", columns="measure",
                                               values="pctile_among_members").round(1))
    print(art.round(3).to_string(index=False))
    print(tsum[tsum.measure == "neg_p_partners"].round(3).to_string(index=False))
    print(agree.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
