#!/usr/bin/env python3
"""Aggregate isolation-ranking members (script 18) into ranked tables,
FDR flags and figures.

Uncertainty (--resample), same conventions as script 14:
  seed  : members differ only in training seed. p-values are SEED
          STABILITY (t on mean / (sd/sqrt(n))), not sampling inference.
  years : members are year-bootstrap replicates; sd is the SE and
          mean/sd is referred to t(n-1).

Primary statistic: delta_cd_z (the focal state's change in centroid
distance in units of that member's baseline cross-member SD at t+h).
Members are separately trained encoders whose embedding scales differ, so
raw delta_cd is not averaged for inference; it is still reported.

FDR: Benjamini-Hochberg within families focal x horizon x i x op x
touches_focal (plus Benjamini-Yekutieli as a sensitivity check), on the
test of mean delta_cd_z == 0.

Ranking: within each family, candidates are ranked by mean delta_cd_z
(descending = most ISOLATING for the focal state; ascending = most
INTEGRATING). topk_share_* is the share of members in which the
candidate is in that member's own top-k in the same direction.

Inputs : {in-dir}/*_sweep_long.csv.gz and *_candidates.csv (one per member)
Outputs (in --out-dir):
  isolation_ranking_summary.csv.gz  every cell (all horizons, windows)
  isolation_ranking_top.csv         top-k per family and direction at
                                    the rank horizons
  isolation_significance_counts.csv FDR counts by family
  fig_iso_top_{focal}_h{h}.png      top-10 isolating / integrating bars
  fig_iso_horizons_{focal}.png      effect across horizons, top-5
  fig_iso_window_{focal}.png        effect vs window i, top-5
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FOCAL_NAMES = {2: "USA", 365: "Russia", 710: "China", 750: "India"}
KEYS = ["cand_id", "i", "focal_ccode", "horizon"]
META = ["cand_id", "layer", "op", "a_ccode", "b_ccode", "frame"]
COLS = ["delta_cd", "delta_cd_z", "delta_aff"]


def _load_uq_helpers():
    p = Path(__file__).with_name("14_run_ensemble_uq.py")
    spec = importlib.util.spec_from_file_location("ens14", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.summarise_cells, mod.fdr_by_family


def _labeller(cow_path: str | None):
    names = {}
    if cow_path and Path(cow_path).is_file():
        cow = pd.read_csv(cow_path)
        if "iso3" in cow.columns:
            last = cow.dropna(subset=["iso3"]).sort_values("year").groupby("ccode")["iso3"].last()
            names = {int(k): str(v) for k, v in last.items()}
    names.update({2: "USA", 365: "RUS", 710: "CHN", 750: "IND"})
    return lambda cc: names.get(int(cc), str(int(cc)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--resample", choices=["seed", "years"], required=True)
    ap.add_argument("--n-members", type=int, required=True)
    ap.add_argument("--rank-horizons", default="5,10")
    ap.add_argument("--primary-i", type=int, default=4)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--fdr-q", type=float, default=0.05)
    ap.add_argument("--sd-tol", type=float, default=1e-10)
    ap.add_argument("--cow-membership", default="data/processed/cow_state_membership.csv")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    summarise_cells, fdr_by_family = _load_uq_helpers()
    in_dir = Path(args.in_dir)
    out = Path(args.out_dir) if args.out_dir else in_dir
    out.mkdir(parents=True, exist_ok=True)
    rank_h = [int(x) for x in args.rank_horizons.split(",")]
    lab = _labeller(args.cow_membership)

    files = sorted(in_dir.glob("*_sweep_long.csv.gz"))
    if len(files) != args.n_members:
        raise SystemExit(f"found {len(files)} member files in {in_dir}, expected "
                         f"{args.n_members}: {[f.name for f in files]}")
    cand_sets = []
    for f in files:
        cf = Path(str(f).replace("_sweep_long.csv.gz", "_candidates.csv"))
        cand_sets.append(frozenset(pd.read_csv(cf, usecols=["cand_id"])["cand_id"]))
    if len(set(cand_sets)) != 1:
        raise SystemExit("candidate sets differ across members (check --candidate-seed "
                         "and that every member used the same data)")

    parts, meta = [], None
    for m, f in enumerate(files):
        d = pd.read_csv(f)
        if meta is None:
            meta = d[META + ["n_years_changed", "i"]].drop_duplicates(["cand_id", "i"])
        d = d[KEYS + COLS].copy()
        d["member"] = m
        parts.append(d)
    long = pd.concat(parts, ignore_index=True)
    del parts
    long["cand_id"] = long["cand_id"].astype("category")
    print(f"{len(files)} members, {long['cand_id'].nunique()} candidates, {len(long):,} rows")

    summ = summarise_cells(long, KEYS, COLS, sd_tol=args.sd_tol,
                           bootstrap=(args.resample == "years"))
    summ["cand_id"] = summ["cand_id"].astype(str)
    summ = summ.merge(meta, on=["cand_id", "i"], how="left")
    fc = summ["focal_ccode"].astype(int)
    summ["touches_focal"] = (summ["a_ccode"] == fc) | (summ["b_ccode"] == fc)
    summ["focal_name"] = fc.map(FOCAL_NAMES)
    fam = ["focal_ccode", "horizon", "i", "op", "touches_focal"]
    summ["fdr_bh"] = fdr_by_family(summ, "delta_cd_z_p", fam, args.fdr_q, "bh")
    summ["fdr_by"] = fdr_by_family(summ, "delta_cd_z_p", fam, args.fdr_q, "by")
    summ["inference"] = ("year-bootstrap t(n-1), sd = SE" if args.resample == "years"
                         else "seed stability t (not sampling inference)")
    summ["rank_isolating"] = summ.groupby(fam)["delta_cd_z_mean"].rank(ascending=False, method="min")
    summ["rank_integrating"] = summ.groupby(fam)["delta_cd_z_mean"].rank(ascending=True, method="min")

    # Per-member top-k shares at the rank horizons
    lr = long[long["horizon"].isin(rank_h)].copy()
    lr["cand_id"] = lr["cand_id"].astype(str)
    lr = lr.merge(meta[["cand_id", "i", "op", "a_ccode", "b_ccode"]], on=["cand_id", "i"])
    lf = lr["focal_ccode"].astype(int)
    lr["touches_focal"] = (lr["a_ccode"] == lf) | (lr["b_ccode"] == lf)
    g = lr.groupby(fam + ["member"])["delta_cd_z"]
    lr["in_top_iso"] = g.rank(ascending=False, method="min") <= args.top_k
    lr["in_top_int"] = g.rank(ascending=True, method="min") <= args.top_k
    share = (lr.groupby(KEYS)[["in_top_iso", "in_top_int"]].mean()
             .rename(columns={"in_top_iso": "topk_share_isolating",
                              "in_top_int": "topk_share_integrating"}).reset_index())
    summ = summ.merge(share, on=KEYS, how="left")
    summ["n_members"] = len(files)
    summ.to_csv(out / "isolation_ranking_summary.csv.gz", index=False)

    rk = summ[summ["horizon"].isin(rank_h)]
    top = pd.concat([
        rk[rk["rank_isolating"] <= args.top_k].assign(direction="isolating",
                                                      rank=lambda d: d["rank_isolating"]),
        rk[rk["rank_integrating"] <= args.top_k].assign(direction="integrating",
                                                        rank=lambda d: d["rank_integrating"]),
    ]).sort_values(fam + ["direction", "rank"])
    top["a_name"] = top["a_ccode"].map(lab); top["b_name"] = top["b_ccode"].map(lab)
    top.to_csv(out / "isolation_ranking_top.csv", index=False)

    counts = (summ.groupby(fam).agg(n_tested=("delta_cd_z_p", lambda s: int(s.notna().sum())),
                                    n_fdr_bh=("fdr_bh", "sum"), n_fdr_by=("fdr_by", "sum"),
                                    n_bh_isolating=("fdr_bh", lambda s: int((s.astype(bool) & (summ.loc[s.index, "delta_cd_z_mean"] > 0)).sum())),
                                    n_bh_integrating=("fdr_bh", lambda s: int((s.astype(bool) & (summ.loc[s.index, "delta_cd_z_mean"] < 0)).sum())))
              .reset_index())
    counts["n_members"] = len(files); counts["resample"] = args.resample
    counts.to_csv(out / "isolation_significance_counts.csv", index=False)

    # ---------------- figures ----------------
    se_div = np.sqrt(summ["delta_cd_z_n"]) if args.resample == "seed" else 1.0
    summ["z_se"] = summ["delta_cd_z_sd"] / se_div
    se_label = "±1.96 SE (seed: sd/√n)" if args.resample == "seed" else "±1.96 SE (bootstrap sd)"

    def lbl(r):
        return f"{lab(r.a_ccode)}–{lab(r.b_ccode)} ({r.layer})"

    pi = args.primary_i
    for f_cc, f_name in FOCAL_NAMES.items():
        sf = summ[(summ["focal_ccode"] == f_cc) & (summ["i"] == pi)]
        if sf.empty:
            continue
        for h in rank_h:
            sh = sf[sf["horizon"] == h]
            fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
            for r_i, op in enumerate(["remove", "add"]):
                so = sh[sh["op"] == op]
                for c_i, (direc, asc) in enumerate([("isolating", False), ("integrating", True)]):
                    ax = axes[r_i, c_i]
                    s = so.sort_values("delta_cd_z_mean", ascending=asc).head(10)
                    if s.empty:
                        ax.set_axis_off(); continue
                    y = np.arange(len(s))[::-1]
                    colors = ["#c0392b" if t else "#7f8c8d" for t in s["touches_focal"]]
                    ax.barh(y, s["delta_cd_z_mean"], xerr=1.96 * s["z_se"], color=colors,
                            ecolor="#333333", capsize=2)
                    ax.set_yticks(y); ax.set_yticklabels([lbl(r) for r in s.itertuples()], fontsize=8)
                    ax.axvline(0, color="black", lw=0.8)
                    ax.set_title(f"{'Deletions' if op == 'remove' else 'Additions'}: most {direc}",
                                 fontsize=10)
                    ax.set_xlabel("Δ centroid distance (SD units)\npositive = more isolated")
            fig.suptitle(f"{f_name}: ties whose change most moves its embeddedness at t+{h}\n"
                         f"(window i={pi}; red = tie involves {f_name}; bars {se_label})", fontsize=11)
            fig.savefig(out / f"fig_iso_top_{f_name}_h{h}.png", dpi=200)
            plt.close(fig)

        # horizons and window figures: top-5 isolating per op at the last rank horizon
        hmax = max(rank_h)
        fig_h, ax_h = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True, sharey=True)
        fig_w, ax_w = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True, sharey=True)
        for k, op in enumerate(["remove", "add"]):
            pick = (sf[(sf["horizon"] == hmax) & (sf["op"] == op)]
                    .sort_values("delta_cd_z_mean", ascending=False).head(5)["cand_id"].tolist())
            for cid in pick:
                tr = sf[sf["cand_id"] == cid].sort_values("horizon")
                r0 = tr.iloc[0]
                ax_h[k].plot(tr["horizon"], tr["delta_cd_z_mean"], marker="o", label=lbl(r0))
                tw = summ[(summ["focal_ccode"] == f_cc) & (summ["cand_id"] == cid)
                          & (summ["horizon"] == hmax)].sort_values("i")
                ax_w[k].plot(tw["i"], tw["delta_cd_z_mean"], marker="o", label=lbl(r0))
            for ax, xl in ((ax_h[k], "Forecast horizon (years after t)"),
                           (ax_w[k], "Window i (tie toggled in t-i..t)")):
                ax.axhline(0, color="black", lw=0.8)
                ax.set_title("Deletions" if op == "remove" else "Additions", fontsize=10)
                ax.set_xlabel(xl); ax.legend(fontsize=7)
            ax_h[k].set_ylabel("Δ centroid distance (SD units)")
            ax_w[k].set_ylabel("Δ centroid distance (SD units)")
            ax_w[k].set_xticks(sorted(summ["i"].unique()))
        fig_h.suptitle(f"{f_name}: top-5 isolating ties (at t+{hmax}, i={pi}) across horizons", fontsize=11)
        fig_w.suptitle(f"{f_name}: top-5 isolating ties (at t+{hmax}) by window length", fontsize=11)
        fig_h.savefig(out / f"fig_iso_horizons_{f_name}.png", dpi=200)
        fig_w.savefig(out / f"fig_iso_window_{f_name}.png", dpi=200)
        plt.close(fig_h); plt.close(fig_w)

    print(f"Wrote {out}/isolation_ranking_summary.csv.gz ({len(summ):,} cells), "
          f"isolation_ranking_top.csv ({len(top)} rows), figures.")
    print(counts[counts["horizon"].isin(rank_h) & (counts["i"] == pi)].to_string(index=False))


if __name__ == "__main__":
    main()
