#!/usr/bin/env python3
"""Aggregate isolation-ranking members (script 18) into ranked tables,
FDR flags and figures.

Uncertainty (--resample), same conventions as script 14:
  seed  : members differ only in training seed. p-values are SEED
          STABILITY (t on mean / (sd/sqrt(n))), not sampling inference.
  years : members are year-bootstrap replicates; sd is the SE and
          mean/sd is referred to t(n-1).

Primary statistic (--stat, redesign part 2, 2026-11-28): iso_p_partners =
MINUS the change in calibrated P(tie) between the focal state and its
untouched t-1 partners (gnn_forecast.tie_outcomes), in probability units,
POSITIVE = more isolating. Calibration is fitted per member, so the units
are comparable across members. Every tie outcome o is also reported as
iso_o_xheur = -(d_o - d_o_heur), the effect in excess of the non-GNN
heuristic tie model (spillover vs spillover; i = 0 only, since the
heuristic sees the graph at t and the GNN effect at i > 0 includes earlier
years). The sweep's tie deltas are already spillover-only: toggled dyads
are dropped from both arms. --stat delta_cd_z0 reproduces the
original (centroid-distance) ranking, kept as a documented negative result.

Legacy statistic: delta_cd_z0 (the focal state's change in centroid
distance in units of that member's cross-member SD of centroid distance in
the ENCODED year t). Members are separately trained encoders whose
embedding scales differ, so raw delta_cd is not averaged for inference; it
is still reported. A fixed (h = 0) scale is used so that GRU contraction
at long horizons shows up as shrinking effects instead of being divided
away; isolation_contraction.csv reports the baseline SD by horizon.

Decomposition: delta_cd_fixed_centroid is the change in distance to the
BASELINE centroid (the focal state's own movement). centroid_share =
1 - |mean fixed-centroid change| / |mean delta_cd|, clipped to [0, 1]; a
value near 1 means the effect comes from the centroid moving, not from the
focal state moving.

notable = BH-significant AND |mean STAT| >= --min-effect (a
reporting floor, default 0.1 SD). In seed mode the t-test measures
consistency across seeds, so tiny deterministic effects can pass FDR; the
floor keeps them out of the headline list.

FDR: Benjamini-Hochberg within families focal x horizon x i x op x
touches_focal (plus Benjamini-Yekutieli as a sensitivity check), on the
test of mean STAT == 0.

Ranking: within each family, candidates are ranked by mean STAT
(descending = most ISOLATING for the focal state; ascending = most
INTEGRATING). The top table and figures list a candidate as isolating
only if its mean is > 0 and as integrating only if < 0. Figure labels end
with the number of window years the tie was actually toggled (a tie that
formed in t is toggled once even at i = 4); rank_*_fullwindow ranks only
candidates toggled in every window year. topk_share_* is the share of members in which the
candidate is in that member's own top-k in the same direction.

Inputs : {in-dir}/*_sweep_long.csv.gz and *_candidates.csv (one per member)
Outputs (in --out-dir):
  isolation_ranking_summary.csv.gz  every cell (all horizons, windows)
  isolation_ranking_top.csv         top-k per family and direction at
                                    the rank horizons
  isolation_significance_counts.csv FDR counts by family
  isolation_contraction.csv         baseline SD by horizon / SD at t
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
STAT = "iso_p_partners"
LEGACY_COLS = ["delta_cd_z0", "delta_cd", "delta_cd_fixed_centroid", "focal_move",
               "centroid_shift", "delta_cd_z", "delta_aff"]
COLS = list(LEGACY_COLS)


def add_iso_columns(d: pd.DataFrame) -> list:
    """Derive iso_o and iso_o_xheur from the sweep's d_o columns. xheur is
    NaN for i != 0 (audit fix: the heuristic only sees the graph at t).
    Returns the new column names."""
    new = []
    outs = [c[2:] for c in d.columns if c.startswith("d_")
            and not c.endswith("_mech") and not c.endswith("_heur")]
    for o in outs:
        d[f"iso_{o}"] = -d[f"d_{o}"]
        new.append(f"iso_{o}")
        if f"d_{o}_heur" in d:
            x = -(d[f"d_{o}"] - d[f"d_{o}_heur"])
            if "i" in d:
                x = x.where(d["i"] == 0)
            d[f"iso_{o}_xheur"] = x; new.append(f"iso_{o}_xheur")
    return new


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
    ap.add_argument("--stat", default="iso_p_partners",
                    help="ranking statistic (positive = isolating): iso_<outcome>, "
                         "iso_<outcome>_xheur (i = 0 only), or delta_cd_z0 (legacy)")
    ap.add_argument("--min-effect", type=float, default=None,
                    help="reporting floor on |mean STAT| for `notable` (default 0.1 for "
                         "delta_cd_z0, 0.005 = half a percentage point for iso_* statistics)")
    ap.add_argument("--cow-membership", default="data/processed/cow_state_membership.csv")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    global STAT, COLS
    STAT = args.stat
    if args.min_effect is None:
        args.min_effect = 0.1 if STAT == "delta_cd_z0" else 0.005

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

    parts, meta, contraction = [], None, []
    for m, f in enumerate(files):
        # audit fix (memory): read only what is used, tie columns as float32
        hdr = pd.read_csv(f, nrows=0).columns
        want = set(KEYS + META + ["n_years_changed", "cd_sd_base", "cd_sd_t"] + LEGACY_COLS)
        base_o = STAT[4:].replace("_xheur", "") if STAT.startswith("iso_") else "p_partners"
        for o in {base_o, "p_partners"}:
            want |= {f"d_{o}", f"d_{o}_heur"}
        use = [c for c in hdr if c in want]
        d = pd.read_csv(f, usecols=use,
                        dtype={c: "float32" for c in use if c.startswith("d_")})
        if meta is None:
            meta = d[META + ["n_years_changed", "i"]].drop_duplicates(["cand_id", "i"])
        sdh = d.drop_duplicates("horizon")[["horizon", "cd_sd_base", "cd_sd_t"]].copy()
        sdh["member"] = m; contraction.append(sdh)
        iso = add_iso_columns(d)
        if m == 0:
            COLS = LEGACY_COLS + iso
            if STAT not in COLS:
                raise SystemExit(f"--stat {STAT} not available; have {COLS}")
        d = d[KEYS + COLS].copy()
        d["member"] = m
        parts.append(d)
    con = pd.concat(contraction, ignore_index=True)
    con["sd_ratio_to_t"] = con["cd_sd_base"] / con["cd_sd_t"]
    con.groupby("horizon")[["cd_sd_base", "cd_sd_t", "sd_ratio_to_t"]].agg(["mean", "min", "max"]) \
        .to_csv(out / "isolation_contraction.csv")
    print("Baseline cross-member SD of centroid distance, ratio to encoded year t:")
    print(con.groupby("horizon")["sd_ratio_to_t"].describe()[["mean", "min", "max"]].round(3))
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
    summ["fdr_bh"] = fdr_by_family(summ, f"{STAT}_p", fam, args.fdr_q, "bh")
    summ["fdr_by"] = fdr_by_family(summ, f"{STAT}_p", fam, args.fdr_q, "by")
    summ["inference"] = ("year-bootstrap of encoder training, t(n-1), sd = SE "
                         "(GRU and sweep use the full data)" if args.resample == "years"
                         else "seed stability t (not sampling inference)")
    summ["rank_isolating"] = summ.groupby(fam)[f"{STAT}_mean"].rank(ascending=False, method="min")
    summ["rank_integrating"] = summ.groupby(fam)[f"{STAT}_mean"].rank(ascending=True, method="min")

    summ["n_family"] = summ.groupby(fam)[f"{STAT}_mean"].transform("size")
    full = summ["n_years_changed"] == summ["i"] + 1
    summ["rank_isolating_fullwindow"] = (summ[full].groupby(fam)[f"{STAT}_mean"]
                                         .rank(ascending=False, method="min"))
    summ["rank_integrating_fullwindow"] = (summ[full].groupby(fam)[f"{STAT}_mean"]
                                           .rank(ascending=True, method="min"))
    with np.errstate(divide="ignore", invalid="ignore"):
        cs = 1 - (summ["delta_cd_fixed_centroid_mean"].abs() / summ["delta_cd_mean"].abs())
    summ["centroid_share"] = cs.clip(0, 1)
    summ["notable"] = ((summ["fdr_bh"] == 1)
                       & (summ[f"{STAT}_mean"].abs() >= args.min_effect)).astype(int)

    # Per-member top-k shares at the rank horizons
    lr = long[long["horizon"].isin(rank_h)].copy()
    lr["cand_id"] = lr["cand_id"].astype(str)
    lr = lr.merge(meta[["cand_id", "i", "op", "a_ccode", "b_ccode"]], on=["cand_id", "i"])
    lf = lr["focal_ccode"].astype(int)
    lr["touches_focal"] = (lr["a_ccode"] == lf) | (lr["b_ccode"] == lf)
    g = lr.groupby(fam + ["member"])[STAT]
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
        rk[(rk["rank_isolating"] <= args.top_k) & (rk[f"{STAT}_mean"] > 0)].assign(direction="isolating",
                                                      rank=lambda d: d["rank_isolating"]),
        rk[(rk["rank_integrating"] <= args.top_k) & (rk[f"{STAT}_mean"] < 0)].assign(direction="integrating",
                                                        rank=lambda d: d["rank_integrating"]),
    ]).sort_values(fam + ["direction", "rank"])
    top["a_name"] = top["a_ccode"].map(lab); top["b_name"] = top["b_ccode"].map(lab)
    top.to_csv(out / "isolation_ranking_top.csv", index=False)

    counts = (summ.groupby(fam).agg(n_tested=(f"{STAT}_p", lambda s: int(s.notna().sum())),
                                    n_fdr_bh=("fdr_bh", "sum"), n_notable=("notable", "sum"), n_fdr_by=("fdr_by", "sum"),
                                    n_bh_isolating=("fdr_bh", lambda s: int((s.astype(bool) & (summ.loc[s.index, f"{STAT}_mean"] > 0)).sum())),
                                    n_bh_integrating=("fdr_bh", lambda s: int((s.astype(bool) & (summ.loc[s.index, f"{STAT}_mean"] < 0)).sum())))
              .reset_index())
    counts["n_members"] = len(files); counts["resample"] = args.resample
    counts.to_csv(out / "isolation_significance_counts.csv", index=False)

    # ---------------- figures ----------------
    se_div = np.sqrt(summ[f"{STAT}_n"]) if args.resample == "seed" else 1.0
    summ["z_se"] = summ[f"{STAT}_sd"] / se_div
    se_label = "±1.96 SE (seed: sd/√n)" if args.resample == "seed" else "±1.96 SE (bootstrap sd)"

    def lbl(r):
        yrs = f", {int(r.n_years_changed)}y" if hasattr(r, "n_years_changed") and pd.notna(r.n_years_changed) else ""
        return f"{lab(r.a_ccode)}–{lab(r.b_ccode)} ({r.layer}{yrs})"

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
                    sgn = so[f"{STAT}_mean"] > 0 if not asc else so[f"{STAT}_mean"] < 0
                    s = so[sgn].sort_values(f"{STAT}_mean", ascending=asc).head(10)
                    if s.empty:
                        ax.set_axis_off(); continue
                    y = np.arange(len(s))[::-1]
                    colors = ["#c0392b" if t else "#7f8c8d" for t in s["touches_focal"]]
                    ax.barh(y, s[f"{STAT}_mean"], xerr=1.96 * s["z_se"], color=colors,
                            ecolor="#333333", capsize=2)
                    ax.set_yticks(y); ax.set_yticklabels([lbl(r) for r in s.itertuples()], fontsize=8)
                    ax.axvline(0, color="black", lw=0.8)
                    ax.set_title(f"{'Deletions' if op == 'remove' else 'Additions'}: most {direc}",
                                 fontsize=10)
                    ax.set_xlabel("Δ centroid distance (SD at t)\npositive = more isolated")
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
                    .sort_values(f"{STAT}_mean", ascending=False).head(5)["cand_id"].tolist())
            for cid in pick:
                tr = sf[sf["cand_id"] == cid].sort_values("horizon")
                r0 = tr.iloc[0]
                ax_h[k].plot(tr["horizon"], tr[f"{STAT}_mean"], marker="o", label=lbl(r0))
                tw = summ[(summ["focal_ccode"] == f_cc) & (summ["cand_id"] == cid)
                          & (summ["horizon"] == hmax)].sort_values("i")
                ax_w[k].plot(tw["i"], tw[f"{STAT}_mean"], marker="o", label=lbl(r0))
            for ax, xl in ((ax_h[k], "Forecast horizon (years after t)"),
                           (ax_w[k], "Window i (tie toggled in t-i..t)")):
                ax.axhline(0, color="black", lw=0.8)
                ax.set_title("Deletions" if op == "remove" else "Additions", fontsize=10)
                ax.set_xlabel(xl); ax.legend(fontsize=7)
            ax_h[k].set_ylabel("Δ centroid distance (SD at t)")
            ax_w[k].set_ylabel("Δ centroid distance (SD at t)")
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
