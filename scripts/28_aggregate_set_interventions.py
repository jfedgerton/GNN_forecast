#!/usr/bin/env python3
"""Aggregate set-level interventions over ensemble members (script 27).

Per set x focal x horizon x measure (neg_*; positive = more isolating):
  delta_set_mean, _lo, _hi        mean and 2.5/97.5% across members
  interaction_mean, _lo, _hi      set minus the sum of its singles
  not_additive                    the interaction band excludes 0
For blocs, against their matched random sets (same size and layer/op/focal
mix), per member then summarised:
  null_pctile_median              median over members of the bloc's
                                  percentile among its random sets
  null_p_upper                    pooled share of random sets with
                                  delta >= the bloc's (same member), + 1
                                  correction
  rand_interaction_lo / _hi       2.5/97.5% of random-set interactions
                                  (chance reference for the bloc's)
Greedy sets: --selected-on names the selection member; it is dropped from
the *_eval columns so the reported effect is out of selection.

Outputs (--out-dir): set_effects_summary.csv, set_effects_blocs.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["set_id", "focal_ccode", "horizon", "measure"]


def band(x: pd.Series):
    x = x.dropna()
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    return float(x.mean()), float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))


def summarise(d: pd.DataFrame, min_members: int) -> pd.DataFrame:
    rows = []
    for k, g in d.groupby(KEYS):
        m, lo, hi = band(g.delta_set)
        im, ilo, ihi = band(g.interaction)
        n_int = int(g.interaction.notna().sum())
        rows.append(dict(zip(KEYS, k), kind=g.kind.iloc[0], n_edits=int(g.n_edits.iloc[0]),
                         n_members=g.member.nunique(), delta_set_mean=m, delta_set_lo=lo,
                         delta_set_hi=hi, sum_singles_mean=float(g.sum_singles.mean()),
                         interaction_mean=im, interaction_lo=ilo, interaction_hi=ihi,
                         n_members_interaction=n_int,
                         not_additive=bool(n_int >= min_members and (ilo > 0 or ihi < 0))))
    return pd.DataFrame(rows)


def bloc_null(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["bloc"] = d.set_id.str.split("__rand", n=1).str[0]
    rows = []
    for (b, f, h, m), g in d[d.kind.isin(["bloc", "random"])].groupby(
            ["bloc", "focal_ccode", "horizon", "measure"]):
        pct, ge, n = [], 0, 0
        for mem, gm in g.groupby("member"):
            bl = gm[gm.kind == "bloc"].delta_set
            rd = gm[gm.kind == "random"].delta_set.dropna()
            if len(bl) == 0 or np.isnan(bl.iloc[0]) or len(rd) == 0:
                continue
            v = float(bl.iloc[0])
            pct.append(float((rd < v).mean() * 100))
            ge += int((rd >= v).sum()); n += len(rd)
        ri = g[g.kind == "random"].interaction.dropna()
        rows.append(dict(bloc=b, focal_ccode=f, horizon=h, measure=m,
                         n_members=len(pct),
                         null_pctile_median=float(np.median(pct)) if pct else np.nan,
                         null_p_upper=(ge + 1) / (n + 1) if n else np.nan,
                         rand_interaction_lo=float(np.quantile(ri, .025)) if len(ri) else np.nan,
                         rand_interaction_hi=float(np.quantile(ri, .975)) if len(ri) else np.nan))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="outputs/set_interventions")
    ap.add_argument("--n-members", type=int, required=True)
    ap.add_argument("--selected-on", default="member0",
                    help="member tag used for greedy selection (excluded from *_eval)")
    ap.add_argument("--min-members", type=int, default=5)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    ind = Path(args.in_dir); out = Path(args.out_dir or ind); out.mkdir(parents=True, exist_ok=True)
    files = sorted(ind.glob("*_set_effects.csv.gz"))
    if len(files) != args.n_members:
        raise SystemExit(f"found {len(files)} member files, expected {args.n_members}")
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    defs = {f.name: frozenset(pd.read_csv(str(f).replace("_set_effects.csv.gz", "_set_definitions.csv"))
                              .query("kind != 'random'").set_id) for f in files}
    if len(set(defs.values())) != 1:
        raise SystemExit("bloc/greedy set ids differ across members")
    s = summarise(d, args.min_members)
    ev = summarise(d[(d.kind != "greedy") | (d.member != args.selected_on)], args.min_members)
    ev = ev[ev.kind == "greedy"][KEYS + ["delta_set_mean", "delta_set_lo", "delta_set_hi",
                                         "interaction_mean", "interaction_lo", "interaction_hi",
                                         "not_additive"]]
    s = s.merge(ev, on=KEYS, how="left", suffixes=("", "_eval"))
    s.to_csv(out / "set_effects_summary.csv", index=False)
    bn = bloc_null(d)
    bn.to_csv(out / "set_effects_blocs.csv", index=False)
    show = s[(s.kind != "random") & (s.measure == "neg_p_partners")]
    print(show[KEYS + ["n_edits", "delta_set_mean", "delta_set_lo", "delta_set_hi",
                       "interaction_mean", "not_additive"]].to_string(index=False))
    print(bn[bn.measure == "neg_p_partners"].to_string(index=False))


if __name__ == "__main__":
    main()
