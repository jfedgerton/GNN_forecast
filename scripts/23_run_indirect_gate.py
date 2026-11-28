#!/usr/bin/env python3
"""Indirect-effects gate, amendment 2 (docs/INDIRECT_GATE_AMENDMENT2.md):
fresh seeds 2123-2152, replicate-level tests, layer-0 statistic, null
placebo. Original rules: docs/INDIRECT_GATE_PREREG.md and its amendment.

Outputs (--out-dir): rep_{rep:03d}.csv per replicate, indirect_gate_per_rep.csv,
indirect_gate_verdict.csv (D0, I1, I2, I3 at h = 1 and 5, window i = 0, plus
OVERALL), indirect_gate_diagnostics.csv (reported only).
"""
from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from gnn_forecast.simulation_indirect import run_replicate

GATE_H = (1, 5)
GATE_I = 0


def wilson_lb(k, n, z=1.959964):
    if n == 0:
        return np.nan
    p = k / n; den = 1 + z * z / n
    return (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / den


def rep_level(per: pd.DataFrame, h: int):
    """Amendment 2: the replicate is the unit (the 3 focal states of a rep
    share one model). A focal cell is usable if it has >= 5 truth<0
    candidates; a rep is usable if >= 2 of its 3 planted cells are usable.
    Rep values are means over usable planted cells (I1, I2) or over all
    cells (I3, placebo)."""
    pl = per[(per.world == "planted") & (per.i == GATE_I) & (per.horizon == h)].copy()
    nu = per[(per.world == "null") & (per.i == GATE_I) & (per.horizon == h)].copy()
    pl["usable"] = pl.n_truth_neg >= 5
    pl["i1"] = pl.mean_d_truthneg - pl.mean_d_truth0
    u = pl[pl.usable]
    r = pd.DataFrame({"n_usable": pl.groupby("rep").usable.sum()})
    r["rep_usable"] = r.n_usable >= 2
    r["i1"] = u.groupby("rep").i1.mean()
    r["rho"] = u.groupby("rep").rho.mean()
    r["rho_placebo_null"] = nu.groupby("rep").rho_placebo.mean()
    r["cc_planted"] = pl.groupby("rep").closure_contrast.mean()
    r["cc_null"] = nu.groupby("rep").closure_contrast.mean()
    r["rho_union"] = u.groupby("rep").rho_union.mean()
    r["rho_union_xheur"] = u.groupby("rep").rho_union_xheur.mean()
    r["cc_union_planted"] = pl.groupby("rep").closure_contrast_union.mean()
    r["cc_union_null"] = nu.groupby("rep").closure_contrast_union.mean()
    return r


def _wilcoxon(x, alternative):
    x = pd.Series(x).dropna()
    x = x[x != 0]
    return float(stats.wilcoxon(x, alternative=alternative).pvalue) if len(x) > 5 else np.nan


def verdict(per: pd.DataFrame):
    """Amendment 2 rules (docs/INDIRECT_GATE_AMENDMENT2.md). NaN stats fail."""
    rows, diag, reps = [], [], []
    for h in GATE_H:
        r = rep_level(per, h); r["horizon"] = h; reps.append(r.reset_index())
        n_rep = len(r); n_ok = int(r.rep_usable.sum())
        d0 = bool(n_rep > 0 and n_ok / n_rep >= 0.8)
        rows.append(dict(gate="D0", horizon=h, stat=f"{n_ok}/{n_rep} reps usable",
                         threshold=">= 80% of reps have >= 2 of 3 focal cells with >= 5 truth<0 candidates",
                         passed=d0))
        ru = r[r.rep_usable]
        i1 = ru.i1.dropna(); k = int((i1 < 0).sum()); lb = wilson_lb(k, len(i1))
        rows.append(dict(gate="I1", horizon=h, stat=f"{k}/{len(i1)} reps (LB {lb:.3f})",
                         threshold="Wilson LB of share of usable reps with i1 < 0 >= 0.5",
                         passed=bool(lb >= 0.5) if not np.isnan(lb) else False))
        med = float(ru.rho.median()) if ru.rho.notna().any() else np.nan
        p2 = _wilcoxon(ru.rho - ru.rho_placebo_null, "greater")
        rows.append(dict(gate="I2", horizon=h,
                         stat=f"median rep rho {med:.3f}; planted - null placebo p={p2:.2e} (n={ru.rho.notna().sum()})",
                         threshold="median rep rho >= 0.2 and paired Wilcoxon (rho - null placebo) > 0, p < 0.01",
                         passed=bool(med >= 0.2 and p2 < 0.01) if not (np.isnan(med) or np.isnan(p2)) else False))
        p3 = _wilcoxon(r.cc_planted - r.cc_null, "less")
        rows.append(dict(gate="I3", horizon=h,
                         stat=f"median cc planted {r.cc_planted.median():.4f} / null {r.cc_null.median():.4f}, p={p3:.2e}",
                         threshold="paired Wilcoxon (planted - null closure contrast) < 0, p < 0.01",
                         passed=bool(p3 < 0.01) if not np.isnan(p3) else False))
        diag += [dict(horizon=h, quantity="median null placebo rho (rep level)",
                      value=f"{r.rho_placebo_null.median():.3f}"),
                 dict(horizon=h, quantity="union statistic (original registration): median rep rho / xheur",
                      value=f"{ru.rho_union.median():.3f} / {ru.rho_union_xheur.median():.3f}"),
                 dict(horizon=h, quantity="union closure contrast planted / null (median)",
                      value=f"{r.cc_union_planted.median():.4f} / {r.cc_union_null.median():.4f}"),
                 dict(horizon=h, quantity="cell-level median rho (pseudo-replicated, for comparison)",
                      value=f"{per[(per.world == 'planted') & (per.i == GATE_I) & (per.horizon == h)].rho.median():.3f}")]
    for (h, i), g in per[(per.world == "planted")].groupby(["horizon", "i"]):
        if h in GATE_H and i == GATE_I:
            continue
        diag.append(dict(horizon=h, quantity=f"i={i}: cell median rho / I1 share",
                         value=f"{g.rho.median():.3f} / {(g.mean_d_truthneg < g.mean_d_truth0).mean():.3f}"))
    v = pd.DataFrame(rows)
    v = pd.concat([v, pd.DataFrame([dict(gate="OVERALL", horizon="both", stat="",
                                         threshold="all gates", passed=bool(v.passed.all()))])],
                  ignore_index=True)
    v["result"] = np.where(v.passed, "PASS", "FAIL")
    return v, pd.DataFrame(diag), pd.concat(reps, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-reps", type=int, default=30)
    ap.add_argument("--rep-ids", default=None)
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--encoder-epochs", type=int, default=60)
    ap.add_argument("--gru-epochs", type=int, default=100)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--seed-base", type=int, default=2123,
                    help="2123 = amendment 2 seeds; use another base ONLY for smoke tests")
    ap.add_argument("--out-dir", default="outputs/indirect_gate")
    args = ap.parse_args()
    import torch
    n = args.threads or (int(os.environ["OMP_NUM_THREADS"]) if os.environ.get("OMP_NUM_THREADS") else None)
    if n:
        torch.set_num_threads(n)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    if not args.aggregate_only:
        reps = [int(x) for x in args.rep_ids.split(",")] if args.rep_ids else list(range(args.n_reps))
        for r in reps:
            rows, long = run_replicate(r, args.encoder_epochs, args.gru_epochs,
                                       seed_base=args.seed_base)
            pd.DataFrame([asdict(x) for x in rows]).to_csv(out / f"rep_{r:03d}.csv", index=False)
            long.to_csv(out / f"long_{r:03d}.csv.gz", index=False)
            g = pd.DataFrame([asdict(x) for x in rows])
            g = g[(g.i == GATE_I) & (g.horizon.isin(GATE_H))]
            print(f"rep {r}: " + "; ".join(f"{w} h{h} rho={d.rho.median():.2f} placebo={d.rho_placebo.median():.2f} cc={d.closure_contrast.median():.4f}"
                                          for (w, h), d in g.groupby(["world", "horizon"])), flush=True)
        if args.rep_ids:
            return
    expected = {f"rep_{r:03d}.csv" for r in range(args.n_reps)}
    have = {f.name for f in out.glob("rep_*.csv")}
    if have != expected:
        raise SystemExit(f"rep files mismatch: missing {sorted(expected - have)[:5]}, extra {sorted(have - expected)[:5]}")
    per = pd.concat([pd.read_csv(out / f, keep_default_na=False, na_values=[""]) for f in sorted(expected)],
                    ignore_index=True)
    per.to_csv(out / "indirect_gate_per_rep.csv", index=False)
    v, diag, reps = verdict(per)
    reps.to_csv(out / "indirect_gate_rep_level.csv", index=False)
    v.to_csv(out / "indirect_gate_verdict.csv", index=False)
    diag.to_csv(out / "indirect_gate_diagnostics.csv", index=False)
    print(v.to_string(index=False)); print(diag.to_string(index=False))


if __name__ == "__main__":
    main()
