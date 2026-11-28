#!/usr/bin/env python3
"""Indirect-effects gate, amendment 2 as revised after the GPT audit (spec
a2.2, docs/INDIRECT_GATE_AMENDMENT2.md): fresh seeds 2123-2152,
replicate-level tests, layer-0 statistic, full-law horizon-matched truth,
null placebo and untrained-encoder control, out-of-sample calibration, I3
reported only, finite-metric usability and a run manifest. Original rules: docs/INDIRECT_GATE_SPEC.md and its amendment.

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


MIN_INFORMATIVE = 24      # of 30 reps (80%): fewer informative reps = FAIL


def rep_level(per: pd.DataFrame, h: int):
    """Spec a2.2: the replicate is the unit. A planted cell is usable if it
    has >= 15 candidates, varying truth and FINITE metrics; a rep is usable
    if >= 2 of its 3 planted cells are usable AND its null and control
    rep-level values are finite (GPT audit fix: missing metrics no longer
    drop out silently). Rep values are means over usable planted cells
    (I1, I2) or over all cells (reported I3)."""
    sel = (per.i == GATE_I) & (per.horizon == h)
    pl = per[sel & (per.world == "planted")].copy()
    nu = per[sel & (per.world == "null")]
    co = per[sel & (per.world == "control")]
    pl["i1"] = pl.mean_d_truth_low - pl.mean_d_truth_high
    u = pl[pl.usable.astype(bool)]
    reps = sorted(per.rep.unique())
    r = pd.DataFrame(index=pd.Index(reps, name="rep"))
    r["n_usable_cells"] = pl.groupby("rep").usable.sum().reindex(reps).fillna(0)
    r["i1"] = u.groupby("rep").i1.mean()
    r["rho"] = u.groupby("rep").rho.mean()
    r["rho_placebo_null"] = nu.groupby("rep").rho_placebo.mean()
    r["rho_control"] = co.groupby("rep").rho.mean()
    r["cc_std_planted"] = pl.groupby("rep").closure_contrast_std.mean()
    r["cc_std_null"] = nu.groupby("rep").closure_contrast_std.mean()
    r["cc_planted"] = pl.groupby("rep").closure_contrast.mean()
    r["cc_null"] = nu.groupby("rep").closure_contrast.mean()
    r["rho_union"] = u.groupby("rep").rho_union.mean()
    r["rho_union_xheur"] = u.groupby("rep").rho_union_xheur.mean()
    r["cal_valid_planted"] = pl.groupby("rep").cal_valid.all()
    fin = r[["i1", "rho", "rho_placebo_null", "rho_control"]].notna().all(axis=1)
    r["rep_usable"] = (r.n_usable_cells >= 2) & fin
    return r


def _wilcoxon(x, alternative):
    x = pd.Series(x).dropna()
    x = x[x != 0]
    return float(stats.wilcoxon(x, alternative=alternative).pvalue) if len(x) > 5 else np.nan


def verdict(per: pd.DataFrame, n_reps: int = 30):
    """Spec a2.2 rules (docs/INDIRECT_GATE_AMENDMENT2.md). Any NaN statistic
    or fewer than MIN_INFORMATIVE informative reps = FAIL. I3 is reported
    only. Denominators are always printed."""
    rows, diag, reps = [], [], []
    for h in GATE_H:
        r = rep_level(per, h); r["horizon"] = h; reps.append(r.reset_index())
        ru = r[r.rep_usable]
        n_ok = len(ru)
        d0 = bool(n_ok >= MIN_INFORMATIVE and n_ok / max(n_reps, 1) >= 0.8)
        rows.append(dict(gate="D0", horizon=h, stat=f"{n_ok}/{n_reps} reps usable (finite metrics)",
                         threshold=f">= {MIN_INFORMATIVE} reps with >= 2 usable planted cells and finite "
                                   "planted, null and control metrics", passed=d0))
        i1 = ru.i1.dropna(); k = int((i1 < 0).sum()); lb = wilson_lb(k, len(i1))
        rows.append(dict(gate="I1", horizon=h, stat=f"{k}/{len(i1)} reps (LB {lb:.3f})",
                         threshold=f"n >= {MIN_INFORMATIVE} and Wilson LB of share with "
                                   "d(bottom truth tercile) < d(top tercile) >= 0.5",
                         passed=bool(len(i1) >= MIN_INFORMATIVE and lb >= 0.5)))
        med = float(ru.rho.median()) if len(ru) else np.nan
        p_null = _wilcoxon(ru.rho - ru.rho_placebo_null, "greater")
        p_ctrl = _wilcoxon(ru.rho - ru.rho_control, "greater")
        ok2 = (len(ru) >= MIN_INFORMATIVE and np.isfinite(med) and np.isfinite(p_null)
               and np.isfinite(p_ctrl) and med >= 0.2 and p_null < 0.01 and p_ctrl < 0.01)
        rows.append(dict(gate="I2", horizon=h,
                         stat=(f"median rep rho {med:.3f}; vs null placebo p={p_null:.2e}; "
                               f"vs untrained control p={p_ctrl:.2e} (n={len(ru)})"),
                         threshold=("n >= 24, median rep rho >= 0.2, paired Wilcoxon rho > null "
                                    "placebo and rho > untrained-encoder control, both p < 0.01"),
                         passed=bool(ok2)))
        p3 = _wilcoxon(r.cc_std_planted - r.cc_std_null, "less")
        diag += [dict(horizon=h, quantity="I3 (reported only): standardised closure contrast planted / null, paired p",
                      value=f"{r.cc_std_planted.median():.3f} / {r.cc_std_null.median():.3f}, p={p3:.2e}"),
                 dict(horizon=h, quantity="raw closure contrast planted / null (median)",
                      value=f"{r.cc_planted.median():.4f} / {r.cc_null.median():.4f}"),
                 dict(horizon=h, quantity="median rep rho: null placebo / untrained control",
                      value=f"{r.rho_placebo_null.median():.3f} / {r.rho_control.median():.3f}"),
                 dict(horizon=h, quantity="union statistic: median rep rho / xheur",
                      value=f"{ru.rho_union.median():.3f} / {ru.rho_union_xheur.median():.3f}"),
                 dict(horizon=h, quantity="reps with an invalid planted calibration at this h",
                      value=f"{int((~r.cal_valid_planted.fillna(False)).sum())}/{len(r)}")]
    for (h, i), g in per[(per.world == "planted")].groupby(["horizon", "i"]):
        if h in GATE_H and i == GATE_I:
            continue
        diag.append(dict(horizon=h, quantity=f"i={i}: cell median rho",
                         value=f"{g.rho.median():.3f}"))
    v = pd.DataFrame(rows)
    v = pd.concat([v, pd.DataFrame([dict(gate="OVERALL", horizon="both", stat="",
                                         threshold="D0, I1, I2 at h = 1 and 5", passed=bool(v.passed.all()))])],
                  ignore_index=True)
    v["result"] = np.where(v.passed, "PASS", "FAIL")
    return v, pd.DataFrame(diag), pd.concat(reps, ignore_index=True)


def check_manifest(per: pd.DataFrame, n_reps: int, seed_base: int, spec: str,
                   horizons=(1, 5, 10), windows=(0, 4)):
    """GPT audit fix: refuse mixed or stale outputs. Every rep must carry
    seed == seed_base + rep, one spec, one epoch setting, and the complete
    exact cell grid: unique keys, 3 worlds x 3 DISTINCT focal states x
    horizons x windows, each cell once."""
    errs = []
    if set(per.rep) != set(range(n_reps)):
        errs.append(f"reps {sorted(set(range(n_reps)) - set(per.rep))[:5]} missing")
    bad = per[per.seed != per.seed_base + per.rep]
    if len(bad) or set(per.seed_base) != {seed_base}:
        errs.append(f"seed != {seed_base} + rep in {bad.rep.nunique()} reps (or other seed_base)")
    if set(per.spec) != {spec}:
        errs.append(f"spec values {sorted(set(per.spec))}, expected {spec}")
    if per[["encoder_epochs", "gru_epochs"]].drop_duplicates().shape[0] != 1:
        errs.append("mixed encoder/GRU epochs across reps")
    # exact cell grid, not counts (GPT re-audit): unique keys; every rep has
    # the three worlds; every (rep, world) has exactly 3 distinct focal
    # states, each with every horizon x window exactly once
    key = ["rep", "world", "focal", "horizon", "i"]
    dup = per.duplicated(key)
    if dup.any():
        errs.append(f"{int(dup.sum())} duplicate (rep, world, focal, horizon, i) rows")
    grid = {(int(h), int(i)) for h in horizons for i in windows}
    for r, g in per.groupby("rep"):
        if set(g.world) != {"planted", "null", "control"}:
            errs.append(f"rep {r}: worlds {sorted(set(g.world))}"); continue
        for w, gw in g.groupby("world"):
            if gw.focal.nunique() != 3:
                errs.append(f"rep {r} {w}: {gw.focal.nunique()} distinct focal states, expected 3")
            for f, gf in gw.groupby("focal"):
                cells = set(zip(gf.horizon.astype(int), gf.i.astype(int)))
                if cells != grid or len(gf) != len(grid):
                    errs.append(f"rep {r} {w} focal {f}: cells {sorted(cells)} != {sorted(grid)}")
    errs = errs[:10] + ([f"... {len(errs) - 10} more"] if len(errs) > 10 else [])
    if errs:
        raise SystemExit("manifest check failed: " + "; ".join(errs))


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
            print(f"rep {r}: " + "; ".join(f"{w} h{h} rho={d.rho.median():.2f} placebo={d.rho_placebo.median():.2f} usable={d.usable.mean():.2f} cc={d.closure_contrast.median():.4f}"
                                          for (w, h), d in g.groupby(["world", "horizon"])), flush=True)
        if args.rep_ids:
            return
    expected = {f"rep_{r:03d}.csv" for r in range(args.n_reps)}
    have = {f.name for f in out.glob("rep_*.csv")}
    if have != expected:
        raise SystemExit(f"rep files mismatch: missing {sorted(expected - have)[:5]}, extra {sorted(have - expected)[:5]}")
    per = pd.concat([pd.read_csv(out / f, keep_default_na=False, na_values=[""]) for f in sorted(expected)],
                    ignore_index=True)
    from gnn_forecast.simulation_indirect import SPEC
    check_manifest(per, args.n_reps, args.seed_base, SPEC)
    per.to_csv(out / "indirect_gate_per_rep.csv", index=False)
    v, diag, reps = verdict(per, n_reps=args.n_reps)
    reps.to_csv(out / "indirect_gate_rep_level.csv", index=False)
    v.to_csv(out / "indirect_gate_verdict.csv", index=False)
    diag.to_csv(out / "indirect_gate_diagnostics.csv", index=False)
    print(v.to_string(index=False)); print(diag.to_string(index=False))


if __name__ == "__main__":
    main()
