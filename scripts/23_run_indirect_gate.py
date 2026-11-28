#!/usr/bin/env python3
"""Pre-registered indirect-effects gate (docs/INDIRECT_GATE_PREREG.md).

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


def verdict(per: pd.DataFrame):
    rows, diag = [], []
    # Amendment: focal x rep cells with < 5 truth<0 candidates are excluded
    # from I1/I2 (both worlds keep all cells for I3); D0 needs >= 80% usable.
    pl0 = per[(per.world == "planted") & (per.i == GATE_I)]
    cells = pl0.drop_duplicates(["rep", "focal"])
    usable = set(map(tuple, cells[cells.n_truth_neg >= 5][["rep", "focal"]].values))
    share_ok = len(usable) / max(len(cells), 1)
    d0 = bool(share_ok >= 0.8)
    for h in GATE_H:
        pl = per[(per.world == "planted") & (per.i == GATE_I) & (per.horizon == h)]
        nu = per[(per.world == "null") & (per.i == GATE_I) & (per.horizon == h)]
        rows.append(dict(gate="D0", horizon=h, stat=f"{len(usable)}/{len(cells)} cells usable ({share_ok:.2f})",
                         threshold=">= 80% of focal x rep cells have >= 5 truth<0 candidates", passed=d0))
        pl = pl[[(r, f) in usable for r, f in zip(pl.rep, pl.focal)]]
        ok = pl.dropna(subset=["mean_d_truthneg", "mean_d_truth0"])
        k = int((ok.mean_d_truthneg < ok.mean_d_truth0).sum()); lb = wilson_lb(k, len(ok))
        rows.append(dict(gate="I1", horizon=h, stat=f"{k}/{len(ok)} (LB {lb:.3f})",
                         threshold="Wilson LB >= 0.5", passed=bool(lb >= 0.5)))
        r = pl.rho.dropna()
        p_w = stats.wilcoxon(r, alternative="greater").pvalue if len(r) > 5 else np.nan
        rows.append(dict(gate="I2", horizon=h, stat=f"median rho {r.median():.3f}, p={p_w:.2e} (n={len(r)})",
                         threshold="median >= 0.2 and Wilcoxon p < 0.01",
                         passed=bool(r.median() >= 0.2 and p_w < 0.01)))
        pl_all = per[(per.world == "planted") & (per.i == GATE_I) & (per.horizon == h)]
        x, y = pl_all.closure_contrast.dropna(), nu.closure_contrast.dropna()
        p_m = stats.mannwhitneyu(x, y, alternative="less").pvalue
        rows.append(dict(gate="I3", horizon=h, stat=f"p={p_m:.2e} (n={len(x)}/{len(y)})",
                         threshold="one-sided MW p < 0.01", passed=bool(p_m < 0.01)))
        # reported only
        rx = pl.rho_xheur.dropna()
        diag += [dict(horizon=h, quantity="median rho, excess over heuristic", value=f"{rx.median():.3f}"),
                 dict(horizon=h, quantity="closure contrast planted / null (median)",
                      value=f"{x.median():.4f} / {y.median():.4f}"),
                 dict(horizon=h, quantity="closure contrast xheur planted / null (median)",
                      value=f"{pl.closure_contrast_xheur.median():.4f} / {nu.closure_contrast_xheur.median():.4f}"),
                 dict(horizon=h, quantity="planted median |d| far / closure",
                      value=f"{pl.far_median_abs.median():.4f} / {pl.closure_median_abs.median():.4f}")]
    for (h, i), g in per[(per.world == "planted")].groupby(["horizon", "i"]):
        if h in GATE_H and i == GATE_I:
            continue
        diag.append(dict(horizon=h, quantity=f"i={i}: median rho / I1 share",
                         value=f"{g.rho.median():.3f} / {(g.mean_d_truthneg < g.mean_d_truth0).mean():.3f}"))
    v = pd.DataFrame(rows)
    v = pd.concat([v, pd.DataFrame([dict(gate="OVERALL", horizon="both", stat="",
                                         threshold="all gates", passed=bool(v.passed.all()))])],
                  ignore_index=True)
    v["result"] = np.where(v.passed, "PASS", "FAIL")
    return v, pd.DataFrame(diag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-reps", type=int, default=30)
    ap.add_argument("--rep-ids", default=None)
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--encoder-epochs", type=int, default=60)
    ap.add_argument("--gru-epochs", type=int, default=100)
    ap.add_argument("--threads", type=int, default=None)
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
            rows, long = run_replicate(r, args.encoder_epochs, args.gru_epochs)
            pd.DataFrame([asdict(x) for x in rows]).to_csv(out / f"rep_{r:03d}.csv", index=False)
            long.to_csv(out / f"long_{r:03d}.csv.gz", index=False)
            g = pd.DataFrame([asdict(x) for x in rows])
            g = g[(g.i == GATE_I) & (g.horizon.isin(GATE_H))]
            print(f"rep {r}: " + "; ".join(f"{w} h{h} rho={d.rho.median():.2f} cc={d.closure_contrast.median():.4f}"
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
    v, diag = verdict(per)
    v.to_csv(out / "indirect_gate_verdict.csv", index=False)
    diag.to_csv(out / "indirect_gate_diagnostics.csv", index=False)
    print(v.to_string(index=False)); print(diag.to_string(index=False))


if __name__ == "__main__":
    main()
