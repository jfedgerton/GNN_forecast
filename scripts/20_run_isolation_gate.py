#!/usr/bin/env python3
"""Pre-registered simulation gate for the isolation ranking.

Rules: docs/ISOLATION_GATE_PREREG.md (fixed before the first run).
Worlds and pipeline: gnn_forecast.simulation_isolation.

Outputs (in --out-dir):
  iso_gate_per_replicate.csv   one row per world x rep x i x horizon
  iso_gate_verdict.csv         D0, H1, H2, N1, N2 per horizon + OVERALL
  iso_gate_diagnostics.csv     reported-only quantities
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from gnn_forecast.simulation_isolation import run_replicate

PRIMARY_I = 4
HORIZONS = (5, 10)


def wilson(k: int, n: int, z: float = 1.959964):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - hw, c + hw)


def verdict(per: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, diag = [], []
    d0 = bool(per.drop_duplicates(["world", "rep"])["design_ok"].all())
    for h in HORIZONS:
        pl = per[(per.world == "planted") & (per.i == PRIMARY_I) & (per.horizon == h)]
        nu = per[(per.world == "null") & (per.i == PRIMARY_I) & (per.horizon == h)]
        rows.append({"gate": "D0", "horizon": h, "stat": d0, "threshold": "all reps",
                     "pass": d0})
        k1 = int(((pl.del_ah_rank >= 1) & (pl.del_ah_rank <= 3) & (pl.del_ah_z > 0)).sum())
        lb1 = wilson(k1, len(pl))[0]
        rows.append({"gate": "H1", "horizon": h, "stat": f"{k1}/{len(pl)} (LB {lb1:.3f})",
                     "threshold": "Wilson LB >= 0.5", "pass": bool(lb1 >= 0.5)})
        k2 = int((pl.best_add_is_a_core & (pl.best_add_z < 0)).sum())
        lb2 = wilson(k2, len(pl))[0]
        rows.append({"gate": "H2", "horizon": h, "stat": f"{k2}/{len(pl)} (LB {lb2:.3f})",
                     "threshold": "Wilson LB >= 0.5", "pass": bool(lb2 >= 0.5)})
        p1 = stats.mannwhitneyu(pl.del_ah_z.dropna(), nu.del_ah_z.dropna(),
                                alternative="greater").pvalue
        rows.append({"gate": "N1", "horizon": h, "stat": f"p={p1:.2e}",
                     "threshold": "one-sided MW p < 0.01", "pass": bool(p1 < 0.01)})
        p2 = stats.mannwhitneyu(pl.min_a_core_add_z.dropna(), nu.min_a_core_add_z.dropna(),
                                alternative="less").pvalue
        rows.append({"gate": "N2", "horizon": h, "stat": f"p={p2:.2e}",
                     "threshold": "one-sided MW p < 0.01", "pass": bool(p2 < 0.01)})
        kn = int(((nu.del_ah_rank >= 1) & (nu.del_ah_rank <= 3)).sum())
        lo, hi = wilson(kn, len(nu))
        diag.append({"horizon": h, "quantity": "null A-H deletion top-3 rate",
                     "value": f"{kn}/{len(nu)} (Wilson {lo:.3f}-{hi:.3f})"})
        for w, d in (("planted", pl), ("null", nu)):
            diag.append({"horizon": h, "quantity": f"median del A-H z ({w})",
                         "value": f"{d.del_ah_z.median():.3f}"})
            diag.append({"horizon": h, "quantity": f"median min A-core add z ({w})",
                         "value": f"{d.min_a_core_add_z.median():.3f}"})
        for i in sorted(per.i.unique()):
            if i == PRIMARY_I:
                continue
            q = per[(per.world == "planted") & (per.i == i) & (per.horizon == h)]
            k = int(((q.del_ah_rank <= 3) & (q.del_ah_rank >= 1) & (q.del_ah_z > 0)).sum())
            k_ = int((q.best_add_is_a_core & (q.best_add_z < 0)).sum())
            diag.append({"horizon": h, "quantity": f"H1 rate at i={i}", "value": f"{k}/{len(q)}"})
            diag.append({"horizon": h, "quantity": f"H2 rate at i={i}", "value": f"{k_}/{len(q)}"})
    v = pd.DataFrame(rows)
    v = pd.concat([v, pd.DataFrame([{"gate": "OVERALL", "horizon": "both",
                                     "stat": "", "threshold": "all gates, both horizons",
                                     "pass": bool(v["pass"].all())}])], ignore_index=True)
    v["result"] = np.where(v["pass"], "PASS", "FAIL")
    return v, pd.DataFrame(diag)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-reps", type=int, default=30)
    ap.add_argument("--rep-ids", default=None, help="e.g. 0,1,2 (array use)")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--encoder-epochs", type=int, default=60)
    ap.add_argument("--gru-epochs", type=int, default=100)
    ap.add_argument("--out-dir", default="outputs/isolation_gate")
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    if not args.aggregate_only:
        reps = ([int(x) for x in args.rep_ids.split(",")] if args.rep_ids
                else list(range(args.n_reps)))
        for r in reps:
            for world in ("planted", "null"):
                rows, _ = run_replicate(world, r, args.encoder_epochs, args.gru_epochs)
                pd.DataFrame([asdict(x) for x in rows]).to_csv(
                    out / f"rep_{world}_{r:03d}.csv", index=False)
                pr = [x for x in rows if x.i == PRIMARY_I]
                print(f"  rep {r} {world}: " + "; ".join(
                    f"h{x.horizon} del rank {x.del_ah_rank}/{x.n_deletions} z={x.del_ah_z:.2f}, "
                    f"best add A-core={x.best_add_is_a_core} z={x.best_add_z:.2f}" for x in pr),
                    flush=True)
        if args.rep_ids:
            return
    files = sorted(out.glob("rep_*.csv"))
    per = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    n_pl = per[per.world == "planted"].rep.nunique(); n_nu = per[per.world == "null"].rep.nunique()
    if n_pl != args.n_reps or n_nu != args.n_reps:
        raise SystemExit(f"expected {args.n_reps} reps per world, found planted={n_pl} null={n_nu}")
    per.to_csv(out / "iso_gate_per_replicate.csv", index=False)
    v, diag = verdict(per)
    v.to_csv(out / "iso_gate_verdict.csv", index=False)
    diag.to_csv(out / "iso_gate_diagnostics.csv", index=False)
    print(v.to_string(index=False)); print(diag.to_string(index=False))


if __name__ == "__main__":
    main()
