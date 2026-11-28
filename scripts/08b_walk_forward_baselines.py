#!/usr/bin/env python3
"""Walk-forward evaluation of the GNN against naive baselines, scored on
IDENTICAL dyad pairs (revised 2026-11-27 after audit).

Needs script 08 run with --save-forecasts (forecast_s{split}_h{h}.pt). The
GNN score for a dyad is the inner product of its forecast embeddings.

Three evaluations per (split, horizon), all on member dyads (both states
COW members at split and at target year):
  overall      positives = dyads tied at target year; negatives = untied.
               Same sample as 08's link_pred_auc (consistency asserted).
  formation    positives = dyads tied at target year but NOT at split;
               negatives = dyads untied at both. Persistence is ~0.5 here
               by construction; this is where a forecaster must add value.
  dissolution  among dyads tied at split: positive = still tied at target,
               negative = dissolved.

Baselines (from data at or before split_year):
  persistence, layer_count, recency_5y, degree_product, common_nbrs, random.
Pre-specified primary baseline per evaluation (fixed before seeing results):
  overall = persistence, formation = common_nbrs, dissolution = layer_count.
For each, GNN minus primary baseline with a paired bootstrap 95% CI
(1000 resamples of positives and negatives, seed 123). Caveat: dyads
share nodes, so iid dyad resampling understates variance; the CIs are
per cell (no multiplicity control) and descriptive, not a coded gate.
Formation/dissolution: positives, negatives and baseline scores all use
one layer universe (--formation-definition common | first_ever).

Outputs (in --out-dir):
  walk_forward_eval_by_pair_set.csv   one row per split x h x eval x scorer
  walk_forward_gnn_vs_primary.csv     GNN - primary baseline with CI
  walk_forward_baselines_summary.csv  mean AUC by eval x scorer x horizon
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gnn_forecast.diagnostic_v3 import (
    discover_sparse_layers, build_sparse_dataset, _merge_edge_indices,
    sample_auc_pairs, auc_from_pair_scores, member_mask, unique_dyads,
)

SEED = 123
PRIMARY = {"overall": "persistence", "formation": "common_nbrs",
           "dissolution": "layer_count"}
N_BOOT = 1000


def filter_layer_to_cow(df: pd.DataFrame, cow_set: set) -> pd.DataFrame:
    from gnn_forecast.diagnostic_v3 import filter_layer_to_cow as _f
    return _f(df, cow_set)


def adjacency_any(snap, n: int, layers=None) -> np.ndarray:
    a = np.zeros((n, n), dtype=np.float64)
    for ln, ok in snap.layer_mask.items():
        if not ok or (layers is not None and ln not in layers):
            continue
        ei = snap.edge_indices[ln].numpy()
        if ei.size:
            a[ei[0], ei[1]] = 1.0
    a = np.maximum(a, a.T)
    np.fill_diagonal(a, 0.0)
    return a


def adjacency_count(snap, n: int, layers=None) -> np.ndarray:
    c = np.zeros((n, n), dtype=np.float64)
    for ln, ok in snap.layer_mask.items():
        if not ok or (layers is not None and ln not in layers):
            continue
        ei = snap.edge_indices[ln].numpy()
        if ei.size:
            layer = np.zeros((n, n), dtype=np.float64)
            layer[ei[0], ei[1]] = 1.0
            c += np.maximum(layer, layer.T)
    np.fill_diagonal(c, 0.0)
    return c


def baseline_scores(ds, split: int, n: int, rand: np.ndarray, layers=None) -> dict:
    """Baseline score matrices from data at or before `split`, using only
    `layers` (None = every layer observed that year)."""
    snap_t = ds.snapshots[split]
    a_any = adjacency_any(snap_t, n, layers)
    a_cnt = adjacency_count(snap_t, n, layers)
    recent = [y for y in range(split - 4, split + 1) if y in ds.snapshots]
    rec = sum(adjacency_any(ds.snapshots[y], n, layers) for y in recent) / max(len(recent), 1)
    deg = a_any.sum(axis=1)
    return {"persistence": a_any, "layer_count": a_cnt, "recency_5y": rec,
            "degree_product": np.outer(deg, deg), "common_nbrs": a_any @ a_any,
            "random": rand}


def merged_on_layers(snap, layers) -> torch.LongTensor:
    """Unique dyads (both directions) tied in any of `layers` in snap."""
    parts = [snap.edge_indices[ln] for ln in layers
             if snap.layer_mask.get(ln, False) and snap.edge_indices[ln].numel() > 0]
    if not parts:
        return torch.zeros(2, 0, dtype=torch.long)
    d = unique_dyads(torch.cat(parts, dim=1))
    return torch.cat([d, d.flip(0)], dim=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--cow-membership", default="data/processed/cow_state_membership.csv")
    ap.add_argument("--start-year", type=int, default=1948)
    ap.add_argument("--end-year", type=int, default=2016)
    ap.add_argument("--split-years", nargs="+", type=int,
                    default=[1985, 1990, 1995, 2000, 2005])
    ap.add_argument("--horizons", nargs="+", type=int, default=[5, 10, 15, 20])
    ap.add_argument("--forecasts-dir", required=True,
                    help="Directory of forecast_s{split}_h{h}.pt from 08 --save-forecasts")
    ap.add_argument("--gnn-backtest", default=None,
                    help="walk_forward_backtest.csv from 08; used to assert overall AUC matches")
    ap.add_argument("--n-neg", type=int, default=1000)
    ap.add_argument("--formation-definition", choices=["common", "first_ever"], default="common",
                    help="common: within layers observed at both years (default); "
                         "first_ever: union of layers, dyad never tied up to split")
    ap.add_argument("--out-dir", default="outputs_v4/walk_forward")
    args = ap.parse_args()

    np.random.seed(SEED); torch.manual_seed(SEED)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    cow = pd.read_csv(args.cow_membership)
    cow["ccode"] = cow["ccode"].astype(int); cow["year"] = cow["year"].astype(int)
    cow_set = set(zip(cow["ccode"], cow["year"]))
    layer_dfs = discover_sparse_layers(Path(args.data_dir))
    cow_filtered = {}
    for name, df in layer_dfs.items():
        df_cow = filter_layer_to_cow(df, cow_set)
        cow_filtered[name] = df_cow[(df_cow["year"] >= args.start_year)
                                    & (df_cow["year"] <= args.end_year)].copy()
    ds = build_sparse_dataset(cow_filtered, year_range=(args.start_year, args.end_year), cow_set=cow_set)
    n = ds.num_nodes
    print(f"Dataset: {len(ds.years)} years, {n} nodes, layers={ds.layer_names}")

    gnn_ref = None
    if not args.gnn_backtest:
        print("WARNING: --gnn-backtest not given; the overall-pair identity with 08 is NOT checked.")
    if args.gnn_backtest:
        gnn_ref = pd.read_csv(args.gnn_backtest).set_index(["split_year", "horizon"])["link_pred_auc"]

    rng_rand = np.random.default_rng(SEED)
    boot_rng = np.random.default_rng(SEED)
    rows, comps = [], []
    for split in args.split_years:
        if split not in ds.snapshots:
            print(f"  SKIP split {split}: not in dataset years")
            continue
        snap_t = ds.snapshots[split]
        rand = rng_rand.random((n, n)); rand = (rand + rand.T) / 2
        scores = baseline_scores(ds, split, n, rand)          # overall: all layers
        split_edges = _merge_edge_indices(snap_t, torch.device("cpu"))
        ever_before = None
        if args.formation_definition == "first_ever":
            ever = [merged_on_layers(ds.snapshots[y], ds.layer_names)
                    for y in ds.years if y <= split]
            ever = [e for e in ever if e.numel()]
            ever_before = torch.cat(ever, dim=1) if ever else torch.zeros(2, 0, dtype=torch.long)
        for h in args.horizons:
            ty = split + h
            if ty not in ds.snapshots:
                continue
            fpath = Path(args.forecasts_dir) / f"forecast_s{split}_h{h}.pt"
            if not fpath.exists():
                print(f"  SKIP split {split} h={h}: no {fpath.name}")
                continue
            payload = torch.load(fpath, map_location="cpu", weights_only=False)
            f = payload["forecast"].float()
            assert payload["num_nodes"] == n and f.shape[0] == n, "forecast/node index mismatch"
            all_scores = dict(scores, gnn=(f @ f.T).numpy())

            target = _merge_edge_indices(ds.snapshots[ty], torch.device("cpu"))
            if target.numel() == 0:
                continue
            mm = member_mask(ds, [split, ty])
            pair_sets = {}
            # overall: identical to 08's stratified_link_auc sample
            pr = sample_auc_pairs(target, n, n_neg=args.n_neg, node_mask=mm)
            if pr is not None:
                pair_sets["overall"] = pr
            # formation / dissolution: ONE layer universe for positives,
            # negatives and baseline scores (GPT audit P2-3).
            #   common (default): layers observed at both split and target;
            #     a coverage gap (e.g. Kinne DCA ending ~2010) is neither a
            #     dissolution nor a formation.
            #   first_ever: union of all layers; a formation is a dyad tied
            #     at target that was never tied in any layer up to split, and
            #     negatives are never-tied dyads untied at target.
            common = [ln for ln in ds.layer_names
                      if snap_t.layer_mask.get(ln, False)
                      and ds.snapshots[ty].layer_mask.get(ln, False)]
            target_c = merged_on_layers(ds.snapshots[ty], common)
            split_c = merged_on_layers(snap_t, common)
            scores_c = baseline_scores(ds, split, n, rand, layers=common)
            t_d = unique_dyads(target_c)
            if args.formation_definition == "common":
                prior = split_c
                t_form = t_d
                excl = torch.cat([target_c, split_c], dim=1)
                form_scores = scores_c
            else:
                prior = ever_before
                t_form = unique_dyads(target)
                excl = torch.cat([target, ever_before], dim=1)
                form_scores = scores
            prior_set = set(map(tuple, unique_dyads(prior).T.tolist())) if prior.numel() else set()
            new = [d for d in map(tuple, t_form.T.tolist()) if d not in prior_set]
            if new:
                new_ei = torch.tensor(new, dtype=torch.long).T
                pr = sample_auc_pairs(new_ei, n, n_neg=args.n_neg, node_mask=mm,
                                      exclude_edge_index=excl)
                if pr is not None:
                    pair_sets["formation"] = pr
            # dissolution (all member dyads tied at split in common layers)
            sd = unique_dyads(split_c)
            if sd.numel() > 0:
                ok = (mm[sd[0]] & mm[sd[1]])
                sd = sd[:, ok]
                t_set = set(map(tuple, t_d.T.tolist()))
                lab = np.array([tuple(d) in t_set for d in sd.T.tolist()])
                if lab.any() and (~lab).any():
                    pos, neg = sd[:, torch.from_numpy(lab)], sd[:, torch.from_numpy(~lab)]
                    pair_sets["dissolution"] = (pos[0], pos[1], neg[0], neg[1])
            gnn_S = (f @ f.T).numpy()
            ev_scores = {"overall": all_scores,
                         "formation": dict(form_scores, gnn=gnn_S),
                         "dissolution": dict(scores_c, gnn=gnn_S)}

            for ev, (ps, pt, ns, nt) in pair_sets.items():
                ps, pt, ns, nt = (x.numpy() for x in (ps, pt, ns, nt))
                pair_scores = {k: (S[ps, pt], S[ns, nt]) for k, S in ev_scores[ev].items()}
                for k, (sp, sn) in pair_scores.items():
                    rows.append({"split_year": split, "horizon": h, "target_year": ty,
                                 "evaluation": ev, "scorer": k,
                                 "auc": auc_from_pair_scores(sp, sn),
                                 "n_pos": len(sp), "n_neg": len(sn)})
                if (ev == "overall" and gnn_ref is not None and (split, h) in gnn_ref.index
                        and np.isfinite(gnn_ref.loc[(split, h)])):
                    ref = float(gnn_ref.loc[(split, h)])
                    got = auc_from_pair_scores(*pair_scores["gnn"])
                    assert abs(ref - got) < 1e-6, (
                        f"overall GNN AUC {got:.6f} != 08's {ref:.6f} at split {split} h={h}; "
                        "pair samples differ")
                base = PRIMARY[ev]
                gp, gn = pair_scores["gnn"]; bp, bn = pair_scores[base]
                diff = auc_from_pair_scores(gp, gn) - auc_from_pair_scores(bp, bn)
                bs = []
                for _ in range(N_BOOT):
                    ip = boot_rng.integers(0, len(gp), len(gp))
                    ineg = boot_rng.integers(0, len(gn), len(gn))
                    bs.append(auc_from_pair_scores(gp[ip], gn[ineg])
                              - auc_from_pair_scores(bp[ip], bn[ineg]))
                comps.append({"split_year": split, "horizon": h, "evaluation": ev,
                              "layers_used": ("all" if ev == "overall" or
                                              (ev == "formation" and args.formation_definition == "first_ever")
                                              else ",".join(common)),
                              "formation_definition": args.formation_definition,
                              "primary_baseline": base, "gnn_minus_primary": diff,
                              "ci_lo": float(np.percentile(bs, 2.5)),
                              "ci_hi": float(np.percentile(bs, 97.5)),
                              "n_pos": len(gp), "n_neg": len(gn)})
            print(f"  split {split} h={h}: " + "; ".join(
                f"{r['evaluation']} gnn={r['auc']:.3f}" for r in rows
                if r["split_year"] == split and r["horizon"] == h and r["scorer"] == "gnn"))

    if not rows:
        raise SystemExit("No (split, horizon) evaluated: check --forecasts-dir and years.")
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "walk_forward_eval_by_pair_set.csv", index=False)
    pd.DataFrame(comps).to_csv(out_dir / "walk_forward_gnn_vs_primary.csv", index=False)
    summ = df.groupby(["evaluation", "scorer", "horizon"])["auc"].mean().unstack("horizon")
    summ.to_csv(out_dir / "walk_forward_baselines_summary.csv")
    print("\nMean AUC by evaluation x scorer x horizon:\n" + summ.round(3).to_string())
    print("\nGNN minus primary baseline:\n" + pd.DataFrame(comps).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
