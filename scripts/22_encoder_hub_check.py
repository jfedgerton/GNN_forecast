#!/usr/bin/env python3
"""Redesign part 1: does the encoder read a hub's tie loss as LOWER tie
propensity, or does it just shrink the hub toward the centroid?

Toy hub world (seed 123 + rep): 60 nodes, 3 layers, 20 years, background
ER ties (p = 0.06) plus 3 hubs (nodes 0-2) tied to each other node with
p = 0.6 per layer. Ties persist (5% redraw per year).

For each encoder variant (gnn_forecast.encoder_variants) and replicate:
train on all years, then at the last year t re-encode with
  remove_all : every tie of hub h removed (all layers)
  single     : one random tie of hub h removed (10 draws per hub)
Encoder only (h = 0); the GRU is not involved.

Outcomes per hub (sign of the change; "isolating" = expected direction):
  aff_former   mean z_h . z_j over the hub's former partners  (expect down)
  pcal_former  mean calibrated P(tie) with former partners    (expect down)
               calibration = 1-D logistic fit of tie ~ z_i.z_j on the
               BASELINE year-t graph, held fixed for the edited graph
  pcal_deg_pct percentile of sum_j P_cal(h, j) among all nodes (expect down)
  cd           distance to the node centroid                  (expect up)
  norm         ||z_h|| (diagnostic)
Note (audit): pcal_former validates P with the REMOVED partners (does the
encoder lower P on the toggled dyads?). It is not the paper's p_partners,
which is spillover onto UNTOUCHED partners with toggled dyads dropped.

Pass rule (fixed before running, posted to Jared 2026-11-28): a variant
passes if remove_all lowers pcal_former in > 90% of hub draws
(10 reps x 3 hubs = 30 draws).

Outputs: outputs/encoder_hub_check/{hub_check_draws,hub_check_summary}.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

from gnn_forecast.diagnostic_v3 import _merge_edge_indices, build_sparse_dataset
from gnn_forecast.encoder_variants import VARIANTS, VariantEncoder
from gnn_forecast.training_v2 import infonce_loss

N, HUBS, LAYERS = 60, (0, 1, 2), ["L0", "L1", "L2"]
YEARS = list(range(1997, 2017))
P_BG, P_HUB, P_REDRAW = 0.06, 0.6, 0.05
CC0 = 1000


def make_world(seed):
    rng = np.random.default_rng(seed)
    rows = []
    for ln in LAYERS:
        state = {}
        for a in range(N):
            for b in range(a + 1, N):
                p = P_HUB if (a in HUBS or b in HUBS) else P_BG
                state[(a, b)] = (bool(rng.random() < p), p)
        for yi, y in enumerate(YEARS):
            if yi > 0:
                for k, (v, p) in state.items():
                    if rng.random() < P_REDRAW:
                        state[k] = (bool(rng.random() < p), p)
            for (a, b), (v, _) in state.items():
                if v:
                    rows.append((ln, CC0 + a, CC0 + b, y))
    df = pd.DataFrame(rows, columns=["layer", "source_ccode", "target_ccode", "year"])
    df["tie"] = 1.0
    layer_dfs = {}
    for ln in LAYERS:
        d = df[df.layer == ln].drop(columns="layer").reset_index(drop=True)
        d.attrs["observed_years"] = list(YEARS)
        layer_dfs[ln] = d
    cow = {(CC0 + i, y) for i in range(N) for y in YEARS}
    ds = build_sparse_dataset(layer_dfs, year_range=(YEARS[0], YEARS[-1]), cow_set=cow)
    x = torch.tensor(rng.standard_normal((ds.num_nodes, 4)), dtype=torch.float32)
    return ds, x


def train(ds, x, variant, seed, epochs):
    torch.manual_seed(seed)
    enc = VariantEncoder(ds.num_nodes, ds.layer_names, x.size(1), variant)
    opt = torch.optim.Adam(enc.parameters(), lr=1e-3, weight_decay=1e-5)
    for _ in range(epochs):
        enc.train()
        for y in ds.years:
            s = ds.snapshots[y]
            emb = enc(x, s.edge_indices, s.edge_weights, s.layer_mask)
            loss = infonce_loss(emb, _merge_edge_indices(s, torch.device("cpu")), 10, 0.5)
            opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    return enc


def drop_ties(snap, node, partner=None):
    """Remove all ties of `node` (or only node-partner) in every layer."""
    eis, ews = {}, {}
    for ln, ei in snap.edge_indices.items():
        if partner is None:
            keep = (ei[0] != node) & (ei[1] != node)
        else:
            keep = ~(((ei[0] == node) & (ei[1] == partner)) | ((ei[0] == partner) & (ei[1] == node)))
        eis[ln] = ei[:, keep]
        ew = snap.edge_weights.get(ln)
        ews[ln] = ew[keep] if ew is not None else None
    return eis, ews


def fit_calibration(z, adj):
    iu = np.triu_indices(z.shape[0], 1)
    s = (z @ z.T)[iu]; yv = adj[iu]
    sd = s.std() + 1e-9
    def nll(p):
        eta = p[0] + p[1] * s / sd
        return np.sum(np.logaddexp(0, eta) - yv * eta)
    p = minimize(nll, np.zeros(2), method="BFGS").x
    return lambda sc: 1 / (1 + np.exp(-(p[0] + p[1] * sc / sd)))


def outcomes(z, h, partners, cal):
    pc = cal(z @ z[h]); pc[h] = 0.0
    deg = cal(z @ z.T); np.fill_diagonal(deg, 0.0); deg = deg.sum(1)
    return dict(aff_former=float((z[partners] @ z[h]).mean()),
                pcal_former=float(pc[partners].mean()),
                pcal_deg_pct=float((deg < deg[h]).mean() * 100),
                cd=float(np.linalg.norm(z[h] - z.mean(0))),
                norm=float(np.linalg.norm(z[h])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-reps", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--out-dir", default="outputs/encoder_hub_check")
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    rows = []
    for rep in range(args.n_reps):
        seed = 123 + rep
        ds, x = make_world(seed)
        t = ds.years[-1]; snap = ds.snapshots[t]
        merged = _merge_edge_indices(snap, torch.device("cpu"))
        adj = np.zeros((ds.num_nodes, ds.num_nodes))
        adj[merged[0].numpy(), merged[1].numpy()] = 1
        adj = np.maximum(adj, adj.T)
        for v in args.variants.split(","):
            enc = train(ds, x, v, seed, args.epochs)
            with torch.no_grad():
                z0 = enc(x, snap.edge_indices, snap.edge_weights, snap.layer_mask).numpy()
            cal = fit_calibration(z0, adj)
            rng = np.random.default_rng(seed)
            for hub in HUBS:
                h = ds.ccode_to_idx[CC0 + hub]
                partners = np.flatnonzero(adj[h])
                base = outcomes(z0, h, partners, cal)
                edits = [("remove_all", None)] + [("single", int(p)) for p in
                                                   rng.choice(partners, 10, replace=False)]
                for kind, p in edits:
                    eis, ews = drop_ties(snap, h, p)
                    with torch.no_grad():
                        z1 = enc(x, eis, ews, snap.layer_mask).numpy()
                    tgt = partners if p is None else np.array([p])
                    b = outcomes(z0, h, tgt, cal) if p is not None else base
                    a = outcomes(z1, h, tgt, cal)
                    rows.append(dict(rep=rep, variant=v, hub=hub, edit=kind, partner=p,
                                     degree=len(partners),
                                     **{f"d_{k}": a[k] - b[k] for k in a},
                                     **{f"base_{k}": b[k] for k in a}))
            print(f"rep {rep} {v} done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(out / "hub_check_draws.csv", index=False)
    expect = {"d_aff_former": -1, "d_pcal_former": -1, "d_pcal_deg_pct": -1, "d_cd": +1}
    summ = []
    for (v, e), g in d.groupby(["variant", "edit"]):
        r = {"variant": v, "edit": e, "n": len(g)}
        for k, sgn in expect.items():
            r[f"share_expected_{k[2:]}"] = float((np.sign(g[k]) == sgn).mean())
        r["median_d_norm"] = float(g["d_norm"].median())
        summ.append(r)
    s = pd.DataFrame(summ)
    s["PASS_remove_all"] = np.where(s.edit == "remove_all",
                                    s.share_expected_pcal_former > 0.9, np.nan)
    s.to_csv(out / "hub_check_summary.csv", index=False)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
