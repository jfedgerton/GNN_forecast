"""Indirect-effects simulation gate (pre-registered in
docs/INDIRECT_GATE_PREREG.md, commit 0dbaa93, amended before any
pre-registered run in docs/INDIRECT_GATE_PREREG_AMENDMENT.md, and
re-specified on fresh seeds in docs/INDIRECT_GATE_AMENDMENT2.md after the
audit (Jared's choice, 2026-11-28). Under amendment 2: seeds 2123-2152, the
primary statistic is d_p_layer_L0 (layer-0 partners, matching the layer-0
truth), calibration is the pipeline default (walk-forward per horizon), and
the null world supplies a placebo correlation against the planted rule.
Worlds, focal choice and truth are unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from gnn_forecast.diagnostic_v3 import build_sparse_dataset
from gnn_forecast.feature_intervention import encode_history
from gnn_forecast.forecast_v3 import train_gru
from gnn_forecast.isolation_ranking import SweepConfig, run_isolation_sweep
from gnn_forecast.node_features import NodeFeatureSet
from gnn_forecast.simulation_v3 import train_sbm_encoder

N = 40
LAYERS = ["L0", "L1", "L2"]
YEARS = list(range(1997, 2017))
CC0 = 1000
P0_INIT, P_NOISE, P_REDRAW = 0.12, 0.08, 0.05
TARGET_DENSITY = 0.12
CN_CAP = 6
SEED_BASE = 2123          # amendment 2: fresh seeds 2123-2152 (rep 0-29)
PRIMARY = "d_p_layer_L0"  # amendment 2: layer-0 statistic for a layer-0 truth


def q_dissolve(cn):
    """Amendment: capped CN effect, 0.30 at CN = 0 down to 0.06 at CN >= 6."""
    return 0.30 - 0.04 * np.minimum(cn, CN_CAP)


def p_form(cn, p0):
    """Amendment: p0 is set each year so expected density stays at TARGET_DENSITY."""
    return np.clip(p0 + 0.02 * np.minimum(cn, CN_CAP), 0.0, 1.0)


def _cn(A):
    C = A @ A
    np.fill_diagonal(C, 0)
    return C


def simulate_layer0(seed: int) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Returns ({year: A_planted}, {year: A_null}) for layer 0."""
    rng = np.random.default_rng(seed)
    iu = np.triu_indices(N, 1)
    target = TARGET_DENSITY * len(iu[0])
    A = np.zeros((N, N)); m = rng.random(len(iu[0])) < P0_INIT
    A[iu[0][m], iu[1][m]] = 1; A = A + A.T
    planted = {YEARS[0]: A.copy()}
    yearly = {}
    for y in YEARS[1:]:
        cn = _cn(A)[iu]
        tied = A[iu] > 0
        ret = (1 - q_dissolve(cn[tied])).sum()
        add = 0.02 * np.minimum(cn[~tied], CN_CAP).sum()
        p0 = max(0.0, (target - ret - add) / max(int((~tied).sum()), 1))
        yearly[y] = (cn[tied].mean() if tied.any() else 0.0,
                     cn[~tied].mean() if (~tied).any() else 0.0, p0)
        u = rng.random(len(cn))
        new = np.where(tied, u >= q_dissolve(cn), u < p_form(cn, p0))
        A = np.zeros((N, N)); A[iu[0][new], iu[1][new]] = 1; A = A + A.T
        planted[y] = A.copy()
    # null: same initial graph; each year's rates use the planted world's mean
    # CN among tied / untied dyads and its p0, so CN has no dyad-level effect
    rng2 = np.random.default_rng(seed + 10_000)
    B = planted[YEARS[0]].copy()
    null = {YEARS[0]: B.copy()}
    for y in YEARS[1:]:
        tied = B[iu] > 0
        mt, mu, p0 = yearly[y]
        u = rng2.random(len(tied))
        new = np.where(tied, u >= q_dissolve(np.full(len(tied), mt)),
                       u < p_form(np.full(len(tied), mu), p0))
        B = np.zeros((N, N)); B[iu[0][new], iu[1][new]] = 1; B = B + B.T
        null[y] = B.copy()
    return planted, null


def build_world(A0: Dict[int, np.ndarray], seed: int):
    rng = np.random.default_rng(seed + 20_000)
    rows = []
    iu = np.triu_indices(N, 1)
    for y in YEARS:
        a, b = np.nonzero(np.triu(A0[y], 1))
        rows += [("L0", CC0 + i, CC0 + j, y) for i, j in zip(a, b)]
    for ln in LAYERS[1:]:
        st = rng.random(len(iu[0])) < P_NOISE
        for yi, y in enumerate(YEARS):
            if yi:
                r = rng.random(len(st)) < P_REDRAW
                st = np.where(r, rng.random(len(st)) < P_NOISE, st)
            rows += [(ln, CC0 + i, CC0 + j, y) for i, j in zip(iu[0][st], iu[1][st])]
    df = pd.DataFrame(rows, columns=["layer", "source_ccode", "target_ccode", "year"])
    df["tie"] = 1.0
    layer_dfs = {}
    for ln in LAYERS:
        d = df[df.layer == ln].drop(columns="layer").reset_index(drop=True)
        d.attrs["observed_years"] = list(YEARS)
        layer_dfs[ln] = d
    cow = {(CC0 + i, y) for i in range(N) for y in YEARS}
    ds = build_sparse_dataset(layer_dfs, year_range=(YEARS[0], YEARS[-1]), cow_set=cow,
                              include_all_members=True)
    if ds.num_nodes != N:
        raise RuntimeError(f"expected {N} nodes, got {ds.num_nodes}")
    x = torch.tensor(rng.standard_normal((N, 4)), dtype=torch.float32)
    feats = NodeFeatureSet(feature_names=[f"f{k}" for k in range(4)], num_features=4,
                           by_year={y: x.clone() for y in YEARS},
                           feature_means=np.zeros(4), feature_stds=np.ones(4))
    return ds, feats


def focal_nodes(A_t: np.ndarray) -> List[int]:
    """Amendment: the 3 highest-degree layer-0 nodes at t (hubs, like the
    empirical focal states), ties broken by lowest index."""
    deg = A_t.sum(1)
    return sorted(range(N), key=lambda i: (-deg[i], i))[:3]


def true_effect(A_t: np.ndarray, A_tm1: np.ndarray, f: int, a: int, b: int, planted: bool) -> float:
    """One-step true change in f's mean retention of its untouched t-1
    layer-0 partners after removing layer-0 tie (a, b) at t."""
    if not planted:
        return 0.0
    partners = [j for j in np.flatnonzero(A_tm1[f]) if j != f]
    if not partners:
        return np.nan
    C = _cn(A_t)
    A2 = A_t.copy(); A2[a, b] = A2[b, a] = 0
    C2 = _cn(A2)
    return float(np.mean([q_dissolve(C[f, j]) - q_dissolve(C2[f, j]) for j in partners]))


def bystander_candidates(ds, A_t: np.ndarray, focal: List[int]) -> pd.DataFrame:
    """Every layer-0 tie at t (all are bystanders for at least the focal
    states they do not touch; rows touching a focal state are dropped per
    focal at analysis time)."""
    rows = []
    for a, b in zip(*np.nonzero(np.triu(A_t, 1))):
        ia, ib = ds.ccode_to_idx[CC0 + a], ds.ccode_to_idx[CC0 + b]
        rows.append(dict(cand_id=f"remove|L0|{CC0 + a}|{CC0 + b}", layer="L0", op="remove",
                         a_ccode=CC0 + a, b_ccode=CC0 + b, a_idx=ia, b_idx=ib, frame="bystander"))
    return pd.DataFrame(rows)


@dataclass
class IndirectRow:
    world: str
    rep: int
    seed: int
    focal: int
    horizon: int
    i: int
    n_cand: int
    n_truth_neg: int
    n_closure: int
    mean_d_truthneg: float
    mean_d_truth0: float
    rho: float                    # planted: vs truth; null: NaN (truth is 0)
    rho_placebo: float            # vs the planted rule (null-world placebo)
    closure_contrast: float
    far_median_abs: float
    closure_median_abs: float
    # reported only: the union statistic of the original registration
    rho_union: float
    closure_contrast_union: float
    rho_union_xheur: float


def run_replicate(rep: int, encoder_epochs: int = 60, gru_epochs: int = 100,
                  horizons=(1, 5, 10), windows=(0, 4), seed_base: int = SEED_BASE
                  ) -> Tuple[List[IndirectRow], pd.DataFrame]:
    from scipy.stats import spearmanr
    seed = seed_base + rep
    planted, null = simulate_layer0(seed)
    out, longs = [], []
    t = YEARS[-1]
    for world, A0 in (("planted", planted), ("null", null)):
        torch.manual_seed(seed); np.random.seed(seed)
        ds, feats = build_world(A0, seed)
        A_t, A_tm1 = A0[t], A0[t - 1]
        focal = focal_nodes(A_t)
        torch.manual_seed(seed)
        enc = train_sbm_encoder(SimpleNamespace(dataset=ds, feat_set=feats), num_epochs=encoder_epochs)
        emb = encode_history(enc, ds, feats.by_year)
        gru, _ = train_gru(emb, seq_len=5, num_epochs=gru_epochs, seed=seed, verbose=False)
        cand = bystander_candidates(ds, A_t, focal)
        cfg = SweepConfig(focal_ccodes=tuple(CC0 + f for f in focal), windows=windows,
                          horizons=horizons, calibration="per_horizon")   # amendment 2
        long, _ = run_isolation_sweep(enc, gru, ds, feats.by_year, cand, seq_len=5,
                                      config=cfg, verbose=False)
        long = long[~long.touches_focal].copy()
        long["world"] = world; long["rep"] = rep
        a = long.a_ccode.values - CC0; b = long.b_ccode.values - CC0; fo = long.focal_ccode.values - CC0
        long["truth"] = [true_effect(A_t, A_tm1, int(f), int(x), int(y), world == "planted")
                         for f, x, y in zip(fo, a, b)]
        long["truth_planted_rule"] = [true_effect(A_t, A_tm1, int(f), int(x), int(y), True)
                                      for f, x, y in zip(fo, a, b)]
        P = {int(f): set(np.flatnonzero(A_tm1[f])) for f in set(fo)}
        P2 = {f: set().union(*[set(np.flatnonzero(A_t[j])) for j in P[f]]) | P[f] if P[f] else set()
              for f in P}
        long["closure_pos"] = [(int(x) in P[int(f)]) and (int(y) in P[int(f)])
                               for f, x, y in zip(fo, a, b)]
        long["far"] = [(int(x) not in P2[int(f)]) and (int(y) not in P2[int(f)])
                       for f, x, y in zip(fo, a, b)]
        if PRIMARY not in long.columns:
            raise RuntimeError(f"{PRIMARY} missing from the sweep output (layer L0 not calibrated)")
        long["d_xheur"] = long["d_p_partners"] - long["d_p_partners_heur"]
        longs.append(long)
        D = PRIMARY
        for (f, h, i), g in long.groupby(["focal_ccode", "horizon", "i"]):
            tn = g[g.truth_planted_rule < 0]; t0 = g[g.truth_planted_rule == 0]

            def _rho(col, truth):
                x = g[[col, truth]].dropna()
                if len(x) < 3 or x[truth].nunique() < 2 or x[col].nunique() < 2:
                    return np.nan
                return float(spearmanr(x[col], x[truth])[0])
            cl = g[g.closure_pos]; ot = g[~g.closure_pos]

            def _cc(col):
                return float(cl[col].mean() - ot[col].mean()) if len(cl) and len(ot) else np.nan
            out.append(IndirectRow(
                world=world, rep=rep, seed=seed, focal=int(f), horizon=int(h), i=int(i),
                n_cand=len(g), n_truth_neg=int((g.truth_planted_rule < 0).sum()),
                n_closure=len(cl),
                mean_d_truthneg=float(tn[D].mean()) if len(tn) else np.nan,
                mean_d_truth0=float(t0[D].mean()) if len(t0) else np.nan,
                rho=_rho(D, "truth") if world == "planted" else np.nan,
                rho_placebo=_rho(D, "truth_planted_rule"),
                closure_contrast=_cc(D),
                far_median_abs=float(g[g.far][D].abs().median()) if g.far.any() else np.nan,
                closure_median_abs=float(cl[D].abs().median()) if len(cl) else np.nan,
                rho_union=_rho("d_p_partners", "truth") if world == "planted" else np.nan,
                closure_contrast_union=_cc("d_p_partners"),
                rho_union_xheur=_rho("d_xheur", "truth") if world == "planted" else np.nan,
            ))
    return out, pd.concat(longs, ignore_index=True)
