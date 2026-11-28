"""Indirect-effects simulation check (specified in
docs/INDIRECT_GATE_SPEC.md, commit 0dbaa93, amended before its first run in
docs/INDIRECT_GATE_SPEC_AMENDMENT.md, and re-specified on fresh seeds in docs/INDIRECT_GATE_AMENDMENT2.md after the
audit (Jared's choice, 2026-11-28). Under amendment 2: seeds 2123-2152, the
primary statistic is d_p_layer_L0 (layer-0 partners, matching the layer-0
truth), calibration is the pipeline default (walk-forward per horizon), and
the null world supplies a placebo correlation against the planted rule.
Revised after the GPT audit (spec "a2.1", approved by Jared 2026-11-28):
truth from the complete planted transition law with the density controller
reacting to the intervention and horizon-matched Monte Carlo trajectories;
out-of-sample calibration (origin models refit on years <= b); an
UNTRAINED-encoder control world; replicate usability needs finite metrics.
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


def build_world(A0: Dict[int, np.ndarray], seed: int, years=None):
    """years: a prefix of YEARS (origin models see only years <= b); the
    noise layers use the same draws as the full world for those years."""
    years = list(YEARS) if years is None else list(years)
    rng = np.random.default_rng(seed + 20_000)
    rows = []
    iu = np.triu_indices(N, 1)
    for y in years:
        a, b = np.nonzero(np.triu(A0[y], 1))
        rows += [("L0", CC0 + i, CC0 + j, y) for i, j in zip(a, b)]
    for ln in LAYERS[1:]:
        st = rng.random(len(iu[0])) < P_NOISE
        for yi, y in enumerate(YEARS):
            if yi:
                r = rng.random(len(st)) < P_REDRAW
                st = np.where(r, rng.random(len(st)) < P_NOISE, st)
            if y in years:
                rows += [(ln, CC0 + i, CC0 + j, y) for i, j in zip(iu[0][st], iu[1][st])]
    df = pd.DataFrame(rows, columns=["layer", "source_ccode", "target_ccode", "year"])
    df["tie"] = 1.0
    layer_dfs = {}
    for ln in LAYERS:
        d = df[df.layer == ln].drop(columns="layer").reset_index(drop=True)
        d.attrs["observed_years"] = list(years)
        layer_dfs[ln] = d
    cow = {(CC0 + i, y) for i in range(N) for y in years}
    ds = build_sparse_dataset(layer_dfs, year_range=(years[0], years[-1]), cow_set=cow,
                              include_all_members=True)
    if ds.num_nodes != N:
        raise RuntimeError(f"expected {N} nodes, got {ds.num_nodes}")
    x = torch.tensor(rng.standard_normal((N, 4)), dtype=torch.float32)
    feats = NodeFeatureSet(feature_names=[f"f{k}" for k in range(4)], num_features=4,
                           by_year={y: x.clone() for y in years},
                           feature_means=np.zeros(4), feature_stds=np.ones(4))
    return ds, feats


def focal_nodes(A_t: np.ndarray) -> List[int]:
    """Amendment: the 3 highest-degree layer-0 nodes at t (hubs, like the
    empirical focal states), ties broken by lowest index."""
    deg = A_t.sum(1)
    return sorted(range(N), key=lambda i: (-deg[i], i))[:3]


def transition_probs(A: np.ndarray) -> np.ndarray:
    """Planted law, one step: P(tie at y+1 | graph A at y) for every dyad,
    [..., N, N]. Tied dyads survive with 1 - q(CN); untied form with
    p_form(CN, p0), where p0 is the DENSITY CONTROLLER recomputed from A
    itself (so an intervention moves p0 too; Jared's choice, 2026-11-28)."""
    A = np.asarray(A, dtype=np.float64)
    iu = np.triu_indices(N, 1)
    C = A @ A
    cn = C[..., iu[0], iu[1]]
    tied = A[..., iu[0], iu[1]] > 0
    target = TARGET_DENSITY * len(iu[0])
    ret = np.where(tied, 1 - q_dissolve(cn), 0.0).sum(-1)
    add = np.where(~tied, 0.02 * np.minimum(cn, CN_CAP), 0.0).sum(-1)
    n_un = np.maximum((~tied).sum(-1), 1)
    p0 = np.maximum(0.0, (target - ret - add) / n_un)
    pu = np.where(tied, 1 - q_dissolve(cn), p_form(cn, np.asarray(p0)[..., None]))
    P = np.zeros(A.shape)
    P[..., iu[0], iu[1]] = pu
    return P + np.swapaxes(P, -1, -2)


def _simulate_paths(A: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Advance S copies of A by len(U) planted steps with uniforms U
    [steps, S, n_dyads] (common random numbers across arms). Returns the
    graphs [S, N, N] after the last step."""
    iu = np.triu_indices(N, 1)
    G = np.broadcast_to(A, (U.shape[1], N, N)).copy()
    for k in range(U.shape[0]):
        P = transition_probs(G)[:, iu[0], iu[1]]
        new = U[k] < P
        G = np.zeros_like(G); G[:, iu[0], iu[1]] = new; G = G + np.swapaxes(G, 1, 2)
    return G


def truth_effects(A_t: np.ndarray, A_tm1: np.ndarray, focal: List[int], cands: List[Tuple[int, int]],
                  h: int, planted: bool, n_sims: int = 200, seed: int = SEED_BASE) -> np.ndarray:
    """GPT audit fix: horizon-matched truth from the COMPLETE planted law.
    For each candidate removal (a, b) at t and focal f: the change in f's
    mean P(tie at t+h) with its t-1 layer-0 partners (whatever their status
    at t), cf minus base. h = 1 is exact; h > 1 simulates h-1 steps with
    common random numbers in both arms (n_sims paths) and applies the exact
    last-step probabilities. The null world's law does not depend on the
    graph, so its truth is 0. Returns [len(cands), len(focal)]."""
    out = np.zeros((len(cands), len(focal)))
    if not planted:
        return out
    parts = [[j for j in np.flatnonzero(A_tm1[f]) if j != f] for f in focal]
    rng = np.random.default_rng(seed + 30_000 + h)
    iu = np.triu_indices(N, 1)
    U = rng.random((h - 1, n_sims, len(iu[0]))) if h > 1 else None

    def score(A):
        G = _simulate_paths(A, U) if h > 1 else A[None]
        P = transition_probs(G).mean(0)
        return np.array([P[f, pj].mean() if len(pj) else np.nan for f, pj in zip(focal, parts)])
    base = score(A_t)
    for k, (a, b) in enumerate(cands):
        A2 = A_t.copy(); A2[a, b] = A2[b, a] = 0
        out[k] = score(A2) - base
    return out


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


SPEC = "a2.2"              # a2.1 + GPT re-audit (holdout gates validity, exact manifest)
GATE_ORIGINS_BACK = (10, 5)  # OOS calibration origins (YEARS start 1997: t-15 is too short for the GRU)


@dataclass
class IndirectRow:
    world: str                    # planted | null | control (planted graph, UNTRAINED encoder)
    rep: int
    seed: int
    seed_base: int
    spec: str
    encoder_epochs: int
    gru_epochs: int
    focal: int
    horizon: int
    i: int
    n_cand: int
    truth_sd: float
    n_closure: int
    usable: bool                  # >= 15 candidates, truth varies, finite metrics
    mean_d_truth_low: float       # bottom tercile of truth (most negative)
    mean_d_truth_high: float      # top tercile of truth
    rho: float                    # vs truth (planted, control); NaN in null (truth is 0)
    rho_placebo: float            # vs the planted law applied to THIS graph
    closure_contrast: float
    closure_contrast_std: float   # standardised by the SD of d over candidates
    far_median_abs: float
    closure_median_abs: float
    cal_valid: bool
    rho_union: float
    closure_contrast_union: float
    rho_union_xheur: float


def _origin_calibrations(A0, seed, encoder_epochs, gru_epochs, horizons, trained: bool):
    """OOS calibration for one world: models refit at origins t-10, t-5 on
    years <= b only (trained=False: untrained encoders, for the control)."""
    from gnn_forecast.tie_outcomes import fit_oos_calibrations, train_origin_rollouts
    t = YEARS[-1]
    origins = [t - k for k in GATE_ORIGINS_BACK]
    worlds = {b: build_world(A0, seed, years=[y for y in YEARS if y <= b]) for b in origins}

    def train_encoder(b, feats):
        ds_b, fs_b = worlds[b]
        torch.manual_seed(seed)
        return train_sbm_encoder(SimpleNamespace(dataset=ds_b, feat_set=fs_b),
                                 num_epochs=encoder_epochs if trained else 0)
    ds_full, fs_full = build_world(A0, seed)
    rolls = train_origin_rollouts(ds_full, origins, max(horizons), 5, train_encoder,
                                  lambda b: fs_full.by_year, gru_epochs=gru_epochs, seed=seed)
    return fit_oos_calibrations(rolls, ds_full, [h for h in horizons if h > 0])


def run_replicate(rep: int, encoder_epochs: int = 60, gru_epochs: int = 100,
                  horizons=(1, 5, 10), windows=(0, 4), seed_base: int = SEED_BASE,
                  n_sims: int = 200) -> Tuple[List[IndirectRow], pd.DataFrame]:
    from scipy.stats import spearmanr
    seed = seed_base + rep
    planted, null = simulate_layer0(seed)
    out, longs = [], []
    t = YEARS[-1]
    for world, A0, trained in (("planted", planted, True), ("null", null, True),
                               ("control", planted, False)):
        torch.manual_seed(seed); np.random.seed(seed)
        ds, feats = build_world(A0, seed)
        A_t, A_tm1 = A0[t], A0[t - 1]
        focal = focal_nodes(A_t)
        torch.manual_seed(seed)
        enc = train_sbm_encoder(SimpleNamespace(dataset=ds, feat_set=feats),
                                num_epochs=encoder_epochs if trained else 0)
        emb = encode_history(enc, ds, feats.by_year)
        gru, _ = train_gru(emb, seq_len=5, num_epochs=gru_epochs, seed=seed, verbose=False)
        cals, cal_rep = _origin_calibrations(A0, seed, encoder_epochs, gru_epochs, horizons, trained)
        cand = bystander_candidates(ds, A_t, focal)
        cfg = SweepConfig(focal_ccodes=tuple(CC0 + f for f in focal), windows=windows,
                          horizons=horizons, calibration="oos")
        long, _ = run_isolation_sweep(enc, gru, ds, feats.by_year, cand, seq_len=5,
                                      config=cfg, verbose=False, oos_calibrations=cals)
        long = long[~long.touches_focal].copy()
        long["world"] = world; long["rep"] = rep
        if PRIMARY not in long.columns:
            raise RuntimeError(f"{PRIMARY} missing from the sweep output (layer L0 not calibrated)")
        pairs = sorted({(int(a) - CC0, int(b) - CC0) for a, b in zip(long.a_ccode, long.b_ccode)})
        pk = {p_: k for k, p_ in enumerate(pairs)}
        fpos = {f: q for q, f in enumerate(focal)}
        is_planted_law = world in ("planted", "control")
        for h in sorted(long.horizon.unique()):
            Tw = truth_effects(A_t, A_tm1, focal, pairs, int(h), is_planted_law, n_sims, seed)
            Tp = Tw if is_planted_law else truth_effects(A_t, A_tm1, focal, pairs, int(h), True,
                                                         n_sims, seed)
            m = long.horizon == h
            kk = [pk[(int(a) - CC0, int(b) - CC0)] for a, b in zip(long.a_ccode[m], long.b_ccode[m])]
            qq = [fpos[int(f) - CC0] for f in long.focal_ccode[m]]
            long.loc[m, "truth"] = Tw[kk, qq]
            long.loc[m, "truth_planted_rule"] = Tp[kk, qq]
        a = long.a_ccode.values - CC0; b = long.b_ccode.values - CC0; fo = long.focal_ccode.values - CC0
        P = {int(f): set(np.flatnonzero(A_tm1[f])) for f in set(fo)}
        P2 = {f: set().union(*[set(np.flatnonzero(A_t[j])) for j in P[f]]) | P[f] if P[f] else set()
              for f in P}
        long["closure_pos"] = [(int(x) in P[int(f)]) and (int(y) in P[int(f)])
                               for f, x, y in zip(fo, a, b)]
        long["far"] = [(int(x) not in P2[int(f)]) and (int(y) not in P2[int(f)])
                       for f, x, y in zip(fo, a, b)]
        long["d_xheur"] = long["d_p_partners"] - long["d_p_partners_heur"]
        longs.append(long)
        D = PRIMARY
        for (f, h, i), g in long.groupby(["focal_ccode", "horizon", "i"]):
            def _rho(col, truth):
                x = g[[col, truth]].dropna()
                if len(x) < 3 or x[truth].nunique() < 2 or x[col].nunique() < 2:
                    return np.nan
                return float(spearmanr(x[col], x[truth])[0])
            tr = g["truth_planted_rule"]
            q1, q2 = (tr.quantile(1 / 3), tr.quantile(2 / 3)) if tr.notna().any() else (np.nan, np.nan)
            lo = g[tr <= q1]; hi = g[tr >= q2]
            cl = g[g.closure_pos]; ot = g[~g.closure_pos]
            sd_d = float(g[D].std())

            def _cc(col):
                return float(cl[col].mean() - ot[col].mean()) if len(cl) and len(ot) else np.nan
            cc = _cc(D)
            m_lo = float(lo[D].mean()) if len(lo) else np.nan
            m_hi = float(hi[D].mean()) if len(hi) else np.nan
            rho = _rho(D, "truth") if world != "null" else np.nan
            usable = bool(len(g) >= 15 and float(tr.std()) > 0 and np.isfinite(m_lo)
                          and np.isfinite(m_hi) and (world == "null" or np.isfinite(rho)))
            out.append(IndirectRow(
                world=world, rep=rep, seed=seed, seed_base=seed_base, spec=SPEC,
                encoder_epochs=encoder_epochs, gru_epochs=gru_epochs,
                focal=int(f), horizon=int(h), i=int(i),
                n_cand=len(g), truth_sd=float(tr.std()), n_closure=len(cl), usable=usable,
                mean_d_truth_low=m_lo, mean_d_truth_high=m_hi,
                rho=rho, rho_placebo=_rho(D, "truth_planted_rule"),
                closure_contrast=cc,
                closure_contrast_std=cc / sd_d if sd_d and np.isfinite(sd_d) else np.nan,
                far_median_abs=float(g[g.far][D].abs().median()) if g.far.any() else np.nan,
                closure_median_abs=float(cl[D].abs().median()) if len(cl) else np.nan,
                cal_valid=bool(cals[int(h)].valid) if int(h) in cals else True,
                rho_union=_rho("d_p_partners", "truth") if world != "null" else np.nan,
                closure_contrast_union=_cc("d_p_partners"),
                rho_union_xheur=_rho("d_xheur", "truth") if world != "null" else np.nan,
            ))
    return out, pd.concat(longs, ignore_index=True)
