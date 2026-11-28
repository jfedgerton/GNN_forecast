"""Isolation ranking: which tie additions or deletions most isolate (or
integrate) each focal state in the forecast.

Estimand (agreed with Jared, 2026-11-28)
----------------------------------------
For a candidate tie {a, b} in layer L and a window length i, toggle the
tie in every observed year t-i..t (t = last observed year) where the
toggle is possible, re-encode those years with the frozen R-GCN, roll
the GRU forward from the counterfactual window, and compare with the
baseline rollout. For each focal state f and forecast horizon h:

  delta_cd   = cd_cf(f, t+h) - cd_base(f, t+h)
               cd = Euclidean distance to the centroid of the COW members
               of year t (the members-only centroid used throughout).
               POSITIVE = f ends up MORE ISOLATED.
  delta_cd_z0 = delta_cd / sd of the baseline cd across members in the
               ENCODED year t. The empirical ranking statistic: comparable
               across ensemble members (different embedding scales) and it
               keeps any GRU contraction at long horizons visible.
  delta_cd_z  = delta_cd / sd of the baseline cd across members at t+h.
               Used only by the pre-registered simulation gate; it hides
               contraction because the denominator shrinks with it.
  delta_cd_fixed_centroid = change in the focal's distance to the BASELINE
               centroid (focal movement only); delta_cd minus this is the
               part due to the centroid moving.
  delta_aff  = change in the mean inner product z_f . z_j over members
               j != f (the decoder used in training; NEGATIVE = weaker
               forecast ties for f overall).

Candidates (fixed from the data alone, so identical across ensemble
members):
  remove : every existing tie at t in every layer (both endpoints members
           at t).
  add    : every focal-X non-tie at t in every layer (frame "focal"),
           plus, per layer, a seeded sample of non-ties between members
           that share at least one partner in the union graph at t
           (frame "shared") and a seeded uniform sample of member
           non-ties (frame "random"). Non-focal additions are a SAMPLE;
           rankings among them are rankings within the sample.

Window rules (per year y in t-i..t):
  - skipped if layer L has no data in y (coverage gap, both operations);
  - skipped if either endpoint is not a COW member in y;
  - skipped if the toggle is a no-op in y (removing an absent tie or
    adding a present one).
  n_years_changed records how many years actually changed.
Added ties take the median weight of layer L's existing ties in that year
(1.0 if the layer-year is empty), so a weighted layer is not given an
unusually small or large tie.

This is a model-based scenario projection, not a causal estimate.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from gnn_forecast.diagnostic_v3 import MultiplexTemporalDataset, member_indices
from gnn_forecast.edge_intervention import dyad_exists, _drop_dyads, _append_dyads
from gnn_forecast.feature_intervention import encode_history, centroid_distance
from gnn_forecast.forecast_v3 import EmbeddingGRU
from gnn_forecast.heterogeneous_model import HeterogeneousEncoder
from gnn_forecast.heuristic_baseline import HeuristicTieModel, apply_edits_adj, predict_many
from gnn_forecast.tie_outcomes import (
    build_spec, fit_calibration, layer_adjacency, mechanical_P, outcome_names,
    outcomes_from_P, partner_outcomes, prob_matrices, toggled_partner_mask,
)

SEED = 123


# ---------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------

def _layer_dyads(ei: torch.LongTensor) -> set:
    """Unique undirected dyads (lo, hi) in a mirrored or one-way edge index."""
    if ei.numel() == 0:
        return set()
    a = ei[0].cpu().numpy(); b = ei[1].cpu().numpy()
    keep = a != b
    lo = np.minimum(a[keep], b[keep]); hi = np.maximum(a[keep], b[keep])
    return set(zip(lo.tolist(), hi.tolist()))


def build_candidates(
    dataset: MultiplexTemporalDataset,
    focal_ccodes: Sequence[int],
    year: Optional[int] = None,
    n_shared_per_layer: int = 500,
    n_random_per_layer: int = 500,
    seed: int = SEED,
) -> pd.DataFrame:
    """Candidate table, one row per (layer, a, b, op). a < b (node index).

    Columns: cand_id, layer, op, a_idx, b_idx, a_ccode, b_ccode, frame.
    Deterministic given the dataset and seed.
    """
    rng = np.random.default_rng(seed)
    t = dataset.years[-1] if year is None else year
    snap = dataset.snapshots[t]
    members = sorted(member_indices(dataset, t))
    mem_set = set(members)
    focal_idx = [dataset.ccode_to_idx[c] for c in focal_ccodes if c in dataset.ccode_to_idx]

    # Union graph at t, for the shared-partner frame
    nbrs: Dict[int, set] = {m: set() for m in members}
    layer_dy: Dict[str, set] = {}
    for ln in dataset.layer_names:
        dy = {(a, b) for (a, b) in _layer_dyads(snap.edge_indices[ln])
              if a in mem_set and b in mem_set}
        layer_dy[ln] = dy
        for a, b in dy:
            nbrs[a].add(b); nbrs[b].add(a)

    rows: List[dict] = []
    for ln in dataset.layer_names:
        if not snap.layer_mask.get(ln, False):
            # No data in this layer at t: no candidates. A tie in a layer
            # that ends before the GRU window cannot reach the forecast, so
            # the layer is excluded and listed by layer_coverage().
            continue
        dy = layer_dy[ln]
        for a, b in sorted(dy):
            rows.append({"layer": ln, "op": "remove", "a_idx": a, "b_idx": b,
                         "frame": "existing"})
        seen = set()
        for f in focal_idx:
            if f not in mem_set:
                continue
            for x in members:
                if x == f:
                    continue
                p = (min(f, x), max(f, x))
                if p in dy or p in seen:
                    continue
                seen.add(p)
                rows.append({"layer": ln, "op": "add", "a_idx": p[0], "b_idx": p[1],
                             "frame": "focal"})
        # Shared-partner non-ties (excluding focal pairs already listed)
        shared = []
        for ai, a in enumerate(members):
            na = nbrs[a]
            if not na:
                continue
            for b in members[ai + 1:]:
                p = (a, b)
                if p in dy or p in seen:
                    continue
                if na & nbrs[b]:
                    shared.append(p)
        if shared and n_shared_per_layer > 0:
            k = min(n_shared_per_layer, len(shared))
            pick = rng.choice(len(shared), size=k, replace=False)
            for q in sorted(pick.tolist()):
                p = shared[q]; seen.add(p)
                rows.append({"layer": ln, "op": "add", "a_idx": p[0], "b_idx": p[1],
                             "frame": "shared"})
        # Uniform random member non-ties
        if n_random_per_layer > 0 and len(members) > 1:
            m_arr = np.array(members)
            want = n_random_per_layer
            tries = 0
            got = 0
            while got < want and tries < want * 50:
                tries += 1
                a, b = rng.choice(m_arr, size=2, replace=False).tolist()
                p = (min(a, b), max(a, b))
                if p in dy or p in seen:
                    continue
                seen.add(p); got += 1
                rows.append({"layer": ln, "op": "add", "a_idx": p[0], "b_idx": p[1],
                             "frame": "random"})
    cand = pd.DataFrame(rows, columns=["layer", "op", "a_idx", "b_idx", "frame"])
    cand["a_ccode"] = cand["a_idx"].map(dataset.idx_to_ccode).astype(int)
    cand["b_ccode"] = cand["b_idx"].map(dataset.idx_to_ccode).astype(int)
    cand.insert(0, "cand_id", [f"{r.op}|{r.layer}|{r.a_ccode}|{r.b_ccode}"
                               for r in cand.itertuples()])
    if cand["cand_id"].duplicated().any():
        raise RuntimeError("duplicate candidate ids")
    return cand.reset_index(drop=True)


def layer_coverage(dataset: MultiplexTemporalDataset, seq_len: int = 5) -> pd.DataFrame:
    """Per layer: last observed year and whether it has data at t and in each
    GRU-window year. Layers without data at t contribute no candidates."""
    t = dataset.years[-1]
    win = dataset.years[-seq_len:]
    rows = []
    for ln in dataset.layer_names:
        obs = [y for y in dataset.years if dataset.snapshots[y].layer_mask.get(ln, False)]
        rows.append({"layer": ln, "last_observed_year": max(obs) if obs else None,
                     "has_data_at_t": bool(dataset.snapshots[t].layer_mask.get(ln, False)),
                     "window_years_with_data": " ".join(str(y) for y in win if y in obs),
                     "in_ranking": bool(dataset.snapshots[t].layer_mask.get(ln, False))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# Batched GRU rollout
# ---------------------------------------------------------------

def rollout_batched(
    gru: EmbeddingGRU,
    windows: torch.Tensor,
    n_steps: int,
) -> torch.Tensor:
    """windows: [B, K, N, D] (B scenarios, K window years). Returns
    [B, n_steps, N, D], the GRU rollout for steps 1..n_steps. Identical to
    forecast_v3.rollout_forecast applied to each scenario separately."""
    B, K, N, D = windows.shape
    seq = windows.permute(0, 2, 1, 3).reshape(B * N, K, D)
    outs = []
    gru.eval()
    with torch.no_grad():
        for _ in range(n_steps):
            pred = gru(seq)                                # [B*N, D]
            outs.append(pred.reshape(B, N, D))
            seq = torch.cat([seq[:, 1:, :], pred.unsqueeze(1)], dim=1)
    return torch.stack(outs, dim=1)


# ---------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------

@dataclass
class SweepConfig:
    focal_ccodes: Tuple[int, ...] = (2, 365, 710, 750)
    windows: Tuple[int, ...] = (0, 2, 4)
    horizons: Tuple[int, ...] = (1, 2, 3, 5, 7, 10)
    batch_size: int = 32
    # Redesign part 2 (2026-11-28): calibrated tie-probability outcomes
    # (gnn_forecast.tie_outcomes) with mechanical and heuristic baselines.
    tie_outcomes: bool = True


def _outcomes(z: torch.Tensor, members: List[int], focal_idx: List[int]):
    """z: [..., N, D]. Returns (cd [..., F], cd_sd [...], aff [..., F],
    centroid [..., 1, D], zf [..., F, D])."""
    mem = torch.as_tensor(members, dtype=torch.long)
    zm = z.index_select(-2, mem)
    centroid = zm.mean(dim=-2, keepdim=True)
    cd_all = torch.linalg.vector_norm(z - centroid, dim=-1)        # [..., N]
    cd_sd = cd_all.index_select(-1, mem).std(dim=-1)
    fi = torch.as_tensor(focal_idx, dtype=torch.long)
    cd = cd_all.index_select(-1, fi)
    zf = z.index_select(-2, fi)                                     # [..., F, D]
    dots = zf @ zm.transpose(-1, -2)                                # [..., F, M]
    # exclude self (f is a member): subtract z_f.z_f and divide by M-1
    self_dot = (zf * zf).sum(-1)
    is_mem = torch.tensor([f in set(members) for f in focal_idx], dtype=z.dtype)
    aff = (dots.sum(-1) - self_dot * is_mem) / (len(members) - is_mem)
    return cd, cd_sd, aff, centroid, zf


def run_isolation_sweep(
    encoder: HeterogeneousEncoder,
    gru: EmbeddingGRU,
    dataset: MultiplexTemporalDataset,
    features_by_year: Dict[int, torch.Tensor],
    candidates: pd.DataFrame,
    seq_len: int,
    config: SweepConfig = SweepConfig(),
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (long, audit).

    long : one row per candidate x window i x focal x horizon with
           delta_cd (raw), delta_cd_z (per-horizon baseline SD; used by the
           pre-registered gate), delta_cd_z0 (SD at the encoded year t; the
           empirical ranking statistic), delta_cd_fixed_centroid (focal
           movement only), focal_move, centroid_shift, delta_aff,
           cd_base, cd_sd_base (per horizon), cd_sd_t, n_years_changed.
    audit: one row per candidate x window with years changed / skipped.
    """
    if device is None:
        device = torch.device("cpu")
    encoder = encoder.to(device).eval()
    gru = gru.to(device).eval()
    if max(config.windows) > seq_len - 1:
        raise ValueError(f"window i={max(config.windows)} exceeds the GRU window "
                         f"({seq_len} years, so i <= {seq_len - 1})")
    years = list(dataset.years)
    t = years[-1]
    gru_years = years[-seq_len:]
    if gru_years != list(range(t - seq_len + 1, t + 1)):
        raise ValueError(f"GRU window years are not contiguous: {gru_years}")
    max_i = max(config.windows)
    pert_years = [y for y in gru_years if y >= t - max_i]
    focal = [c for c in config.focal_ccodes if c in dataset.ccode_to_idx]
    missing = [c for c in config.focal_ccodes if c not in dataset.ccode_to_idx]
    if missing:
        print(f"  WARNING focal ccodes not in dataset, dropped: {missing}")
    focal_idx = [dataset.ccode_to_idx[c] for c in focal]
    members_t = sorted(member_indices(dataset, t))
    H = max(config.horizons)
    hz = list(config.horizons)

    base_emb = encode_history(encoder, dataset, features_by_year, device=device)
    base_win = torch.stack([base_emb[y] for y in gru_years], dim=0)       # [K, N, D]
    base_roll = rollout_batched(gru, base_win.unsqueeze(0).to(device), H)[0].cpu()
    b_cd, b_sd, b_aff, b_cen, b_zf = _outcomes(base_roll, members_t, focal_idx)  # [H,F],[H],[H,F],[H,1,D],[H,F,D]
    # Fixed scale: cross-member SD of cd in the ENCODED last year t (h = 0).
    # Unlike the per-horizon SD it does not shrink if the GRU contracts, so
    # delta_cd_z0 keeps long-horizon shrinkage visible (audit B, 2026-11-28).
    sd0 = float(_outcomes(base_win[-1], members_t, focal_idx)[1].item())

    hk = np.array(hz) - 1
    tie = None
    if config.tie_outcomes:
        cal = fit_calibration(base_win[-1], dataset, members_t)
        spec = build_spec(dataset, focal_idx, cal)
        onames = outcome_names(spec.layers)
        Pu_b, Pl_b = prob_matrices(base_roll[hk], cal, members_t, spec.focal_pos)  # [nH,M,M]
        base_full = outcomes_from_P(Pu_b, Pl_b, spec)                              # {o: [nH,F]}
        adj_t = layer_adjacency(dataset, t)
        hm = HeuristicTieModel(dataset, hz)
        Ph_b = predict_many(hm, adj_t, hz)
        heur_full = outcomes_from_P(Ph_b, {}, spec)
        tie = dict(cal=cal, spec=spec, names=onames, Pu_b=Pu_b, Pl_b=Pl_b,
                   base_full=base_full, adj_t=adj_t, hm=hm, Ph_b=Ph_b, heur_full=heur_full,
                   per_cand={})
        if verbose:
            print(f"  tie outcomes: calibration AUC (union, t) {cal.auc_union:.3f}; "
                  f"layers {spec.layers}")

    def _cand_baselines(edits, ex):
        """Mechanical and heuristic deltas for one candidate: {o: [nH, F]}."""
        T = tie
        b_ex = dict(T["base_full"]); b_ex.update(partner_outcomes(T["Pu_b"], T["Pl_b"], T["spec"], ex))
        Pm, Plm = mechanical_P(T["Pu_b"], T["Pl_b"], edits, T["spec"], T["adj_t"])
        mo = outcomes_from_P(Pm, Plm, T["spec"], exclude=ex)
        h_ex = dict(T["heur_full"]); h_ex.update(partner_outcomes(T["Ph_b"], {}, T["spec"], ex))
        Ph = predict_many(T["hm"], apply_edits_adj(T["adj_t"], edits), hz)
        ho = outcomes_from_P(Ph, {}, T["spec"], exclude=ex)
        return ({o: (mo[o] - b_ex[o]).numpy() for o in T["names"]},
                {o: (ho[o] - h_ex[o]).numpy() for o in T["names"]})

    # Per-year cached inputs
    ei_y = {y: {k: v.to(device) for k, v in dataset.snapshots[y].edge_indices.items()}
            for y in pert_years}
    ew_y = {y: {k: v.to(device) for k, v in dataset.snapshots[y].edge_weights.items()}
            for y in pert_years}
    nf_y = {y: features_by_year[y].to(device) for y in pert_years}
    mem_y = {y: set(member_indices(dataset, y)) for y in pert_years}
    add_w = {}
    for y in pert_years:
        for ln in dataset.layer_names:
            w = ew_y[y][ln]
            add_w[(y, ln)] = float(w.median().item()) if w.numel() > 0 else 1.0

    rows_long: List[pd.DataFrame] = []
    rows_audit: List[dict] = []
    cand = candidates.reset_index(drop=True)
    n = len(cand)
    pending: List[tuple] = []   # (cand row, i, window, n_changed, exclude [F,M] or None)

    def flush():
        if not pending:
            return
        W = torch.stack([p[2] for p in pending], dim=0).to(device)        # [B, K, N, D]
        roll = rollout_batched(gru, W, H).cpu()                             # [B, H, N, D]
        cd, sd, aff, cen, zf = _outcomes(roll, members_t, focal_idx)       # [B,H,F], [B,H], [B,H,F]
        B = len(pending); F = len(focal); nH = len(hz)
        d_cd = (cd[:, hk, :] - b_cd[hk].unsqueeze(0)).numpy()            # [B, nH, F]
        d_aff = (aff[:, hk, :] - b_aff[hk].unsqueeze(0)).numpy()
        # decomposition: focal movement vs centroid movement
        zf_h = zf[:, hk]; bzf_h = b_zf[hk].unsqueeze(0)                    # [B,nH,F,D]
        d_fixc = (torch.linalg.vector_norm(zf_h - b_cen[hk].unsqueeze(0), dim=-1)
                  - b_cd[hk].unsqueeze(0)).numpy()                         # focal moves, centroid fixed
        f_move = torch.linalg.vector_norm(zf_h - bzf_h, dim=-1).numpy()   # [B,nH,F]
        c_shift = torch.linalg.vector_norm(cen[:, hk, 0] - b_cen[hk, 0].unsqueeze(0), dim=-1).numpy()  # [B,nH]
        c_shift = np.repeat(c_shift[:, :, None], F, axis=2)
        sdv = b_sd[hk].numpy()                                             # [nH]
        with np.errstate(divide="ignore", invalid="ignore"):
            d_z = np.where(sdv[None, :, None] > 0, d_cd / sdv[None, :, None], np.nan)
        ci_arr = np.array([p[0] for p in pending]); i_arr = np.array([p[1] for p in pending])
        nch_arr = np.array([p[3] for p in pending])
        rep = nH * F
        sub = cand.iloc[np.repeat(ci_arr, rep)]
        df = pd.DataFrame({
            "cand_id": sub["cand_id"].values, "layer": sub["layer"].values,
            "op": sub["op"].values, "a_ccode": sub["a_ccode"].values,
            "b_ccode": sub["b_ccode"].values, "frame": sub["frame"].values,
            "i": np.repeat(i_arr, rep), "n_years_changed": np.repeat(nch_arr, rep),
            "focal_ccode": np.tile(np.array(focal), B * nH),
            "horizon": np.tile(np.repeat(np.array(hz), F), B),
            "forecast_year": t + np.tile(np.repeat(np.array(hz), F), B),
            "cd_base": np.tile(b_cd[hk].numpy().reshape(-1), B),
            "cd_sd_base": np.tile(np.repeat(sdv, F), B), "cd_sd_t": sd0,
            "delta_cd": d_cd.reshape(-1), "delta_cd_z": d_z.reshape(-1),
            "delta_cd_z0": d_cd.reshape(-1) / sd0 if sd0 > 0 else np.nan,
            "delta_cd_fixed_centroid": d_fixc.reshape(-1),
            "focal_move": f_move.reshape(-1), "centroid_shift": c_shift.reshape(-1),
            "delta_aff": d_aff.reshape(-1),
        })
        if tie is not None:
            T = tie
            EX = torch.stack([p[4] for p in pending], 0).unsqueeze(1)           # [B,1,F,M]
            Pu_c, Pl_c = prob_matrices(roll[:, hk], T["cal"], members_t, T["spec"].focal_pos)
            co = outcomes_from_P(Pu_c, Pl_c, T["spec"], exclude=EX)             # {o: [B,nH,F]}
            bp = partner_outcomes(T["Pu_b"].unsqueeze(0), {k: v.unsqueeze(0) for k, v in T["Pl_b"].items()},
                                  T["spec"], EX)
            for o in T["names"]:
                base_o = bp[o] if o in bp else T["base_full"][o].unsqueeze(0).expand(B, -1, -1)
                mech = np.stack([T["per_cand"][p[0]][0][o] for p in pending], 0)
                heur = np.stack([T["per_cand"][p[0]][1][o] for p in pending], 0)
                df[f"base_{o}"] = base_o.numpy().reshape(-1)
                df[f"d_{o}"] = (co[o] - base_o).numpy().reshape(-1)
                df[f"d_{o}_mech"] = mech.reshape(-1)
                df[f"d_{o}_heur"] = heur.reshape(-1)
        rows_long.append(df)
        pending.clear()

    for ci in range(n):
        r = cand.iloc[ci]
        a, b, ln, op = int(r.a_idx), int(r.b_idx), r.layer, r.op
        cf_year: Dict[int, torch.Tensor] = {}
        changed, skipped = [], []
        for y in pert_years:
            snap = dataset.snapshots[y]
            if not snap.layer_mask.get(ln, False):
                skipped.append((y, "no_layer_data")); continue
            if a not in mem_y[y] or b not in mem_y[y]:
                skipped.append((y, "not_member")); continue
            ei_l, ew_l = ei_y[y][ln], ew_y[y][ln]
            present = dyad_exists(ei_l, a, b)
            if (op == "remove" and not present) or (op == "add" and present):
                skipped.append((y, "noop")); continue
            if op == "remove":
                new_ei, new_ew = _drop_dyads(ei_l, ew_l, [(a, b)], device)
            else:
                new_ei, new_ew = _append_dyads(ei_l, ew_l, [(a, b)], device,
                                               weight=add_w[(y, ln)])
            mod_ei = dict(ei_y[y]); mod_ew = dict(ew_y[y])
            mod_ei[ln] = new_ei; mod_ew[ln] = new_ew
            with torch.no_grad():
                cf_year[y] = encoder(nf_y[y], mod_ei, mod_ew, dict(snap.layer_mask)).detach().cpu()
            changed.append(y)
        ex_c = None
        if tie is not None and changed:
            edits = [(ln, a, b, op)] if t in changed else []
            ex_c = toggled_partner_mask([(ln, a, b, op)], tie["spec"], focal_idx)
            tie["per_cand"][ci] = _cand_baselines(edits, ex_c)
        for i in config.windows:
            yrs = [y for y in changed if y >= t - i]
            rows_audit.append({
                "cand_id": r.cand_id, "i": i, "n_years_changed": len(yrs),
                "years_changed": " ".join(map(str, yrs)),
                "years_skipped": " ".join(f"{y}:{why}" for y, why in skipped if y >= t - i),
            })
            if not yrs:
                continue   # nothing changed in this window: no row (audited)
            win = base_win.clone()
            for k, y in enumerate(gru_years):
                if y in yrs:
                    win[k] = cf_year[y]
            pending.append((ci, i, win, len(yrs), ex_c))
        if len(pending) >= config.batch_size:
            flush()
            if tie is not None:
                keep = {p[0] for p in pending}
                tie["per_cand"] = {k: v for k, v in tie["per_cand"].items() if k in keep or k == ci}
        if verbose and (ci + 1) % 500 == 0:
            print(f"    {ci + 1}/{n} candidates")
    flush()
    long = pd.concat(rows_long, ignore_index=True) if rows_long else pd.DataFrame()
    if len(long):
        fc = long["focal_ccode"].astype(int)
        long["touches_focal"] = (long["a_ccode"] == fc) | (long["b_ccode"] == fc)
    return long, pd.DataFrame(rows_audit)
