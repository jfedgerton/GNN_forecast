"""Set-level interventions (Jared, 2026-11-28): remove or add GROUPS of ties
and ask whether the group isolates the focal states more than its parts.

This is a thin layer on gnn_forecast.isolation_pilot.run_pilot_scenarios, so it
uses the same tie outcomes, calibration and spillover rule as the pilot and
the ranking (toggled dyads dropped from both arms). Three kinds of set:

  bloc     theory-driven groups (BLOCS below; editable defaults until Jared
           names his own): existing ties removed, or absent ties added,
           between an anchor group and a partner group in chosen layers
  random   matched null sets: same size, same (layer, op, touches-a-focal)
           mix, drawn from the same pools
  greedy   forward selection from the top single ties of the ranking: at
           each step add the tie that most increases the focal state's
           isolation at one horizon; selected on ONE member (selection) and
           evaluated on all members (evaluation), so the reported effect is
           not the selection-optimised one

Interaction: set delta minus the sum of the single-tie deltas, where every
single is scored with the SET's toggled dyads masked (mask_edits), so the
set and its singles are measured on the same untouched partners. Positive
interaction on a neg_* measure = the set isolates more than its parts.
Node ids in edits are dataset indices; blocs are written in COW ccodes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from gnn_forecast.diagnostic_v3 import MultiplexTemporalDataset, member_indices
from gnn_forecast.isolation_pilot import run_pilot_scenarios
from gnn_forecast.tie_outcomes import layer_adjacency

SEED = 123
ALLIANCE_LAYERS = ("defensive_alliances", "offensive_alliances", "dca")
ALL_LAYERS = None   # every layer observed at t


@dataclass(frozen=True)
class Bloc:
    name: str
    anchors: Tuple[int, ...]      # ccodes on one side
    partners: Tuple[int, ...]     # ccodes on the other side
    op: str                       # "remove" (existing ties) or "add" (absent ties)
    layers: Optional[Tuple[str, ...]] = ALL_LAYERS
    note: str = ""


# Editable defaults (proposed to Jared 2026-11-28; membership lists are
# approximate and should be checked before the run).
BLOCS: List[Bloc] = [
    Bloc("us_asia_alliances_remove", (2,), (740, 732, 840, 800, 900, 920, 713), "remove",
         ALLIANCE_LAYERS, "US hub-and-spoke alliances in Asia-Pacific (JPN, ROK, PHI, THI, AUL, NEW, TAW)"),
    Bloc("nato_east_remove", (290, 366, 367, 368, 360, 355, 317, 310, 316, 349),
         (2, 200, 220, 255), "remove", ALLIANCE_LAYERS,
         "Eastern-flank NATO members' ties to USA, UK, France, Germany"),
    Bloc("china_bri_remove", (710,), (770, 705, 780, 771, 775, 811, 812, 820, 850, 501, 530,
                                      651, 630, 640, 350, 310, 345, 370, 365, 712), "remove",
         ALL_LAYERS, "China's ties with prominent BRI partners (approximate list; BRI starts 2013)"),
    Bloc("russia_csto_remove", (365,), (370, 371, 702, 703, 705), "remove", ALL_LAYERS,
         "Russia's ties with CSTO members (BLR, ARM, TAJ, KYR, KZK)"),
    Bloc("us_asia_alliances_add", (2,), (750, 816, 850, 820, 830), "add",
         ("defensive_alliances", "dca"), "New US alliance/DCA ties with IND, DRV, INS, MAL, SIN"),
    Bloc("china_partners_add", (710,), (770, 775, 811, 812), "add",
         ("defensive_alliances", "dca"), "New China alliance/DCA ties with PAK, MYA, CAM, LAO"),
]


def _layers_at_t(dataset: MultiplexTemporalDataset, wanted) -> List[str]:
    t = dataset.years[-1]
    obs = [ln for ln in dataset.layer_names if dataset.snapshots[t].layer_mask.get(ln, False)]
    return obs if wanted is None else [ln for ln in obs if ln in wanted]


def _window_ties(dataset, layers, window_max: int) -> Dict[str, set]:
    """{layer: {(a, b)}} dataset-index dyads (a < b) tied in any year of
    [t - window_max, t], members at t only."""
    t = dataset.years[-1]
    mem = set(member_indices(dataset, t))
    out = {}
    for ln in layers:
        s = set()
        for y in [y for y in dataset.years if y >= t - window_max]:
            A = layer_adjacency(dataset, y).get(ln)
            if A is None:
                continue
            a, b = np.nonzero(np.triu(A, 1))
            s |= {(int(i), int(j)) for i, j in zip(a, b) if i in mem and j in mem}
        out[ln] = s
    return out


def bloc_edits(dataset: MultiplexTemporalDataset, bloc: Bloc, window_max: int = 4) -> List[tuple]:
    """Edits (layer, a_idx, b_idx, op) for a bloc. remove: dyads tied in any
    year of the window (the runner removes them wherever present); add:
    dyads absent at t."""
    idx = dataset.ccode_to_idx
    t = dataset.years[-1]
    mem = set(member_indices(dataset, t))
    A_ = [idx[c] for c in bloc.anchors if c in idx and idx[c] in mem]
    B_ = [idx[c] for c in bloc.partners if c in idx and idx[c] in mem]
    layers = _layers_at_t(dataset, bloc.layers)
    pairs = sorted({(min(a, b), max(a, b)) for a in A_ for b in B_ if a != b})
    if bloc.op == "remove":
        tied = _window_ties(dataset, layers, window_max)
        return [(ln, a, b, "remove") for ln in layers for a, b in pairs if (a, b) in tied[ln]]
    adj = layer_adjacency(dataset, t)
    return [(ln, a, b, "add") for ln in layers for a, b in pairs if adj[ln][a, b] == 0]


def matched_random_sets(dataset: MultiplexTemporalDataset, edits: List[tuple],
                        focal_idx: Sequence[int], n_draws: int, seed: int = SEED,
                        window_max: int = 4) -> Tuple[List[List[tuple]], List[tuple]]:
    """Null sets with the same count per (layer, op, touches-a-focal) cell
    as `edits`, drawn without replacement from ties (remove) or non-ties at
    t (add) in that cell, excluding the bloc's own dyads. When a cell's pool
    is too small (e.g. the bloc removes most of a focal state's ties), that
    cell is matched on (layer, op) only; such cells are returned as
    `relaxed` so the output can say so. Returns (sets, relaxed)."""
    rng = np.random.default_rng(seed)
    t = dataset.years[-1]
    mem = sorted(member_indices(dataset, t))
    fset = set(focal_idx)
    own = {(ln, a, b) for ln, a, b, _ in edits}
    cells: Dict[tuple, int] = {}
    for ln, a, b, op in edits:
        k = (ln, op, bool({a, b} & fset)); cells[k] = cells.get(k, 0) + 1
    layers = sorted({ln for ln, _, _ in cells})
    tied = _window_ties(dataset, layers, window_max)
    adj = layer_adjacency(dataset, t)
    pools, relaxed = {}, []
    for (ln, op, tf) in cells:
        if op == "remove":
            cand = [(a, b) for a, b in tied[ln]]
        else:
            iu = np.triu_indices(len(mem), 1)
            cand = [(mem[i], mem[j]) for i, j in zip(*iu) if adj[ln][mem[i], mem[j]] == 0]
        pools[(ln, op, tf)] = [(a, b) for a, b in cand
                               if bool({a, b} & fset) == tf and (ln, a, b) not in own]
        if len(pools[(ln, op, tf)]) < cells[(ln, op, tf)]:
            pools[(ln, op, tf)] = [(a, b) for a, b in cand if (ln, a, b) not in own]
            relaxed.append((ln, op, tf))
    out = []
    for _ in range(n_draws):
        s = []
        for (ln, op, tf), k in sorted(cells.items()):
            pool = pools[(ln, op, tf)]
            if len(pool) < k:
                raise ValueError(f"pool for {(ln, op, tf)} has {len(pool)} < {k} dyads")
            for j in rng.choice(len(pool), size=k, replace=False):
                s.append((ln, pool[j][0], pool[j][1], op))
        out.append(s)
    return out, relaxed


def _scenario(label, kind, edits, set_id, draw=0, mask=None, member_of=None):
    d = {"label": label, "focal_ccode": -1, "kind": kind, "layer": "set", "q": len(edits),
         "draw": draw, "edits": list(edits), "set_id": set_id}
    if mask is not None:
        d["mask_edits"] = list(mask)
    if member_of is not None:
        d["member_of"] = member_of
    return d


def evaluate_sets(encoder, gru, dataset, features_by_year, sets: List[dict], focal_ccodes,
                  seq_len: int, horizons=(0, 1, 5, 10), window_i: int = 0,
                  interaction: bool = True, tie_cache: Optional[dict] = None,
                  measures: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """sets: dicts with set_id, kind (bloc/random/greedy), edits, and
    optional interaction flag. Returns one row per set x focal x horizon x
    measure: delta_set, sum_singles, interaction, n_singles."""
    cache = tie_cache if tie_cache is not None else {}
    scen = []
    for s in sets:
        scen.append(_scenario(f"{s['set_id']}|set", s["kind"], s["edits"], s["set_id"],
                              draw=s.get("draw", 0)))
        if interaction and s.get("interaction", True):
            for j, e in enumerate(s["edits"]):
                scen.append(_scenario(f"{s['set_id']}|single{j}", "single", [e], s["set_id"],
                                      mask=s["edits"], member_of=s["set_id"]))
    d, _ = run_pilot_scenarios(encoder, gru, dataset, features_by_year, scen, focal_ccodes,
                               seq_len, window_i=window_i, horizons=horizons, tie_cache=cache)
    lab = d["label"].str.split("|", n=1, expand=True)
    d["set_id"] = lab[0]; d["part"] = lab[1]
    if measures is not None:
        d = d[d.measure.isin(measures)]
    keys = ["set_id", "focal_ccode", "horizon", "measure"]
    st = d[d.part == "set"][keys + ["kind", "n_edits", "n_edits_applied_t", "base", "delta"]] \
        .rename(columns={"delta": "delta_set"})
    sg = d[d.part.str.startswith("single")]
    if len(sg):
        agg = sg.groupby(keys).agg(sum_singles=("delta", lambda v: v.sum(min_count=1)),
                                   n_singles=("delta", "size"),
                                   n_singles_nan=("delta", lambda v: int(v.isna().sum())))
        st = st.merge(agg.reset_index(), on=keys, how="left")
        st["interaction"] = st["delta_set"] - st["sum_singles"]
        # an incomplete sum is not a sum: NaN when any single is NaN
        st.loc[st["n_singles_nan"] > 0, "interaction"] = np.nan
    else:
        st["sum_singles"] = np.nan; st["n_singles"] = 0; st["n_singles_nan"] = 0
        st["interaction"] = np.nan
    st["window_i"] = window_i
    return st.reset_index(drop=True)


def greedy_select(encoder, gru, dataset, features_by_year, pool: List[tuple], focal_ccode: int,
                  seq_len: int, k_max: int = 10, horizon: int = 5, stat: str = "neg_p_partners",
                  window_i: int = 0, tie_cache: Optional[dict] = None) -> pd.DataFrame:
    """Forward selection: at step s, evaluate current set + each remaining
    pool tie on the focal state's `stat` (neg_*; larger = more isolated) at
    `horizon`, keep the best; stop at k_max or when no tie raises the
    objective. Returns the path (step, edit, objective, gain)."""
    cache = tie_cache if tie_cache is not None else {}
    cur: List[tuple] = []
    best_val = 0.0
    path = []
    remaining = list(pool)
    for step in range(1, k_max + 1):
        scen = [_scenario(f"g{step}|{j}", "greedy_try", cur + [e], f"g{step}")
                for j, e in enumerate(remaining)]
        d, _ = run_pilot_scenarios(encoder, gru, dataset, features_by_year, scen, [focal_ccode],
                                   seq_len, window_i=window_i, horizons=(horizon,), tie_cache=cache)
        d = d[(d.measure == stat) & (d.horizon == horizon) & (d.focal_ccode == focal_ccode)]
        if d["delta"].notna().sum() == 0:
            break
        j = int(d["delta"].fillna(-np.inf).values.argmax())
        val = float(d["delta"].values[j])
        if step > 1 and val <= best_val:
            break
        e = remaining.pop(j)
        path.append({"focal_ccode": focal_ccode, "step": step, "layer": e[0], "a_idx": e[1],
                     "b_idx": e[2], "op": e[3], "objective": val, "gain": val - best_val,
                     "horizon": horizon, "stat": stat})
        cur.append(e); best_val = val
    return pd.DataFrame(path)


def pool_from_ranking(summary: pd.DataFrame, dataset, focal_ccode: int, top: int = 200,
                      stat: str = "iso_p_partners_mean", horizon: int = 5, window_i: int = 0
                      ) -> List[tuple]:
    """Top single ties for a focal state from script 19's
    isolation_ranking_summary (most isolating first), as dataset-index edits."""
    s = summary[(summary.focal_ccode == focal_ccode) & (summary.horizon == horizon)
                & (summary.i == window_i)].dropna(subset=[stat])
    s = s.sort_values(stat, ascending=False).head(top)
    idx = dataset.ccode_to_idx
    out = []
    for cid in s.cand_id:
        op, ln, a, b = cid.split("|")
        a, b = int(a), int(b)
        if a in idx and b in idx:
            ia, ib = idx[a], idx[b]
            out.append((ln, min(ia, ib), max(ia, ib), op))
    return out
