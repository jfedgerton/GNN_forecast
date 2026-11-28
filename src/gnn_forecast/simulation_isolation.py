"""Simulation gate for the isolation ranking (specified in
docs/ISOLATION_GATE_SPEC.md; do not change the world or the gate rules
here without recording a new specification).

Planted world: core C (0-29), periphery P (30-39), focal A = 30, H = 0.
The only cross-block tie in any layer/year is A-H in L0, so deleting it
cuts P off from C. Null world: every periphery node also has 3 ties to
random core nodes in every layer, so A-H is redundant.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from gnn_forecast.diagnostic_v3 import build_sparse_dataset, MultiplexTemporalDataset
from gnn_forecast.feature_intervention import encode_history
from gnn_forecast.forecast_v3 import train_gru
from gnn_forecast.isolation_ranking import SweepConfig, build_candidates, run_isolation_sweep
from gnn_forecast.node_features import NodeFeatureSet
from gnn_forecast.simulation_v3 import train_sbm_encoder

N_CORE, N_PERI = 30, 10
A, H = 30, 0
LAYERS = ["L0", "L1", "L2"]
YEARS = list(range(1997, 2017))
P_CORE, P_PERI, P_REDRAW = 0.25, 0.35, 0.05
CC0 = 1000          # ccode = CC0 + node index (keeps index order)


def _er_block(rng, nodes: List[int], p: float) -> Dict[Tuple[int, int], bool]:
    return {(a, b): bool(rng.random() < p)
            for k, a in enumerate(nodes) for b in nodes[k + 1:]}


def generate_world(world: str, seed: int):
    """Returns (dataset, feat_set). world in {"planted", "null"}."""
    if world not in ("planted", "null"):
        raise ValueError(world)
    rng = np.random.default_rng(seed)
    core = list(range(N_CORE)); peri = list(range(N_CORE, N_CORE + N_PERI))
    n = N_CORE + N_PERI
    cross: Dict[str, set] = {ln: set() for ln in LAYERS}
    cross["L0"].add((H, A))
    if world == "null":
        for ln in LAYERS:
            for p_ in peri:
                for c in rng.choice(core, size=3, replace=False).tolist():
                    cross[ln].add((min(c, p_), max(c, p_)))
    rows = []
    for ln in LAYERS:
        state_c = _er_block(rng, core, P_CORE)
        state_p = _er_block(rng, peri, P_PERI)
        for yi, y in enumerate(YEARS):
            if yi > 0:
                for st, p in ((state_c, P_CORE), (state_p, P_PERI)):
                    for k in st:
                        if rng.random() < P_REDRAW:
                            st[k] = bool(rng.random() < p)
            edges = [k for st in (state_c, state_p) for k, v in st.items() if v]
            edges += sorted(cross[ln])
            for a, b in edges:
                rows.append((ln, CC0 + a, CC0 + b, y))
    df = pd.DataFrame(rows, columns=["layer", "source_ccode", "target_ccode", "year"])
    df["tie"] = 1.0
    layer_dfs = {}
    for ln in LAYERS:
        d = df[df["layer"] == ln].drop(columns="layer").reset_index(drop=True)
        d.attrs["observed_years"] = list(YEARS)
        layer_dfs[ln] = d
    cow_set = {(CC0 + i, y) for i in range(n) for y in YEARS}
    ds = build_sparse_dataset(layer_dfs, year_range=(YEARS[0], YEARS[-1]), cow_set=cow_set)
    if ds.num_nodes != n:
        raise RuntimeError(f"expected {n} nodes, got {ds.num_nodes} (an isolated node?)")
    x = torch.tensor(rng.standard_normal((n, 4)), dtype=torch.float32)
    feats = NodeFeatureSet(feature_names=[f"f{k}" for k in range(4)], num_features=4,
                           by_year={y: x.clone() for y in YEARS},
                           feature_means=np.zeros(4), feature_stds=np.ones(4))
    return ds, feats


def design_check(ds: MultiplexTemporalDataset, world: str) -> bool:
    """D0. Planted: A-H only in L0 and its removal disconnects P from C in
    the union graph at t. Null: A still reaches C without A-H."""
    import networkx as nx
    t = ds.years[-1]; snap = ds.snapshots[t]
    a, h = ds.ccode_to_idx[CC0 + A], ds.ccode_to_idx[CC0 + H]
    g = nx.Graph(); g.add_nodes_from(range(ds.num_nodes))
    in_layer = {}
    for ln in ds.layer_names:
        ei = snap.edge_indices[ln]
        pairs = set(map(tuple, ei.t().tolist()))
        in_layer[ln] = (a, h) in pairs or (h, a) in pairs
        g.add_edges_from(pairs)
    g.remove_edge(a, h)
    reach = nx.node_connected_component(g, a)
    core = {ds.ccode_to_idx[CC0 + c] for c in range(N_CORE)}
    if world == "planted":
        return in_layer["L0"] and not in_layer["L1"] and not in_layer["L2"] \
            and not (reach & core)
    return in_layer["L0"] and bool(reach & core)


@dataclass
class GateRow:
    world: str
    rep: int
    seed: int
    design_ok: bool
    i: int
    horizon: int
    del_ah_z: float          # delta_cd_z of deleting A-H (L0)
    del_ah_rank: int         # rank among all deletions (1 = most isolating)
    n_deletions: int
    best_add_z: float        # min delta_cd_z over all additions
    best_add_is_a_core: bool
    min_a_core_add_z: float  # min delta_cd_z over A-core additions
    # Diagnostics added after the specification (reported, never gated):
    median_a_core_add_z: float = float("nan")
    median_a_peri_add_z: float = float("nan")
    n_a_core_adds: int = 0
    n_a_peri_adds: int = 0


def run_replicate(world: str, rep: int, encoder_epochs: int = 60,
                  gru_epochs: int = 100) -> Tuple[List[GateRow], pd.DataFrame]:
    seed = 123 + rep
    torch.manual_seed(seed); np.random.seed(seed)
    ds, feats = generate_world(world, seed)
    ok = design_check(ds, world)
    torch.manual_seed(seed)
    enc = train_sbm_encoder(SimpleNamespace(dataset=ds, feat_set=feats),
                            num_epochs=encoder_epochs)
    emb = encode_history(enc, ds, feats.by_year)
    gru, _ = train_gru(emb, seq_len=5, num_epochs=gru_epochs, seed=seed, verbose=False)
    fa = CC0 + A
    cand = build_candidates(ds, [fa], n_shared_per_layer=100, n_random_per_layer=100,
                            seed=seed)
    # this check uses delta_cd_z only; tie outcomes (and their calibration)
    # are not needed here
    cfg = SweepConfig(focal_ccodes=(fa,), windows=(0, 2, 4), horizons=(5, 10), tie_outcomes=False)
    long, _ = run_isolation_sweep(enc, gru, ds, feats.by_year, cand, seq_len=5,
                                  config=cfg, verbose=False)
    long["world"] = world; long["rep"] = rep
    ah_id = f"remove|L0|{CC0 + H}|{CC0 + A}"
    core_cc = set(range(CC0, CC0 + N_CORE))
    out = []
    for (i, h), d in long.groupby(["i", "horizon"]):
        dels = d[d["op"] == "remove"].copy()
        dels["rk"] = dels["delta_cd_z"].rank(ascending=False, method="min")
        ah = dels[dels["cand_id"] == ah_id]
        adds = d[d["op"] == "add"]
        a_core = adds[((adds["a_ccode"] == fa) & adds["b_ccode"].isin(core_cc))
                      | ((adds["b_ccode"] == fa) & adds["a_ccode"].isin(core_cc))]
        peri_cc = set(range(CC0 + N_CORE, CC0 + N_CORE + N_PERI)) - {fa}
        a_peri = adds[((adds["a_ccode"] == fa) & adds["b_ccode"].isin(peri_cc))
                      | ((adds["b_ccode"] == fa) & adds["a_ccode"].isin(peri_cc))]
        best = adds.loc[adds["delta_cd_z"].idxmin()]
        best_is = (((best["a_ccode"] == fa) and (best["b_ccode"] in core_cc))
                   or ((best["b_ccode"] == fa) and (best["a_ccode"] in core_cc)))
        out.append(GateRow(
            world=world, rep=rep, seed=seed, design_ok=ok, i=int(i), horizon=int(h),
            del_ah_z=float(ah["delta_cd_z"].iloc[0]) if len(ah) else np.nan,
            del_ah_rank=int(ah["rk"].iloc[0]) if len(ah) else -1,
            n_deletions=int(len(dels)),
            best_add_z=float(best["delta_cd_z"]), best_add_is_a_core=bool(best_is),
            min_a_core_add_z=float(a_core["delta_cd_z"].min()) if len(a_core) else np.nan,
            median_a_core_add_z=float(a_core["delta_cd_z"].median()) if len(a_core) else np.nan,
            median_a_peri_add_z=float(a_peri["delta_cd_z"].median()) if len(a_peri) else np.nan,
            n_a_core_adds=int(len(a_core)), n_a_peri_adds=int(len(a_peri)),
        ))
    return out, long
