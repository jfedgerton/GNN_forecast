"""Tests for set-level interventions (scripts 27-28)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from gnn_forecast.forecast_v3 import EmbeddingGRU
from gnn_forecast.heterogeneous_model import HeterogeneousEncoder, HeterogeneousEncoderConfig
from gnn_forecast.set_interventions import (Bloc, bloc_edits, evaluate_sets, greedy_select,
                                            matched_random_sets)
from gnn_forecast.simulation_isolation import A, CC0, generate_world
from gnn_forecast.tie_outcomes import layer_adjacency

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def world():
    torch.manual_seed(123)
    ds, feats = generate_world("planted", seed=999)
    cfg = HeterogeneousEncoderConfig(relation_names=list(ds.layer_names),
                                     raw_feat_dim=feats.num_features, identity_dim=4,
                                     hidden_dim=16, emb_dim=8, dropout=0.0)
    enc = HeterogeneousEncoder(ds.num_nodes, cfg).eval()
    gru = EmbeddingGRU(emb_dim=8, hidden_dim=8).eval()
    return ds, feats, enc, gru


def _partners(ds, f):
    t = ds.years[-1]
    adj = layer_adjacency(ds, t)
    return sorted({int(x) for A_ in adj.values() for x in np.flatnonzero(A_[ds.ccode_to_idx[f]])})


def test_bloc_edits_remove_existing_add_absent(world):
    ds = world[0]
    t = ds.years[-1]; adj = layer_adjacency(ds, t)
    fa = CC0 + A
    idx_cc = {v: k for k, v in ds.ccode_to_idx.items()}
    part = [idx_cc[i] for i in _partners(ds, fa)][:5]
    rm = bloc_edits(ds, Bloc("r", (fa,), tuple(part), "remove"), window_max=0)
    assert rm and all(adj[ln][a, b] == 1 for ln, a, b, op in rm) and {e[3] for e in rm} == {"remove"}
    others = [CC0 + j for j in range(40) if CC0 + j != fa][:10]
    ad = bloc_edits(ds, Bloc("a", (fa,), tuple(others), "add"), window_max=0)
    assert ad and all(adj[ln][a, b] == 0 for ln, a, b, op in ad)


def test_matched_random_sets_preserve_cells(world):
    ds = world[0]
    fa = CC0 + A; fidx = [ds.ccode_to_idx[fa]]
    idx_cc = {v: k for k, v in ds.ccode_to_idx.items()}
    part = [idx_cc[i] for i in _partners(ds, fa)][:1]
    ed = bloc_edits(ds, Bloc("r", (fa,), tuple(part), "remove"), window_max=0)
    rs, relaxed = matched_random_sets(ds, ed, fidx, n_draws=5, seed=123, window_max=0)

    def cells(e):
        return sorted((ln, op, bool({a, b} & set(fidx))) for ln, a, b, op in e)
    own = {(ln, a, b) for ln, a, b, _ in ed}
    for r in rs:
        if not relaxed:
            assert cells(r) == cells(ed)
        assert sorted((ln, op) for ln, _, _, op in r) == sorted((ln, op) for ln, _, _, op in ed)
        assert not ({(ln, a, b) for ln, a, b, _ in r} & own)
        assert len({(ln, a, b) for ln, a, b, _ in r}) == len(r)
    again, _ = matched_random_sets(ds, ed, fidx, n_draws=5, seed=123, window_max=0)
    assert rs == again                                     # seeded
    # removing ALL the focal's ties leaves no focal-touching pool: relaxed
    allp = [idx_cc[i] for i in _partners(ds, fa)]
    ed2 = bloc_edits(ds, Bloc("r2", (fa,), tuple(allp), "remove"), window_max=0)
    rs2, rel2 = matched_random_sets(ds, ed2, fidx, n_draws=2, seed=123, window_max=0)
    assert rel2 and all(len(r) == len(ed2) for r in rs2)


def test_one_tie_set_has_zero_interaction_and_sum_is_complete(world):
    """A one-edit set and its single are the same scenario with the same
    mask, so the interaction is exactly 0; multi-edit interactions are
    delta_set - sum_singles."""
    ds, feats, enc, gru = world
    fa = CC0 + A
    f = ds.ccode_to_idx[fa]
    t = ds.years[-1]; adj = layer_adjacency(ds, t)
    ln = max(adj, key=lambda l: adj[l].sum())
    bys = [(ln, min(a, b), max(a, b), "remove") for a, b in zip(*np.nonzero(np.triu(adj[ln], 1)))
           if f not in (a, b)][:3]
    sets = [{"set_id": "one", "kind": "bloc", "edits": [bys[0]]},
            {"set_id": "three", "kind": "bloc", "edits": bys}]
    r = evaluate_sets(enc, gru, ds, feats.by_year, sets, [fa], 5, horizons=(0, 1),
                      measures=["neg_p_partners", "neg_exp_degree"])
    one = r[r.set_id == "one"]
    np.testing.assert_allclose(one.interaction.dropna(), 0.0, atol=1e-10)
    three = r[r.set_id == "three"].dropna(subset=["interaction"])
    assert len(three) and (three.n_singles == 3).all()
    np.testing.assert_allclose(three.interaction, three.delta_set - three.sum_singles)


def test_greedy_path_monotone(world):
    ds, feats, enc, gru = world
    fa = CC0 + A
    f = ds.ccode_to_idx[fa]
    adj = layer_adjacency(ds, ds.years[-1])
    pool = [(ln, min(f, int(x)), max(f, int(x)), "remove") for ln, A_ in adj.items()
            for x in np.flatnonzero(A_[f])][:8]
    p = greedy_select(enc, gru, ds, feats.by_year, pool, fa, 5, k_max=3, horizon=1,
                      stat="neg_exp_degree")
    assert 1 <= len(p) <= 3
    assert (np.diff(p.objective.values) > 0).all()
    assert len(set(zip(p.layer, p.a_idx, p.b_idx))) == len(p)


def test_aggregate_flags_and_bloc_null(tmp_path):
    p = ROOT / "scripts/28_aggregate_set_interventions.py"
    spec = importlib.util.spec_from_file_location("a28", p)
    g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
    rng = np.random.default_rng(123)
    rows = []
    for m in range(6):
        base = dict(focal_ccode=2, horizon=5, measure="neg_p_partners", n_edits=4,
                    n_edits_applied_t=4, base=0.0, n_singles=4, n_singles_nan=0,
                    window_i=0, member=f"member{m}")
        rows.append({**base, "set_id": "blocA", "kind": "bloc", "delta_set": 0.05,
                     "sum_singles": 0.02, "interaction": 0.03 + rng.normal(0, .002)})
        for d in range(20):
            v = rng.normal(0, 0.01)
            rows.append({**base, "set_id": f"blocA__rand{d:03d}", "kind": "random",
                         "delta_set": v, "sum_singles": v, "interaction": rng.normal(0, .002)})
    d = pd.DataFrame(rows)
    s = g.summarise(d, min_members=5)
    assert s.set_index("set_id").loc["blocA", "not_additive"]
    bn = g.bloc_null(d)
    r = bn.iloc[0]
    assert r.bloc == "blocA" and r.null_pctile_median == 100 and r.null_p_upper < 0.01
