"""Regression tests for the 2026-11-27 fixes (edge direction, layer
matching, dyad toggle, planted-edge test, AUC ties, baselines)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from gnn_forecast.diagnostic_v3 import (
    build_sparse_dataset, discover_sparse_layers, symmetrize_edge_index,
    stratified_link_auc, stratified_link_auc_from_scores,
)
from gnn_forecast.edge_intervention import (
    toggle_dyad, dyad_exists, neighbours, unique_dyad_degree,
    _modify_edges_symmetric, pairwise_wedges,
)

SEED = 123


def _layer(rows):
    return pd.DataFrame(rows, columns=["year", "source_ccode", "target_ccode", "tie"])


def _write(tmp: Path, name: str, rows):
    _layer(rows).to_csv(tmp / name, index=False)


# ---------- symmetry ----------

def test_symmetrize_mirrors_dedupes_and_drops_self_loops():
    s, t, w = symmetrize_edge_index(np.array([0, 1, 2, 3]), np.array([1, 0, 3, 3]),
                                    np.array([1.0, 2.0, 1.0, 1.0]))
    pairs = set(zip(s.tolist(), t.tolist()))
    assert pairs == {(0, 1), (1, 0), (2, 3), (3, 2)}
    # duplicate dyad keeps max weight in both directions
    wmap = dict(zip(zip(s.tolist(), t.tolist()), w.tolist()))
    assert wmap[(0, 1)] == 2.0 and wmap[(1, 0)] == 2.0


def test_build_sparse_dataset_edges_are_symmetric_and_degrees_not_doubled():
    df = _layer([(2000, 2, 20, 1), (2000, 2, 200, 1), (2000, 20, 200, 1)])
    ds = build_sparse_dataset({"fta": df})
    snap = ds.snapshots[2000]
    ei = snap.edge_indices["fta"]
    pairs = set(zip(ei[0].tolist(), ei[1].tolist()))
    assert all((j, i) in pairs for (i, j) in pairs)
    assert ei.size(1) == 6
    # triangle: every node has unique-dyad degree 2
    assert unique_dyad_degree(ei, ds.num_nodes).tolist() == [2, 2, 2]


def test_symmetrize_false_reproduces_legacy_one_way():
    df = _layer([(2000, 2, 20, 1)])
    ds = build_sparse_dataset({"fta": df}, symmetrize=False)
    assert ds.snapshots[2000].edge_indices["fta"].size(1) == 1


def test_messages_flow_both_ways_after_fix():
    """Node 0 (lowest ccode) must receive a message from node 1."""
    from gnn_forecast.heterogeneous_model import _symmetric_normalized_aggregate
    df = _layer([(2000, 2, 20, 1)])
    ds = build_sparse_dataset({"fta": df})
    ei = ds.snapshots[2000].edge_indices["fta"]
    ew = ds.snapshots[2000].edge_weights["fta"]
    x = torch.tensor([[1.0], [2.0]])
    out = _symmetric_normalized_aggregate(x, ei, ew)
    # each node has degree 1, so each receives exactly its neighbour's value
    assert out[0, 0].item() == pytest.approx(2.0)
    assert out[1, 0].item() == pytest.approx(1.0)
    # legacy one-way list: one endpoint hears nothing
    ds_old = build_sparse_dataset({"fta": df}, symmetrize=False)
    old = _symmetric_normalized_aggregate(
        x, ds_old.snapshots[2000].edge_indices["fta"],
        ds_old.snapshots[2000].edge_weights["fta"])
    assert (old == 0).any()


# ---------- exact layer matching ----------

def test_alliance_layers_load_distinct_files(tmp_path):
    _write(tmp_path, "layer_defensive_alliances.csv", [(2000, 2, 20, 1)])
    _write(tmp_path, "layer_offensive_alliances.csv", [(2000, 2, 200, 1)])
    _write(tmp_path, "layer_alliances_defensive_offensive_undirected.csv",
           [(2000, 2, 20, 1), (2000, 2, 200, 1)])
    layers = discover_sparse_layers(tmp_path, requested=["defensive_alliances",
                                                         "offensive_alliances"])
    assert layers["defensive_alliances"]["target_ccode"].tolist() == [20]
    assert layers["offensive_alliances"]["target_ccode"].tolist() == [200]


def test_combined_alliance_file_is_not_a_fallback(tmp_path):
    _write(tmp_path, "layer_alliances_defensive_offensive_undirected.csv", [(2000, 2, 20, 1)])
    with pytest.raises(FileNotFoundError):
        discover_sparse_layers(tmp_path, requested=["defensive_alliances"])


def test_weighted_and_similar_names_not_matched(tmp_path):
    _write(tmp_path, "layer_dca_weighted.csv", [(2000, 2, 20, 1)])
    _write(tmp_path, "layer_dca.csv", [(2000, 2, 20, 1)])
    with pytest.raises(FileNotFoundError):
        discover_sparse_layers(tmp_path, requested=["dca"])


def test_legacy_mode_reproduces_duplicate(tmp_path):
    _write(tmp_path, "layer_alliances_defensive_offensive_undirected.csv", [(2000, 2, 20, 1)])
    layers = discover_sparse_layers(tmp_path, requested=["defensive_alliances",
                                                         "offensive_alliances"],
                                    legacy_alliance_file=True)
    assert layers["defensive_alliances"].equals(layers["offensive_alliances"])


# ---------- dyad toggle ----------

def _toy_graph():
    # nodes 0..4; layer "a": dyads {0,1}, {0,2}, {3,4}; mirrored
    s, t, w = symmetrize_edge_index(np.array([0, 0, 3]), np.array([1, 2, 4]), np.ones(3))
    ei = {"a": torch.tensor(np.stack([s, t])), "b": torch.zeros(2, 0, dtype=torch.long)}
    ew = {"a": torch.tensor(w), "b": torch.zeros(0)}
    return ei, ew


def test_toggle_removes_named_dyad_both_directions_only():
    ei, ew = _toy_graph()
    mod_ei, _, changed = toggle_dyad(ei, ew, "a", 2, 0, "remove", torch.device("cpu"))
    assert changed
    assert not dyad_exists(mod_ei["a"], 0, 2)
    assert dyad_exists(mod_ei["a"], 0, 1) and dyad_exists(mod_ei["a"], 3, 4)
    assert mod_ei["a"].size(1) == ei["a"].size(1) - 2
    assert torch.equal(ei["a"], _toy_graph()[0]["a"])  # input not mutated


def test_toggle_add_and_noops():
    ei, ew = _toy_graph()
    cpu = torch.device("cpu")
    mod_ei, mod_ew, changed = toggle_dyad(ei, ew, "a", 1, 4, "add", cpu)
    assert changed and dyad_exists(mod_ei["a"], 4, 1)
    assert mod_ei["a"].size(1) == ei["a"].size(1) + 2
    assert mod_ew["a"].size(0) == mod_ei["a"].size(1)
    assert toggle_dyad(ei, ew, "a", 0, 1, "add", cpu)[2] is False      # exists
    assert toggle_dyad(ei, ew, "a", 1, 4, "remove", cpu)[2] is False   # absent
    assert toggle_dyad(ei, ew, "a", 2, 2, "add", cpu)[2] is False      # self
    assert toggle_dyad(ei, ew, "b", 0, 1, "add", cpu)[2] is True       # empty layer


def test_toggle_mode_picks_operation():
    ei, ew = _toy_graph()
    cpu = torch.device("cpu")
    m1, _, _ = toggle_dyad(ei, ew, "a", 0, 1, "toggle", cpu)
    assert not dyad_exists(m1["a"], 0, 1)
    m2, _, _ = toggle_dyad(ei, ew, "a", 1, 2, "toggle", cpu)
    assert dyad_exists(m2["a"], 1, 2)


def test_neighbours_operator_precedence():
    ei, _ = _toy_graph()
    assert neighbours(ei["a"], 0) == [1, 2]
    assert neighbours(ei["a"], 4) == [3]


def test_partner_k_random_targets_are_seeded_and_not_lowest_index():
    n = 30
    s, t, w = symmetrize_edge_index(np.zeros(10, int), np.arange(1, 11), np.ones(10))
    ei = {"a": torch.tensor(np.stack([s, t]))}
    ew = {"a": torch.tensor(w)}
    cpu = torch.device("cpu")
    r1, _ = _modify_edges_symmetric(ei, ew, "a", 0, "add", 5, n, cpu,
                                    rng=np.random.default_rng(SEED))
    r2, _ = _modify_edges_symmetric(ei, ew, "a", 0, "add", 5, n, cpu,
                                    rng=np.random.default_rng(SEED))
    assert torch.equal(r1["a"], r2["a"])
    new = set(neighbours(r1["a"], 0)) - set(range(1, 11))
    assert len(new) == 5 and new != set(range(11, 16))
    pairs = set(zip(r1["a"][0].tolist(), r1["a"][1].tolist()))
    assert all((j, i) in pairs for (i, j) in pairs)
    rr, _ = _modify_edges_symmetric(ei, ew, "a", 0, "remove", 3, n, cpu,
                                    rng=np.random.default_rng(SEED))
    assert unique_dyad_degree(rr["a"], n)[0] == 7


def test_pairwise_wedges_keeps_toggle_focal_separate():
    df = pd.DataFrame({
        "toggle_focal_ccode": [2, 2, 710, 710],
        "partner_ccode": [20, 20, 20, 20],
        "layer_name": ["a"] * 4, "operation": ["add"] * 4,
        "focal_ccode": [2, 710, 2, 710],
        "delta_centroid": [1.0, 0.0, 0.0, 3.0],
    })
    w = pairwise_wedges(df)
    usa = w[(w.toggle_focal_ccode == 2) & (w.focal_a_ccode == 2)]["wedge"].item()
    chn = w[(w.toggle_focal_ccode == 710) & (w.focal_a_ccode == 2)]["wedge"].item()
    assert usa == 1.0 and chn == -3.0


# ---------- AUC ----------

def test_auc_wrapper_matches_from_scores_and_handles_ties():
    torch.manual_seed(SEED)
    n = 40
    s, t, _ = symmetrize_edge_index(np.arange(0, 20), np.arange(20, 40), np.ones(20))
    ei = torch.tensor(np.stack([s, t]))
    emb = torch.randn(n, 4)
    a1 = stratified_link_auc(emb, ei, n)
    a2 = stratified_link_auc_from_scores(emb @ emb.T, ei, n)
    assert a1 == pytest.approx(a2)
    # constant scores -> exactly 0.5 with tie-aware ranks
    assert stratified_link_auc_from_scores(torch.ones(n, n), ei, n) == pytest.approx(0.5)
    # perfect persistence scores -> 1.0
    adj = torch.zeros(n, n); adj[ei[0], ei[1]] = 1.0
    assert stratified_link_auc_from_scores(adj, ei, n) == pytest.approx(1.0)


# ---------- planted edge ----------

def test_planted_sbm_has_exactly_one_planted_dyad_with_weight():
    from gnn_forecast.simulation_v3 import generate_sbm_with_planted_edge
    rep = generate_sbm_with_planted_edge(num_nodes=24, num_years=3, seed=SEED)
    null = generate_sbm_with_planted_edge(num_nodes=24, num_years=3, seed=SEED,
                                          null_scenario=True)
    for r, w in ((rep, 12.0), (null, 1.0)):
        y = r.dataset.years[-1]
        ei = r.dataset.snapshots[y].edge_indices[r.planted_layer]
        ew = r.dataset.snapshots[y].edge_weights[r.planted_layer]
        hit = (((ei[0] == r.focal_a_idx) & (ei[1] == r.partner_idx))
               | ((ei[0] == r.partner_idx) & (ei[1] == r.focal_a_idx)))
        assert int(hit.sum()) == 2
        assert torch.allclose(ew[hit], torch.full((2,), w))
