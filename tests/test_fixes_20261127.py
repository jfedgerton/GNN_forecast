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

def test_planted_bridge_design_and_reach_ground_truth():
    from gnn_forecast.simulation_v3 import (generate_sbm_with_planted_edge,
                                            reach_ground_truth)
    pl = generate_sbm_with_planted_edge(num_years=3, seed=SEED)
    nu = generate_sbm_with_planted_edge(num_years=3, seed=SEED, null_scenario=True)
    block2 = set(np.flatnonzero(pl.dataset.nodes_df["block"].to_numpy() == 2).tolist())
    for r in (pl, nu):
        snap = r.dataset.snapshots[r.dataset.years[-1]]
        for ln, ew in snap.edge_weights.items():
            assert torch.all(ew == 1.0), "plant must be binary like the empirical layers"
        ei = snap.edge_indices[r.planted_layer]
        hit = (((ei[0] == r.focal_a_idx) & (ei[1] == r.partner_idx))
               | ((ei[0] == r.partner_idx) & (ei[1] == r.focal_a_idx)))
        assert int(hit.sum()) == 2
    # planted: every layer-0 tie between C and blocks 0/1 is A-P or B-Q
    snap = pl.dataset.snapshots[pl.dataset.years[-1]]
    ei = snap.edge_indices[pl.planted_layer]
    cross = {(min(a, b), max(a, b)) for a, b in zip(ei[0].tolist(), ei[1].tolist())
             if (a in block2) != (b in block2)}
    assert cross == {tuple(sorted((pl.focal_a_idx, pl.partner_idx))),
                     tuple(sorted((pl.focal_b_idx, pl.mirror_idx)))}
    key = (pl.planted_layer, pl.partner_idx)
    g_pl = reach_ground_truth(snap, pl.dataset.num_nodes, pl.focal_a_idx, [key])[key]
    sn = nu.dataset.snapshots[nu.dataset.years[-1]]
    g_nu = reach_ground_truth(sn, nu.dataset.num_nodes, nu.focal_a_idx, [key])[key]
    assert g_pl >= len(block2) - 3 and g_nu == 0.0


# ---------- round 2 (2026-11-27) ----------

def _load_script(name):
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bh_and_by_rejections_and_nan_handling():
    m = _load_script("14_run_ensemble_uq.py")
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, np.nan])
    bh = m.bh_reject(p, 0.05, "bh")
    # BH on the 8 finite p: thresholds q*i/8 -> 0.00625, 0.0125, ...; only first 2 pass
    assert bh.tolist() == [True, True] + [False] * 7
    by = m.bh_reject(p, 0.05, "by")
    assert by.sum() <= bh.sum() and not by[-1]
    df = pd.DataFrame({"p": [0.001, 0.5, 0.001, 0.5], "fam": ["a", "a", "b", "b"]})
    assert m.fdr_by_family(df, "p", ["fam"], 0.05).tolist() == [1, 0, 1, 0]


def test_summarise_cells_flags_degenerate_and_counts_n():
    m = _load_script("14_run_ensemble_uq.py")
    df = pd.DataFrame({"k": [1, 1, 1, 2, 2, 2], "v": [0.5, 0.5, 0.5, 1.0, 2.0, np.nan]})
    out = m.summarise_cells(df, ["k"], ["v"]).set_index("k")
    assert out.loc[1, "v_degenerate"] == 1 and np.isnan(out.loc[1, "v_p"])
    assert out.loc[2, "v_n"] == 2 and out.loc[2, "v_degenerate"] == 0


def test_partial_spearman_removes_shared_driver():
    m = _load_script("17_validate_embeddedness.py")
    rng = np.random.default_rng(SEED)
    c = rng.normal(size=400)
    df = pd.DataFrame({"x": c + 0.3 * rng.normal(size=400),
                       "y": c + 0.3 * rng.normal(size=400), "c": c})
    from scipy.stats import spearmanr
    assert spearmanr(df["x"], df["y"]).statistic > 0.8
    assert abs(m.partial_spearman(df, "x", "y", ["c"])) < 0.15


def test_holdout_split_disjoint_and_mirrored():
    from gnn_forecast.diagnostic_v3 import split_holdout_dyads, unique_dyads, _merge_edge_indices
    from gnn_forecast.simulation_v3 import generate_sbm_with_features
    rep = generate_sbm_with_features(num_nodes=30, num_years=2, seed=SEED)
    snap = rep.dataset.snapshots[rep.dataset.years[-1]]
    train, held = split_holdout_dyads(snap, frac=0.2, seed=SEED)
    all_d = unique_dyads(_merge_edge_indices(snap, torch.device("cpu")))
    assert held.size(1) == round(0.2 * all_d.size(1))
    held_set = set(map(tuple, held.T.tolist()))
    for ln, ei in train.edge_indices.items():
        pairs = set(zip(ei[0].tolist(), ei[1].tolist()))
        assert all((b, a) in pairs for a, b in pairs), "train layers must stay mirrored"
        assert not ({(min(a, b), max(a, b)) for a, b in pairs} & held_set)


def test_08b_overall_pairs_match_08_auc():
    from gnn_forecast.diagnostic_v3 import (sample_auc_pairs, auc_from_pair_scores,
                                            stratified_link_auc)
    torch.manual_seed(SEED)
    n = 50
    s, t, _ = symmetrize_edge_index(np.arange(0, 25), np.arange(25, 50), np.ones(25))
    ei = torch.tensor(np.stack([s, t]))
    mask = torch.ones(n, dtype=torch.bool); mask[:5] = False
    emb = torch.randn(n, 4)
    ref = stratified_link_auc(emb, ei, n, node_mask=mask)
    ps, pt, ns, nt = sample_auc_pairs(ei, n, node_mask=mask)
    S = (emb @ emb.T).numpy()
    assert auc_from_pair_scores(S[ps, pt], S[ns, nt]) == pytest.approx(ref, abs=1e-9)
    assert bool(mask[ps].all() and mask[pt].all() and mask[ns].all() and mask[nt].all())


def test_dyad_sweep_end_to_end_one_row_per_tie():
    from gnn_forecast.simulation_v3 import generate_sbm_with_features, train_sbm_encoder
    from gnn_forecast.edge_intervention import multi_focal_edge_sweep, dyad_exists
    rep = generate_sbm_with_features(num_nodes=20, num_years=2, seed=SEED)
    enc = train_sbm_encoder(rep, num_epochs=1)
    ds = rep.dataset
    focals = [ds.idx_to_ccode[0], ds.idx_to_ccode[1]]
    y = ds.years[-1]
    df = multi_focal_edge_sweep(enc, ds, rep.feat_set, focal_ccodes=focals,
                                focal_year=y, mode="dyad", progress_every=10_000)
    own = df[df["focal_ccode"] == df["toggle_focal_ccode"]]
    key = ["toggle_focal_ccode", "partner_ccode", "layer_name"]
    assert not own.duplicated(key).any()
    # focal-focal tie toggled once, not twice
    ff = own[own["partner_ccode"].isin(focals)]
    assert len(ff) == len(ds.layer_names)
    assert set(df["focal_is_endpoint"].unique()) <= {0, 1}
    snap = ds.snapshots[y]
    for _, r in own.head(25).iterrows():
        a, b = ds.ccode_to_idx[r["toggle_focal_ccode"]], ds.ccode_to_idx[r["partner_ccode"]]
        exists = dyad_exists(snap.edge_indices[r["layer_name"]], a, b)
        assert r["operation"] == ("remove" if exists else "add")


def test_edge_forecast_noop_outside_window_raises():
    from gnn_forecast.simulation_v3 import generate_sbm_with_features, train_sbm_encoder
    from gnn_forecast.forecast_v3 import (EmbeddingGRU, EdgeScenarioConfig,
                                          run_edge_scenario_forecast)
    from gnn_forecast.edge_intervention import NoOpInterventionError, dyad_exists
    rep = generate_sbm_with_features(num_nodes=20, num_years=7, seed=SEED)
    enc = train_sbm_encoder(rep, num_epochs=1)
    ds = rep.dataset
    ln = ds.layer_names[0]
    # find a dyad absent in every year -> "remove" is a no-op everywhere
    a = 0
    b = next(j for j in range(1, ds.num_nodes)
             if not any(dyad_exists(ds.snapshots[y].edge_indices[ln], a, j) for y in ds.years))
    emb_dim = enc(rep.feat_set.by_year[ds.years[0]], ds.snapshots[ds.years[0]].edge_indices,
                  ds.snapshots[ds.years[0]].edge_weights,
                  ds.snapshots[ds.years[0]].layer_mask).shape[1]
    gru = EmbeddingGRU(emb_dim, hidden_dim=8)
    cfg = EdgeScenarioConfig(label="noop", focal_ccode=ds.idx_to_ccode[a],
                             partner_ccode=ds.idx_to_ccode[b], layer_name=ln,
                             operation="remove")
    with pytest.raises(NoOpInterventionError):
        run_edge_scenario_forecast(enc, gru, ds, rep.feat_set, cfg,
                                   forecast_until_year=ds.years[-1] + 2, seq_len=5)
    cfg_add = EdgeScenarioConfig(label="add", focal_ccode=ds.idx_to_ccode[a],
                                 partner_ccode=ds.idx_to_ccode[b], layer_name=ln,
                                 operation="add")
    res = run_edge_scenario_forecast(enc, gru, ds, rep.feat_set, cfg_add,
                                     forecast_until_year=ds.years[-1] + 2, seq_len=5)
    assert res.n_window_years_changed == 5 and res.window_len == 5


# ---------- GPT audit (2026-11-28) ----------

def test_observed_all_zero_layer_year_is_available_but_absent_year_is_not(tmp_path):
    from gnn_forecast.diagnostic_v3 import filter_layer_to_cow
    # defensive: ties in 2000 and 2001; offensive: tie in 2000, ALL-ZERO rows
    # in 2001 (observed empty graph), no rows at all in 2002 (coverage gap)
    _write(tmp_path, "layer_defensive_alliances.csv",
           [(2000, 2, 20, 1), (2001, 2, 20, 1), (2002, 2, 20, 1)])
    _write(tmp_path, "layer_offensive_alliances.csv",
           [(2000, 2, 20, 1), (2001, 2, 20, 0), (2001, 2, 200, 0)])
    layers = discover_sparse_layers(tmp_path, requested=["defensive_alliances",
                                                         "offensive_alliances"])
    cow = {(c, y) for c in (2, 20, 200) for y in (2000, 2001, 2002)}
    layers = {k: filter_layer_to_cow(v, cow) for k, v in layers.items()}
    ds = build_sparse_dataset(layers, year_range=(2000, 2002), cow_set=cow)
    m = {y: ds.snapshots[y].layer_mask["offensive_alliances"] for y in ds.years}
    assert m == {2000: True, 2001: True, 2002: False}
    assert ds.snapshots[2001].edge_indices["offensive_alliances"].numel() == 0
    # the encoder runs with an available-but-empty layer
    from gnn_forecast.heterogeneous_model import HeterogeneousEncoder, HeterogeneousEncoderConfig
    cfg = HeterogeneousEncoderConfig(relation_names=list(ds.layer_names), raw_feat_dim=3,
                                     identity_dim=4, hidden_dim=8, emb_dim=4)
    enc = HeterogeneousEncoder(ds.num_nodes, cfg)
    s = ds.snapshots[2001]
    z = enc(torch.zeros(ds.num_nodes, 3), s.edge_indices, s.edge_weights, s.layer_mask)
    assert torch.isfinite(z).all()


def _run_08b_fixture(tmp_path, definition):
    """Fixture (GPT audit P2-3): dyad 2-20 is tied ONLY in DCA at the split
    (1990) and in FTA at the target (1995); DCA is absent at the target.
    A control dyad 2-200 is also DCA-only at the split and untied later."""
    import subprocess, sys
    d = tmp_path / "data"; d.mkdir()
    members = [2, 20, 200, 300, 400, 500, 600, 700]
    cow = pd.DataFrame([(c, y) for c in members for y in range(1986, 1996)],
                       columns=["ccode", "year"])
    cow.to_csv(d / "cow.csv", index=False)
    fta = [(y, 300, 400, 1) for y in range(1986, 1996)] + [(y, 500, 600, 1) for y in range(1986, 1996)]
    fta += [(1995, 2, 20, 1), (1995, 300, 700, 1)]
    dca = [(y, 2, 20, 1) for y in range(1986, 1991)] + [(y, 2, 200, 1) for y in range(1986, 1991)]
    _write(d, "layer_fta_undirected.csv", fta)
    _write(d, "layer_dca_undirected.csv", dca)
    for name in ("layer_defensive_alliances.csv", "layer_offensive_alliances.csv",
                 "layer_pta_services_undirected.csv", "layer_cu_undirected.csv"):
        _write(d, name, [(y, 500, 600, 1) for y in range(1986, 1996)])
    fdir = tmp_path / "fc"; fdir.mkdir()
    from gnn_forecast.diagnostic_v3 import discover_sparse_layers as _d
    ds = build_sparse_dataset(_d(d), year_range=(1986, 1995))
    torch.manual_seed(SEED)
    torch.save({"forecast": torch.randn(ds.num_nodes, 4), "split_year": 1990, "horizon": 5,
                "num_nodes": ds.num_nodes}, fdir / "forecast_s1990_h5.pt")
    out = tmp_path / "out"
    script = Path(__file__).resolve().parents[1] / "scripts" / "08b_walk_forward_baselines.py"
    env = dict(__import__("os").environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    r = subprocess.run([sys.executable, str(script), "--data-dir", str(d),
                        "--cow-membership", str(d / "cow.csv"), "--start-year", "1986",
                        "--end-year", "1995", "--split-years", "1990", "--horizons", "5",
                        "--forecasts-dir", str(fdir), "--out-dir", str(out), "--n-neg", "20",
                        "--formation-definition", definition],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-2000:]
    return pd.read_csv(out / "walk_forward_eval_by_pair_set.csv")


def test_08b_common_formation_uses_one_layer_universe(tmp_path):
    ev = _run_08b_fixture(tmp_path, "common")
    form = ev[(ev["evaluation"] == "formation") & (ev["scorer"] == "persistence")]
    # positives and negatives are all untied in the common layer (FTA) at
    # the split, so common-layer persistence must be exactly chance
    assert len(form) == 1 and form["auc"].iloc[0] == pytest.approx(0.5)


def test_08b_first_ever_formation_excludes_previously_tied_pairs(tmp_path):
    ev = _run_08b_fixture(tmp_path, "first_ever")
    form = ev[(ev["evaluation"] == "formation") & (ev["scorer"] == "persistence")]
    # 2-20 was tied (in DCA) before the split, so it is NOT a first-ever
    # formation; only 300-700 is, and persistence is again exactly chance
    assert len(form) == 1 and int(form["n_pos"].iloc[0]) == 1
    assert form["auc"].iloc[0] == pytest.approx(0.5)


def test_top_wedge_figure_ranks_within_each_family(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.axes
    m = _load_script("16_make_paper_figures.py")
    rows = []
    for (a, b) in [(2, 365), (2, 710), (2, 750), (365, 710), (365, 750), (710, 750)]:
        for op, ep, scale in [("add", 0, 0.01), ("add", 1, 1.0), ("remove", 0, 10.0), ("remove", 1, 100.0)]:
            for j in range(30):
                rows.append({"focal_a_ccode": a, "focal_b_ccode": b, "operation": op,
                             "wedge_involves_endpoint": ep, "toggle_focal_ccode": a,
                             "partner_ccode": 1000 + j, "layer_name": "fta",
                             "wedge": scale * (30 - j) / 30})
    od = tmp_path / "outputs" / "multi_focal_edge"; od.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(od / "top_k_wedges.csv", index=False)
    seen = []
    orig = matplotlib.axes.Axes.barh
    def spy(self, y, w, *a, **k):
        seen.append(float(np.max(np.abs(w))))
        return orig(self, y, w, *a, **k)
    monkeypatch.setattr(matplotlib.axes.Axes, "barh", spy)
    figs = tmp_path / "figs"
    assert m.fig_top_wedge_edges(tmp_path / "outputs", figs) is True
    files = sorted(p.name for p in figs.glob("fig_top_wedge_edges_*.png"))
    assert files == ["fig_top_wedge_edges_add_bystander.png", "fig_top_wedge_edges_add_endpoint.png",
                     "fig_top_wedge_edges_remove_bystander.png", "fig_top_wedge_edges_remove_endpoint.png"]
    assert len(seen) == 24                       # 4 families x all 6 focal pairs
    assert max(seen) == pytest.approx(100.0)     # large remove effects are drawn


def test_block_ci_refuses_short_series_and_respects_calendar_gaps():
    m = _load_script("17_validate_embeddedness.py")
    short = pd.Series([0.3, -0.2, 0.25, 0.4, -0.1, 0.25, 0.3, 0.2, -0.3, 0.25],
                      index=range(2000, 2010))
    lo, hi = m.year_block_ci(short)
    assert np.isnan(lo) and np.isnan(hi)         # one possible block -> no CI
    rng = np.random.default_rng(SEED)
    long = pd.Series(rng.normal(0.3, 0.1, 40), index=range(1970, 2010))
    lo, hi = m.year_block_ci(long)
    assert np.isfinite(lo) and hi > lo
    # a 30-year gap counts toward the calendar span (not squeezed out)
    gappy = pd.Series([0.3] * 5 + [0.3] * 5, index=list(range(1950, 1955)) + list(range(1985, 1990)))
    lo, hi = m.year_block_ci(gappy)
    assert np.isfinite(lo)                        # span 40 years >= 3 blocks of 10
