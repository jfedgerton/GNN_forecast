"""Tests for the isolation-ranking sweep (scripts 18-20)."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from gnn_forecast.edge_intervention import dyad_exists
from gnn_forecast.forecast_v3 import (
    EdgeScenarioConfig, EmbeddingGRU, rollout_forecast, run_edge_scenario_forecast,
)
from gnn_forecast.heterogeneous_model import HeterogeneousEncoder, HeterogeneousEncoderConfig
from gnn_forecast.isolation_ranking import (
    SweepConfig, build_candidates, rollout_batched, run_isolation_sweep,
)
from gnn_forecast.simulation_isolation import A, CC0, H, design_check, generate_world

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


def test_rollout_batched_matches_single(world):
    ds, feats, enc, gru = world
    from gnn_forecast.feature_intervention import encode_history
    emb = encode_history(enc, ds, feats.by_year)
    ref = rollout_forecast(gru, emb, ds.years[-1] + 6, seq_len=5)
    win = torch.stack([emb[y] for y in ds.years[-5:]], 0)
    noise = win + 0.1
    out = rollout_batched(gru, torch.stack([win, noise], 0), 6)
    for k, y in enumerate(sorted(ref)):
        assert torch.allclose(out[0, k], ref[y], atol=1e-5)
    assert not torch.allclose(out[1, 0], ref[ds.years[-1] + 1])


def test_sweep_matches_edge_scenario_forecast(world):
    """One removal over t-4..t must reproduce run_edge_scenario_forecast."""
    ds, feats, enc, gru = world
    t = ds.years[-1]
    cand = build_candidates(ds, [CC0 + A], n_shared_per_layer=0, n_random_per_layer=0)
    cid = f"remove|L0|{CC0 + H}|{CC0 + A}"
    one = cand[cand.cand_id == cid]
    assert len(one) == 1
    long, audit = run_isolation_sweep(enc, gru, ds, feats.by_year, one, seq_len=5,
                                      config=SweepConfig(focal_ccodes=(CC0 + A,),
                                                         windows=(4,), horizons=(1, 5),
                                                         tie_outcomes=False),
                                      verbose=False)
    ref = run_edge_scenario_forecast(
        enc, gru, ds, feats,
        EdgeScenarioConfig(label="x", focal_ccode=CC0 + A, partner_ccode=CC0 + H,
                           layer_name="L0", operation="remove", perturb_start_year=t - 4),
        forecast_until_year=t + 5, seq_len=5)
    for h in (1, 5):
        b = ref.trajectory_baseline.set_index("year").loc[t + h, "focal_centroid_dist"]
        c = ref.trajectory_counterfactual.set_index("year").loc[t + h, "focal_centroid_dist"]
        got = long[(long.horizon == h)]
        assert got["delta_cd"].iloc[0] == pytest.approx(c - b, abs=1e-5)
        assert got["cd_base"].iloc[0] == pytest.approx(b, abs=1e-5)
    assert audit["n_years_changed"].iloc[0] == 5


def test_candidates_are_valid_and_deterministic(world):
    ds, _, _, _ = world
    t = ds.years[-1]
    c1 = build_candidates(ds, [CC0 + A], n_shared_per_layer=20, n_random_per_layer=20)
    c2 = build_candidates(ds, [CC0 + A], n_shared_per_layer=20, n_random_per_layer=20)
    pd.testing.assert_frame_equal(c1, c2)
    assert c1.cand_id.is_unique
    snap = ds.snapshots[t]
    for r in c1.sample(60, random_state=1).itertuples():
        ex = dyad_exists(snap.edge_indices[r.layer], r.a_idx, r.b_idx)
        assert ex == (r.op == "remove")
    foc = c1[c1.frame == "focal"]
    # every A-X non-tie in every layer is listed
    for ln in ds.layer_names:
        n_ties = sum(dyad_exists(snap.edge_indices[ln], ds.ccode_to_idx[CC0 + A], x)
                     for x in range(ds.num_nodes) if x != ds.ccode_to_idx[CC0 + A])
        assert (foc.layer == ln).sum() == ds.num_nodes - 1 - n_ties


def test_window_skips_years_where_toggle_is_noop(world):
    ds, feats, enc, gru = world
    t = ds.years[-1]
    cand = build_candidates(ds, [CC0 + A], n_shared_per_layer=0, n_random_per_layer=0)
    rem = cand[cand.op == "remove"]
    # find a removal whose tie is absent in at least one of t-4..t-1
    pick = None
    for r in rem.itertuples():
        pres = [dyad_exists(ds.snapshots[y].edge_indices[r.layer], r.a_idx, r.b_idx)
                for y in range(t - 4, t + 1)]
        if not all(pres):
            pick, expect = r, pres
            break
    assert pick is not None
    _, audit = run_isolation_sweep(enc, gru, ds, feats.by_year, rem[rem.cand_id == pick.cand_id],
                                   seq_len=5, config=SweepConfig(focal_ccodes=(CC0 + A,),
                                                                 windows=(0, 2, 4), horizons=(1,),
                                                                 tie_outcomes=False),
                                   verbose=False)
    a4 = audit[audit.i == 4].iloc[0]
    assert a4["n_years_changed"] == sum(expect)
    assert "noop" in a4["years_skipped"]
    assert audit[audit.i == 0].iloc[0]["n_years_changed"] == 1


def test_window_i_cannot_exceed_gru_window(world):
    ds, feats, enc, gru = world
    cand = build_candidates(ds, [CC0 + A], n_shared_per_layer=0, n_random_per_layer=0).head(1)
    with pytest.raises(ValueError):
        run_isolation_sweep(enc, gru, ds, feats.by_year, cand, seq_len=5,
                            config=SweepConfig(focal_ccodes=(CC0 + A,), windows=(5,)),
                            verbose=False)


def test_design_check_both_worlds():
    for w in ("planted", "null"):
        ds, _ = generate_world(w, seed=5)
        assert design_check(ds, w)
    ds, _ = generate_world("null", seed=5)
    assert not design_check(ds, "planted")


def _fake_members(tmp: Path, n: int, rng, perturb_cand: bool = False):
    base = None
    for m in range(n):
        cands = pd.DataFrame({"cand_id": [f"remove|L0|{k + 100}|99" for k in range(6)]
                              + [f"add|L0|{k + 100}|98" for k in range(6)]})
        if perturb_cand and m == n - 1:
            cands.loc[0, "cand_id"] = "remove|L0|177|99"
        cands.to_csv(tmp / f"member{m}_candidates.csv", index=False)
        rows = []
        for cid in cands.cand_id:
            op, ln, a, b = cid.split("|")
            for i in (0, 2, 4):
                for f in (2, 710):
                    for h in (1, 5, 10):
                        eff = 1.0 if cid == "remove|L0|100|99" else 0.0
                        rows.append(dict(cand_id=cid, layer=ln, op=op, a_ccode=int(a),
                                         b_ccode=int(b), frame="x", i=i, n_years_changed=i + 1,
                                         focal_ccode=f, horizon=h, forecast_year=2016 + h,
                                         cd_base=1.0, delta_cd=eff + rng.normal(0, .05),
                                         delta_cd_z=eff + rng.normal(0, .05),
                                         delta_cd_z0=eff + rng.normal(0, .05),
                                         delta_cd_fixed_centroid=eff + rng.normal(0, .05),
                                         focal_move=abs(eff) + 0.01, centroid_shift=0.01,
                                         cd_sd_base=1.0 / h, cd_sd_t=1.0,
                                         delta_aff=rng.normal(0, .05),
                                         d_p_partners=-0.05 * eff + rng.normal(0, .002),
                                         d_p_partners_heur=rng.normal(0, .001)))
        pd.DataFrame(rows).to_csv(tmp / f"member{m}_sweep_long.csv.gz", index=False)


def test_aggregate_ranks_and_flags(tmp_path):
    rng = np.random.default_rng(123)
    _fake_members(tmp_path, 4, rng)
    r = subprocess.run([sys.executable, str(ROOT / "scripts/19_aggregate_isolation_ranking.py"),
                        "--in-dir", str(tmp_path), "--resample", "years", "--n-members", "4",
                        "--top-k", "2", "--cow-membership", "none"],
                       capture_output=True, text=True, env={"PYTHONPATH": str(ROOT / "src"),
                                                            "PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, r.stderr
    top = pd.read_csv(tmp_path / "isolation_ranking_top.csv")
    first = top[(top.direction == "isolating") & (top.op == "remove") & (top.horizon == 10)
                & (top.i == 4) & (top["rank"] == 1)]
    assert set(first.cand_id) == {"remove|L0|100|99"}
    assert (first.topk_share_isolating == 1.0).all()
    s = pd.read_csv(tmp_path / "isolation_ranking_summary.csv.gz")
    hit = s[(s.cand_id == "remove|L0|100|99")]
    assert (hit.fdr_bh == 1).all()
    assert (tmp_path / "fig_iso_top_USA_h10.png").exists()
    assert (hit[hit.horizon == 10].notable == 1).all()
    con = pd.read_csv(tmp_path / "isolation_contraction.csv", header=[0, 1], index_col=0)
    assert con.loc[10, ("sd_ratio_to_t", "mean")] == pytest.approx(0.1)
    integ = top[top.direction == "integrating"]
    assert (integ["iso_p_partners_mean"] < 0).all()
    assert "iso_p_partners_xheur_mean" in s.columns and "iso_p_partners_xmech_mean" not in s.columns
    assert s[s.i != 0]["iso_p_partners_xheur_mean"].isna().all()       # heuristic: i = 0 only
    assert s[s.i == 0]["iso_p_partners_xheur_mean"].notna().any()
    # legacy statistic still runs
    r2 = subprocess.run([sys.executable, str(ROOT / "scripts/19_aggregate_isolation_ranking.py"),
                         "--in-dir", str(tmp_path), "--resample", "years", "--n-members", "4",
                         "--top-k", "2", "--cow-membership", "none", "--stat", "delta_cd_z0",
                         "--out-dir", str(tmp_path / "legacy")],
                        capture_output=True, text=True, env={"PYTHONPATH": str(ROOT / "src"),
                                                             "PATH": "/usr/bin:/bin"})
    assert r2.returncode == 0, r2.stderr


def test_aggregate_refuses_mismatched_candidates(tmp_path):
    rng = np.random.default_rng(123)
    _fake_members(tmp_path, 3, rng, perturb_cand=True)
    r = subprocess.run([sys.executable, str(ROOT / "scripts/19_aggregate_isolation_ranking.py"),
                        "--in-dir", str(tmp_path), "--resample", "seed", "--n-members", "3",
                        "--cow-membership", "none"],
                       capture_output=True, text=True, env={"PYTHONPATH": str(ROOT / "src"),
                                                            "PATH": "/usr/bin:/bin"})
    assert r.returncode != 0 and "candidate sets differ" in (r.stderr + r.stdout)


def test_gate_verdict_logic():
    spec = importlib.util.spec_from_file_location("g20", ROOT / "scripts/20_run_isolation_gate.py")
    g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
    rows = []
    for w in ("planted", "null"):
        for r in range(30):
            for h in (5, 10):
                good = w == "planted"
                rows.append(dict(world=w, rep=r, seed=123 + r, design_ok=True, i=4, horizon=h,
                                 del_ah_z=(1.0 if good else 0.1) + r * 1e-3,
                                 del_ah_rank=1 if good else 8, n_deletions=100,
                                 best_add_z=-1.0 if good else -0.1, best_add_is_a_core=True,
                                 min_a_core_add_z=(-1.0 if good else -0.1) - r * 1e-3))
    v, _ = g.verdict(pd.DataFrame(rows))
    assert v.set_index("gate").loc["OVERALL", "result"] == "PASS"
    df = pd.DataFrame(rows)
    df.loc[(df.world == "planted"), "del_ah_rank"] = 10
    v2, _ = g.verdict(df)
    assert v2.set_index("gate").loc["OVERALL", "result"] == "FAIL"
    assert (v2[v2.gate == "H1"]["result"] == "FAIL").all()


def test_node_index_includes_never_tied_members():
    from gnn_forecast.diagnostic_v3 import build_sparse_dataset, member_indices
    d = pd.DataFrame({"source_ccode": [2, 2], "target_ccode": [20, 20], "year": [2000, 2001],
                      "tie": [1.0, 1.0]})
    d.attrs["observed_years"] = [2000, 2001]
    cow = {(2, 2000), (20, 2000), (2, 2001), (20, 2001), (999, 2001), (888, 1990)}
    ds = build_sparse_dataset({"L0": d}, year_range=(2000, 2001), cow_set=cow)
    assert 999 in ds.ccode_to_idx and 888 not in ds.ccode_to_idx
    assert ds.ccode_to_idx[999] in member_indices(ds, 2001)
    old = build_sparse_dataset({"L0": d}, year_range=(2000, 2001), cow_set=cow,
                               include_all_members=False)
    assert 999 not in old.ccode_to_idx


def test_pilot_measures_orientation():
    from gnn_forecast.isolation_pilot import measures
    torch.manual_seed(123)
    z = torch.randn(30, 4) * 0.1 + torch.tensor([1.0, 0, 0, 0])
    z[0] = torch.tensor([-3.0, 0, 0, 0])          # far, dissimilar outsider
    m = measures(z, list(range(30)), [0, 1])
    for k, v in m.items():
        assert v[0] > v[1], k                      # positive = more isolated


def test_pilot_scenarios_run_and_remove_all_counts(world):
    from gnn_forecast.isolation_pilot import build_pilot_scenarios, run_pilot_scenarios
    ds, feats, enc, gru = world
    fa = CC0 + A
    sc = build_pilot_scenarios(ds, [fa], n_draws=2, add_counts=(3,))
    allrm = [s for s in sc if s["label"] == f"{fa}_remove_all_layers"][0]
    t = ds.years[-1]; a = ds.ccode_to_idx[fa]
    deg = sum(dyad_exists(ds.snapshots[t].edge_indices[ln], a, x)
              for ln in ds.layer_names for x in range(ds.num_nodes) if x != a)
    union = {(ln, min(a, x), max(a, x)) for y in ds.years[-5:] for ln in ds.layer_names
             for x in range(ds.num_nodes) if x != a
             and dyad_exists(ds.snapshots[y].edge_indices[ln], a, x)}
    assert len(allrm["edits"]) == len(union) >= deg
    d, b = run_pilot_scenarios(enc, gru, ds, feats.by_year, sc, [fa], 5, horizons=(0, 5))
    r = d[(d.label == allrm["label"]) & (d.horizon == 0)]
    assert (r.n_edits_applied_t == deg).all()
    assert str(t) in r.n_edits_applied_by_year.iloc[0]
    assert set(b.measure) == set(d.measure)
    # tie outcomes (audit fix: spillover only): no mechanical columns; the
    # toggled partner is dropped, so remove_all leaves no partner and
    # p_partners is NaN there; single removals keep the other partners;
    # heuristic NaN at h=0; bystander draws cap at 50 edits and never touch
    # any focal state
    tp = d[d.measure == "neg_p_partners"]
    assert len(tp) and "delta_mech" not in d.columns and "excess_mech" not in d.columns
    ra = tp[tp.label == allrm["label"]]
    assert (ra.n_partners_left == 0).all() and ra["delta"].isna().all()
    # h = 0 (year-t calibration, valid on the fixture); h > 0 may be an
    # INVALID horizon for the untrained fixture models, where NaN is correct
    rs = tp[(tp.kind == "remove_single") & (tp.n_partners_left > 0) & (tp.horizon == 0)]
    assert len(rs) and rs["delta"].notna().all()
    assert tp[tp.horizon == 0]["delta_heur"].isna().all()
    # default window i = 4: the t-only heuristic is not comparable (GPT re-audit)
    assert tp["delta_heur"].isna().all() and tp["excess_heur"].isna().all()
    s0 = [s_ for s_ in sc if s_["kind"] == "remove_single"][:2]
    d0, _ = run_pilot_scenarios(enc, gru, ds, feats.by_year, s0, [fa], 5, horizons=(0, 5), window_i=0)
    t0 = d0[d0.measure == "neg_p_partners"]
    assert t0[t0.horizon == 5]["delta_heur"].notna().any()
    by = [s_ for s_ in sc if s_["kind"].startswith("bystander")]
    assert by and all(a not in (e[1], e[2]) for s_ in by for e in s_["edits"])
    assert all(len(s_["edits"]) <= 50 for s_ in by)


def test_layer_coverage_reports_layers_without_data_at_t():
    from gnn_forecast.diagnostic_v3 import build_sparse_dataset
    from gnn_forecast.isolation_ranking import layer_coverage
    rows = []
    for y in range(2000, 2011):
        rows.append((1, 2, y)); rows.append((2, 3, y))
    full = pd.DataFrame(rows, columns=["source_ccode", "target_ccode", "year"]); full["tie"] = 1.0
    full.attrs["observed_years"] = list(range(2000, 2011))
    short = full[full.year <= 2006].copy(); short.attrs["observed_years"] = list(range(2000, 2007))
    cow = {(c, y) for c in (1, 2, 3) for y in range(2000, 2011)}
    ds = build_sparse_dataset({"A": full, "B": short}, year_range=(2000, 2010), cow_set=cow)
    cov = layer_coverage(ds).set_index("layer")
    assert cov.loc["A", "in_ranking"] and not cov.loc["B", "in_ranking"]
    assert cov.loc["B", "last_observed_year"] == 2006
    c = build_candidates(ds, [1], n_shared_per_layer=0, n_random_per_layer=0)
    assert set(c.layer) == {"A"}


def test_gate_aggregate_reads_null_world_label(tmp_path):
    """pandas reads the string "null" as NaN by default; the gate must not."""
    row = dict(world="null", rep=0, seed=123, design_ok=True, i=4, horizon=5, del_ah_z=0.1,
               del_ah_rank=2, n_deletions=10, best_add_z=-0.1, best_add_is_a_core=True,
               min_a_core_add_z=-0.1)
    for w in ("planted", "null"):
        pd.DataFrame([{**row, "world": w}]).to_csv(tmp_path / f"rep_{w}_000.csv", index=False)
    r = subprocess.run([sys.executable, str(ROOT / "scripts/20_run_isolation_gate.py"),
                        "--aggregate-only", "--n-reps", "1", "--out-dir", str(tmp_path)],
                       capture_output=True, text=True, env={"PYTHONPATH": str(ROOT / "src"),
                                                            "PATH": "/usr/bin:/bin"})
    assert "found planted=1 null=0" not in (r.stdout + r.stderr)
    per = pd.read_csv(tmp_path / "iso_gate_per_replicate.csv", keep_default_na=False)
    assert set(per.world) == {"planted", "null"}


def test_sweep_tie_outcomes_columns_and_mechanics(world):
    """Tie outcomes (audit fix): spillover-only columns exist, no mechanical
    columns; batched GNN deltas (year-t calibration, toggled dyads dropped
    from both arms) match a direct single-scenario computation."""
    from gnn_forecast.feature_intervention import encode_history
    from gnn_forecast.diagnostic_v3 import member_indices
    from gnn_forecast.tie_outcomes import (build_spec, fit_calibration, outcomes_from_P,
                                           prob_matrices, toggled_dyad_mask,
                                           toggled_partner_mask)
    from gnn_forecast.edge_intervention import _drop_dyads
    ds, feats, enc, gru = world
    t = ds.years[-1]
    fa = CC0 + A
    cand = build_candidates(ds, [fa], n_shared_per_layer=0, n_random_per_layer=0)
    rem = cand[(cand.op == "remove") & ((cand.a_ccode == fa) | (cand.b_ccode == fa))].head(2)
    oth = cand[(cand.op == "remove") & (cand.a_ccode != fa) & (cand.b_ccode != fa)].head(1)
    sel = pd.concat([rem, oth])
    long, _ = run_isolation_sweep(enc, gru, ds, feats.by_year, sel, seq_len=5,
                                  config=SweepConfig(focal_ccodes=(fa,), windows=(0,),
                                                     horizons=(1, 5), calibration="year_t"),
                                  verbose=False)
    for c in ("d_p_partners", "d_p_partners_heur", "d_eig_cal", "d_exp_deg_pct_heur",
              "base_p_majors"):
        assert c in long.columns
    assert not any(c.endswith("_mech") for c in long.columns)
    # direct recomputation for the first candidate at h=1, window i=0
    r = sel.iloc[0]
    emb = encode_history(enc, ds, feats.by_year)
    mem = sorted(member_indices(ds, t)); f = ds.ccode_to_idx[fa]
    cal = fit_calibration(emb[t], ds, mem); spec = build_spec(ds, [f], cal)
    win = torch.stack([emb[y] for y in ds.years[-5:]], 0)
    snap = ds.snapshots[t]
    ei = dict(snap.edge_indices); ew = dict(snap.edge_weights)
    ei[r.layer], ew[r.layer] = _drop_dyads(ei[r.layer], ew[r.layer], [(int(r.a_idx), int(r.b_idx))],
                                           torch.device("cpu"))
    with torch.no_grad():
        zt = enc(feats.by_year[t], ei, ew, dict(snap.layer_mask))
    cw = win.clone(); cw[-1] = zt
    rb = rollout_batched(gru, torch.stack([win, cw], 0), 1)[:, 0]
    ed_ = [(r.layer, int(r.a_idx), int(r.b_idx), "remove")]
    ex = toggled_partner_mask(ed_, spec, [f]); dr = toggled_dyad_mask(ed_, spec)
    ob = outcomes_from_P(*prob_matrices(rb[0], cal, mem, spec.focal_pos), spec, exclude=ex, drop=dr)
    oc = outcomes_from_P(*prob_matrices(rb[1], cal, mem, spec.focal_pos), spec, exclude=ex, drop=dr)
    got = long[(long.cand_id == r.cand_id) & (long.horizon == 1)].iloc[0]
    for o in ("p_partners", "exp_degree", "eig_cal", "p_majors"):
        np.testing.assert_allclose(got[f"d_{o}"], float(oc[o][0] - ob[o][0]), atol=1e-6)  # NaN==NaN


def test_sweep_oos_calibration_runs(world):
    """Default calibration is out of sample: origin models trained only on
    years <= b. Here the 'training' is a stand-in (the fixture encoder) to
    test the plumbing; the sweep refuses to run without oos_calibrations."""
    from gnn_forecast.tie_outcomes import fit_oos_calibrations, train_origin_rollouts
    ds, feats, enc, gru = world
    fa = CC0 + A
    cand = build_candidates(ds, [fa], n_shared_per_layer=0, n_random_per_layer=0)
    sel = cand[(cand.op == "remove") & (cand.a_ccode != fa) & (cand.b_ccode != fa)].head(2)
    cfg = SweepConfig(focal_ccodes=(fa,), windows=(0,), horizons=(1, 5))
    with pytest.raises(ValueError):
        run_isolation_sweep(enc, gru, ds, feats.by_year, sel, seq_len=5, config=cfg, verbose=False)
    rolls = train_origin_rollouts(ds, [2006, 2011], 5, 5, lambda b, f_: enc,
                                  lambda b: feats.by_year, gru_epochs=3, seed=123)
    cals, report = fit_oos_calibrations(rolls, ds, [1, 5])
    assert set(report.horizon) == {1, 5} and (report.n_origins == 2).all()
    assert "holdout_auc" in report and report.holdout_origin.eq(2011).all()
    long, _ = run_isolation_sweep(enc, gru, ds, feats.by_year, sel, seq_len=5, config=cfg,
                                  verbose=False, oos_calibrations=cals)
    for h, c in cals.items():
        d = long[long.horizon == h]
        if c.valid:
            assert d["d_exp_degree"].notna().all()
        else:                                   # invalid horizon: tie outcomes NaN
            assert d["d_exp_degree"].isna().all() and d["d_p_partners"].isna().all()


def test_fit_horizon_calibrations_walk_forward(world):
    """One calibration per h > 0; slope sign agrees with the walk-forward AUC
    (the fixture's untrained models can rank ties worse than chance, which
    must raise a warning, not pass silently)."""
    from gnn_forecast.feature_intervention import encode_history
    from gnn_forecast.tie_outcomes import fit_horizon_calibrations
    ds, feats, enc, gru = world
    emb = encode_history(enc, ds, feats.by_year)
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        cals = fit_horizon_calibrations(emb, gru, ds, [1, 5], seq_len=5)
    assert set(cals) == {1, 5}
    for c in cals.values():
        assert (c.union.b > 0) == (c.auc_union > 0.5)
    n_neg = sum(c.union.b <= 0 for c in cals.values())
    assert sum("calibration INVALID" in str(x.message) for x in w) >= n_neg
    for c in cals.values():
        assert c.valid == (c.union.b > 0 and c.auc_union > 0.5 and c.union.converged)


def _psd_embed(M: np.ndarray, D: int) -> torch.Tensor:
    w, V = np.linalg.eigh(0.5 * (M + M.T))
    idx = np.argsort(w)[::-1][:D]
    return torch.as_tensor(V[:, idx] * np.sqrt(np.clip(w[idx], 0, None)), dtype=torch.float32)


def test_oos_holdout_gates_validity(world):
    """GPT re-audit: good pooled AUC with a failed temporal holdout must be
    INVALID; a single origin (no holdout) must be INVALID too."""
    from gnn_forecast.tie_outcomes import (fit_oos_calibrations, layer_adjacency, outcome_layers,
                                           union_adjacency)
    ds = world[0]
    t = ds.years[-1]; h = 1
    lay = outcome_layers(ds)

    def U(y):
        adj = {k: v for k, v in layer_adjacency(ds, y).items() if k in lay}
        return union_adjacency(adj, ds.num_nodes).astype(float)
    good_b, bad_b = t - 10, t - 5
    N, D = ds.num_nodes, 8
    roll_good = _psd_embed(U(good_b + h), D).unsqueeze(0)            # tracks ties at b+h
    roll_bad = _psd_embed(1.0 - U(bad_b + h), D).unsqueeze(0)        # anti-tracks them
    roll_bad = roll_bad * 0.3                                         # weaker, so pooled AUC > .5
    cals, rep = fit_oos_calibrations({good_b: roll_good, bad_b: roll_bad}, ds, [h])
    r = rep.iloc[0]
    assert r.auc_pooled > 0.5 and r.holdout_auc < 0.5
    assert not cals[h].valid and "holdout" in cals[h].reason
    cals1, rep1 = fit_oos_calibrations({good_b: roll_good}, ds, [h])
    assert not cals1[h].valid and "insufficient validation origins" in cals1[h].reason
