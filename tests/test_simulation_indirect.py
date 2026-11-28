"""Design checks for the indirect-effects gate worlds (no model training)."""
from __future__ import annotations

import numpy as np

from gnn_forecast.simulation_indirect import (N, YEARS, focal_nodes, simulate_layer0,
                                              transition_probs, truth_effects)


def test_worlds_stable_and_matched_density():
    planted, null = simulate_layer0(1023)
    for w in (planted, null):
        ties = [w[y].sum() / 2 for y in YEARS]
        assert min(ties) > 0.06 * N * (N - 1) / 2 and max(ties) < 0.2 * N * (N - 1) / 2
        assert all(np.allclose(w[y], w[y].T) and np.all(np.diag(w[y]) == 0) for y in YEARS)
    # closure leaves more triangles in the planted world
    t = YEARS[-1]
    tri = lambda A: np.trace(A @ A @ A) / 6
    assert tri(planted[t]) > tri(null[t])


def test_truth_full_law_h1_exact_and_null_zero():
    """GPT audit fix: h = 1 truth is the exact change in the planted
    transition probabilities, including partners untied at t (formation) and
    the density controller's response; the null law gives 0."""
    planted, _ = simulate_layer0(1023)
    t = YEARS[-1]
    A, Am = planted[t], planted[t - 1]
    f = focal_nodes(A)[0]
    part = [j for j in np.flatnonzero(Am[f]) if j != f]
    cands = [(int(a), int(b)) for a, b in zip(*np.nonzero(np.triu(A, 1))) if f not in (a, b)][:12]
    T = truth_effects(A, Am, [f], cands, 1, True)
    P0 = transition_probs(A)
    for k, (a, b) in enumerate(cands):
        A2 = A.copy(); A2[a, b] = A2[b, a] = 0
        np.testing.assert_allclose(T[k, 0], (transition_probs(A2)[f, part] - P0[f, part]).mean())
    assert np.all(truth_effects(A, Am, [f], cands, 5, False) == 0)
    # the density controller reacts: removing ANY tie lowers expected
    # retention, raises p0, so formation rises for untied partners; truth is
    # therefore nonzero even for ties far from f
    assert np.count_nonzero(T) == len(cands)


def test_truth_untied_partner_uses_formation_not_dissolution():
    """A t-1 partner that is untied at t gets p_form, not 1 - q."""
    planted, _ = simulate_layer0(1023)
    t = YEARS[-1]
    A, Am = planted[t], planted[t - 1]
    P = transition_probs(A)
    i, j = next((int(a), int(b)) for a, b in zip(*np.nonzero(np.triu(Am, 1))) if A[a, b] == 0)
    assert P[i, j] < 0.5            # formation probability, not retention (>= 0.7)


def test_truth_h5_monte_carlo_reproducible():
    planted, _ = simulate_layer0(1023)
    t = YEARS[-1]
    A, Am = planted[t], planted[t - 1]
    f = focal_nodes(A)[0]
    cands = [(int(a), int(b)) for a, b in zip(*np.nonzero(np.triu(A, 1))) if f not in (a, b)][:4]
    T1 = truth_effects(A, Am, [f], cands, 5, True, n_sims=50, seed=7)
    T2 = truth_effects(A, Am, [f], cands, 5, True, n_sims=50, seed=7)
    np.testing.assert_array_equal(T1, T2)
    assert np.isfinite(T1).all()


def _g23():
    import importlib.util
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "scripts/23_run_indirect_gate.py"
    spec = importlib.util.spec_from_file_location("g23", p)
    g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
    return g


def _fake_per(rng, n_reps=30, good=True):
    import pandas as pd
    rows = []
    for rep in range(n_reps):
        for world in ("planted", "null", "control"):
            for f in range(3):
                for h in (1, 5, 10):
                    for i in (0, 4):
                        pl = world == "planted"
                        rows.append(dict(world=world, rep=rep, seed=2123 + rep, seed_base=2123,
                                         spec="a2.2", encoder_epochs=60, gru_epochs=100,
                                         focal=f, horizon=h, i=i, n_cand=40, truth_sd=0.01,
                                         n_closure=5, usable=True,
                                         mean_d_truth_low=-0.02 if (pl and good) else 0.0,
                                         mean_d_truth_high=0.0,
                                         rho=(0.5 + rng.normal(0, .05)) if pl else
                                         (np.nan if world == "null" else rng.normal(0, .05)),
                                         rho_placebo=rng.normal(0, .05),
                                         closure_contrast=-0.01 if pl else 0.0,
                                         closure_contrast_std=-0.5 + rng.normal(0, .05) if pl
                                         else rng.normal(0, .05),
                                         far_median_abs=0.0, closure_median_abs=0.0, cal_valid=True,
                                         rho_union=0.1, closure_contrast_union=0.0,
                                         rho_union_xheur=0.0))
    return pd.DataFrame(rows)


def test_verdict_rep_level_pass_and_nan_reps_fail():
    """Spec a2.2: the rep is the unit; reps with missing metrics are NOT
    usable, so 20 of 30 NaN reps fail D0 and I2 (GPT audit's false PASS)."""
    g = _g23()
    rng = np.random.default_rng(123)
    per = _fake_per(rng)
    g.check_manifest(per, 30, 2123, "a2.2")
    v, _, reps = g.verdict(per)
    assert len(reps) == 60
    assert v.set_index("gate").loc["OVERALL", "passed"]
    per2 = per.copy()
    m = (per2.world == "planted") & (per2.rep < 20)
    per2.loc[m, "rho"] = np.nan; per2.loc[m, "mean_d_truth_low"] = np.nan
    v2, _, _ = g.verdict(per2)
    vv = v2.set_index(["gate", "horizon"])
    assert not vv.loc[("D0", 1), "passed"] and not vv.loc[("I2", 1), "passed"]
    assert not v2.set_index("gate").loc["OVERALL", "passed"]


def test_verdict_fails_when_control_matches_trained():
    g = _g23()
    rng = np.random.default_rng(123)
    per = _fake_per(rng)
    m = per.world == "control"
    per.loc[m, "rho"] = 0.5 + rng.normal(0, .05, m.sum())   # untrained encoder as good
    v, _, _ = g.verdict(per)
    assert not v[v.gate == "I2"].passed.any()


def test_manifest_rejects_wrong_seed_and_missing_cells():
    import pytest
    g = _g23()
    per = _fake_per(np.random.default_rng(1))
    bad = per.copy(); bad.loc[bad.rep == 3, "seed"] = 9012
    with pytest.raises(SystemExit):
        g.check_manifest(bad, 30, 2123, "a2.2")
    short = per[~((per.rep == 5) & (per.horizon == 10))]
    with pytest.raises(SystemExit):
        g.check_manifest(short, 30, 2123, "a2.2")
    # GPT re-audit: three copies of one focal replacing three distinct focals
    # keeps the row count but must fail
    rep_focal = per.copy()
    m = rep_focal.rep == 7
    first = rep_focal.loc[m, "focal"].iloc[0]
    rep_focal.loc[m, "focal"] = first
    with pytest.raises(SystemExit):
        g.check_manifest(rep_focal, 30, 2123, "a2.2")
    g.check_manifest(per, 30, 2123, "a2.2")          # the clean fixture passes
