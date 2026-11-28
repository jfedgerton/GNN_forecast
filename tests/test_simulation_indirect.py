"""Design checks for the indirect-effects gate worlds (no model training)."""
from __future__ import annotations

import numpy as np

from gnn_forecast.simulation_indirect import (N, YEARS, focal_nodes, simulate_layer0,
                                              true_effect)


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


def test_truth_sign_and_null_zero():
    planted, _ = simulate_layer0(1023)
    t = YEARS[-1]
    A, Am = planted[t], planted[t - 1]
    f = focal_nodes(A)[0]
    vals = [true_effect(A, Am, f, a, b, True) for a, b in zip(*np.nonzero(np.triu(A, 1)))
            if f not in (a, b)]
    assert all(v <= 1e-12 for v in vals) and any(v < 0 for v in vals)
    assert true_effect(A, Am, f, 1, 2, False) == 0.0


def test_verdict_rep_level_and_nan_fails():
    """Amendment 2: the rep is the unit; NaN statistics fail rather than pass."""
    import importlib.util
    from pathlib import Path
    import pandas as pd
    p = Path(__file__).resolve().parents[1] / "scripts/23_run_indirect_gate.py"
    spec = importlib.util.spec_from_file_location("g23", p)
    g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
    rng = np.random.default_rng(123)
    rows = []
    for rep in range(30):
        for world in ("planted", "null"):
            for f in range(3):
                for h in (1, 5):
                    good = world == "planted"
                    rows.append(dict(world=world, rep=rep, focal=f, horizon=h, i=0,
                                     n_truth_neg=8, mean_d_truthneg=-0.02 if good else 0.0,
                                     mean_d_truth0=0.0,
                                     rho=0.5 + rng.normal(0, .05) if good else np.nan,
                                     rho_placebo=rng.normal(0, .05),
                                     closure_contrast=-0.01 + rng.normal(0, .002) if good
                                     else rng.normal(0, .002),
                                     rho_union=0.1, rho_union_xheur=0.0,
                                     closure_contrast_union=0.0))
    per = pd.DataFrame(rows)
    v, _, reps = g.verdict(per)
    assert len(reps) == 60                       # 30 reps x 2 horizons, not 180 cells
    assert v.set_index("gate").loc["OVERALL", "passed"]
    per2 = per.copy(); per2["rho"] = np.nan
    v2, _, _ = g.verdict(per2)
    assert not v2[v2.gate == "I2"].passed.any() and not v2.set_index("gate").loc["OVERALL", "passed"]
