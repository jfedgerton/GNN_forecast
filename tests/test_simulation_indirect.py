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
