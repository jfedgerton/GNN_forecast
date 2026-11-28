"""Tests for the redesign-part-2 outcomes (tie_outcomes, heuristic_baseline)."""
from __future__ import annotations

import numpy as np
import torch

from gnn_forecast.diagnostic_v3 import member_indices
from gnn_forecast.heuristic_baseline import HeuristicTieModel, apply_edits_adj
from gnn_forecast.simulation_isolation import CC0, generate_world
from gnn_forecast.tie_outcomes import (
    build_spec, fit_calibration, layer_adjacency, mechanical_P, outcomes_from_P,
    prob_matrices, toggled_partner_mask, union_adjacency,
)


def _world():
    ds, _ = generate_world("null", 123)
    t = ds.years[-1]
    U = union_adjacency(layer_adjacency(ds, t), ds.num_nodes)
    # embeddings whose inner products track the observed graph (spectral)
    w, V = np.linalg.eigh(U + np.eye(ds.num_nodes))
    z = torch.tensor(V[:, -6:] * np.sqrt(np.abs(w[-6:])), dtype=torch.float32)
    return ds, z, U


def test_calibration_positive_and_bounded():
    ds, z, _ = _world()
    mem = sorted(member_indices(ds, ds.years[-1]))
    cal = fit_calibration(z, ds, mem)
    assert cal.union.b > 0
    assert cal.auc_union > 0.7
    Pu, Pl = prob_matrices(z, cal, mem, [0])
    assert float(Pu.min()) >= 0 and float(Pu.max()) < 1
    assert torch.all(Pu.diagonal() == 0)
    assert set(Pl) <= set(ds.layer_names)


def test_mechanical_removal_and_exclusion():
    ds, z, U = _world()
    t = ds.years[-1]
    mem = sorted(member_indices(ds, t))
    f = ds.ccode_to_idx[CC0 + 30]
    cal = fit_calibration(z, ds, mem)
    spec = build_spec(ds, [f], cal)
    Pu, Pl = prob_matrices(z, cal, mem, spec.focal_pos)
    base = outcomes_from_P(Pu, Pl, spec)
    adj_t = layer_adjacency(ds, t)
    # remove every tie of f in every layer at t
    edits = [(ln, f, int(x), "remove") for ln, A in adj_t.items() for x in np.flatnonzero(A[f])]
    ex = toggled_partner_mask(edits, spec, [f])
    Pm, Plm = mechanical_P(Pu, Pl, edits, spec, adj_t)
    mech = outcomes_from_P(Pm, Plm, spec, exclude=ex)
    pos = {m: q for q, m in enumerate(mem)}
    removed = {pos[int(x)] for x in np.flatnonzero(U[f])}
    expect = float(Pu[pos[f], sorted(removed)].sum())
    assert np.isclose(float(base["exp_degree"][0] - mech["exp_degree"][0]), expect, atol=1e-8)
    # every t-1 partner that is also a t partner is excluded; the rest unchanged
    b2 = outcomes_from_P(Pu, Pl, spec, exclude=ex)
    if not torch.isnan(b2["p_partners"][0]):
        assert np.isclose(float(mech["p_partners"][0]), float(b2["p_partners"][0]))


def test_union_kept_when_other_layer_holds_tie():
    ds, z, _ = _world()
    t = ds.years[-1]
    mem = sorted(member_indices(ds, t))
    cal = fit_calibration(z, ds, mem)
    adj_t = layer_adjacency(ds, t)
    lns = list(adj_t)
    both = np.argwhere((adj_t[lns[0]] > 0) & (adj_t[lns[1]] > 0))
    a, b = map(int, both[both[:, 0] < both[:, 1]][0])
    spec = build_spec(ds, [a], cal)
    Pu, Pl = prob_matrices(z, cal, mem, spec.focal_pos)
    Pm, Plm = mechanical_P(Pu, Pl, [(lns[0], a, b, "remove")], spec, adj_t)
    pos = {m: q for q, m in enumerate(mem)}
    assert float(Pm[pos[a], pos[b]]) == float(Pu[pos[a], pos[b]])
    if lns[0] in Plm:
        assert float(Plm[lns[0]][0, pos[b]]) == 0.0


def test_batched_outcomes_match_single():
    ds, z, _ = _world()
    mem = sorted(member_indices(ds, ds.years[-1]))
    f = [ds.ccode_to_idx[CC0 + 30], ds.ccode_to_idx[CC0 + 0]]
    cal = fit_calibration(z, ds, mem)
    spec = build_spec(ds, f, cal)
    zb = torch.stack([z, z * 0.9, z + 0.01], 0)
    Pu, Pl = prob_matrices(zb, cal, mem, spec.focal_pos)
    ob = outcomes_from_P(Pu, Pl, spec)
    for k in range(3):
        P1, L1 = prob_matrices(zb[k], cal, mem, spec.focal_pos)
        o1 = outcomes_from_P(P1, L1, spec)
        for name in o1:
            assert torch.allclose(ob[name][k], o1[name], equal_nan=True)


def test_heuristic_baseline_responds_to_edit():
    ds, _, _ = _world()
    t = ds.years[-1]
    hm = HeuristicTieModel(ds, horizons=(1, 5))
    assert hm.coef[5][1] > 0                         # layer_count raises future ties
    adj_t = layer_adjacency(ds, t)
    ln = list(adj_t)[0]
    a, b = map(int, np.argwhere(np.triu(adj_t[ln]) > 0)[0])
    P0 = hm.predict(adj_t, 5)
    P1 = hm.predict(apply_edits_adj(adj_t, [(ln, a, b, "remove")]), 5)
    pos = {m: q for q, m in enumerate(hm.members)}
    assert float(P1[pos[a], pos[b]]) < float(P0[pos[a], pos[b]])


def test_drop_zeroes_toggled_dyads_only():
    """Spillover (audit fix): drop removes toggled dyads from Pu before the
    degree outcomes; with nothing toggled the outcomes are unchanged."""
    from gnn_forecast.tie_outcomes import toggled_dyad_mask
    ds, z, _ = _world()
    t = ds.years[-1]
    mem = sorted(member_indices(ds, t))
    f = ds.ccode_to_idx[CC0 + 30]
    cal = fit_calibration(z, ds, mem)
    spec = build_spec(ds, [f], cal)
    Pu, Pl = prob_matrices(z, cal, mem, spec.focal_pos)
    base = outcomes_from_P(Pu, Pl, spec)
    none = outcomes_from_P(Pu, Pl, spec, drop=toggled_dyad_mask([], spec))
    for o in base:
        np.testing.assert_allclose(base[o].numpy(), none[o].numpy())
    pos = {m: q for q, m in enumerate(mem)}
    x = [m for m in mem if m != f][0]
    D = toggled_dyad_mask([("L", f, x, "remove")], spec)
    assert D.sum() == 2 and D[pos[f], pos[x]] and D[pos[x], pos[f]]
    dr = outcomes_from_P(Pu, Pl, spec, drop=D)
    assert np.isclose(float(base["exp_degree"][0] - dr["exp_degree"][0]),
                      float(Pu[pos[f], pos[x]]))


def test_eigvec_star_hub_and_nan():
    """GPT audit: power iteration returned equal centralities on a star."""
    from gnn_forecast.tie_outcomes import _eigvec
    P = torch.tensor([[0., 1., 1.], [1., 0., 0.], [1., 0., 0.]], dtype=torch.float64)
    v = _eigvec(P)
    np.testing.assert_allclose(v.numpy(), [1 / np.sqrt(2), 0.5, 0.5], atol=1e-10)
    Pn = P.clone(); Pn[0, 1] = float("nan")
    assert torch.isnan(_eigvec(torch.stack([P, Pn]))[1]).all()
    assert not torch.isnan(_eigvec(torch.stack([P, Pn]))[0]).any()


def test_invalid_calibration_gives_nan_outcomes():
    from gnn_forecast.tie_outcomes import Calibration, Logit1D, validate_calibration
    ds, z, _ = _world()
    mem = sorted(member_indices(ds, ds.years[-1]))
    f = ds.ccode_to_idx[CC0 + 30]
    good = fit_calibration(z, ds, mem)
    spec = build_spec(ds, [f], good)
    bad = validate_calibration(Calibration(union=Logit1D(0.0, -1.0, 1.0), auc_union=0.4))
    assert not bad.valid and "slope" in bad.reason
    Pu, Pl = prob_matrices(z, bad, mem, spec.focal_pos)
    o = outcomes_from_P(Pu, Pl, spec)
    assert all(torch.isnan(v).all() for v in o.values())
