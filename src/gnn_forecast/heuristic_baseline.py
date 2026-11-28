"""Non-GNN tie forecaster used as the second mechanical baseline for the
isolation ranking (redesign part 2, 2026-11-28).

For each horizon h, a logistic model of the union tie at y+h on dyad
features at y, fitted on member pairs over years y = t-15 .. t-h:
    layer_count  number of layers with a tie (persistence, multiplexity)
    log1p(CN)    common neighbours in the union graph (the walk-forward
                 formation baseline, script 08b)
    log1p(d_i) + log1p(d_j)  union degrees
Applied to the (edited) graph at t, it gives P_h [M, M] over the members
at t. Its response to an edit is what simple network dynamics predict:
the toggled dyad plus common-neighbour spillover onto nearby dyads. The
GNN's "excess over heuristic" is the part of an effect this model does
not produce.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import torch
from scipy.optimize import minimize

from gnn_forecast.diagnostic_v3 import MultiplexTemporalDataset, member_indices
from gnn_forecast.tie_outcomes import layer_adjacency, union_adjacency


def dyad_features(adj_layers: Dict[str, np.ndarray], mem: np.ndarray) -> np.ndarray:
    """[M, M, 3] features over members from layer adjacencies [N, N]."""
    n = next(iter(adj_layers.values())).shape[0]
    cnt = np.zeros((n, n), dtype=np.float64)
    for A in adj_layers.values():
        cnt += A
    U = (cnt > 0).astype(np.float64)
    Um = U[np.ix_(mem, mem)]
    cn = Um @ Um
    deg = Um.sum(1)
    ld = np.log1p(deg)
    return np.stack([cnt[np.ix_(mem, mem)], np.log1p(cn), ld[:, None] + ld[None, :]], axis=-1)


def _fit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    Xa = np.column_stack([np.ones(len(X)), X])
    mu, sd = Xa.mean(0), Xa.std(0); mu[0], sd[0] = 0.0, 1.0; sd[sd == 0] = 1.0
    Xs = (Xa - mu) / sd

    def nll(w):
        eta = Xs @ w
        return float(np.sum(np.logaddexp(0.0, eta) - y * eta)) + 1e-4 * float(w[1:] @ w[1:])

    def grad(w):
        r = 1.0 / (1.0 + np.exp(-(Xs @ w))) - y
        g = Xs.T @ r; g[1:] += 2e-4 * w[1:]
        return g

    w = minimize(nll, np.zeros(Xs.shape[1]), jac=grad, method="BFGS").x
    # back to raw-feature coefficients: eta = w0' + sum w_k' x_k
    wr = w / sd
    wr[0] = w[0] - float((w[1:] * mu[1:] / sd[1:]).sum())
    return wr


class HeuristicTieModel:
    def __init__(self, dataset: MultiplexTemporalDataset, horizons: Sequence[int],
                 lookback: int = 15):
        self.t = dataset.years[-1]
        self.members = np.asarray(sorted(member_indices(dataset, self.t)))
        self.coef: Dict[int, np.ndarray] = {}
        # Audit fix: only layers observed in EVERY year of [t-lookback, t], so
        # a layer that ends early does not look like mass dissolution and
        # layer_count means the same thing in training and prediction.
        yrs = [y for y in dataset.years if y >= self.t - lookback]
        self.layers = [ln for ln in dataset.layer_names
                       if all(dataset.snapshots[y].layer_mask.get(ln, False) for y in yrs)]
        if not self.layers:
            raise ValueError("no layer is observed throughout the heuristic training window")
        adj = {y: {k: v for k, v in layer_adjacency(dataset, y).items() if k in self.layers}
               for y in yrs}
        for h in horizons:
            Xs, ys = [], []
            for y in range(self.t - lookback, self.t - h + 1):
                if y not in adj or (y + h) not in adj or not adj[y]:
                    continue
                mem = np.asarray(sorted(set(member_indices(dataset, y))
                                        & set(member_indices(dataset, y + h))))
                F = dyad_features(adj[y], mem)
                U = union_adjacency(adj[y + h], dataset.num_nodes)[np.ix_(mem, mem)]
                iu = np.triu_indices(len(mem), 1)
                Xs.append(F[iu]); ys.append(U[iu])
            if not Xs:
                raise ValueError(f"no training years for horizon {h}")
            self.coef[h] = _fit(np.concatenate(Xs), np.concatenate(ys))

    def predict(self, adj_layers_t: Dict[str, np.ndarray], h: int) -> torch.Tensor:
        """P [M, M] (zero diagonal) over members at t from a graph at t."""
        F = dyad_features({k: v for k, v in adj_layers_t.items() if k in self.layers}, self.members)
        w = self.coef[h]
        P = 1.0 / (1.0 + np.exp(-(w[0] + F @ w[1:])))
        np.fill_diagonal(P, 0.0)
        return torch.as_tensor(P, dtype=torch.float64)


def predict_many(model: HeuristicTieModel, adj_layers_t: Dict[str, np.ndarray],
                 horizons: Sequence[int]) -> torch.Tensor:
    """[len(horizons), M, M]; dyad features computed once."""
    F = dyad_features({k: v for k, v in adj_layers_t.items() if k in model.layers}, model.members)
    out = []
    for h in horizons:
        w = model.coef[h]
        P = 1.0 / (1.0 + np.exp(-(w[0] + F @ w[1:])))
        np.fill_diagonal(P, 0.0)
        out.append(P)
    return torch.as_tensor(np.stack(out), dtype=torch.float64)


def apply_edits_adj(adj_t: Dict[str, np.ndarray], edits) -> Dict[str, np.ndarray]:
    """Copy of the layer adjacencies at t with edits (layer, a, b, op) applied."""
    out = {k: v.copy() for k, v in adj_t.items()}
    for ln, a, b, op in edits:
        if ln not in out:
            continue
        val = 1.0 if op == "add" else 0.0
        out[ln][a, b] = val; out[ln][b, a] = val
    return out
