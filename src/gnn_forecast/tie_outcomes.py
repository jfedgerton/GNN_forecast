"""Tie-probability outcomes for the isolation ranking (redesign part 2,
approved by Jared 2026-11-28). Replaces centroid distance, which reads a
hub's tie loss as MORE embedded (pilot 57770799; encoder hub check aa1e59c).

All outcomes are oriented so that HIGHER = MORE EMBEDDED. A change
delta = cf - base < 0 therefore means the edit ISOLATES the focal state.

Calibration
-----------
The decoder is an inner product trained with InfoNCE, so sigmoid(z_i.z_j/T)
is not a probability (on real data it saturates near 1 for every member
pair). We fit, on the BASELINE encoded year t,
    P(tie_ij) = logistic(a + b * (z_i.z_j) / s)
over all member pairs (s = SD of the baseline scores), once for the union
graph and once per layer. The fit is held fixed for edited and forecast
embeddings, so only the embeddings move.

Outcomes (per focal state f; members = COW members at t)
--------------------------------------------------------
  p_partners    PRIMARY. Mean P(tie) between f and its t-1 partners
                (union graph), EXCLUDING any partner whose dyad with f is
                toggled by the edit. Persistence predicts zero change, so
                any change is spillover onto f's untouched ties.
  exp_degree    A1. Sum_j P(tie_fj) over members j != f.
  exp_deg_pct   A2. Percentile of exp_degree among members (0-100).
  eig_cal       A3. Eigenvector centrality of f in the calibrated member
                graph, times sqrt(M).
  p_majors      A4. Mean P(tie) between f and the major powers and focal
                states (MAJORS), j != f.
  p_layer_<L>   A5. Mean layer-calibrated P(tie) between f and its t-1
                partners in layer L, excluding toggled partners.

Mechanical counterfactual
-------------------------
mechanical_P() sets the toggled dyads of the BASELINE probability matrix
to 0 (removal; union only when no other layer still holds the tie at t)
or 1 (addition) and changes nothing else. "Excess" = GNN delta minus the
delta of this mechanical counterfactual, i.e. the part of the effect
beyond the toggled tie itself (Jared's question, 2026-11-28).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import minimize

from gnn_forecast.diagnostic_v3 import MultiplexTemporalDataset, member_indices

# COW major powers in the 2010s plus the focal states.
MAJORS = (2, 200, 220, 255, 365, 710, 740, 750)
PRIMARY = "p_partners"
BASE_OUTCOMES = ["p_partners", "exp_degree", "exp_deg_pct", "eig_cal", "p_majors"]


def outcome_names(layers: Sequence[str]) -> List[str]:
    return BASE_OUTCOMES + [f"p_layer_{ln}" for ln in layers]


# ---------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------

@dataclass
class Logit1D:
    a: float
    b: float
    s: float

    def __call__(self, score: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.a + self.b * score / self.s)


def _fit_logit(score: np.ndarray, y: np.ndarray, s: float) -> Logit1D:
    x = score / s

    def nll(p):
        eta = p[0] + p[1] * x
        return float(np.sum(np.logaddexp(0.0, eta) - y * eta))

    def grad(p):
        r = 1.0 / (1.0 + np.exp(-(p[0] + p[1] * x))) - y
        return np.array([r.sum(), (r * x).sum()])

    p0 = np.array([np.log((y.mean() + 1e-6) / (1 - y.mean() + 1e-6)), 0.0])
    p = minimize(nll, p0, jac=grad, method="BFGS").x
    return Logit1D(float(p[0]), float(p[1]), float(s))


@dataclass
class Calibration:
    union: Logit1D
    layers: Dict[str, Logit1D] = field(default_factory=dict)
    auc_union: float = float("nan")


def layer_adjacency(dataset: MultiplexTemporalDataset, year: int) -> Dict[str, np.ndarray]:
    """{layer: symmetric 0/1 [N, N]} for layers with data in `year`."""
    n = dataset.num_nodes
    snap = dataset.snapshots[year]
    out = {}
    for ln in dataset.layer_names:
        if not snap.layer_mask.get(ln, False):
            continue
        A = np.zeros((n, n), dtype=np.float32)
        ei = snap.edge_indices[ln]
        if ei.numel():
            A[ei[0].numpy(), ei[1].numpy()] = 1.0
        A = np.maximum(A, A.T); np.fill_diagonal(A, 0.0)
        out[ln] = A
    return out


def union_adjacency(adj_layers: Dict[str, np.ndarray], n: int) -> np.ndarray:
    U = np.zeros((n, n), dtype=np.float32)
    for A in adj_layers.values():
        U = np.maximum(U, A)
    return U


def fit_calibration(z_t: torch.Tensor, dataset: MultiplexTemporalDataset,
                    members: Sequence[int]) -> Calibration:
    """Fit on the baseline encoded year t = dataset.years[-1]."""
    t = dataset.years[-1]
    mem = np.asarray(sorted(members))
    adj = layer_adjacency(dataset, t)
    U = union_adjacency(adj, dataset.num_nodes)
    zm = z_t[mem].double().numpy()
    S = zm @ zm.T
    iu = np.triu_indices(len(mem), 1)
    sc = S[iu]; s = float(sc.std()) or 1.0
    yu = U[np.ix_(mem, mem)][iu]
    cal = Calibration(union=_fit_logit(sc, yu, s))
    for ln, A in adj.items():
        yl = A[np.ix_(mem, mem)][iu]
        if yl.sum() > 0:
            cal.layers[ln] = _fit_logit(sc, yl, s)
    # in-sample AUC of the union fit (Mann-Whitney), reported only
    from scipy.stats import rankdata
    r = rankdata(sc); n1 = yu.sum(); n0 = len(yu) - n1
    if n1 > 0 and n0 > 0:
        cal.auc_union = float((r[yu == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return cal


# ---------------------------------------------------------------
# Probability matrices and outcomes
# ---------------------------------------------------------------

def prob_matrices(z: torch.Tensor, cal: Calibration, members: Sequence[int],
                  focal_pos: Sequence[int]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """z: [..., N, D]. Returns P_union [..., M, M] over MEMBERS (sorted, zero
    diagonal) and {layer: [..., F, M]}, the layer-calibrated rows of the
    focal states only (memory: per-layer outcomes need only those rows)."""
    mem = torch.as_tensor(sorted(members), dtype=torch.long)
    zm = z.index_select(-2, mem).double()
    S = zm @ zm.transpose(-1, -2)
    eye = torch.eye(len(mem), dtype=torch.bool)
    Pu = cal.union(S).masked_fill(eye, 0.0)
    fp = torch.as_tensor(list(focal_pos), dtype=torch.long)
    Sf = S.index_select(-2, fp)
    selfm = torch.zeros(len(fp), len(mem), dtype=torch.bool)
    selfm[torch.arange(len(fp)), fp] = True
    Pl = {ln: f(Sf).masked_fill(selfm, 0.0) for ln, f in cal.layers.items()}
    return Pu, Pl


@dataclass
class OutcomeSpec:
    """Fixed per run. Indices are positions in the sorted member list."""
    members: List[int]
    focal_pos: List[int]                       # [F]
    partners: torch.Tensor                      # [F, M] bool, union t-1 partners
    partners_layer: Dict[str, torch.Tensor]     # {L: [F, M] bool}
    majors: torch.Tensor                        # [F, M] bool
    layers: List[str]


def build_spec(dataset: MultiplexTemporalDataset, focal_idx: Sequence[int],
               cal: Calibration, partner_year: Optional[int] = None) -> OutcomeSpec:
    t = dataset.years[-1]
    py = partner_year if partner_year is not None else dataset.years[-2]
    members = sorted(member_indices(dataset, t))
    pos = {m: q for q, m in enumerate(members)}
    missing = [f for f in focal_idx if f not in pos]
    if missing:
        raise ValueError(f"focal nodes not members at t={t}: {missing}")
    fpos = [pos[f] for f in focal_idx]
    mem = np.asarray(members)
    adj = layer_adjacency(dataset, py)
    U = union_adjacency(adj, dataset.num_nodes)[np.ix_(mem, mem)]
    partners = torch.as_tensor(U[fpos] > 0)
    pl = {ln: torch.as_tensor(A[np.ix_(mem, mem)][fpos] > 0)
          for ln, A in adj.items() if ln in cal.layers}
    maj_pos = [pos[dataset.ccode_to_idx[c]] for c in MAJORS
               if c in dataset.ccode_to_idx and dataset.ccode_to_idx[c] in pos]
    majors = torch.zeros(len(fpos), len(members), dtype=torch.bool)
    for q, fp in enumerate(fpos):
        for mp in maj_pos:
            if mp != fp:
                majors[q, mp] = True
    return OutcomeSpec(members, fpos, partners, pl, majors, sorted(pl))


def _masked_mean(P_f: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(P_f.dtype)
    den = m.sum(-1)
    return torch.where(den > 0, (P_f * m).sum(-1) / den.clamp(min=1), torch.full_like(den, float("nan")))


def _eigvec(P: torch.Tensor, iters: int = 100) -> torch.Tensor:
    """Batched power iteration on symmetric non-negative [..., M, M]."""
    M = P.size(-1)
    v = torch.full(P.shape[:-1], 1.0 / np.sqrt(M), dtype=P.dtype)
    for _ in range(iters):
        v2 = (P @ v.unsqueeze(-1)).squeeze(-1)
        v2 = v2 / torch.linalg.vector_norm(v2, dim=-1, keepdim=True).clamp(min=1e-12)
        if torch.allclose(v2, v, atol=1e-10):
            v = v2; break
        v = v2
    return v


def outcomes_from_P(Pu: torch.Tensor, Pl: Dict[str, torch.Tensor], spec: OutcomeSpec,
                    exclude: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
    """Pu: [..., M, M]; Pl: {layer: [..., F, M]} focal rows. exclude: optional bool [..., F, M] of partners to
    drop from p_partners and p_layer_* (toggled dyads). Returns
    {outcome: [..., F]}."""
    fp = torch.as_tensor(spec.focal_pos, dtype=torch.long)
    Pf = Pu.index_select(-2, fp)                                   # [..., F, M]
    part = spec.partners
    if exclude is not None:
        part = part & ~exclude
    out = {"p_partners": _masked_mean(Pf, part)}
    deg_all = Pu.sum(-1)                                           # [..., M]
    deg_f = deg_all.index_select(-1, fp)                           # [..., F]
    out["exp_degree"] = deg_f
    out["exp_deg_pct"] = (deg_all.unsqueeze(-2) < deg_f.unsqueeze(-1)).to(Pu.dtype).mean(-1) * 100
    v = _eigvec(Pu)
    out["eig_cal"] = v.index_select(-1, fp) * np.sqrt(Pu.size(-1))
    out["p_majors"] = _masked_mean(Pf, spec.majors)
    for ln in spec.layers:
        pl = spec.partners_layer[ln]
        if exclude is not None:
            pl = pl & ~exclude
        if ln not in Pl:      # e.g. the heuristic baseline has no layer model
            out[f"p_layer_{ln}"] = torch.full_like(deg_f, float("nan"))
            continue
        out[f"p_layer_{ln}"] = _masked_mean(Pl[ln], pl)
    return out


def partner_outcomes(Pu: torch.Tensor, Pl: Dict[str, torch.Tensor], spec: OutcomeSpec,
                     exclude: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
    """Only the outcomes that depend on the exclusion mask (p_partners,
    p_layer_*); cheap, for re-scoring a shared baseline per candidate."""
    fp = torch.as_tensor(spec.focal_pos, dtype=torch.long)
    part = spec.partners if exclude is None else spec.partners & ~exclude
    out = {"p_partners": _masked_mean(Pu.index_select(-2, fp), part)}
    for ln in spec.layers:
        pl = spec.partners_layer[ln] if exclude is None else spec.partners_layer[ln] & ~exclude
        if ln not in Pl:
            out[f"p_layer_{ln}"] = torch.full(out["p_partners"].shape, float("nan"), dtype=Pu.dtype)
        else:
            out[f"p_layer_{ln}"] = _masked_mean(Pl[ln], pl)
    return out


# ---------------------------------------------------------------
# Edits: exclusion masks and the mechanical counterfactual
# ---------------------------------------------------------------

def toggled_partner_mask(edits: Iterable[Tuple[str, int, int, str]], spec: OutcomeSpec,
                         focal_idx: Sequence[int]) -> torch.Tensor:
    """[F, M] bool: partners of each focal state whose dyad is toggled
    (any layer, either op). Node ids are dataset indices."""
    pos = {m: q for q, m in enumerate(spec.members)}
    ex = torch.zeros(len(focal_idx), len(spec.members), dtype=torch.bool)
    for _, a, b, _ in edits:
        for q, f in enumerate(focal_idx):
            if a == f and b in pos:
                ex[q, pos[b]] = True
            elif b == f and a in pos:
                ex[q, pos[a]] = True
    return ex


def mechanical_P(Pu: torch.Tensor, Pl: Dict[str, torch.Tensor],
                 edits: Iterable[Tuple[str, int, int, str]], spec: OutcomeSpec,
                 adj_t: Dict[str, np.ndarray]
                 ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Baseline P with only the toggled dyads changed (see module doc).
    Pu: [..., M, M], Pl: {layer: [..., F, M]} baseline. adj_t: layer
    adjacency at t [N, N]. Node ids in edits are dataset indices."""
    pos = {m: q for q, m in enumerate(spec.members)}
    fpos = list(spec.focal_pos)
    Pu = Pu.clone(); Pl = {k: v.clone() for k, v in Pl.items()}
    removed = {}
    for ln, a, b, op in edits:
        if a not in pos or b not in pos:
            continue
        i, j = pos[a], pos[b]
        val = 0.0 if op == "remove" else 1.0
        if ln in Pl:
            for q, fp in enumerate(fpos):
                if fp == i:
                    Pl[ln][..., q, j] = val
                elif fp == j:
                    Pl[ln][..., q, i] = val
        if op == "add":
            Pu[..., i, j] = 1.0; Pu[..., j, i] = 1.0
        else:
            removed.setdefault((min(a, b), max(a, b)), set()).add(ln)
    for (a, b), lns in removed.items():
        still = any(A[a, b] > 0 for ln, A in adj_t.items() if ln not in lns)
        if not still:
            i, j = pos[a], pos[b]
            Pu[..., i, j] = 0.0; Pu[..., j, i] = 0.0
    return Pu, Pl
