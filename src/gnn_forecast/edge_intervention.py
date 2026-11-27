"""Multi-focal edge-intervention machinery for the R-GCN pipeline.

Counterpart to `feature_intervention.py` (which perturbs node features).
This module sweeps over (partner, layer, operation) edge perturbations,
re-encodes the perturbed graph at the same frozen R-GCN encoder weights,
and reports per-focal embeddedness deltas for an arbitrary set of focal
countries.

Why a new module instead of generalizing isolation_analysis.py? The old
isolation_analysis.dual_focal_simulation depends on MultiplexTemporalGNN
(the deprecated per-layer GCN + attention encoder). The new pipeline uses
HeterogeneousEncoder (R-GCN). Rather than touch a working file that
serves the old pipeline, we mirror the design here against the new
encoder. Both can coexist.

Design principles:
  - Long-form output: one row per (partner, layer, operation, focal).
    This makes pairwise wedge computation a pure DataFrame operation
    downstream and avoids the wide-format combinatorial explosion you
    get when adding focals.
  - Headline perturbation (2026-11-27 fix): toggle ONE named
    focal-partner dyad in one layer, both directions. The k-edge
    partner perturbation is kept only as a robustness mode, with random
    (seeded) targets instead of lowest-ccode targets.
  - Frozen encoder. Same weights for baseline and counterfactual passes.
  - No temporal head. Operates on year-of-perturbation embeddings only.
    Once we train the GRU on R-GCN embeddings, a sister function will
    extend this to forecasted-year deltas.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from gnn_forecast.heterogeneous_model import HeterogeneousEncoder
from gnn_forecast.diagnostic_v3 import MultiplexTemporalDataset
from gnn_forecast.node_features import NodeFeatureSet
from gnn_forecast.counterfactual import (
    USA_CCODE, CHN_CCODE, RUS_CCODE, IND_CCODE, FOUR_FOCAL_CCODES,
    MAJOR_POWER_CCODES,
)

SEED = 123


# ---------------------------------------------------------------
# Embeddedness metrics (compact reimplementation for new pipeline)
# ---------------------------------------------------------------

def _embeddedness_for_focals(
    emb: torch.Tensor,
    focal_indices: List[int],
    major_power_indices: List[int],
    knn_k: int = 5,
    members: Optional[List[int]] = None,
) -> Dict[int, Dict[str, float]]:
    """Centroid distance, mean cosine, mean distance to majors, kNN density
    for each focal. Returns {focal_idx: {metric_name: value}}.

    2026-11-27: if `members` (COW-member node indices that year) is given,
    the centroid, the cosine average and the kNN pool are computed over
    members only, so states outside the system do not move the reference.
    """
    n = emb.size(0)
    ref_idx = (torch.arange(n, device=emb.device) if members is None
               else torch.as_tensor(list(members), dtype=torch.long, device=emb.device))
    ref = emb[ref_idx]
    centroid = ref.mean(dim=0, keepdim=True)
    centroid_dist = torch.linalg.vector_norm(emb - centroid, dim=1)  # [N]

    norm = torch.linalg.vector_norm(emb, dim=1, keepdim=True).clamp_min(1e-8)
    unit = emb / norm
    cos_to_ref = unit @ unit[ref_idx].T               # [N, R]
    is_ref = torch.zeros(n, dtype=torch.bool, device=emb.device)
    is_ref[ref_idx] = True
    self_in_ref = is_ref.float()                       # subtract self-similarity (=1)
    denom = (ref_idx.numel() - self_in_ref).clamp_min(1.0)
    mean_cos = (cos_to_ref.sum(dim=1) - self_in_ref) / denom

    if major_power_indices:
        mp_emb = emb[major_power_indices]
        diff = emb.unsqueeze(1) - mp_emb.unsqueeze(0)
        mp_dist = torch.linalg.vector_norm(diff, dim=2).mean(dim=1)
    else:
        mp_dist = torch.zeros(n, device=emb.device)

    pairwise = torch.cdist(emb, ref)                  # [N, R]
    pairwise[ref_idx, torch.arange(ref_idx.numel(), device=emb.device)] = float("inf")
    kk = max(1, min(knn_k, ref_idx.numel() - 1))
    knn_vals, _ = pairwise.topk(kk, dim=1, largest=False)
    knn_density = knn_vals.mean(dim=1)

    out: Dict[int, Dict[str, float]] = {}
    for idx in focal_indices:
        out[idx] = {
            "centroid_distance": float(centroid_dist[idx].item()),
            "mean_cosine": float(mean_cos[idx].item()),
            "major_power_distance": float(mp_dist[idx].item()),
            "knn_density": float(knn_density[idx].item()),
        }
    return out


# ---------------------------------------------------------------
# Edge perturbation primitives
# ---------------------------------------------------------------
#
# Fix 2026-11-27. Edge lists are now stored in BOTH directions (see
# diagnostic_v3.symmetrize_edge_index), so every primitive here works at
# the level of the undirected dyad {i, j} and always adds or removes both
# directed rows together.
#
# Headline estimand ("dyad" mode): toggle ONE named tie, focal-partner,
# in one layer. If the tie exists it is removed, otherwise it is added.
# The previous code instead added/removed k ties around the partner,
# choosing targets by node index (i.e. by ccode order), so "USA-Japan
# defensive remove" never touched the USA-Japan tie.
#
# Robustness ("partner_k" mode): add or remove k of the partner's ties,
# with targets drawn at random from a seeded generator (seed 123).


class NoOpInterventionError(ValueError):
    """Raised when a requested edge intervention would change nothing
    (tie state already matches, or the layer has no data that year).
    Scripts catch this specifically, so real config errors still raise."""


def dyad_mask(ei: torch.LongTensor, i: int, j: int) -> torch.BoolTensor:
    """Boolean mask over the columns of ei that encode the dyad {i, j}."""
    if ei.numel() == 0:
        return torch.zeros(0, dtype=torch.bool, device=ei.device)
    return ((ei[0] == i) & (ei[1] == j)) | ((ei[0] == j) & (ei[1] == i))


def dyad_exists(ei: torch.LongTensor, i: int, j: int) -> bool:
    return bool(dyad_mask(ei, i, j).any().item()) if ei.numel() > 0 else False


def neighbours(ei: torch.LongTensor, i: int) -> List[int]:
    """Sorted unique neighbours of node i (either column)."""
    if ei.numel() == 0:
        return []
    a = ei[1, ei[0] == i].cpu().tolist()
    b = ei[0, ei[1] == i].cpu().tolist()
    return sorted((set(a) | set(b)) - {i})


def unique_dyad_degree(ei: torch.LongTensor, num_nodes: int) -> np.ndarray:
    """Degree per node counting each undirected dyad once, whether ei is
    one-way or mirrored."""
    deg = np.zeros(num_nodes, dtype=np.int64)
    if ei.numel() == 0:
        return deg
    a = ei[0].cpu().numpy()
    b = ei[1].cpu().numpy()
    keep = a != b
    lo = np.minimum(a[keep], b[keep])
    hi = np.maximum(a[keep], b[keep])
    pairs = np.unique(np.stack([lo, hi], axis=1), axis=0)
    np.add.at(deg, pairs[:, 0], 1)
    np.add.at(deg, pairs[:, 1], 1)
    return deg


def _clone_layers(edge_indices, edge_weights, device):
    mod_ei = {ln: edge_indices[ln].clone().to(device) for ln in edge_indices}
    mod_ew = {ln: edge_weights[ln].clone().to(device) for ln in edge_weights}
    return mod_ei, mod_ew


def _drop_dyads(ei, ew, pairs: List[Tuple[int, int]], device):
    keep = torch.ones(ei.size(1), dtype=torch.bool, device=device)
    for (i, j) in pairs:
        keep &= ~dyad_mask(ei, i, j)
    return ei[:, keep], ew[keep]


def _append_dyads(ei, ew, pairs: List[Tuple[int, int]], device, weight: float = 1.0):
    if not pairs:
        return ei, ew
    src = [i for i, j in pairs] + [j for i, j in pairs]
    tgt = [j for i, j in pairs] + [i for i, j in pairs]
    new_e = torch.tensor([src, tgt], dtype=torch.long, device=device)
    new_w = torch.full((len(src),), float(weight), device=device)
    if ei.numel() > 0:
        return torch.cat([ei, new_e], dim=1), torch.cat([ew, new_w])
    return new_e, new_w


def toggle_dyad(
    edge_indices: Dict[str, torch.LongTensor],
    edge_weights: Dict[str, torch.FloatTensor],
    layer_name: str,
    i: int,
    j: int,
    operation: str,
    device: torch.device,
) -> Tuple[Dict[str, torch.LongTensor], Dict[str, torch.FloatTensor], bool]:
    """Clone all layers; in `layer_name` add or remove the single dyad {i, j}
    in both directions.

    operation: "add", "remove", or "toggle" (remove if present, else add).
    Returns (mod_ei, mod_ew, changed). `changed` is False when the request
    is a no-op (adding a tie that exists, removing one that does not, or
    i == j); callers should skip or flag those rows.
    """
    mod_ei, mod_ew = _clone_layers(edge_indices, edge_weights, device)
    if layer_name not in mod_ei or i == j:
        return mod_ei, mod_ew, False
    ei_l, ew_l = mod_ei[layer_name], mod_ew[layer_name]
    present = dyad_exists(ei_l, i, j)
    if operation == "toggle":
        operation = "remove" if present else "add"
    if operation == "remove":
        if not present:
            return mod_ei, mod_ew, False
        mod_ei[layer_name], mod_ew[layer_name] = _drop_dyads(ei_l, ew_l, [(i, j)], device)
        return mod_ei, mod_ew, True
    if operation == "add":
        if present:
            return mod_ei, mod_ew, False
        mod_ei[layer_name], mod_ew[layer_name] = _append_dyads(ei_l, ew_l, [(i, j)], device)
        return mod_ei, mod_ew, True
    raise ValueError(f"operation must be add/remove/toggle, got {operation!r}")


def _modify_edges_symmetric(
    edge_indices: Dict[str, torch.LongTensor],
    edge_weights: Dict[str, torch.FloatTensor],
    layer_name: str,
    partner_idx: int,
    operation: str,
    k: int,
    num_nodes: int,
    device: torch.device,
    rng: Optional[np.random.Generator] = None,
    exclude: Optional[List[int]] = None,
) -> Tuple[Dict[str, torch.LongTensor], Dict[str, torch.FloatTensor]]:
    """ROBUSTNESS primitive: add or remove k of partner_idx's dyads in
    `layer_name`, both directions, with RANDOM targets.

    add: link partner to k nodes drawn without replacement from the nodes
         it is not already tied to (excluding itself and `exclude`).
    remove: drop k dyads drawn without replacement from partner's ties.

    rng defaults to np.random.default_rng(SEED). Signature is kept
    compatible with the pre-fix version; the old version picked the
    lowest-index targets, which is what this replaces.
    """
    if rng is None:
        rng = np.random.default_rng(SEED)
    mod_ei, mod_ew = _clone_layers(edge_indices, edge_weights, device)
    if layer_name not in mod_ei or k <= 0:
        return mod_ei, mod_ew
    ei_l, ew_l = mod_ei[layer_name], mod_ew[layer_name]
    nbrs = neighbours(ei_l, partner_idx)
    excl = set(exclude or [])

    if operation == "remove":
        if not nbrs:
            return mod_ei, mod_ew
        pick = rng.choice(np.array(nbrs), size=min(k, len(nbrs)), replace=False)
        pairs = [(partner_idx, int(t)) for t in pick]
        mod_ei[layer_name], mod_ew[layer_name] = _drop_dyads(ei_l, ew_l, pairs, device)
    elif operation == "add":
        nbr_set = set(nbrs)
        pool = [n for n in range(num_nodes)
                if n != partner_idx and n not in nbr_set and n not in excl]
        if not pool:
            return mod_ei, mod_ew
        pick = rng.choice(np.array(pool), size=min(k, len(pool)), replace=False)
        pairs = [(partner_idx, int(t)) for t in pick]
        mod_ei[layer_name], mod_ew[layer_name] = _append_dyads(ei_l, ew_l, pairs, device)
    else:
        raise ValueError(f"operation must be add/remove, got {operation!r}")
    return mod_ei, mod_ew


# ---------------------------------------------------------------
# Multi-focal edge sweep
# ---------------------------------------------------------------

def _metric_row(base_m, cf_m):
    return {
        "delta_centroid": cf_m["centroid_distance"] - base_m["centroid_distance"],
        "delta_cosine":   cf_m["mean_cosine"]        - base_m["mean_cosine"],
        "delta_mp_dist":  cf_m["major_power_distance"] - base_m["major_power_distance"],
        "delta_knn":      cf_m["knn_density"]         - base_m["knn_density"],
        "baseline_centroid": base_m["centroid_distance"],
        "cf_centroid":       cf_m["centroid_distance"],
        "baseline_cosine":   base_m["mean_cosine"],
        "cf_cosine":         cf_m["mean_cosine"],
    }


def multi_focal_edge_sweep(
    encoder: HeterogeneousEncoder,
    dataset: MultiplexTemporalDataset,
    feat_set: NodeFeatureSet,
    focal_ccodes: List[int] = FOUR_FOCAL_CCODES,
    partner_ccodes: Optional[List[int]] = None,
    layer_names: Optional[List[str]] = None,
    operations: Optional[List[str]] = None,
    focal_year: Optional[int] = None,
    symmetric_n_edges: int = 5,
    device: Optional[torch.device] = None,
    progress_every: int = 200,
    mode: str = "dyad",
    seed: int = SEED,
    toggle_focal_ccodes: Optional[List[int]] = None,
    target_seed: int = SEED,
    include_focal_focal: bool = True,
) -> pd.DataFrame:
    """Sweep edge perturbations and report per-focal deltas.

    mode="dyad" (headline, default): one perturbation per
        (toggle_focal, partner, layer). The single toggle_focal-partner
        tie is removed if present and added if absent; `operation`
        records which. Every focal's embeddedness is recorded under that
        same perturbation, so a wedge (delta_a - delta_b) compares two
        focals under an identical graph change.
    mode="partner_k" (robustness): one perturbation per
        (partner, layer, operation): k of the partner's ties are added or
        removed with random targets (seeded). toggle_focal_ccode = -1.

    Returns long-form rows keyed by (toggle_focal_ccode, partner_ccode,
    layer_name, operation, focal_ccode) with delta_* and baseline/cf
    columns. `n_dyads_changed` is 1 in dyad mode.

    toggle_focal_ccodes (dyad mode only): restrict which focals' ties are
    toggled (default: all focal_ccodes). Deltas are still recorded for
    every focal in focal_ccodes.

    Revised 2026-11-27 after audit:
      * default partners are COW members in focal_year (if known);
      * include_focal_focal: focal-focal ties (e.g. USA-CHN) are toggled
        once per unordered pair (toggle_focal = the smaller ccode);
      * focal_is_endpoint marks rows where the focal is one end of the
        toggled tie (direct effect) vs a bystander (indirect effect);
      * partner_k: random targets exclude every focal, and each job's
        targets come from its own generator seeded by (target_seed,
        partner, layer, op), so draws are identical across ensemble
        members and independent of job order;
      * centroid/cosine use members only; delta_emb_norm = ||z_cf - z_base||
        for the focal (direction-free size of the move).
    """
    if mode not in ("dyad", "partner_k"):
        raise ValueError(f"mode must be 'dyad' or 'partner_k', got {mode!r}")
    if device is None:
        device = next(encoder.parameters()).device
    encoder.eval()
    torch.manual_seed(seed)

    if focal_year is None:
        focal_year = dataset.years[-1]
    if layer_names is None:
        layer_names = list(dataset.layer_names)
    if operations is None:
        operations = ["add", "remove"]

    ccode_to_idx = dataset.ccode_to_idx
    for cc in focal_ccodes:
        if cc not in ccode_to_idx:
            raise ValueError(f"focal_ccode {cc} not in dataset node index")

    focal_indices = [ccode_to_idx[cc] for cc in focal_ccodes]
    focal_set = set(focal_ccodes)

    from gnn_forecast.diagnostic_v3 import member_indices
    members = member_indices(dataset, focal_year)
    member_cc = {dataset.idx_to_ccode[i] for i in members}
    if partner_ccodes is None:
        partner_ccodes = sorted(cc for cc in ccode_to_idx.keys()
                                if cc not in focal_set and cc in member_cc)

    major_power_indices = [
        ccode_to_idx[cc] for cc in MAJOR_POWER_CCODES if cc in ccode_to_idx
    ]
    layer_pos = {ln: i for i, ln in enumerate(dataset.layer_names)}
    op_code = {"add": 1, "remove": 2}

    snap = dataset.snapshots[focal_year]
    nf = feat_set.by_year[focal_year].to(device)
    base_ei = {k: v.to(device) for k, v in snap.edge_indices.items()}
    base_ew = {k: v.to(device) for k, v in snap.edge_weights.items()}

    with torch.no_grad():
        base_emb = encoder(nf, base_ei, base_ew, snap.layer_mask)
    baseline_metrics = _embeddedness_for_focals(
        base_emb, focal_indices, major_power_indices, members=members,
    )

    # Build the perturbation list up front so progress counts are exact.
    jobs = []  # (toggle_focal_ccode, partner_ccode, layer_name, op)
    active_layers = [ln for ln in layer_names if snap.layer_mask.get(ln, False)]
    if mode == "dyad":
        tf_list = focal_ccodes if toggle_focal_ccodes is None else toggle_focal_ccodes
        for tf_cc in tf_list:
            if tf_cc not in ccode_to_idx:
                raise ValueError(f"toggle_focal_ccode {tf_cc} not in dataset")
            tf_idx = ccode_to_idx[tf_cc]
            plist = list(partner_ccodes)
            if include_focal_focal:
                # each focal-focal dyad once: skip only if the other focal
                # also toggles and will cover the pair (re-audit 2026-11-27)
                plist += [f for f in focal_ccodes
                          if f != tf_cc and f not in plist
                          and (f > tf_cc or f not in tf_list)]
            for partner_ccode in plist:
                if partner_ccode == tf_cc:
                    continue
                p_idx = ccode_to_idx[partner_ccode]
                for ln in active_layers:
                    op = "remove" if dyad_exists(base_ei[ln], tf_idx, p_idx) else "add"
                    if op in operations:
                        jobs.append((tf_cc, partner_ccode, ln, op))
    else:
        for partner_ccode in partner_ccodes:
            for ln in active_layers:
                for op in operations:
                    jobs.append((-1, partner_ccode, ln, op))

    # partner_k random targets: never focals, never non-members that year
    member_set = set(int(m) for m in members) if members is not None else set(range(dataset.num_nodes))
    excl_targets = list(focal_indices) + [i for i in range(dataset.num_nodes) if i not in member_set]

    rows: List[Dict] = []
    print(f"[multi-focal:{mode}] {len(jobs)} perturbations over "
          f"{len(focal_ccodes)} focals at year {focal_year}")

    for done, (tf_cc, partner_ccode, ln, op) in enumerate(jobs, start=1):
        p_idx = ccode_to_idx[partner_ccode]
        if mode == "dyad":
            mod_ei, mod_ew, changed = toggle_dyad(
                base_ei, base_ew, ln, ccode_to_idx[tf_cc], p_idx, op, device,
            )
            if not changed:
                raise RuntimeError(f"dyad job {tf_cc}-{partner_ccode} {ln} {op} was a no-op")
            n_changed = 1
        else:
            job_rng = np.random.default_rng(
                [int(target_seed), int(partner_ccode), layer_pos.get(ln, 0), op_code[op]])
            mod_ei, mod_ew = _modify_edges_symmetric(
                base_ei, base_ew, ln, p_idx, op, symmetric_n_edges,
                dataset.num_nodes, device, rng=job_rng, exclude=excl_targets,
            )
            n_changed = abs(
                int(unique_dyad_degree(mod_ei[ln], dataset.num_nodes)[p_idx])
                - int(unique_dyad_degree(base_ei[ln], dataset.num_nodes)[p_idx])
            )
        with torch.no_grad():
            cf_emb = encoder(nf, mod_ei, mod_ew, snap.layer_mask)
        cf_metrics = _embeddedness_for_focals(
            cf_emb, focal_indices, major_power_indices, members=members,
        )
        move = torch.linalg.vector_norm(cf_emb - base_emb, dim=1)
        for focal_ccode, focal_idx in zip(focal_ccodes, focal_indices):
            row = {
                "mode": mode,
                "toggle_focal_ccode": tf_cc,
                "partner_ccode": partner_ccode,
                "layer_name": ln,
                "operation": op,
                "n_dyads_changed": n_changed,
                "focal_ccode": focal_ccode,
                "focal_idx": focal_idx,
                "focal_is_endpoint": int(focal_ccode in (tf_cc, partner_ccode)),
                "delta_emb_norm": float(move[focal_idx].item()),
            }
            row.update(_metric_row(baseline_metrics[focal_idx], cf_metrics[focal_idx]))
            rows.append(row)
        if done % progress_every == 0:
            print(f"  ... {done}/{len(jobs)}")

    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# Pairwise wedges
# ---------------------------------------------------------------

def pairwise_wedges(
    long_df: pd.DataFrame,
    metric: str = "delta_centroid",
) -> pd.DataFrame:
    """Given a long-form sweep DataFrame, compute wedges
    (delta_focal_a - delta_focal_b) for every ordered pair of focals.

    Returns one row per (partner_ccode, layer_name, operation,
    focal_a_ccode, focal_b_ccode) with the wedge value. For a 4-focal
    set this is C(4, 2) = 6 unordered pairs * 2 orderings = 12 rows
    per perturbation; we keep both orderings so callers can sort by
    signed wedge in either direction.
    """
    focal_ccodes = sorted(long_df["focal_ccode"].unique().tolist())
    out_rows: List[Dict] = []
    # toggle_focal_ccode identifies the perturbation in dyad mode
    # (fix 2026-11-27); old sweep files lack it, so treat it as -1.
    if "toggle_focal_ccode" not in long_df.columns:
        long_df = long_df.assign(toggle_focal_ccode=-1)

    for (tf, partner, layer, op), grp in long_df.groupby(
        ["toggle_focal_ccode", "partner_ccode", "layer_name", "operation"]
    ):
        if grp["focal_ccode"].duplicated().any():
            raise ValueError("duplicate focal rows within one perturbation; "
                             "pass one seed at a time to pairwise_wedges")
        deltas = dict(zip(grp["focal_ccode"], grp[metric]))
        for a in focal_ccodes:
            for b in focal_ccodes:
                if a == b:
                    continue
                out_rows.append({
                    "toggle_focal_ccode": tf,
                    # 1 if a or b is an endpoint of the toggled tie (direct
                    # effect on one side); 0 if both are bystanders.
                    "wedge_involves_endpoint": int(tf in (a, b) or partner in (a, b)),
                    "partner_ccode": partner,
                    "layer_name":    layer,
                    "operation":     op,
                    "focal_a_ccode": a,
                    "focal_b_ccode": b,
                    "metric":        metric,
                    f"delta_{a}":    deltas.get(a, np.nan),
                    f"delta_{b}":    deltas.get(b, np.nan),
                    "wedge":         deltas.get(a, np.nan) - deltas.get(b, np.nan),
                })
    return pd.DataFrame(out_rows)
