"""Planted-feature-shock SBM validation for the R-GCN feature-intervention pipeline.

Mirrors the planted-wedge SBM validation in `simulation.py` (which validates
edge interventions on the old multiplex encoder), but for the new pipeline:
R-GCN encoder + feature-intervention machinery.

Validation question: when we shift a node's feature by k SDs, does the
encoder propagate that shock to the focal's k-hop neighborhood with
monotonically decaying magnitude in hop distance, and does the null
condition (no planted shift) show no propagation?

Workflow per replicate:
  1. Generate a 60-node, 3-block, 3-layer multiplex SBM with synthetic
     node features. Features are block-correlated so the encoder has
     real signal to learn.
  2. Train a small R-GCN on the SBM (~50 epochs of InfoNCE — fast).
  3. Pick a focal node from block 2. In the *planted* condition, shift
     its feature value by +3 SDs. In the *null* condition, leave it
     unchanged.
  4. Re-encode at frozen weights for both conditions.
  5. Compute per-hop cascade deltas (centroid distance shift + L2
     displacement), partitioned by k-hop graph distance from focal.
  6. Record: per-hop deltas, monotonic-decay check, max-hop magnitude.

Pass criteria:
  - Planted condition: hop-0 displacement > hop-1 > hop-2 > hop-3+
    (monotonic decay in expected magnitude).
  - Planted condition: hop-0 displacement is at least 3x larger than
    null condition's hop-0 displacement (effect size > noise floor).
  - Null condition: all hops show small (< 0.1) displacement.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from gnn_forecast.heterogeneous_model import (
    HeterogeneousEncoder, HeterogeneousEncoderConfig,
)
from gnn_forecast.diagnostic_v3 import (
    MultiplexTemporalDataset, MultiplexSnapshot, infonce_loss,
    _merge_edge_indices,
)
from gnn_forecast.feature_intervention import (
    apply_feature_intervention, encode_history, k_hop_partition,
    centroid_distance, FeatureInterventionConfig,
)
from gnn_forecast.node_features import NodeFeatureSet

SEED = 123


# ---------------------------------------------------------------
# SBM generator with synthetic node features
# ---------------------------------------------------------------

@dataclass
class SBMReplicate:
    """One synthetic SBM with assigned focal and feature configuration."""
    dataset: MultiplexTemporalDataset
    feat_set: NodeFeatureSet
    focal_idx: int
    focal_ccode: int
    block_assignment: Dict[int, int]


def generate_sbm_with_features(
    num_nodes: int = 60,
    num_years: int = 30,
    num_layers: int = 3,
    num_blocks: int = 3,
    intra_block: float = 0.30,
    inter_block: float = 0.05,
    num_features: int = 4,
    seed: int = SEED,
) -> SBMReplicate:
    """Build a multiplex SBM with block-correlated node features.

    Features are 4-dim per node: 2 block-correlated (informative) +
    2 random (noise). Block-correlated dims have mean = block_id and
    SD = 1, so blocks are linearly separable in feature space.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    # Block assignment
    block_size = num_nodes // num_blocks
    block_assignment: Dict[int, int] = {}
    for i in range(num_nodes):
        b = min(i // block_size, num_blocks - 1)
        block_assignment[i] = b

    # ccode assignment: synthetic codes 1000+i, no special USA/China
    idx_to_ccode = {i: 1000 + i for i in range(num_nodes)}
    ccode_to_idx = {cc: idx for idx, cc in idx_to_ccode.items()}

    # Generate node features ONCE. Features are static across the SBM
    # lifetime (a country's regime type doesn't change year-by-year in
    # this synthetic). 2 block-correlated dims + 2 noise dims.
    feat = np.zeros((num_nodes, num_features), dtype=np.float32)
    for i in range(num_nodes):
        b = block_assignment[i]
        feat[i, 0] = b + rng.normal(0, 0.5)
        feat[i, 1] = b + rng.normal(0, 0.5)
        feat[i, 2] = rng.normal(0, 1.0)
        feat[i, 3] = rng.normal(0, 1.0)
    node_feat_t = torch.tensor(feat, dtype=torch.float32)

    # Per-year, per-layer adjacency
    layer_names = [f"layer_{l}" for l in range(num_layers)]
    base_year = 2000
    snapshots: Dict[int, MultiplexSnapshot] = {}

    for t in range(num_years):
        year = base_year + t
        edge_indices: Dict[str, torch.LongTensor] = {}
        edge_weights: Dict[str, torch.FloatTensor] = {}
        layer_mask: Dict[str, bool] = {}

        for l_idx, ln in enumerate(layer_names):
            intra = intra_block * (0.85 + 0.15 * (l_idx + 1) / num_layers)
            inter = inter_block * (0.85 + 0.15 * (l_idx + 1) / num_layers)

            edges_src: List[int] = []
            edges_tgt: List[int] = []
            for i in range(num_nodes):
                for j in range(i + 1, num_nodes):
                    p = intra if block_assignment[i] == block_assignment[j] else inter
                    if rng.random() < p:
                        edges_src.append(i); edges_tgt.append(j)
                        edges_src.append(j); edges_tgt.append(i)

            ei = (
                torch.tensor([edges_src, edges_tgt], dtype=torch.long)
                if edges_src else torch.zeros((2, 0), dtype=torch.long)
            )
            ew = torch.ones(ei.size(1)) if ei.numel() > 0 else torch.zeros(0)
            edge_indices[ln] = ei
            edge_weights[ln] = ew
            layer_mask[ln] = True

        snapshots[year] = MultiplexSnapshot(
            year=year,
            num_nodes=num_nodes,
            edge_indices=edge_indices,
            edge_weights=edge_weights,
            layer_mask=layer_mask,
            node_features=node_feat_t.clone(),
        )

    years = sorted(snapshots.keys())
    nodes_df = pd.DataFrame({
        "ccode": [idx_to_ccode[i] for i in range(num_nodes)],
        "block": [block_assignment[i] for i in range(num_nodes)],
    })

    dataset = MultiplexTemporalDataset(
        years=years, num_nodes=num_nodes, layer_names=layer_names,
        ccode_to_idx=ccode_to_idx, idx_to_ccode=idx_to_ccode,
        snapshots=snapshots, nodes_df=nodes_df,
    )

    # NodeFeatureSet — z-scored version of the same static feature panel
    feature_names = [f"f_{i}" for i in range(num_features)]
    means = feat.mean(axis=0)
    stds = feat.std(axis=0).clip(min=1e-6)
    feat_z = (feat - means) / stds
    feat_z_t = torch.tensor(feat_z, dtype=torch.float32)
    by_year_z = {y: feat_z_t.clone() for y in years}

    feat_set = NodeFeatureSet(
        feature_names=feature_names,
        num_features=num_features,
        by_year=by_year_z,
        feature_means=means,
        feature_stds=stds,
        raw_df=pd.DataFrame(),
    )

    # Pick a default focal from block 2 (mirrors the planted-wedge SBM)
    block2_indices = [i for i in range(num_nodes) if block_assignment[i] == 2]
    focal_idx = int(block2_indices[0])

    return SBMReplicate(
        dataset=dataset,
        feat_set=feat_set,
        focal_idx=focal_idx,
        focal_ccode=idx_to_ccode[focal_idx],
        block_assignment=block_assignment,
    )


# ---------------------------------------------------------------
# Train a small encoder on the SBM
# ---------------------------------------------------------------

def train_sbm_encoder(
    rep: SBMReplicate,
    num_epochs: int = 50,
    learning_rate: float = 1e-3,
    hidden_dim: int = 32,
    emb_dim: int = 16,
    identity_dim: int = 8,
    num_neg_per_pos: int = 10,
    temperature: float = 0.5,
    device: Optional[torch.device] = None,
) -> HeterogeneousEncoder:
    """Quick R-GCN training run on the SBM. Smaller than the empirical
    encoder (less data, simpler structure)."""
    if device is None:
        device = torch.device("cpu")
    cfg = HeterogeneousEncoderConfig(
        relation_names=list(rep.dataset.layer_names),
        raw_feat_dim=rep.feat_set.num_features,
        identity_dim=identity_dim,
        hidden_dim=hidden_dim,
        emb_dim=emb_dim,
        dropout=0.2,
    )
    encoder = HeterogeneousEncoder(rep.dataset.num_nodes, cfg).to(device)
    opt = torch.optim.Adam(encoder.parameters(), lr=learning_rate, weight_decay=1e-5)

    for epoch in range(num_epochs):
        encoder.train()
        for year in rep.dataset.years:
            snap = rep.dataset.snapshots[year]
            nf = rep.feat_set.by_year[year].to(device)
            ei = {k: v.to(device) for k, v in snap.edge_indices.items()}
            ew = {k: v.to(device) for k, v in snap.edge_weights.items()}
            merged = _merge_edge_indices(snap, device)
            if merged.numel() == 0:
                continue
            emb = encoder(nf, ei, ew, snap.layer_mask)
            loss = infonce_loss(emb, merged, num_neg_per_pos, temperature)
            opt.zero_grad()
            loss.backward()
            opt.step()
    encoder.eval()
    return encoder


# ---------------------------------------------------------------
# Single-replicate planted-shock test
# ---------------------------------------------------------------

@dataclass
class PlantedShockResult:
    replicate_id: int
    scenario: str  # "planted" or "null"
    focal_idx: int
    feature_name: str
    target_z_shift: float
    hop_0_displacement: float
    hop_1_mean_displacement: float
    hop_2_mean_displacement: float
    hop_3plus_mean_displacement: float
    hop_0_centroid_delta: float
    n_hop_1: int
    n_hop_2: int
    n_hop_3plus: int
    monotonic_decay: bool


def _planted_shift_to_raw(
    feat_set: NodeFeatureSet,
    feature_name: str,
    z_shift: float,
    focal_idx: int,
) -> float:
    """Convert a desired z-shift into the equivalent RAW value to pass
    to FeatureInterventionConfig (which expects raw units)."""
    fi = feat_set.feature_names.index(feature_name)
    mu = float(feat_set.feature_means[fi])
    sd = float(feat_set.feature_stds[fi])
    # Current raw value of the focal at any year (features are static here)
    any_year = next(iter(feat_set.by_year))
    cur_z = float(feat_set.by_year[any_year][focal_idx, fi].item())
    cur_raw = cur_z * sd + mu
    return cur_raw + z_shift * sd


def run_planted_shock_replicate(
    replicate_id: int,
    scenario: str,
    z_shift: float = 3.0,
    feature_name: str = "f_0",
    seed: int = SEED,
    num_epochs: int = 50,
) -> PlantedShockResult:
    """One SBM replicate. scenario in {"planted", "null"}.

    "planted": shift focal's f_0 by +z_shift SDs.
    "null": no shift (target_value_raw == current value, so no perturbation).
    """
    rep = generate_sbm_with_features(seed=seed)
    encoder = train_sbm_encoder(rep, num_epochs=num_epochs)

    if scenario == "planted":
        target_raw = _planted_shift_to_raw(
            rep.feat_set, feature_name, z_shift, rep.focal_idx,
        )
        actual_z_shift = z_shift
    elif scenario == "null":
        # No shift — target equals current value
        fi = rep.feat_set.feature_names.index(feature_name)
        any_year = next(iter(rep.feat_set.by_year))
        cur_z = float(rep.feat_set.by_year[any_year][rep.focal_idx, fi].item())
        target_raw = cur_z * float(rep.feat_set.feature_stds[fi]) \
                     + float(rep.feat_set.feature_means[fi])
        actual_z_shift = 0.0
    else:
        raise ValueError(f"unknown scenario: {scenario!r}")

    cfg = FeatureInterventionConfig(
        focal_ccode=rep.focal_ccode,
        feature_name=feature_name,
        target_value_raw=target_raw,
        year_range=(rep.dataset.years[0], rep.dataset.years[-1]),
        label=f"sbm_{scenario}_rep{replicate_id}",
    )

    # Re-encode under both conditions
    perturbed_features = apply_feature_intervention(rep.feat_set, rep.dataset, cfg)
    base_emb_by_year = encode_history(encoder, rep.dataset, rep.feat_set.by_year)
    cf_emb_by_year = encode_history(encoder, rep.dataset, perturbed_features)

    cascade_year = rep.dataset.years[-1]
    z_base = base_emb_by_year[cascade_year]
    z_cf = cf_emb_by_year[cascade_year]
    displacement = torch.linalg.vector_norm(z_cf - z_base, dim=1).numpy()
    cd_delta = (centroid_distance(z_cf) - centroid_distance(z_base)).numpy()

    partition = k_hop_partition(rep.dataset, rep.focal_idx, cascade_year, max_hop=3)

    def mean_or_zero(arr, idx):
        return float(np.mean(arr[idx])) if idx else 0.0

    hop_0_disp = float(displacement[rep.focal_idx])
    hop_1_disp = mean_or_zero(displacement, partition[1])
    hop_2_disp = mean_or_zero(displacement, partition[2])
    hop_3p_disp = mean_or_zero(displacement, partition[3])
    monotonic = hop_0_disp >= hop_1_disp >= hop_2_disp >= hop_3p_disp

    return PlantedShockResult(
        replicate_id=replicate_id,
        scenario=scenario,
        focal_idx=rep.focal_idx,
        feature_name=feature_name,
        target_z_shift=actual_z_shift,
        hop_0_displacement=hop_0_disp,
        hop_1_mean_displacement=hop_1_disp,
        hop_2_mean_displacement=hop_2_disp,
        hop_3plus_mean_displacement=hop_3p_disp,
        hop_0_centroid_delta=float(cd_delta[rep.focal_idx]),
        n_hop_1=len(partition[1]),
        n_hop_2=len(partition[2]),
        n_hop_3plus=len(partition[3]),
        monotonic_decay=monotonic,
    )


# ---------------------------------------------------------------
# Full study: R replicates each of {planted, null}
# ---------------------------------------------------------------

def run_planted_shock_study(
    n_replicates: int = 10,
    z_shift: float = 3.0,
    feature_name: str = "f_0",
    base_seed: int = SEED,
    num_epochs: int = 50,
) -> pd.DataFrame:
    """Run n_replicates each of planted and null. Returns long-form
    DataFrame ready for downstream aggregation."""
    rows = []
    for r in range(n_replicates):
        for scenario in ("planted", "null"):
            res = run_planted_shock_replicate(
                replicate_id=r,
                scenario=scenario,
                z_shift=z_shift,
                feature_name=feature_name,
                seed=base_seed + r,
                num_epochs=num_epochs,
            )
            rows.append({
                "replicate_id": res.replicate_id,
                "scenario": res.scenario,
                "focal_idx": res.focal_idx,
                "feature_name": res.feature_name,
                "target_z_shift": res.target_z_shift,
                "hop_0_displacement": res.hop_0_displacement,
                "hop_1_displacement": res.hop_1_mean_displacement,
                "hop_2_displacement": res.hop_2_mean_displacement,
                "hop_3plus_displacement": res.hop_3plus_mean_displacement,
                "hop_0_centroid_delta": res.hop_0_centroid_delta,
                "n_hop_1": res.n_hop_1,
                "n_hop_2": res.n_hop_2,
                "n_hop_3plus": res.n_hop_3plus,
                "monotonic_decay": res.monotonic_decay,
            })
            print(f"  rep {r:2d} {scenario:>7s}: "
                  f"hop-0={res.hop_0_displacement:.3f}, "
                  f"hop-1={res.hop_1_mean_displacement:.3f}, "
                  f"hop-2={res.hop_2_mean_displacement:.3f}, "
                  f"hop-3+={res.hop_3plus_mean_displacement:.3f}, "
                  f"monotonic={res.monotonic_decay}")
    return pd.DataFrame(rows)


# ===============================================================
# PLANTED-EDGE SBM (R-GCN edge intervention validation)
# Mirrors the design of the planted-shock SBM, but the planted
# treatment is an EDGE: focal_a gets k=12 extra ties to a partner
# node in one layer; the recovery test asks whether removing that
# partner's ties shows up in the top-K wedge ranking when we sweep
# all candidate (partner, layer, operation) perturbations.
# ===============================================================

@dataclass
class SBMPlantedEdge:
    """SBM with a planted BRIDGE tie (all weights 1). See
    generate_sbm_with_planted_edge."""
    dataset: MultiplexTemporalDataset
    feat_set: NodeFeatureSet
    focal_a_idx: int
    focal_b_idx: int
    focal_a_ccode: int
    focal_b_ccode: int
    partner_idx: int            # P: A's bridge to cluster C
    partner_ccode: int
    mirror_idx: int             # Q: B's bridge to cluster C
    mirror_ccode: int
    shared_idx: int             # S: tied to both A and B (control layer)
    shared_ccode: int
    planted_layer: str
    control_layer: str
    scenario: str               # "planted" (unique bridge) or "null" (redundant)
    n_redundant: int


def generate_sbm_with_planted_edge(
    num_nodes: int = 60,
    num_years: int = 30,
    num_layers: int = 3,
    num_blocks: int = 3,
    intra_block: float = 0.30,
    inter_block: float = 0.05,
    num_features: int = 4,
    null_scenario: bool = False,
    n_redundant: int = 4,
    seed: int = SEED,
    **_deprecated,
) -> SBMPlantedEdge:
    """Binary structural plant (redesigned 2026-11-27 after audit).

    Every weight is 1, as in the empirical layers. In the planted layer
    (layer 0), every year:
      * A = node 0 (block 0), B = first block-1 node; cluster C = block 2.
        A and B are never tied directly (A-B dropped in every layer).
      * Within-block-2 ties are dropped, then P (first block-2 node) and
        Q (second) are tied to every other block-2 node: C is a star
        around P and Q with low-degree leaves.
      * All layer-0 ties between C and blocks 0/1 are removed, then A-P and
        B-Q are added: P is A's ONLY bridge into C, Q is B's only bridge.
      * planted: as above, so removing A-P cuts A's 2-hop access to C.
      * null:    A (and B) are additionally tied to `n_redundant` other
        C nodes, each also made a hub of C, so A-P is one of several
        routes into C (2-hop reach loss of A-P = 0) and should be ordinary.
    In every other layer, all ties between C and blocks 0/1 and S's ties to
    the rest of C are cut, so A-P is A's only MULTIPLEX route into C.
    In the control layer (layer 1), S (third block-2 node) is tied to both
    A and B: toggling A-S and B-S should give wedges of opposite sign and
    similar size (a symmetry check, reported but not gated).
    The old weight-12 plant was dropped: it tested the encoder's response
    to edge weight, which the binary empirical layers never exercise.
    """
    rep = generate_sbm_with_features(
        num_nodes=num_nodes, num_years=num_years, num_layers=num_layers,
        num_blocks=num_blocks, intra_block=intra_block, inter_block=inter_block,
        num_features=num_features, seed=seed,
    )
    rng = np.random.default_rng(seed + 10_000)
    A = 0
    B = min(i for i in range(num_nodes) if rep.block_assignment[i] == 1)  # first block-1 node
    block2 = [i for i in range(num_nodes) if rep.block_assignment[i] == (num_blocks - 1)]
    P, Q, S = int(block2[0]), int(block2[1]), int(block2[2])
    C = [c for c in block2 if c not in (P, Q, S)]
    redundant_a = [int(x) for x in rng.choice(C, size=min(n_redundant, len(C)), replace=False)]
    redundant_b = [int(x) for x in rng.choice(C, size=min(n_redundant, len(C)), replace=False)]

    new_idx_to_ccode = {i: 1000 + i for i in range(num_nodes)}
    new_idx_to_ccode[A] = 2
    new_idx_to_ccode[B] = 710
    assert rep.block_assignment[A] == 0 and rep.block_assignment[B] == 1
    new_ccode_to_idx = {cc: idx for idx, cc in new_idx_to_ccode.items()}
    layer_names = rep.dataset.layer_names
    planted_layer, control_layer = layer_names[0], layer_names[1 % len(layer_names)]

    def _rebuild(ei, ew, drop_pairs, add_pairs):
        dyads = set()
        if ei.numel() > 0:
            for a, b in zip(ei[0].tolist(), ei[1].tolist()):
                if a != b:
                    dyads.add((min(a, b), max(a, b)))
        dyads -= {(min(a, b), max(a, b)) for a, b in drop_pairs}
        dyads |= {(min(a, b), max(a, b)) for a, b in add_pairs if a != b}
        d = sorted(dyads)
        if not d:
            return torch.zeros(2, 0, dtype=torch.long), torch.zeros(0)
        src = [a for a, b in d] + [b for a, b in d]
        tgt = [b for a, b in d] + [a for a, b in d]
        return torch.tensor([src, tgt], dtype=torch.long), torch.ones(len(src))

    for year in rep.dataset.years:
        snap = rep.dataset.snapshots[year]
        # C becomes a star around P and Q: drop all within-block-2 ties so
        # leaves have low degree. Without this, GCN normalisation
        # (1/sqrt(d_A d_P)) makes a tie to a dense-cluster hub one of A's
        # LEAST influential ties (checked with receptive_field_ground_truth).
        # Also drop every layer-0 tie between C and the other blocks, so in
        # the planted layer C is reachable ONLY through P (for A) and Q (B).
        others = [i for i in range(num_nodes) if i not in block2]
        drop = ([(o, c) for o in others for c in block2]
                + [(c1, c2) for i, c1 in enumerate(block2) for c2 in block2[i + 1:]]
                + [(A, B)])
        add = [(P, c) for c in block2] + [(Q, c) for c in block2] + [(A, P), (B, Q)]
        if null_scenario:
            # Redundant routes: each redundant partner is itself a hub of C,
            # so removing A-P leaves A's 2-hop reach into C intact.
            hubs = sorted(set(redundant_a) | set(redundant_b))
            add += [(h, c) for h in hubs for c in block2]
            add += [(A, h) for h in redundant_a] + [(B, h) for h in redundant_b]
        ei, ew = _rebuild(snap.edge_indices[planted_layer], snap.edge_weights[planted_layer], drop, add)
        snap.edge_indices[planted_layer], snap.edge_weights[planted_layer] = ei, ew
        # Multiplex bridge (re-audit 2026-11-27): in EVERY other layer, cut
        # all ties between C and blocks 0/1, and cut S's ties to the rest of
        # C, so A's only multiplex route into C is A-P. Otherwise A reached
        # 19-20 of 20 C nodes in the union graph after removing A-P.
        drop_other = ([(o, c) for o in others for c in block2]
                      + [(S, c) for c in block2 if c != S] + [(A, B)])
        for ln in layer_names:
            if ln == planted_layer:
                continue
            add_l = [(A, S), (B, S)] if ln == control_layer else []
            ei, ew = _rebuild(snap.edge_indices[ln], snap.edge_weights[ln], drop_other, add_l)
            snap.edge_indices[ln], snap.edge_weights[ln] = ei, ew

    dataset = MultiplexTemporalDataset(
        years=rep.dataset.years, num_nodes=num_nodes, layer_names=layer_names,
        ccode_to_idx=new_ccode_to_idx, idx_to_ccode=new_idx_to_ccode,
        snapshots=rep.dataset.snapshots,
        nodes_df=pd.DataFrame({
            "ccode": [new_idx_to_ccode[i] for i in range(num_nodes)],
            "block": [rep.block_assignment[i] for i in range(num_nodes)],
        }),
    )
    return SBMPlantedEdge(
        dataset=dataset, feat_set=rep.feat_set,
        focal_a_idx=A, focal_b_idx=int(B), focal_a_ccode=2, focal_b_ccode=710,
        partner_idx=P, partner_ccode=new_idx_to_ccode[P],
        mirror_idx=Q, mirror_ccode=new_idx_to_ccode[Q],
        shared_idx=S, shared_ccode=new_idx_to_ccode[S],
        planted_layer=planted_layer, control_layer=control_layer,
        scenario="null" if null_scenario else "planted",
        n_redundant=n_redundant if null_scenario else 0,
    )


def receptive_field_ground_truth(
    snap: MultiplexSnapshot, num_nodes: int, focal: int,
    ties: List[Tuple[str, int]],
) -> Dict[Tuple[str, int], float]:
    """Model-free importance of each of `focal`'s ties.

    M = I + sum_l D_l^-1/2 A_l D_l^-1/2 (one term per layer, like the
    R-GCN's per-relation normalised aggregation). Two message-passing
    layers reach row `focal` of M and M^2. Importance of tie (layer,
    partner) = L1 change in those two rows when the tie is removed.
    """
    def _norm_adj(ei, n):
        a = np.zeros((n, n))
        if ei.numel() > 0:
            a[ei[0].numpy(), ei[1].numpy()] = 1.0
        a = np.maximum(a, a.T)
        np.fill_diagonal(a, 0.0)
        d = a.sum(1)
        dinv = np.where(d > 0, 1.0 / np.sqrt(np.maximum(d, 1e-12)), 0.0)
        return dinv[:, None] * a * dinv[None, :]

    base = {ln: _norm_adj(ei, num_nodes) for ln, ei in snap.edge_indices.items()
            if snap.layer_mask.get(ln, False)}

    def _rows(mats):
        M = np.eye(num_nodes) + sum(mats.values())
        return M[focal], (M @ M)[focal]

    r1, r2 = _rows(base)
    out = {}
    for ln, j in ties:
        ei = snap.edge_indices[ln]
        keep = ~(((ei[0] == focal) & (ei[1] == j)) | ((ei[0] == j) & (ei[1] == focal)))
        mats = dict(base)
        mats[ln] = _norm_adj(ei[:, keep], num_nodes)
        q1, q2 = _rows(mats)
        out[(ln, j)] = float(np.abs(q1 - r1).sum() + np.abs(q2 - r2).sum())
    return out


def reach_ground_truth(
    snap: MultiplexSnapshot, num_nodes: int, focal: int,
    ties: List[Tuple[str, int]],
) -> Dict[Tuple[str, int], float]:
    """Structural importance: number of nodes that drop out of `focal`'s
    2-hop neighbourhood in the UNION (multiplex) graph when the tie is
    removed from its layer. A tie duplicated in another layer loses
    nothing. This is the 'unique access' notion the bridge plant is built
    to satisfy (G0). The L1 receptive-field score is reported alongside it;
    it is dominated by degree and so ranks a bridge to a hub low.
    """
    def _two_hop(eis):
        nb = {}
        for ei in eis:
            for a, b in zip(ei[0].tolist(), ei[1].tolist()):
                if a != b:
                    nb.setdefault(a, set()).add(b)
                    nb.setdefault(b, set()).add(a)
        one = nb.get(focal, set())
        two = set(one)
        for j in one:
            two |= nb.get(j, set())
        two.discard(focal)
        return two

    avail = {ln: ei for ln, ei in snap.edge_indices.items() if snap.layer_mask.get(ln, False)}
    base = len(_two_hop(avail.values()))
    out = {}
    for ln, j in ties:
        ei = avail[ln]
        keep = ~(((ei[0] == focal) & (ei[1] == j)) | ((ei[0] == j) & (ei[1] == focal)))
        mod = dict(avail)
        mod[ln] = ei[:, keep]
        out[(ln, j)] = float(base - len(_two_hop(mod.values())))
    return out


@dataclass
class PlantedEdgeRecoveryResult:
    replicate_id: int
    scenario: str
    n_candidates: int             # number of focal A's ties ranked
    rank_move: int                # rank of A-P by ||dz_A|| (headline)
    rank_centroid: int            # rank of A-P by |delta centroid_A| (paper metric)
    rank_wedge: int               # rank of A-P by |wedge A-B| on centroid
    rank_cosine: int              # rank of A-P by |delta mean_cosine_A|
    rank_gt: int                  # rank of A-P by 2-hop reach loss (G0 design check)
    reach_loss_ap: float          # nodes lost from A's union 2-hop set when A-P removed
    rank_gt_rf: int               # rank of A-P by L1 receptive-field change
    spearman_move_gt: float       # Spearman(||dz_A||, reach loss) over A's ties
    spearman_move_gt_rf: float    # Spearman(||dz_A||, L1 receptive-field change)
    mirror_rank_move: int         # rank of B-Q among B's ties by ||dz_B||
    mirror_sign_flip: int         # 1 if wedge(A-P) and wedge(B-Q) have opposite signs
    shared_wedge_ratio: float     # |wedge(A-S) + wedge(B-S)| / (|..|+|..|); ~0 = symmetric


def run_planted_edge_replicate(
    replicate_id: int,
    scenario: str,
    seed: int = SEED,
    num_epochs: int = 50,
    n_redundant: int = 4,
    **_deprecated,
) -> PlantedEdgeRecoveryResult:
    """One replicate: build the SBM, train the R-GCN, remove each of A's
    and B's ties one at a time (dyad toggles at the last year), and rank
    the planted bridge."""
    from scipy.stats import spearmanr
    from gnn_forecast.edge_intervention import multi_focal_edge_sweep, pairwise_wedges

    rep = generate_sbm_with_planted_edge(null_scenario=(scenario == "null"),
                                         n_redundant=n_redundant, seed=seed)
    encoder = train_sbm_encoder(rep, num_epochs=num_epochs)
    year = rep.dataset.years[-1]
    long_df = multi_focal_edge_sweep(
        encoder=encoder, dataset=rep.dataset, feat_set=rep.feat_set,
        focal_ccodes=[rep.focal_a_ccode, rep.focal_b_ccode],
        operations=["remove"], focal_year=year, mode="dyad", seed=seed,
        progress_every=10_000,
    )

    def _rank(df, col, partner, layer):
        """Pessimistic rank: 1 + number of ties scoring strictly higher,
        plus ties scoring equal (so a zero-tie in an all-zero column is
        ranked last, not first)."""
        k = df[col].abs().to_numpy()
        m = ((df["partner_ccode"] == partner) & (df["layer_name"] == layer)).to_numpy()
        if not m.any():
            raise RuntimeError(f"tie {partner}/{layer} missing from sweep; planting failed")
        v = k[np.flatnonzero(m)[0]]
        return int((k >= v).sum())

    A, B = rep.focal_a_ccode, rep.focal_b_ccode
    own_a = long_df[(long_df["toggle_focal_ccode"] == A) & (long_df["focal_ccode"] == A)]
    own_b = long_df[(long_df["toggle_focal_ccode"] == B) & (long_df["focal_ccode"] == B)]
    w = pairwise_wedges(long_df, metric="delta_centroid")
    w = w[(w["focal_a_ccode"] == A) & (w["focal_b_ccode"] == B)]
    w_a = w[w["toggle_focal_ccode"] == A]

    tie_keys = [(ln, rep.dataset.ccode_to_idx[pc]) for ln, pc in
                zip(own_a["layer_name"], own_a["partner_ccode"])]
    snap = rep.dataset.snapshots[year]
    gt = reach_ground_truth(snap, rep.dataset.num_nodes, rep.focal_a_idx, tie_keys)
    gt_rf = receptive_field_ground_truth(snap, rep.dataset.num_nodes, rep.focal_a_idx, tie_keys)
    own_a = own_a.assign(gt=[gt[k] for k in tie_keys], gt_rf=[gt_rf[k] for k in tie_keys])

    def _rho(col):
        if len(own_a) < 3 or own_a[col].nunique() < 2:
            return float("nan")
        return float(spearmanr(own_a["delta_emb_norm"], own_a[col]).statistic)
    rho, rho_rf = _rho("gt"), _rho("gt_rf")

    def _wedge(tf, partner, layer):
        r = w[(w["toggle_focal_ccode"] == tf) & (w["partner_ccode"] == partner)
              & (w["layer_name"] == layer)]
        return float(r["wedge"].iloc[0]) if len(r) else float("nan")

    w_ap = _wedge(A, rep.partner_ccode, rep.planted_layer)
    w_bq = _wedge(B, rep.mirror_ccode, rep.planted_layer)
    w_as = _wedge(A, rep.shared_ccode, rep.control_layer)
    w_bs = _wedge(B, rep.shared_ccode, rep.control_layer)
    denom = abs(w_as) + abs(w_bs)
    return PlantedEdgeRecoveryResult(
        replicate_id=replicate_id, scenario=scenario, n_candidates=len(own_a),
        rank_move=_rank(own_a, "delta_emb_norm", rep.partner_ccode, rep.planted_layer),
        rank_centroid=_rank(own_a, "delta_centroid", rep.partner_ccode, rep.planted_layer),
        rank_wedge=_rank(w_a, "wedge", rep.partner_ccode, rep.planted_layer),
        rank_cosine=_rank(own_a, "delta_cosine", rep.partner_ccode, rep.planted_layer),
        rank_gt=_rank(own_a, "gt", rep.partner_ccode, rep.planted_layer),
        reach_loss_ap=float(gt[(rep.planted_layer, rep.partner_idx)]),
        rank_gt_rf=_rank(own_a, "gt_rf", rep.partner_ccode, rep.planted_layer),
        spearman_move_gt=rho,
        spearman_move_gt_rf=rho_rf,
        mirror_rank_move=_rank(own_b, "delta_emb_norm", rep.mirror_ccode, rep.planted_layer),
        mirror_sign_flip=int(np.sign(w_ap) != np.sign(w_bq) and w_ap != 0 and w_bq != 0),
        shared_wedge_ratio=float(abs(w_as + w_bs) / denom) if denom > 0 else float("nan"),
    )


def run_planted_edge_study(
    n_replicates: int = 30,
    base_seed: int = SEED,
    num_epochs: int = 50,
    n_redundant: int = 4,
    **_deprecated,
) -> pd.DataFrame:
    """n_replicates each of planted and null; one row per replicate."""
    rows = []
    for r in range(n_replicates):
        for scenario in ("planted", "null"):
            res = run_planted_edge_replicate(r, scenario, seed=base_seed + r,
                                             num_epochs=num_epochs, n_redundant=n_redundant)
            row = dict(res.__dict__)
            n = max(res.n_candidates, 1)
            row["rank_pct_move"] = (res.rank_move - 0.5) / n
            row["rank_pct_centroid"] = (res.rank_centroid - 0.5) / n
            row["in_top_3_move"] = int(res.rank_move <= 3)
            row["in_top_3_centroid"] = int(res.rank_centroid <= 3)
            rows.append(row)
            print(f"  rep {r:2d} {scenario:>7s}: move rank {res.rank_move}/{res.n_candidates}, "
                  f"centroid rank {res.rank_centroid}, reach-GT rank {res.rank_gt}, "
                  f"RF-GT rank {res.rank_gt_rf}, rho(move,RF)={res.spearman_move_gt_rf:+.2f}")
    return pd.DataFrame(rows)
