"""Diagnostic v3 — sparse strategic-alignment layers + stratified-negatives AUC.

What changed from v2 (2026-05-07 plan):

  1. **Layer subsetting.** Only the sparse, strategically-meaningful layers
     are loaded: defensive alliances, offensive alliances, DCA, FTA,
     PTA-goods, customs unions, EIA. Trade and IGO (near-fully-connected)
     are explicitly excluded — those layers caused link prediction to be
     measurement-degenerate in v2 (every random "negative" was a true
     positive).

  2. **Stratified-negatives AUC.** When evaluating link AUC, negative
     pairs are sampled ONLY from the set of pairs that are NOT in any
     positive edge. Previously we sampled random pairs, which on dense
     layers produced AUC values stuck at 0.5000 regardless of model
     quality (the negative class was contaminated with positives).

  3. **Tie filtering.** Layer files are loaded in full-panel form
     (tie=0 for non-edges, tie=1 for edges). We filter to tie==1 before
     building edge_index tensors so the message-passing graph is sparse.

This module is self-contained — it loads layers directly from the
data/processed CSVs without going through multiplex_data.discover_layers.
That keeps multiplex_data.py untouched while we test the architecture
hypothesis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .heterogeneous_model import (
    HeterogeneousEncoder,
    HeterogeneousEncoderConfig,
)
from .multiplex_data import (
    MultiplexSnapshot,
    MultiplexTemporalDataset,
    compute_degree_features,
)
from .training_v2 import infonce_loss

SEED = 123

# Sparse strategic layers we want to use. Each canonical layer maps to an
# ordered list of EXACT file names (fix 2026-11-27). The previous version
# matched substrings and took the first hit, so "defensive_alliances" and
# "offensive_alliances" both loaded layer_alliances_defensive_offensive_
# undirected.csv and the model saw one alliance layer twice. Candidates are
# tried in order; the first that exists is used. The combined ATOP file is
# deliberately NOT a fallback for either alliance layer.
STRATEGIC_LAYER_FILES = {
    "defensive_alliances": ["layer_defensive_alliances.csv"],
    "offensive_alliances": ["layer_offensive_alliances.csv"],
    "dca":   ["layer_dca_undirected.csv"],
    "fta":   ["layer_fta_undirected.csv"],
    "pta":   ["layer_pta_services_undirected.csv"],
    "cu":    ["layer_cu_undirected.csv"],
    "eia":   ["layer_eia_undirected.csv"],
}
# Backwards-compatible alias (some callers import the old name).
STRATEGIC_LAYER_PATTERNS = STRATEGIC_LAYER_FILES
# Layers loaded when the caller does not ask for a subset. These are the
# six layers the 2026-05 Roar runs actually used ("eia" had no file).
DEFAULT_LAYERS = ["defensive_alliances", "offensive_alliances", "dca",
                  "fta", "pta", "cu"]


# ---------------------------------------------------------------
# Sparse layer loading
# ---------------------------------------------------------------

def _load_sparse_layer(path: Path) -> pd.DataFrame:
    """Read a layer CSV and filter to tie==1 rows (edges only)."""
    df = pd.read_csv(path)
    # Normalize column names like the existing loader
    rename = {}
    for c in df.columns:
        cl = c.lower().strip()
        if cl == "year":
            rename[c] = "year"
        elif cl in ("source_ccode", "ccode1", "src", "source"):
            rename[c] = "source_ccode"
        elif cl in ("target_ccode", "ccode2", "dst", "target"):
            rename[c] = "target_ccode"
        elif cl in ("tie", "value", "weight", "value_raw"):
            rename[c] = "tie"
    df = df.rename(columns=rename)
    required = ["year", "source_ccode", "target_ccode", "tie"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing} in {path}")
    df = df[required].copy()
    df["year"] = df["year"].astype(int)
    df["source_ccode"] = df["source_ccode"].astype(int)
    df["target_ccode"] = df["target_ccode"].astype(int)
    df["tie"] = df["tie"].astype(float)
    df = df[df["tie"] > 0].reset_index(drop=True)
    return df


def discover_sparse_layers(
    data_dir: Path,
    requested: Optional[List[str]] = None,
    strict: bool = True,
    legacy_alliance_file: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Find and load the sparse strategic layer CSVs in data_dir.

    `requested` lists the canonical layer names to look for (a subset of
    STRATEGIC_LAYER_FILES keys). Defaults to all of them.

    Matching is by exact file name (see STRATEGIC_LAYER_FILES). If
    `strict` is True, a requested layer with no file raises; otherwise it
    is skipped with a printed warning. Two canonical layers resolving to
    the same file raises.

    legacy_alliance_file=True reproduces the PRE-FIX behaviour (both
    alliance layers read layer_alliances_defensive_offensive_undirected.csv).
    Use it only to score the May 2026 encoders for a "before" comparison.
    """
    files_map = {k: list(v) for k, v in STRATEGIC_LAYER_FILES.items()}
    if legacy_alliance_file:
        legacy = "layer_alliances_defensive_offensive_undirected.csv"
        files_map["defensive_alliances"] = [legacy]
        files_map["offensive_alliances"] = [legacy]
    if requested is None:
        requested = list(DEFAULT_LAYERS)

    layers: Dict[str, pd.DataFrame] = {}
    used_files: Dict[str, str] = {}
    print(f"  Looking for {len(requested)} layers in {data_dir}")

    for layer_name in requested:
        if layer_name not in files_map:
            raise KeyError(f"Unknown layer {layer_name!r}; "
                           f"known: {sorted(files_map)}")
        match = None
        for fname in files_map[layer_name]:
            candidate = data_dir / fname
            if candidate.is_file():
                match = candidate
                break
        if match is None:
            msg = (f"{layer_name}: none of {files_map[layer_name]} "
                   f"found in {data_dir}")
            if strict:
                raise FileNotFoundError(msg)
            print(f"    SKIP {msg}")
            continue
        if match.name in used_files and not legacy_alliance_file:
            raise ValueError(
                f"Layers {used_files[match.name]!r} and {layer_name!r} both "
                f"resolve to {match.name}; refusing to load a duplicated layer."
            )
        used_files[match.name] = layer_name
        df = _load_sparse_layer(match)
        layers[layer_name] = df
        print(f"    {layer_name}: {match.name} -> {len(df):,} positive ties, "
              f"years {df['year'].min()}-{df['year'].max()}")
    return layers


def symmetrize_edge_index(
    src: np.ndarray,
    tgt: np.ndarray,
    weights: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return an undirected edge list holding both (i, j) and (j, i).

    Input layers are stored once per dyad (source_ccode < target_ccode in
    the processed CSVs). The R-GCN aggregates messages along col -> row
    only, so without mirroring a node hears only from neighbours that
    happen to sit in the other column. Self-loops are dropped. Duplicate
    dyads keep the max weight. Output is sorted by (src, tgt) so it is
    deterministic.
    """
    src = np.asarray(src, dtype=np.int64)
    tgt = np.asarray(tgt, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float32)
    keep = src != tgt
    src, tgt, weights = src[keep], tgt[keep], weights[keep]
    lo = np.minimum(src, tgt)
    hi = np.maximum(src, tgt)
    dyad = pd.DataFrame({"lo": lo, "hi": hi, "w": weights})
    dyad = dyad.groupby(["lo", "hi"], as_index=False)["w"].max()
    s_all = np.concatenate([dyad["lo"].values, dyad["hi"].values])
    t_all = np.concatenate([dyad["hi"].values, dyad["lo"].values])
    w_all = np.concatenate([dyad["w"].values, dyad["w"].values]).astype(np.float32)
    order = np.lexsort((t_all, s_all))
    return s_all[order], t_all[order], w_all[order]


def build_sparse_dataset(
    layer_dfs: Dict[str, pd.DataFrame],
    year_range: Optional[Tuple[int, int]] = None,
    symmetrize: bool = True,
) -> MultiplexTemporalDataset:
    """Build a MultiplexTemporalDataset from sparse layer DataFrames.

    Self-contained — doesn't go through multiplex_data.build_multiplex_dataset
    so we can keep that file untouched.
    """
    # Universe of countries
    all_ccodes: set[int] = set()
    for df in layer_dfs.values():
        all_ccodes |= set(df["source_ccode"].unique())
        all_ccodes |= set(df["target_ccode"].unique())
    sorted_ccodes = sorted(all_ccodes)
    ccode_to_idx = {cc: i for i, cc in enumerate(sorted_ccodes)}
    idx_to_ccode = {i: cc for cc, i in ccode_to_idx.items()}
    num_nodes = len(ccode_to_idx)
    nodes_df = pd.DataFrame({"ccode": sorted_ccodes})

    # Year set
    all_years: set[int] = set()
    for df in layer_dfs.values():
        all_years |= set(df["year"].unique())
    if year_range is not None:
        years = sorted(y for y in range(year_range[0], year_range[1] + 1)
                       if y in all_years)
    else:
        years = sorted(all_years)

    layer_names = list(layer_dfs.keys())
    snapshots: Dict[int, MultiplexSnapshot] = {}
    for year in years:
        edge_indices: Dict[str, torch.LongTensor] = {}
        edge_weights: Dict[str, torch.FloatTensor] = {}
        one_way_ei: Dict[str, torch.LongTensor] = {}
        one_way_ew: Dict[str, torch.FloatTensor] = {}
        layer_mask: Dict[str, bool] = {}
        for ln in layer_names:
            df = layer_dfs[ln]
            year_df = df[df["year"] == year]
            if len(year_df) == 0:
                edge_indices[ln] = torch.zeros(2, 0, dtype=torch.long)
                edge_weights[ln] = torch.zeros(0)
                layer_mask[ln] = False
                continue
            src = year_df["source_ccode"].map(ccode_to_idx)
            tgt = year_df["target_ccode"].map(ccode_to_idx)
            valid = src.notna() & tgt.notna()
            src = src[valid].astype(int).values
            tgt = tgt[valid].astype(int).values
            weights = year_df["tie"][valid.values].astype(np.float32).values
            if len(src) == 0:
                edge_indices[ln] = torch.zeros(2, 0, dtype=torch.long)
                edge_weights[ln] = torch.zeros(0)
                layer_mask[ln] = False
                continue
            # Degree features are computed from the ONE-WAY list (one row
            # per dyad), because compute_degree_features already credits
            # both endpoints. Computing them after mirroring would double
            # every degree.
            one_way_ei[ln] = torch.tensor(np.stack([src, tgt], axis=0),
                                          dtype=torch.long)
            one_way_ew[ln] = torch.tensor(weights, dtype=torch.float32)
            if symmetrize:
                s2, t2, w2 = symmetrize_edge_index(src, tgt, weights)
            else:  # pre-fix behaviour, for "before" comparisons only
                s2, t2, w2 = src, tgt, weights
            edge_indices[ln] = torch.tensor(np.stack([s2, t2], axis=0),
                                             dtype=torch.long)
            edge_weights[ln] = torch.tensor(w2, dtype=torch.float32)
            layer_mask[ln] = True

        node_features = compute_degree_features(
            {ln: one_way_ei.get(ln, edge_indices[ln]) for ln in layer_names},
            {ln: one_way_ew.get(ln, edge_weights[ln]) for ln in layer_names},
            layer_mask, num_nodes, layer_names,
        )
        snapshots[year] = MultiplexSnapshot(
            year=year, num_nodes=num_nodes,
            edge_indices=edge_indices, edge_weights=edge_weights,
            layer_mask=layer_mask, node_features=node_features,
        )

    return MultiplexTemporalDataset(
        years=years, num_nodes=num_nodes, layer_names=layer_names,
        ccode_to_idx=ccode_to_idx, idx_to_ccode=idx_to_ccode,
        snapshots=snapshots, nodes_df=nodes_df,
    )


# ---------------------------------------------------------------
# Stratified-negatives AUC
# ---------------------------------------------------------------

def stratified_link_auc(
    emb: torch.Tensor,
    edge_index: torch.LongTensor,
    num_nodes: int,
    n_neg: int = 1000,
    seed: int = SEED,
) -> float:
    """AUC of inner-product scores at distinguishing positives from
    sampled negatives that are guaranteed to NOT be in the positive set.
    Thin wrapper over stratified_link_auc_from_scores (2026-11-27) so
    that baselines in scripts/08b can be scored on the exact same
    positive/negative sample.
    """
    if edge_index.numel() == 0:
        return 0.5
    scores = (emb @ emb.T).detach().cpu()
    return stratified_link_auc_from_scores(scores, edge_index.cpu(), num_nodes,
                                           n_neg=n_neg, seed=seed)


def sample_auc_pairs(
    edge_index: torch.LongTensor,
    num_nodes: int,
    n_neg: int = 1000,
    seed: int = SEED,
):
    """Draw the (positive, negative) pairs used by the stratified AUC.

    Deterministic given (edge_index, num_nodes, n_neg, seed). Returns
    (pos_src, pos_tgt, neg_src, neg_tgt) or None if the graph is too
    dense to draw >= 10 negatives. Positives are a random subset of the
    columns of edge_index (both directions present once edges are
    mirrored); negatives exclude every positive pair and self-loops.
    """
    if edge_index.numel() == 0:
        return None
    g = torch.Generator().manual_seed(seed)
    mask = torch.zeros(num_nodes, num_nodes, dtype=torch.bool)
    mask[edge_index[0], edge_index[1]] = True
    mask[edge_index[1], edge_index[0]] = True
    over_n = max(n_neg * 8, 5000)
    src_cand = torch.randint(0, num_nodes, (over_n,), generator=g)
    tgt_cand = torch.randint(0, num_nodes, (over_n,), generator=g)
    keep = (src_cand != tgt_cand) & ~mask[src_cand, tgt_cand]
    neg_src = src_cand[keep][:n_neg]
    neg_tgt = tgt_cand[keep][:n_neg]
    if neg_src.numel() < 10:
        return None
    src, tgt = edge_index[0], edge_index[1]
    n_pos = min(len(src), neg_src.numel())
    perm = torch.randperm(len(src), generator=g)[:n_pos]
    return src[perm], tgt[perm], neg_src[:n_pos], neg_tgt[:n_pos]


def stratified_link_auc_from_scores(
    scores: torch.Tensor,
    edge_index: torch.LongTensor,
    num_nodes: int,
    n_neg: int = 1000,
    seed: int = SEED,
) -> float:
    """Stratified-negatives AUC for an arbitrary [N, N] score matrix.

    Ties are handled with average ranks (Mann-Whitney with 0.5 credit
    for ties). The pre-2026-11-27 implementation broke ties by argsort
    order, which is harmless for continuous embedding scores but would
    bias AUC for discrete baseline scores (persistence = 0/1).
    """
    from scipy.stats import rankdata
    pairs = sample_auc_pairs(edge_index, num_nodes, n_neg=n_neg, seed=seed)
    if pairs is None:
        return 0.5
    ps, pt, ns, nt = pairs
    scores = torch.as_tensor(scores)
    pos_scores = scores[ps, pt].detach().cpu().numpy().astype(np.float64)
    neg_scores = scores[ns, nt].detach().cpu().numpy().astype(np.float64)
    n_p, n_n = len(pos_scores), len(neg_scores)
    if n_p == 0 or n_n == 0:
        return 0.5
    ranks = rankdata(np.concatenate([pos_scores, neg_scores]), method="average")
    return float((ranks[:n_p].sum() - n_p * (n_p + 1) / 2) / (n_p * n_n))


def _merge_edge_indices(snapshot: MultiplexSnapshot, device: torch.device) -> torch.LongTensor:
    """Merge edges from all available layers into one edge_index for link loss."""
    parts = []
    for ln, available in snapshot.layer_mask.items():
        if available and ln in snapshot.edge_indices and snapshot.edge_indices[ln].numel() > 0:
            parts.append(snapshot.edge_indices[ln].to(device))
    if not parts:
        return torch.zeros(2, 0, dtype=torch.long, device=device)
    return torch.cat(parts, dim=1)


# ---------------------------------------------------------------
# v3 hypothesis test: R-GCN + sparse strategic layers + InfoNCE
# ---------------------------------------------------------------

@dataclass
class V3Result:
    name: str
    layer_set: List[str]
    final_link_auc: float
    final_mean_norm: float
    n_epochs_run: int
    loss_history: List[float]
    auc_history: List[float]
    notes: str
    # Early-stopping artifacts (added 2026-05-08): the best-AUC checkpoint
    # is the encoder state we recommend using for downstream interventions.
    best_link_auc: float = 0.0
    best_epoch: int = 0
    best_mean_norm: float = 0.0


def run_v3_diagnostic(
    dataset: MultiplexTemporalDataset,
    node_features_by_year: Dict[int, torch.Tensor],
    raw_feat_dim: int,
    num_epochs: int = 200,
    learning_rate: float = 1e-3,
    hidden_dim: int = 64,
    emb_dim: int = 32,
    identity_dim: int = 16,
    num_neg_per_pos: int = 10,
    temperature: float = 0.5,
    seed: int = SEED,
    device: Optional[torch.device] = None,
    encoder_state_path: Optional[str] = None,
) -> V3Result:
    """Train R-GCN + InfoNCE on the sparse strategic-alignment dataset,
    evaluate with stratified-negatives AUC.

    If `encoder_state_path` is provided, save the best-AUC encoder
    state_dict to that path along with the encoder config (sufficient to
    rebuild the encoder for downstream feature/edge interventions and
    GRU training).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    enc_cfg = HeterogeneousEncoderConfig(
        relation_names=list(dataset.layer_names),
        raw_feat_dim=raw_feat_dim,
        identity_dim=identity_dim,
        hidden_dim=hidden_dim,
        emb_dim=emb_dim,
        dropout=0.2,
    )
    encoder = HeterogeneousEncoder(dataset.num_nodes, enc_cfg).to(device)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=learning_rate, weight_decay=1e-5)

    train_years = list(dataset.years)
    print(f"[v3] training on {len(train_years)} years, "
          f"{dataset.num_nodes} nodes, layers={dataset.layer_names}")

    loss_history: List[float] = []
    auc_history: List[float] = []

    # Early-stopping bookkeeping: track the encoder state at the epoch with
    # the best stratified AUC. We don't terminate training early -- we just
    # remember which weights to restore at the end. This is "best-model-by-
    # validation-AUC" rather than true early stopping with patience.
    best_auc: float = -1.0
    best_epoch: int = 0
    best_mean_norm: float = 0.0
    best_state: Dict[str, torch.Tensor] = {
        k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()
    }

    for epoch in range(num_epochs):
        encoder.train()
        epoch_loss = 0.0
        n_batches = 0
        for year in train_years:
            snap = dataset.snapshots[year]
            nf = node_features_by_year[year].to(device)
            ei = {k: v.to(device) for k, v in snap.edge_indices.items()}
            ew = {k: v.to(device) for k, v in snap.edge_weights.items()}
            merged = _merge_edge_indices(snap, device)
            if merged.numel() == 0:
                continue
            emb = encoder(nf, ei, ew, snap.layer_mask)
            loss = infonce_loss(emb, merged, num_neg_per_pos, temperature)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())
            n_batches += 1
        avg = epoch_loss / max(n_batches, 1)
        loss_history.append(avg)

        # Evaluate stratified-negatives AUC on the most recent year
        encoder.eval()
        with torch.no_grad():
            year = train_years[-1]
            snap = dataset.snapshots[year]
            nf = node_features_by_year[year].to(device)
            ei = {k: v.to(device) for k, v in snap.edge_indices.items()}
            ew = {k: v.to(device) for k, v in snap.edge_weights.items()}
            emb = encoder(nf, ei, ew, snap.layer_mask)
            merged = _merge_edge_indices(snap, device)
            auc = stratified_link_auc(emb, merged, dataset.num_nodes)
            mean_norm = float(emb.norm(dim=1).mean().cpu())
        auc_history.append(auc)

        # Track the best-so-far checkpoint
        if auc > best_auc:
            best_auc = auc
            best_epoch = epoch + 1
            best_mean_norm = mean_norm
            best_state = {
                k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()
            }

        if (epoch + 1) % 25 == 0 or epoch == 0:
            print(f"  epoch {epoch+1}/{num_epochs} infonce={avg:.4f} "
                  f"strat_auc={auc:.4f} ||z||={mean_norm:.4f}")

    # Restore the best-AUC encoder state before returning, so downstream
    # consumers (counterfactual interventions, GRU training) get the best
    # available embeddings.
    encoder.load_state_dict(best_state)
    print(f"  [early-stop] restored encoder to epoch {best_epoch}/{num_epochs} "
          f"(best AUC = {best_auc:.4f}, final-epoch AUC = {auc_history[-1]:.4f})")

    # Optionally persist the trained encoder + config for downstream use
    # (counterfactual sweeps, GRU temporal head training, regime-shock
    # cascade analysis). The stored payload is self-sufficient: the
    # consumer can rebuild the encoder via HeterogeneousEncoder(num_nodes,
    # HeterogeneousEncoderConfig(**enc_cfg_dict)) and load the state_dict.
    if encoder_state_path is not None:
        from dataclasses import asdict
        torch.save({
            "encoder_state_dict": best_state,
            "encoder_config": asdict(enc_cfg),
            "num_nodes": dataset.num_nodes,
            "best_epoch": best_epoch,
            "best_link_auc": best_auc,
            "layer_names": list(dataset.layer_names),
            "ccode_to_idx": dataset.ccode_to_idx,
        }, encoder_state_path)
        print(f"  [save] encoder weights -> {encoder_state_path}")

    verdict = (
        "GOOD — sparse layers + stratified AUC + R-GCN learns structure."
        if best_auc > 0.7
        else "WEAK — improvement but not decisive."
        if best_auc > 0.55
        else "FAIL — even with all fixes, link prediction at chance."
    )
    return V3Result(
        name="v3_rgcn_sparse_layers_strat_auc",
        layer_set=list(dataset.layer_names),
        final_link_auc=auc_history[-1],
        final_mean_norm=mean_norm,
        n_epochs_run=num_epochs,
        loss_history=loss_history,
        auc_history=auc_history,
        notes=verdict,
        best_link_auc=best_auc,
        best_epoch=best_epoch,
        best_mean_norm=best_mean_norm,
    )
