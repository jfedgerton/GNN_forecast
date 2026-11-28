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
LAYER_BUILD_SCRIPT = {
    "defensive_alliances": "Rscript scripts/03b_export_alliance_layers.R",
    "offensive_alliances": "Rscript scripts/03b_export_alliance_layers.R",
    "dca": "python scripts/05_convert_kinne_dca.py",
    "fta": "Rscript scripts/04_export_usitc_gravity_layers.R",
    "pta": "Rscript scripts/04_export_usitc_gravity_layers.R",
    "cu": "Rscript scripts/04_export_usitc_gravity_layers.R",
}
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
    # Coverage is recorded BEFORE zeros are dropped (GPT audit P1-2): a year
    # with rows that are all zero is an OBSERVED empty graph, not a gap.
    observed_years = set(int(y) for y in df["year"].unique())
    df = df[df["tie"] > 0].reset_index(drop=True)
    df.attrs["observed_years"] = observed_years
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
                   f"found in {data_dir}. Build it with: "
                   f"{LAYER_BUILD_SCRIPT.get(layer_name, 'see scripts/03-05')}")
            if strict:
                raise FileNotFoundError(msg)
            print(f"    SKIP {msg}")
            continue
        if match.name in used_files and not (
            legacy_alliance_file
            and match.name == "layer_alliances_defensive_offensive_undirected.csv"
        ):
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


def filter_layer_to_cow(df: pd.DataFrame, cow_set: set) -> pd.DataFrame:
    """Keep rows whose source and target are COW members in that year.
    Vectorised replacement (2026-11-27) for the per-row list comprehension
    duplicated across scripts; same result."""
    idx = pd.MultiIndex.from_tuples(list(cow_set), names=["ccode", "year"])
    src = pd.MultiIndex.from_arrays([df["source_ccode"].astype(int), df["year"].astype(int)])
    tgt = pd.MultiIndex.from_arrays([df["target_ccode"].astype(int), df["year"].astype(int)])
    keep = src.isin(idx) & tgt.isin(idx)
    out = df[keep].reset_index(drop=True)
    out.attrs = dict(df.attrs)   # carry observed_years explicitly
    return out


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
    cow_set: Optional[set] = None,
    include_all_members: bool = True,
) -> MultiplexTemporalDataset:
    """Build a MultiplexTemporalDataset from sparse layer DataFrames.

    Self-contained — doesn't go through multiplex_data.build_multiplex_dataset
    so we can keep that file untouched.
    """
    # Universe of countries. Decision 2026-11-28 (Jared): when cow_set is
    # given, every COW member in the year range is a node, including states
    # that are never tied in any layer, so isolates count in the members-only
    # centroid and as AUC negatives. include_all_members=False restores the
    # old ever-tied universe (for scoring pre-2026-11-28 encoders only).
    all_ccodes: set[int] = set()
    for df in layer_dfs.values():
        all_ccodes |= set(int(c) for c in df["source_ccode"].unique())
        all_ccodes |= set(int(c) for c in df["target_ccode"].unique())
    if cow_set is not None and include_all_members:
        lo_y = year_range[0] if year_range is not None else -10**9
        hi_y = year_range[1] if year_range is not None else 10**9
        all_ccodes |= {int(c) for (c, y) in cow_set if lo_y <= int(y) <= hi_y}
    sorted_ccodes = sorted(all_ccodes)
    ccode_to_idx = {cc: i for i, cc in enumerate(sorted_ccodes)}
    idx_to_ccode = {i: cc for cc, i in ccode_to_idx.items()}
    num_nodes = len(ccode_to_idx)
    nodes_df = pd.DataFrame({"ccode": sorted_ccodes})

    # Year set
    all_years: set[int] = set()
    observed: Dict[str, set] = {}
    for ln_, df in layer_dfs.items():
        obs = df.attrs.get("observed_years")
        # Without recorded coverage (positive-only file or old caller), fall
        # back to years that have at least one positive tie.
        observed[ln_] = set(int(y) for y in (obs if obs is not None else df["year"].unique()))
        all_years |= set(int(y) for y in df["year"].unique())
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
                # observed but empty -> available (an empty graph); absent -> gap
                layer_mask[ln] = year in observed[ln]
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
                layer_mask[ln] = year in observed[ln]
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

    members_by_year = None
    if cow_set is not None:
        members_by_year = {
            y: [i for i in range(num_nodes) if (idx_to_ccode[i], y) in cow_set]
            for y in years
        }
    return MultiplexTemporalDataset(
        years=years, num_nodes=num_nodes, layer_names=layer_names,
        ccode_to_idx=ccode_to_idx, idx_to_ccode=idx_to_ccode,
        snapshots=snapshots, nodes_df=nodes_df,
        members_by_year=members_by_year,
    )


def member_indices(dataset: MultiplexTemporalDataset, year: int) -> List[int]:
    """COW-member node indices for `year` (all nodes if unknown). Years past
    the last observed year (forecast years) use the last observed year."""
    mby = getattr(dataset, "members_by_year", None)
    if not mby:
        return list(range(dataset.num_nodes))
    if year in mby:
        return list(mby[year])
    past = [y for y in mby if y <= year]
    y = max(past) if past else min(mby)
    return list(mby[y])


def member_mask(dataset: MultiplexTemporalDataset, years: List[int]) -> torch.BoolTensor:
    """Boolean [N] mask: True if the node is a member in EVERY year listed."""
    m = torch.ones(dataset.num_nodes, dtype=torch.bool)
    for y in years:
        mm = torch.zeros(dataset.num_nodes, dtype=torch.bool)
        mm[member_indices(dataset, y)] = True
        m &= mm
    return m


# ---------------------------------------------------------------
# Stratified-negatives AUC
# ---------------------------------------------------------------

def unique_dyads(edge_index: torch.LongTensor) -> torch.LongTensor:
    """Unique undirected dyads (lo, hi) from a possibly mirrored and
    multi-layer edge list; self-loops dropped. Shape [2, D], sorted."""
    if edge_index.numel() == 0:
        return torch.zeros(2, 0, dtype=torch.long)
    a, b = edge_index[0].cpu(), edge_index[1].cpu()
    keep = a != b
    lo = torch.minimum(a[keep], b[keep])
    hi = torch.maximum(a[keep], b[keep])
    pairs = torch.unique(torch.stack([lo, hi], dim=1), dim=0)
    return pairs.T.contiguous()


def stratified_link_auc(
    emb: torch.Tensor,
    edge_index: torch.LongTensor,
    num_nodes: int,
    n_neg: int = 1000,
    seed: int = SEED,
    node_mask: Optional[torch.BoolTensor] = None,
    exclude_edge_index: Optional[torch.LongTensor] = None,
) -> float:
    """Inner-product AUC: positives = unique dyads of edge_index, negatives =
    random non-tied dyads. See stratified_link_auc_from_scores."""
    if edge_index.numel() == 0:
        return 0.5
    scores = (emb @ emb.T).detach().cpu()
    return stratified_link_auc_from_scores(
        scores, edge_index.cpu(), num_nodes, n_neg=n_neg, seed=seed,
        node_mask=node_mask, exclude_edge_index=exclude_edge_index,
    )


def sample_auc_pairs(
    edge_index: torch.LongTensor,
    num_nodes: int,
    n_neg: int = 1000,
    seed: int = SEED,
    node_mask: Optional[torch.BoolTensor] = None,
    exclude_edge_index: Optional[torch.LongTensor] = None,
):
    """Draw (positive, negative) dyads for the stratified AUC.

    Revised 2026-11-27 after audit:
      * positives are UNIQUE undirected dyads (a dyad tied in 3 layers and
        stored in both directions counts once, not 6 times);
      * if node_mask is given, both endpoints of every positive and every
        negative must be True in it (COW members), so dyads that cannot be
        tied that year are not easy negatives;
      * negatives exclude every dyad in edge_index and, if given,
        exclude_edge_index (used when positives are a held-out subset).
    Deterministic given its inputs. Returns (ps, pt, ns, nt) or None.
    """
    pos = unique_dyads(edge_index)
    if node_mask is not None and pos.numel() > 0:
        ok = node_mask[pos[0]] & node_mask[pos[1]]
        pos = pos[:, ok]
    if pos.numel() == 0:
        return None
    g = torch.Generator().manual_seed(seed)
    mask = torch.zeros(num_nodes, num_nodes, dtype=torch.bool)
    for e in (edge_index, exclude_edge_index):
        if e is not None and e.numel() > 0:
            e = e.cpu()
            mask[e[0], e[1]] = True
            mask[e[1], e[0]] = True
    cand_nodes = (torch.nonzero(node_mask).flatten() if node_mask is not None
                  else torch.arange(num_nodes))
    if cand_nodes.numel() < 2:
        return None
    over_n = max(n_neg * 8, 5000)
    src_cand = cand_nodes[torch.randint(0, cand_nodes.numel(), (over_n,), generator=g)]
    tgt_cand = cand_nodes[torch.randint(0, cand_nodes.numel(), (over_n,), generator=g)]
    keep = (src_cand != tgt_cand) & ~mask[src_cand, tgt_cand]
    neg_src = src_cand[keep][:n_neg]
    neg_tgt = tgt_cand[keep][:n_neg]
    if neg_src.numel() < 10:
        return None
    n_pos = min(pos.size(1), neg_src.numel())
    perm = torch.randperm(pos.size(1), generator=g)[:n_pos]
    return pos[0, perm], pos[1, perm], neg_src[:n_pos], neg_tgt[:n_pos]


def auc_from_pair_scores(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Mann-Whitney AUC with average ranks (0.5 credit for ties)."""
    from scipy.stats import rankdata
    pos_scores = np.asarray(pos_scores, dtype=np.float64)
    neg_scores = np.asarray(neg_scores, dtype=np.float64)
    n_p, n_n = len(pos_scores), len(neg_scores)
    if n_p == 0 or n_n == 0:
        return 0.5
    ranks = rankdata(np.concatenate([pos_scores, neg_scores]), method="average")
    return float((ranks[:n_p].sum() - n_p * (n_p + 1) / 2) / (n_p * n_n))


def stratified_link_auc_from_scores(
    scores: torch.Tensor,
    edge_index: torch.LongTensor,
    num_nodes: int,
    n_neg: int = 1000,
    seed: int = SEED,
    node_mask: Optional[torch.BoolTensor] = None,
    exclude_edge_index: Optional[torch.LongTensor] = None,
) -> float:
    """Stratified-negatives AUC for an arbitrary [N, N] score matrix, on the
    sample drawn by sample_auc_pairs (tie-aware)."""
    pairs = sample_auc_pairs(edge_index, num_nodes, n_neg=n_neg, seed=seed,
                             node_mask=node_mask, exclude_edge_index=exclude_edge_index)
    if pairs is None:
        return 0.5
    ps, pt, ns, nt = pairs
    scores = torch.as_tensor(scores)
    return auc_from_pair_scores(scores[ps, pt].detach().cpu().numpy(),
                                scores[ns, nt].detach().cpu().numpy())


def _merge_edge_indices(snapshot: MultiplexSnapshot, device: torch.device) -> torch.LongTensor:
    """Merge all available layers into one edge list for the link loss.

    Revised 2026-11-27: returns each unique undirected dyad once in EACH
    direction, so a dyad tied in several layers is not counted several
    times as an InfoNCE positive.
    """
    parts = []
    for ln, available in snapshot.layer_mask.items():
        if available and ln in snapshot.edge_indices and snapshot.edge_indices[ln].numel() > 0:
            parts.append(snapshot.edge_indices[ln].cpu())
    if not parts:
        return torch.zeros(2, 0, dtype=torch.long, device=device)
    d = unique_dyads(torch.cat(parts, dim=1))
    return torch.cat([d, d.flip(0)], dim=1).to(device)


def split_holdout_dyads(
    snapshot: MultiplexSnapshot,
    frac: float = 0.1,
    seed: int = SEED,
) -> Tuple[MultiplexSnapshot, torch.LongTensor]:
    """Hold out a random `frac` of the snapshot's unique dyads (across all
    layers) for checkpoint selection.

    Returns (train_snapshot, heldout_dyads). The held-out dyads are removed
    from EVERY layer of train_snapshot, so they are neither message-passing
    inputs nor InfoNCE positives while training; they are scored as AUC
    positives. Added 2026-11-27: before, checkpoints were picked on the
    AUC of edges the encoder trained on and passed messages along.
    """
    all_d = unique_dyads(_merge_edge_indices(snapshot, torch.device("cpu")))
    n = all_d.size(1)
    if n == 0 or frac <= 0:
        return snapshot, torch.zeros(2, 0, dtype=torch.long)
    g = torch.Generator().manual_seed(seed)
    k = max(1, int(round(frac * n)))
    held = all_d[:, torch.randperm(n, generator=g)[:k]]
    held_set = set(zip(held[0].tolist(), held[1].tolist()))
    return remove_dyads(snapshot, held_set), held


def remove_dyads(snapshot: MultiplexSnapshot, dyad_set: set) -> MultiplexSnapshot:
    """Copy of `snapshot` with every (lo, hi) dyad in `dyad_set` removed from
    every layer (both directions)."""
    new_ei, new_ew = {}, {}
    for ln, ei in snapshot.edge_indices.items():
        ew = snapshot.edge_weights[ln]
        if ei.numel() == 0 or not dyad_set:
            new_ei[ln], new_ew[ln] = ei, ew
            continue
        lo = torch.minimum(ei[0], ei[1]).tolist()
        hi = torch.maximum(ei[0], ei[1]).tolist()
        keep = torch.tensor([(a, b) not in dyad_set for a, b in zip(lo, hi)], dtype=torch.bool)
        new_ei[ln], new_ew[ln] = ei[:, keep], ew[keep]
    return MultiplexSnapshot(
        year=snapshot.year, num_nodes=snapshot.num_nodes,
        edge_indices=new_ei, edge_weights=new_ew,
        layer_mask=dict(snapshot.layer_mask), node_features=snapshot.node_features,
    )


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


def train_encoder_heldout(
    dataset: MultiplexTemporalDataset,
    node_features_by_year: Dict[int, torch.Tensor],
    raw_feat_dim: int,
    train_years: Optional[List[int]] = None,
    num_epochs: int = 200,
    learning_rate: float = 1e-3,
    hidden_dim: int = 64,
    emb_dim: int = 32,
    identity_dim: int = 16,
    num_neg_per_pos: int = 10,
    temperature: float = 0.5,
    holdout_frac: float = 0.1,
    seed: int = SEED,
    device: Optional[torch.device] = None,
    verbose: bool = True,
):
    """Shared R-GCN + InfoNCE training loop with HELD-OUT checkpoint selection.

    The selection year is the last distinct year of `train_years`. A random
    `holdout_frac` of its unique dyads is removed from EVERY training year's
    graph (message passing and InfoNCE positives) and scored as AUC positives against member-only
    negatives (2026-11-27 fix; previously selection used in-sample edges).

    `train_years` may contain repeats (year-bootstrap ensembles in script
    14); each listed year is one gradient step per epoch.

    Returns dict with encoder, enc_cfg, best_state, best_epoch, best_auc,
    best_mean_norm, final_auc, loss_history, auc_history.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    if train_years is None:
        train_years = list(dataset.years)
    sel_year = max(train_years)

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

    sel_train_snap, held = split_holdout_dyads(dataset.snapshots[sel_year], holdout_frac, seed)
    full_sel = _merge_edge_indices(dataset.snapshots[sel_year], torch.device("cpu"))
    sel_mask = member_mask(dataset, [sel_year])

    # Held-out dyads are removed from EVERY training year, not just the
    # selection year: ties persist ~97% year to year, so leaving them in
    # earlier years lets the encoder memorise them (re-audit 2026-11-27).
    held_set = set(zip(held[0].tolist(), held[1].tolist()))
    train_snaps = {y: (sel_train_snap if y == sel_year
                       else remove_dyads(dataset.snapshots[y], held_set))
                   for y in set(train_years)}

    def _snap(y):
        return train_snaps[y]

    if verbose:
        print(f"[v3] training on {len(train_years)} year-steps "
              f"({len(set(train_years))} distinct), {dataset.num_nodes} nodes, "
              f"layers={dataset.layer_names}; selection year {sel_year}, "
              f"{held.size(1)} held-out dyads")

    loss_history: List[float] = []
    auc_history: List[float] = []
    best_auc, best_epoch, best_mean_norm = -1.0, 0, 0.0
    best_state = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
    mean_norm = 0.0

    for epoch in range(num_epochs):
        encoder.train()
        epoch_loss, n_batches = 0.0, 0
        for year in train_years:
            snap = _snap(year)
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
        loss_history.append(epoch_loss / max(n_batches, 1))

        encoder.eval()
        with torch.no_grad():
            snap = sel_train_snap
            nf = node_features_by_year[sel_year].to(device)
            ei = {k: v.to(device) for k, v in snap.edge_indices.items()}
            ew = {k: v.to(device) for k, v in snap.edge_weights.items()}
            emb = encoder(nf, ei, ew, snap.layer_mask)
            auc = stratified_link_auc(emb, held, dataset.num_nodes,
                                      node_mask=sel_mask, exclude_edge_index=full_sel)
            mean_norm = float(emb.norm(dim=1).mean().cpu())
        auc_history.append(auc)
        if auc > best_auc:
            best_auc, best_epoch, best_mean_norm = auc, epoch + 1, mean_norm
            best_state = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
        if verbose and ((epoch + 1) % 25 == 0 or epoch == 0):
            print(f"  epoch {epoch+1}/{num_epochs} infonce={loss_history[-1]:.4f} "
                  f"heldout_auc={auc:.4f} ||z||={mean_norm:.4f}")

    encoder.load_state_dict(best_state)
    encoder.eval()
    if verbose:
        print(f"  [select] epoch {best_epoch}/{num_epochs}: held-out AUC {best_auc:.4f} "
              f"(final epoch {auc_history[-1]:.4f})")
    return dict(encoder=encoder, enc_cfg=enc_cfg, best_state=best_state,
                best_epoch=best_epoch, best_auc=best_auc, best_mean_norm=best_mean_norm,
                final_auc=auc_history[-1], final_mean_norm=mean_norm,
                loss_history=loss_history, auc_history=auc_history,
                n_heldout=int(held.size(1)), selection_year=sel_year)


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
    train_years: Optional[List[int]] = None,
    holdout_frac: float = 0.1,
) -> V3Result:
    """Train R-GCN + InfoNCE on the sparse strategic-alignment dataset and
    select the checkpoint on HELD-OUT dyads (see train_encoder_heldout).

    If `encoder_state_path` is provided, save the selected encoder state
    and config. AUCs are held-out and member-restricted, so they are not
    comparable with the May 2026 numbers (in-sample, all nodes).
    """
    r = train_encoder_heldout(
        dataset, node_features_by_year, raw_feat_dim, train_years=train_years,
        num_epochs=num_epochs, learning_rate=learning_rate, hidden_dim=hidden_dim,
        emb_dim=emb_dim, identity_dim=identity_dim, num_neg_per_pos=num_neg_per_pos,
        temperature=temperature, holdout_frac=holdout_frac, seed=seed, device=device,
    )
    best_state, best_epoch, best_auc = r["best_state"], r["best_epoch"], r["best_auc"]
    best_mean_norm, enc_cfg = r["best_mean_norm"], r["enc_cfg"]
    loss_history, auc_history, mean_norm = r["loss_history"], r["auc_history"], r["final_mean_norm"]

    if encoder_state_path is not None:
        from dataclasses import asdict
        torch.save({
            "encoder_state_dict": best_state,
            "encoder_config": asdict(enc_cfg),
            "num_nodes": dataset.num_nodes,
            "best_epoch": best_epoch,
            "best_link_auc": best_auc,
            "auc_type": "heldout_member_dyads",
            "selection_year": r["selection_year"],
            "n_heldout_dyads": r["n_heldout"],
            "layer_names": list(dataset.layer_names),
            "ccode_to_idx": dataset.ccode_to_idx,
            "years": list(dataset.years),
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
