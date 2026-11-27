"""GRU temporal head + 2017-2040 forecast rollout for the R-GCN pipeline.

Pipeline:
  1. Train R-GCN encoder (already done, weights saved by run_diagnostic_v3.py)
  2. With encoder frozen, generate per-year embeddings for 1948-2016
  3. Train GRU on (z_{t-K+1:t}) -> z_{t+1} via embedding-MSE loss
  4. For forecasting: roll the GRU forward from the 2012-2016 embedding
     sequence to 2017-2040. Pure GRU rollout (no future edges, no future
     features). Per-scenario forecasts swap the encoder's last-window
     embeddings for the counterfactual encoding before rolling forward.

Why pure GRU rollout (option 2 from the design discussion):
  - We have no future edges or features post-2016.
  - GRU was trained on encoder-output sequences, so it operates entirely
    in embedding space and doesn't need future inputs to keep rolling.
  - Interventions at 2010-2016 propagate forward via the GRU's learned
    dynamics; the gap between baseline and counterfactual rollouts at
    2040 is the long-run effect of the intervention.

Caveats (paper-honest framing):
  - This is a model-based scenario projection, not a causal forecast.
  - Embedding trajectories don't decode into specific future ties without
    a separate edge predictor (out of scope here).
  - 24 years out from 2016 (i.e., 2040) is past the longest backtested
    horizon (20 years). Treat with appropriate caution.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from gnn_forecast.heterogeneous_model import (
    HeterogeneousEncoder, HeterogeneousEncoderConfig,
)
from gnn_forecast.diagnostic_v3 import MultiplexTemporalDataset
from gnn_forecast.node_features import NodeFeatureSet
from gnn_forecast.feature_intervention import (
    FeatureInterventionConfig, apply_feature_intervention, encode_history,
    centroid_distance,
)

SEED = 123


# ---------------------------------------------------------------
# GRU model + training
# ---------------------------------------------------------------

class EmbeddingGRU(nn.Module):
    """GRU that takes [N, K, D] (N nodes, K-window, D-emb) and predicts [N, D].

    Trained per-node (each node is a row of the sequence batch). Same
    GRU weights apply to all nodes.
    """

    def __init__(self, emb_dim: int, hidden_dim: int = 64, num_layers: int = 1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=emb_dim, hidden_size=hidden_dim,
            num_layers=num_layers, batch_first=True,
        )
        self.head = nn.Linear(hidden_dim, emb_dim)
        self.emb_dim = emb_dim

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        """sequences: [N, K, D]. Returns [N, D]."""
        h, _ = self.gru(sequences)
        return self.head(h[:, -1, :])


def _build_embedding_history(
    encoder: HeterogeneousEncoder,
    dataset: MultiplexTemporalDataset,
    feat_set: NodeFeatureSet,
    device: Optional[torch.device] = None,
) -> Dict[int, torch.Tensor]:
    """Run the frozen encoder over every snapshot, return {year: [N, D]}.
    Same machinery as feature_intervention.encode_history but listed here
    explicitly so this module is self-sufficient."""
    return encode_history(encoder, dataset, feat_set.by_year, device=device)


def train_gru(
    embeddings_by_year: Dict[int, torch.Tensor],
    seq_len: int = 5,
    hidden_dim: int = 64,
    num_epochs: int = 200,
    learning_rate: float = 1e-3,
    val_frac: float = 0.2,
    seed: int = SEED,
    verbose: bool = True,
) -> Tuple[EmbeddingGRU, Dict[str, List[float]]]:
    """Train the GRU on embedding sequences.

    Build (input_seq, target) pairs: for each year t with at least
    seq_len prior years available, use [z_{t-K+1}, ..., z_t] -> z_{t+1}.
    The last 20% of years are held out for validation.

    Returns (trained_gru, history_dict).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    years = sorted(embeddings_by_year.keys())
    if len(years) < seq_len + 2:
        raise ValueError(f"Need >= {seq_len + 2} years, got {len(years)}")

    sample_emb = embeddings_by_year[years[0]]
    num_nodes, emb_dim = sample_emb.shape

    # Build (input, target) for each predict-year t (where t spans
    # seq_len-1 .. len(years)-2 inclusive; target is t+1)
    pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for ti in range(seq_len - 1, len(years) - 1):
        input_years = years[ti - seq_len + 1 : ti + 1]
        target_year = years[ti + 1]
        seq = torch.stack([embeddings_by_year[y] for y in input_years], dim=1)
        # seq: [N, K, D]
        target = embeddings_by_year[target_year]   # [N, D]
        pairs.append((seq, target))

    # Train/val split: hold out the last `val_frac` of pairs (last years)
    n_val = max(1, int(len(pairs) * val_frac))
    train_pairs = pairs[:-n_val]
    val_pairs = pairs[-n_val:]

    if verbose:
        print(f"  GRU training: {len(pairs)} (input,target) pairs, "
              f"split {len(train_pairs)} train / {len(val_pairs)} val")

    device = sample_emb.device
    gru = EmbeddingGRU(emb_dim=emb_dim, hidden_dim=hidden_dim).to(device)
    opt = torch.optim.Adam(gru.parameters(), lr=learning_rate, weight_decay=1e-5)
    loss_fn = nn.MSELoss()

    history = {"train_mse": [], "val_mse": [], "best_epoch": [], "best_val": []}
    best_val = float("inf")
    best_state = {k: v.clone().cpu() for k, v in gru.state_dict().items()}
    best_epoch = 0

    for epoch in range(num_epochs):
        gru.train()
        train_loss_sum = 0.0
        for seq, target in train_pairs:
            pred = gru(seq.to(device))
            loss = loss_fn(pred, target.to(device))
            opt.zero_grad(); loss.backward(); opt.step()
            train_loss_sum += float(loss.detach().cpu())
        train_loss = train_loss_sum / max(len(train_pairs), 1)

        gru.eval()
        with torch.no_grad():
            val_loss_sum = 0.0
            for seq, target in val_pairs:
                pred = gru(seq.to(device))
                val_loss_sum += float(loss_fn(pred, target.to(device)).cpu())
            val_loss = val_loss_sum / max(len(val_pairs), 1)

        history["train_mse"].append(train_loss)
        history["val_mse"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch + 1
            best_state = {k: v.clone().cpu() for k, v in gru.state_dict().items()}

        if verbose and ((epoch + 1) % 25 == 0 or epoch == 0):
            print(f"    epoch {epoch+1:>3d}/{num_epochs} train_mse={train_loss:.5f} "
                  f"val_mse={val_loss:.5f} (best={best_val:.5f} @ ep {best_epoch})")

    gru.load_state_dict(best_state)
    history["best_epoch"] = [best_epoch]
    history["best_val"] = [best_val]
    if verbose:
        print(f"  GRU trained. Best val MSE = {best_val:.5f} at epoch "
              f"{best_epoch}/{num_epochs}.")
    return gru, history


# ---------------------------------------------------------------
# Forecast rollout
# ---------------------------------------------------------------

def rollout_forecast(
    gru: EmbeddingGRU,
    embeddings_by_year: Dict[int, torch.Tensor],
    forecast_until_year: int,
    seq_len: int = 5,
) -> Dict[int, torch.Tensor]:
    """Roll the GRU forward from the last seq_len observed embeddings
    out to forecast_until_year (inclusive). Returns
    {year: [N, D]} for forecasted years only (does NOT include observed years).
    """
    gru.eval()
    years = sorted(embeddings_by_year.keys())
    last_year = years[-1]
    if forecast_until_year <= last_year:
        return {}

    device = next(gru.parameters()).device
    # Initialize sliding window with the last seq_len observed embeddings
    window: List[torch.Tensor] = [
        embeddings_by_year[y].to(device) for y in years[-seq_len:]
    ]
    forecast: Dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for y in range(last_year + 1, forecast_until_year + 1):
            seq = torch.stack(window, dim=1)      # [N, K, D]
            pred = gru(seq)                       # [N, D]
            forecast[y] = pred.detach().cpu()
            # Slide the window: drop oldest, append new prediction
            window = window[1:] + [pred]
    return forecast


# ---------------------------------------------------------------
# Per-focal trajectory extraction (centroid distance over time)
# ---------------------------------------------------------------

def trajectory_centroid_distance(
    embeddings_by_year: Dict[int, torch.Tensor],
    focal_idx: int,
    dataset: Optional[MultiplexTemporalDataset] = None,
) -> pd.DataFrame:
    """Return a DataFrame with one row per year: focal centroid distance,
    mean centroid distance. If `dataset` is given (2026-11-27), the
    centroid and the mean are over that year's COW members (forecast years
    use the last observed year's members)."""
    from gnn_forecast.diagnostic_v3 import member_indices
    rows = []
    for y in sorted(embeddings_by_year.keys()):
        z = embeddings_by_year[y]
        mem = member_indices(dataset, y) if dataset is not None else None
        cd = centroid_distance(z, mem)
        if mem is not None:
            mean_cd = float(cd[torch.as_tensor(mem, dtype=torch.long)].mean().item())
        else:
            mean_cd = float(cd.mean().item())
        rows.append({
            "year": y,
            "focal_centroid_dist": float(cd[focal_idx].item()),
            "mean_centroid_dist": mean_cd,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# Per-scenario paired baseline / counterfactual rollout
# ---------------------------------------------------------------

@dataclass
class ForecastScenarioResult:
    scenario_label: str
    focal_ccode: int
    focal_idx: int
    # Combined observed + forecasted embeddings (long-form)
    trajectory_baseline: pd.DataFrame
    trajectory_counterfactual: pd.DataFrame
    # Added 2026-11-27 for edge scenarios: which observed years the
    # perturbation actually changed (empty = the scenario was a no-op).
    years_changed: List[int] = field(default_factory=list)
    years_skipped: List[int] = field(default_factory=list)
    n_window_years_changed: int = 0
    window_len: int = 0


def run_scenario_forecast(
    encoder: HeterogeneousEncoder,
    gru: EmbeddingGRU,
    dataset: MultiplexTemporalDataset,
    feat_set: NodeFeatureSet,
    feature_cfg: FeatureInterventionConfig,
    forecast_until_year: int = 2040,
    seq_len: int = 5,
    device: Optional[torch.device] = None,
) -> ForecastScenarioResult:
    """For one feature-intervention scenario, produce paired baseline +
    counterfactual trajectories (observed years + GRU rollout to
    forecast_until_year)."""
    if device is None:
        device = next(encoder.parameters()).device
    focal_idx = dataset.ccode_to_idx[feature_cfg.focal_ccode]

    # Baseline encoding
    base_emb = encode_history(encoder, dataset, feat_set.by_year, device=device)
    # Counterfactual encoding
    cf_feats = apply_feature_intervention(feat_set, dataset, feature_cfg)
    cf_emb = encode_history(encoder, dataset, cf_feats, device=device)

    # GRU rollout
    base_fcst = rollout_forecast(gru, base_emb, forecast_until_year, seq_len)
    cf_fcst = rollout_forecast(gru, cf_emb, forecast_until_year, seq_len)

    # Combine observed + forecasted years
    base_combined = {**base_emb, **base_fcst}
    cf_combined = {**cf_emb, **cf_fcst}

    base_traj = trajectory_centroid_distance(base_combined, focal_idx, dataset)
    cf_traj = trajectory_centroid_distance(cf_combined, focal_idx, dataset)
    base_traj["scenario"] = "baseline"
    cf_traj["scenario"] = feature_cfg.label

    return ForecastScenarioResult(
        scenario_label=feature_cfg.label,
        focal_ccode=feature_cfg.focal_ccode,
        focal_idx=focal_idx,
        trajectory_baseline=base_traj,
        trajectory_counterfactual=cf_traj,
    )


# ---------------------------------------------------------------
# Edge-counterfactual forecast scenarios
# ---------------------------------------------------------------

@dataclass
class EdgeScenarioConfig:
    """One edge-perturbation forecast scenario.

    Fix 2026-11-27: the scenario now toggles the NAMED focal-partner dyad
    (both directions) in `layer_name`, and applies it to every observed
    year from `perturb_start_year` through the last observed year. By
    default that is the whole GRU input window (last seq_len years), so
    the GRU sees a counterfactual history rather than one altered year
    followed by unaltered ones. The old version perturbed 2016 only and
    edited k ties around the partner chosen by ccode order, so e.g.
    "USA loses JPN alliance" never removed the USA-Japan tie.
    """
    label: str
    focal_ccode: int
    partner_ccode: int
    layer_name: str
    operation: str                       # "remove" or "add"
    perturb_start_year: Optional[int] = None   # None -> the GRU window (last seq_len years)
    # DEPRECATED, ignored with a warning (kept so old configs still load).
    perturb_year: Optional[int] = None
    symmetric_n_edges: int = 1                 # DEPRECATED, unused


def run_edge_scenario_forecast(
    encoder: HeterogeneousEncoder,
    gru: EmbeddingGRU,
    dataset: MultiplexTemporalDataset,
    feat_set: NodeFeatureSet,
    config: EdgeScenarioConfig,
    forecast_until_year: int = 2040,
    seq_len: int = 5,
    device: Optional[torch.device] = None,
    strict: bool = True,
) -> ForecastScenarioResult:
    """Edge-perturbation analog of run_scenario_forecast.

    Baseline: encode every observed year, roll the GRU forward.
    Counterfactual: for each observed year in [start, last_year], toggle
    the focal-partner dyad in config.layer_name and re-encode that year;
    then roll the GRU forward from the counterfactual window.

    A year is skipped (and listed in years_skipped) if the operation is a
    no-op there (removing a tie that does not exist; adding one that
    exists) or the layer has no data that year (a coverage gap; both
    operations are skipped). With strict=True, a scenario that changes
    no year INSIDE the GRU window raises NoOpInterventionError, so a
    mislabelled scenario cannot silently report a zero effect. Partial
    windows are allowed but recorded (n_window_years_changed).
    """
    from gnn_forecast.edge_intervention import toggle_dyad, NoOpInterventionError
    import warnings

    if device is None:
        device = next(encoder.parameters()).device
    if config.focal_ccode not in dataset.ccode_to_idx:
        raise ValueError(f"focal_ccode {config.focal_ccode} not in dataset")
    if config.partner_ccode not in dataset.ccode_to_idx:
        raise ValueError(f"partner_ccode {config.partner_ccode} not in dataset")
    if config.operation not in ("add", "remove"):
        raise ValueError(f"operation must be add/remove, got {config.operation!r}")
    if config.perturb_year is not None:
        warnings.warn(f"{config.label}: perturb_year is ignored since 2026-11-27; "
                      f"use perturb_start_year (default = GRU window).")
    focal_idx = dataset.ccode_to_idx[config.focal_ccode]
    partner_idx = dataset.ccode_to_idx[config.partner_ccode]

    # The GRU reads exactly the last seq_len list entries (rollout_forecast).
    gru_window = list(dataset.years[-seq_len:])
    if config.perturb_start_year is None:
        perturb_years = gru_window
    else:
        perturb_years = [y for y in dataset.years if y >= config.perturb_start_year]

    base_emb = encode_history(encoder, dataset, feat_set.by_year, device=device)
    cf_emb = dict(base_emb)
    years_changed: List[int] = []
    years_skipped: List[int] = []
    encoder.eval()
    for y in perturb_years:
        snap = dataset.snapshots[y]
        has_data = snap.layer_mask.get(config.layer_name, False)
        if not has_data:
            # Coverage gap: skip both add and remove (an add would create a
            # one-tie layer with inflated normalised weight).
            years_skipped.append(y)
            continue
        base_ei = {k: v.to(device) for k, v in snap.edge_indices.items()}
        base_ew = {k: v.to(device) for k, v in snap.edge_weights.items()}
        mod_ei, mod_ew, changed = toggle_dyad(
            base_ei, base_ew, config.layer_name, focal_idx, partner_idx,
            config.operation, device,
        )
        if not changed:
            years_skipped.append(y)
            continue
        mod_mask = dict(snap.layer_mask)
        nf = feat_set.by_year[y].to(device)
        with torch.no_grad():
            cf_emb[y] = encoder(nf, mod_ei, mod_ew, mod_mask).detach().cpu()
        years_changed.append(y)

    in_window = [y for y in years_changed if y in gru_window]
    if not in_window:
        msg = (f"{config.label}: {config.operation} {config.focal_ccode}-"
               f"{config.partner_ccode} in {config.layer_name} changed no year in the "
               f"GRU window {gru_window} (changed: {years_changed}); the forecast "
               f"cannot differ from baseline.")
        if strict:
            raise NoOpInterventionError(msg)
        print("  WARNING " + msg)
    elif len(in_window) < len(gru_window):
        print(f"  NOTE {config.label}: partial window, changed {in_window} of {gru_window}")

    base_fcst = rollout_forecast(gru, base_emb, forecast_until_year, seq_len)
    cf_fcst = rollout_forecast(gru, cf_emb, forecast_until_year, seq_len)
    base_combined = {**base_emb, **base_fcst}
    cf_combined = {**cf_emb, **cf_fcst}

    base_traj = trajectory_centroid_distance(base_combined, focal_idx, dataset)
    cf_traj = trajectory_centroid_distance(cf_combined, focal_idx, dataset)
    base_traj["scenario"] = "baseline"
    cf_traj["scenario"] = config.label

    return ForecastScenarioResult(
        scenario_label=config.label,
        focal_ccode=config.focal_ccode,
        focal_idx=focal_idx,
        trajectory_baseline=base_traj,
        trajectory_counterfactual=cf_traj,
        years_changed=years_changed,
        years_skipped=years_skipped,
        n_window_years_changed=len(in_window),
        window_len=len(gru_window),
    )


# Pre-baked edge scenarios for the four-focal set. Each toggles one named
# bilateral tie over the GRU input window (2012-2016 by default) and rolls
# forward to 2040. Labels no longer say "2016" because the perturbation
# now spans the window. Scenarios whose tie state does not match the
# operation (e.g. removing an alliance ATOP does not code) raise in
# run_edge_scenario_forecast(strict=True); script 15 catches and logs them.
# UNVERIFIED: whether each of these ties exists in 2012-2016 in the
# processed layers.
EDGE_SCENARIOS: List[EdgeScenarioConfig] = [
    EdgeScenarioConfig(
        label="USA_loses_KOR_defensive_alliance",
        focal_ccode=2, partner_ccode=732,
        layer_name="defensive_alliances", operation="remove",
    ),
    EdgeScenarioConfig(
        label="USA_loses_JPN_defensive_alliance",
        focal_ccode=2, partner_ccode=740,
        layer_name="defensive_alliances", operation="remove",
    ),
    EdgeScenarioConfig(
        label="CHN_gains_USA_FTA",
        focal_ccode=710, partner_ccode=2,
        layer_name="fta", operation="add",
    ),
    # Replaced 2026-11-27 (audit): RUS-CHN defensive removal is a no-op (no
    # RUS-CHN alliance coded after 1980) and IND-USA DCA cannot change the
    # 2012-2016 window if Kinne DCA ends ~2010. Replacements below are
    # HYPOTHESES about tie state: RUS-BLR (365-370) defensive alliance
    # (CSTO / Union State) assumed coded in ATOP through 2016; IND-USA
    # defensive alliance assumed absent. Script 15 logs and skips any
    # scenario that turns out to be a no-op.
    EdgeScenarioConfig(
        label="RUS_loses_BLR_defensive_alliance",
        focal_ccode=365, partner_ccode=370,
        layer_name="defensive_alliances", operation="remove",
    ),
    EdgeScenarioConfig(
        label="IND_gains_USA_defensive_alliance",
        focal_ccode=750, partner_ccode=2,
        layer_name="defensive_alliances", operation="add",
    ),
]
