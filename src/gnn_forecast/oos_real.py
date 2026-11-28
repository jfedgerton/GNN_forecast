"""Out-of-sample tie calibration on the real data (GPT audit fix, approved
by Jared 2026-11-28). Shared by scripts 18 (ranking), 21 (pilot) and 27
(set-level interventions).

For origins b = t - k (k in origins_back, default 15, 10, 5): node features
standardised on years <= b, an encoder trained on years <= b (same trainer
and hyperparameters as the ensemble members, held-out checkpoint selection
in year b, member seed), and a GRU trained on that encoder's embeddings of
years <= b. Their rollouts from the window ending at b are scored against
the realised ties at b + h (tie_outcomes.fit_oos_calibrations). Year-
resample members use plain years <= b at the origins (disclosed).
Cost: len(origins) extra encoder + GRU trainings per member.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from gnn_forecast.diagnostic_v3 import MultiplexTemporalDataset, train_encoder_heldout
from gnn_forecast.node_features import load_node_features
from gnn_forecast.tie_outcomes import fit_oos_calibrations, train_origin_rollouts


def oos_calibrations_real(dataset: MultiplexTemporalDataset, node_features_path: Path,
                          horizons: Sequence[int], origins_back: Sequence[int] = (15, 10, 5),
                          seq_len: int = 5, encoder_epochs: int = 200, gru_epochs: int = 200,
                          seed: int = 123, verbose: bool = True):
    t = dataset.years[-1]
    origins = sorted(t - k for k in origins_back)
    H = max(h for h in horizons if h > 0)
    feats_cache = {}

    def features_for(b):
        if b not in feats_cache:
            feats_cache[b] = load_node_features(Path(node_features_path), dataset.ccode_to_idx,
                                                dataset.years, fit_end_year=b)
        return feats_cache[b].by_year

    def train_encoder(b, feats):
        nf = feats_cache[b].num_features
        r = train_encoder_heldout(dataset, feats, nf,
                                  train_years=[y for y in dataset.years if y <= b],
                                  num_epochs=encoder_epochs, seed=seed, verbose=False)
        return r["encoder"]

    rolls = train_origin_rollouts(dataset, origins, H, seq_len, train_encoder, features_for,
                                  gru_epochs=gru_epochs, seed=seed, verbose=verbose)
    cals, report = fit_oos_calibrations(rolls, dataset, [h for h in horizons if h > 0])
    report["seed"] = seed; report["encoder_epochs"] = encoder_epochs; report["gru_epochs"] = gru_epochs
    if verbose:
        print(report.to_string(index=False), flush=True)
    return cals, report
