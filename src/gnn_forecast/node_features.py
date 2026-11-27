"""Country-year node feature loader.

Loads a CSV of country-year attributes (GDP, polity, CINC, population, etc.)
and turns them into per-year [num_nodes, num_features] tensors aligned to
the canonical ccode_to_idx mapping.

Expected CSV format:

    ccode,year,gdp,gdp_pc,population,polity2,cinc,milex,milper,...
    2,1945,...
    2,1946,...
    200,1945,...
    ...

Missing values are mean-imputed per feature column. All features are
standardized (z-score) across all (ccode, year) cells before being
returned. The mean and std used for standardization are stored on the
returned object so downstream code (e.g., per-year extraction at test
time) uses the same normalization as training.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch


# Canonical feature names we expect from the R export. Extend as needed.
# Listed in ranked order of "must-have" → "nice-to-have" so a partial CSV
# still works (missing columns are silently dropped from the feature set).
DEFAULT_FEATURES = [
    "lp_gdp",         # log GDP
    "lp_gdppc",       # log GDP per capita
    "lp_pop",         # log population
    "polity2",        # Polity score [-10, 10]
    "cinc",           # CINC composite index
    "milex_log",      # log military expenditures
    "milper_log",     # log military personnel
    "energy_log",     # log primary energy consumption
    "lat",            # capital latitude
    "lon",            # capital longitude
]


@dataclass
class NodeFeatureSet:
    """Per-year node feature tensors aligned to a global node index."""
    feature_names: List[str]
    num_features: int
    # year -> [num_nodes, num_features] tensor (z-scored, NaN-imputed to 0 after z-score)
    by_year: Dict[int, torch.Tensor]
    # standardization stats (for any out-of-sample year you encounter later)
    feature_means: np.ndarray   # [num_features]
    feature_stds: np.ndarray    # [num_features]
    # raw attribute table that was loaded (post-merge)
    raw_df: pd.DataFrame = field(default_factory=pd.DataFrame)


def load_node_features(
    path: Path,
    ccode_to_idx: Dict[int, int],
    years: List[int],
    feature_columns: Optional[List[str]] = None,
    fill_with_country_mean: bool = True,
    fit_end_year: Optional[int] = None,
) -> NodeFeatureSet:
    """Load country-year covariate CSV, build per-year feature tensors.

    Parameters
    ----------
    path : Path
        CSV with columns ccode, year, and one or more attribute columns.
    ccode_to_idx : dict
        Global node index from the multiplex dataset.
    years : list of int
        Years for which to build feature tensors. Years missing from the
        CSV will be filled with the closest-available-year values (forward
        fill within each ccode), then NaN-imputed with the global mean.
    feature_columns : list of str, optional
        Which feature columns to keep. Defaults to whichever of
        DEFAULT_FEATURES are present.
    fill_with_country_mean : bool
        If True (default), missing (ccode, year) cells are first imputed
        with that country's own mean before falling back to the global mean.
    fit_end_year : int, optional
        Added 2026-11-27 to stop look-ahead in walk-forward. If set, the
        country means used for imputation, the per-country fallback for
        missing years, and the z-score mean/sd are computed from rows with
        year <= fit_end_year only. Observed values in later years are kept
        as observed (they are inputs at those years), only their imputation
        and scaling use pre-cutoff statistics.
    """
    df = pd.read_csv(path)
    if "ccode" not in df.columns or "year" not in df.columns:
        raise ValueError(f"{path} must have 'ccode' and 'year' columns")
    df["ccode"] = df["ccode"].astype(int)
    df["year"] = df["year"].astype(int)

    # Decide which columns are feature columns
    if feature_columns is None:
        feature_columns = [c for c in DEFAULT_FEATURES if c in df.columns]
        if not feature_columns:
            # fall back to "everything except ccode and year"
            feature_columns = [c for c in df.columns if c not in ("ccode", "year")]
    feature_columns = list(feature_columns)
    if not feature_columns:
        raise ValueError(f"No feature columns found in {path}")

    print(f"  Loading node features: {len(feature_columns)} columns × "
          f"{df['ccode'].nunique()} countries × "
          f"{df['year'].nunique()} years from {path.name}")
    print(f"  Features: {feature_columns}")

    df = df[["ccode", "year"] + feature_columns].copy()

    # Restrict to the countries and years the model will see before any
    # check or statistic (2026-11-27 audit).
    df = df[df["ccode"].isin(set(ccode_to_idx)) & df["year"].isin(set(years))].copy()
    fit = df if fit_end_year is None else df[df["year"] <= fit_end_year]
    if fit.empty:
        raise ValueError(f"No feature rows at or before fit_end_year={fit_end_year}")

    # Fail loudly on all-missing columns (fix 2026-11-27). lat/lon were
    # 100% NaN in the May 2026 node_features.csv; they were z-scored to a
    # constant 0 and silently fed to the encoder as dead inputs.
    all_nan = [c for c in feature_columns if fit[c].isna().all()]
    if all_nan:
        raise ValueError(
            f"Feature columns {all_nan} are 100% missing in the requested "
            f"countries/years of {path}. Fix the export "
            f"(scripts/02b_patch_capital_coords.R for lat/lon) or pass "
            f"feature_columns explicitly to drop them."
        )
    miss = df[feature_columns].isna().mean()
    print("  Missing share by feature (requested rows): "
          + ", ".join(f"{c}={miss[c]:.2f}" for c in feature_columns))

    # Per-country mean imputation (statistics from the fit window only)
    if fill_with_country_mean:
        cmeans = fit.groupby("ccode")[feature_columns].mean()
        df = df.sort_values(["ccode", "year"])
        fill = cmeans.reindex(df["ccode"]).set_axis(df.index)
        df[feature_columns] = df[feature_columns].fillna(fill)

    # Global standardization stats from the fit window only.
    fit_after = df if fit_end_year is None else df[df["year"] <= fit_end_year]
    fit_array = fit_after[feature_columns].to_numpy(dtype=np.float64)
    feat_means = np.nanmean(fit_array, axis=0)
    feat_stds = np.nanstd(fit_array, axis=0)
    feat_stds[feat_stds < 1e-8] = 1.0  # avoid divide-by-zero on constant features

    feat_array = df[feature_columns].to_numpy(dtype=np.float64)
    df_z = df.copy()
    z_array = (feat_array - feat_means) / feat_stds
    z_array = np.nan_to_num(z_array, nan=0.0)  # remaining NaN -> 0 (fit-window mean)
    for i, col in enumerate(feature_columns):
        df_z[col] = z_array[:, i]
    lookup: Dict[Tuple[int, int], np.ndarray] = {
        (int(cc), int(yy)): row.astype(np.float32)
        for cc, yy, row in zip(df_z["ccode"], df_z["year"],
                               df_z[feature_columns].to_numpy(dtype=np.float32))
    }
    # Per-country fallback for years missing entirely: mean over fit-window years
    fit_z = df_z if fit_end_year is None else df_z[df_z["year"] <= fit_end_year]
    per_country_mean: Dict[int, np.ndarray] = {
        int(cc): g[feature_columns].to_numpy(dtype=np.float32).mean(axis=0)
        for cc, g in fit_z.groupby("ccode")
    }

    num_nodes = len(ccode_to_idx)
    num_features = len(feature_columns)
    by_year: Dict[int, torch.Tensor] = {}

    for year in years:
        mat = np.zeros((num_nodes, num_features), dtype=np.float32)
        for cc, idx in ccode_to_idx.items():
            row = lookup.get((cc, year))
            if row is None:
                row = per_country_mean.get(cc)
            if row is None:
                row = np.zeros(num_features, dtype=np.float32)
            mat[idx, :] = row
        by_year[year] = torch.from_numpy(mat)

    return NodeFeatureSet(
        feature_names=feature_columns,
        num_features=num_features,
        by_year=by_year,
        feature_means=feat_means,
        feature_stds=feat_stds,
        raw_df=df,
    )


def concat_with_degree_features(
    rich_features: torch.Tensor,
    degree_features: torch.Tensor,
) -> torch.Tensor:
    """Stack the rich attribute features alongside the degree-profile features.

    Returns shape [num_nodes, num_rich + num_layers].
    """
    return torch.cat([rich_features, degree_features], dim=1)
