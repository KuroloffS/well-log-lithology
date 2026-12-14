"""Feature engineering for well logs. The same code runs in training and in the API.

Input: one row per depth sample, with a WELL column (optional for a single well),
DEPTH_MD and any of the wireline curves below. Missing curves are allowed: real wells
rarely have every log, and LightGBM handles missing values natively.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Wireline curves used as model inputs (FORCE names).
CURVES = ["CALI", "BS", "RSHA", "RMED", "RDEP", "RHOB", "GR", "NPHI", "PEF", "DTC", "SP", "DRHO"]
RESISTIVITY = ["RSHA", "RMED", "RDEP"]
# Curves smoothed over depth windows. Windows are in samples (FORCE spacing is 0.152 m).
WINDOW_CURVES = ["GR", "RHOB", "NPHI", "log_RDEP", "DTC"]
WINDOWS = (5, 25)  # about 0.8 m and 3.8 m
GRADIENT_CURVES = ["GR", "RHOB", "log_RDEP", "DTC"]
LOCATION = ["X_LOC", "Y_LOC", "Z_LOC"]  # map coordinates and true vertical depth (negative)
CATEGORICAL = ["GROUP", "FORMATION"]
REQUIRED = ["DEPTH_MD", "GR"]

MATRIX_DENSITY = 2.65  # g/cc, quartz
FLUID_DENSITY = 1.0


def _well_column(df: pd.DataFrame) -> pd.Series:
    if "WELL" in df.columns:
        return df["WELL"].astype(str)
    return pd.Series("well", index=df.index)


def _robust_scale(values: pd.Series) -> pd.Series:
    """Scale a curve to roughly 0..1 inside one well using its 5th and 95th percentiles.

    Gamma-ray tools are calibrated differently in different wells, so "high GR" is
    relative. Per-well scaling makes the shale/sand contrast comparable across wells.
    """
    lo, hi = np.nanpercentile(values, [5, 95]) if values.notna().any() else (np.nan, np.nan)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-6:
        return pd.Series(np.nan, index=values.index)
    return (values - lo) / (hi - lo)


def validate_input(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    if df.empty:
        raise ValueError("no rows")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return numeric features in the same row order as `df` (categoricals left as text)."""
    validate_input(df)
    data = df.copy()
    for col in CURVES + LOCATION:
        if col not in data.columns:
            data[col] = np.nan
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data["DEPTH_MD"] = pd.to_numeric(data["DEPTH_MD"], errors="coerce")
    data["_well"] = _well_column(data)
    data["_row"] = np.arange(len(data))
    data = data.sort_values(["_well", "DEPTH_MD"], kind="mergesort")

    feats = pd.DataFrame(index=data.index)
    feats["DEPTH_MD"] = data["DEPTH_MD"]
    for col in LOCATION:
        feats[col] = data[col]
    for col in CURVES:
        if col in RESISTIVITY:
            feats[f"log_{col}"] = np.log10(data[col].where(data[col] > 0))
        else:
            feats[col] = data[col]

    # Petrophysics: density porosity and neutron-density separation (large in shale,
    # near zero in clean water-bearing sand, negative in gas sand).
    phid = (MATRIX_DENSITY - feats["RHOB"]) / (MATRIX_DENSITY - FLUID_DENSITY)
    feats["PHID"] = phid
    feats["NPHI_minus_PHID"] = feats["NPHI"] - phid
    # Washout indicator: hole wider than the drill bit, common in soft shale and salt.
    feats["CALI_minus_BS"] = feats["CALI"] - feats["BS"]
    feats["n_curves"] = data[CURVES].notna().sum(axis=1)

    grouped = data["_well"]
    feats["GR_well_scaled"] = feats.groupby(grouped)["GR"].transform(_robust_scale)
    feats["RHOB_well_scaled"] = feats.groupby(grouped)["RHOB"].transform(_robust_scale)
    feats["relative_depth"] = feats.groupby(grouped)["DEPTH_MD"].transform(
        lambda d: (d - d.min()) / max(d.max() - d.min(), 1e-6)
    )

    # Context along the borehole: a geologist reads the shape of the log, not one point.
    for col in WINDOW_CURVES:
        by_well = feats.groupby(grouped)[col]
        for w in WINDOWS:
            feats[f"{col}_mean_{w}"] = by_well.transform(lambda s, w=w: s.rolling(w, center=True, min_periods=1).mean())
            feats[f"{col}_std_{w}"] = by_well.transform(lambda s, w=w: s.rolling(w, center=True, min_periods=2).std())
    for col in GRADIENT_CURVES:
        feats[f"{col}_gradient"] = feats.groupby(grouped)[col].transform(
            lambda s: s.diff().rolling(5, center=True, min_periods=1).mean()
        )

    for col in CATEGORICAL:
        feats[col] = data[col].astype("string").str.strip().str.upper() if col in data else pd.NA

    feats.index = data["_row"].to_numpy()
    return feats.sort_index().reset_index(drop=True)


def feature_names(features: pd.DataFrame) -> list[str]:
    return list(features.columns)
