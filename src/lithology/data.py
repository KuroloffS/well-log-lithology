"""Loading the FORCE 2020 CSV files and splitting by well."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from lithology.labels import CODE_TO_INDEX

TARGET_CODE = "FORCE_2020_LITHOFACIES_LITHOLOGY"
TARGET = "label"  # class index 0..11, added by the loaders

# Files from github.com/bolgebrygg/Force-2020-Machine-Learning-competition (lithology_competition/data)
TRAIN_FILE = "train.csv"  # 98 wells with labels
OPEN_TEST_FILES = ("leaderboard_test_features.csv", "leaderboard_test_target.csv")  # 10 wells
BLIND_TEST_FILE = "hidden_test.csv"  # 10 blind wells used for the final ranking


def read_force_csv(path: str | Path) -> pd.DataFrame:
    """Read a FORCE CSV (semicolon separated) and add the class index column if labels exist."""
    df = pd.read_csv(path, sep=";")
    if TARGET_CODE in df.columns:
        df[TARGET] = df[TARGET_CODE].map(CODE_TO_INDEX).astype("int64")
    return df


def load_train(data_dir: str | Path) -> pd.DataFrame:
    return read_force_csv(Path(data_dir) / TRAIN_FILE)


def load_open_test(data_dir: str | Path) -> pd.DataFrame:
    """Leaderboard test wells: features and labels are in two files with the same row order."""
    features = pd.read_csv(Path(data_dir) / OPEN_TEST_FILES[0], sep=";")
    target = pd.read_csv(Path(data_dir) / OPEN_TEST_FILES[1], sep=";")
    same_rows = (features[["WELL", "DEPTH_MD"]].to_numpy() == target[["WELL", "DEPTH_MD"]].to_numpy()).all()
    if len(features) != len(target) or not same_rows:
        raise ValueError("open test features and target are not aligned")
    features[TARGET_CODE] = target[TARGET_CODE].to_numpy()
    features[TARGET] = features[TARGET_CODE].map(CODE_TO_INDEX).astype("int64")
    return features


def load_blind_test(data_dir: str | Path) -> pd.DataFrame:
    return read_force_csv(Path(data_dir) / BLIND_TEST_FILE)


def split_by_well(df: pd.DataFrame, val_fraction: float = 0.15, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out whole wells for validation.

    Neighbouring samples in one well are 15 cm apart and nearly identical, so a random
    row split would leak the answer and give far too optimistic scores. A new well is
    the real use case, so validation uses wells the model has never seen.
    """
    wells = np.array(sorted(df["WELL"].unique()))
    if len(wells) < 2:
        raise ValueError("need at least 2 wells to split by well")
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(len(wells) * val_fraction)))
    val_wells = set(rng.choice(wells, size=n_val, replace=False))
    is_val = df["WELL"].isin(val_wells)
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)
