"""FORCE-shaped synthetic wells for tests, CI and a no-download quickstart.

Each well is a stack of rock layers. Every lithology has typical log responses
(shale: high gamma ray; sandstone: low gamma ray and lower density; halite: very low
density and gamma ray; coal: very low density). Noise, a compaction trend, per-well tool
calibration and missing curves make it look like real data. The numbers it produces are
only for checking that the code works; they say nothing about real-data accuracy.

    python -m lithology.synthetic --out data/sample
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from lithology.data import BLIND_TEST_FILE, OPEN_TEST_FILES, TARGET_CODE, TRAIN_FILE
from lithology.labels import CODES

STEP = 0.152  # metres between samples, as in FORCE

# index: (frequency, GR, RHOB, NPHI, DTC, log10 RDEP, PEF)
RESPONSES = {
    0: (0.16, 45, 2.30, 0.18, 85, 0.6, 2.0),  # Sandstone
    1: (0.12, 75, 2.38, 0.27, 95, 0.4, 2.6),  # Sandstone/Shale
    2: (0.45, 105, 2.45, 0.36, 110, 0.2, 3.1),  # Shale
    3: (0.05, 65, 2.45, 0.24, 90, 0.6, 3.6),  # Marl
    4: (0.02, 30, 2.78, 0.10, 52, 1.6, 3.1),  # Dolomite
    5: (0.05, 25, 2.62, 0.08, 58, 1.4, 5.0),  # Limestone
    6: (0.03, 18, 2.28, 0.22, 80, 0.9, 4.8),  # Chalk
    7: (0.02, 10, 2.05, 0.00, 67, 2.8, 4.6),  # Halite
    8: (0.015, 15, 2.95, 0.00, 50, 2.6, 5.0),  # Anhydrite
    9: (0.02, 80, 2.35, 0.30, 105, 0.5, 2.8),  # Tuff
    10: (0.01, 45, 1.45, 0.45, 125, 1.8, 0.2),  # Coal
    11: (0.005, 120, 2.67, 0.05, 55, 2.5, 3.0),  # Basement
}
GROUPS = ["NORDLAND GP.", "HORDALAND GP.", "ROGALAND GP.", "SHETLAND GP.", "VIKING GP.", "DUNLIN GP."]


def make_well(name: str, rng: np.random.Generator, n_samples: int = 4000) -> pd.DataFrame:
    classes = np.array(list(RESPONSES))
    freq = np.array([RESPONSES[c][0] for c in classes])
    freq = freq / freq.sum()

    labels = np.empty(n_samples, dtype=int)
    i = 0
    while i < n_samples:
        thickness = int(rng.gamma(2.0, 25)) + 3  # samples per layer
        labels[i : i + thickness] = rng.choice(classes, p=freq)
        i += thickness

    top = rng.uniform(400, 1500)
    depth = top + np.arange(n_samples) * STEP
    resp = np.array([RESPONSES[c][1:] for c in labels], dtype=float)
    compaction = (depth - depth.min()) / 3000  # rocks get denser and faster with depth
    gr_gain, gr_offset = rng.uniform(0.85, 1.2), rng.uniform(-10, 10)  # tool calibration

    def noisy(values, scale):
        smooth = pd.Series(values).rolling(5, center=True, min_periods=1).mean().to_numpy()
        return smooth + rng.normal(0, scale, n_samples)

    df = pd.DataFrame(
        {
            "WELL": name,
            "DEPTH_MD": depth,
            "X_LOC": rng.uniform(430000, 480000),
            "Y_LOC": rng.uniform(6460000, 6800000),
            "Z_LOC": -(depth - 25),
            "GROUP": np.array(GROUPS)[np.minimum((np.arange(n_samples) * len(GROUPS)) // n_samples, len(GROUPS) - 1)],
            "FORMATION": pd.NA,
            "CALI": noisy(np.where(np.isin(labels, [2, 7]), 14.0, 12.4), 0.4),
            "BS": 12.25,
            "RSHA": np.nan,
            "RMED": 10 ** noisy(resp[:, 4] - 0.1, 0.08),
            "RDEP": 10 ** noisy(resp[:, 4], 0.08),
            "RHOB": noisy(resp[:, 1] + 0.15 * compaction, 0.03),
            "GR": noisy(resp[:, 0] * gr_gain + gr_offset, 6),
            "NPHI": noisy(resp[:, 2] - 0.05 * compaction, 0.02),
            "PEF": noisy(resp[:, 5], 0.25),
            "DTC": noisy(resp[:, 3] - 10 * compaction, 3),
            "SP": noisy(np.where(np.isin(labels, [0, 1]), -40.0, 0.0), 4),
            "DRHO": rng.normal(0, 0.02, n_samples),
            TARGET_CODE: np.array([CODES[c] for c in labels]),
            "FORCE_2020_LITHOFACIES_CONFIDENCE": 1.0,
        }
    )
    # Real wells miss curves: drop some at random, per well.
    for col, p_missing in {"NPHI": 0.3, "PEF": 0.4, "SP": 0.3, "RMED": 0.1, "DTC": 0.1}.items():
        if rng.random() < p_missing:
            df[col] = np.nan
    return df


def write_dataset(
    out: str | Path, n_train: int = 12, n_open: int = 3, n_blind: int = 3, n_samples: int = 4000, seed: int = 0
) -> Path:
    """Write train / open test / blind test files with the same names and format as FORCE."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    wells = [make_well(f"SYN-{i + 1:02d}", rng, n_samples) for i in range(n_train + n_open + n_blind)]
    train = pd.concat(wells[:n_train], ignore_index=True)
    open_test = pd.concat(wells[n_train : n_train + n_open], ignore_index=True)
    blind = pd.concat(wells[n_train + n_open :], ignore_index=True)

    train.to_csv(out / TRAIN_FILE, sep=";", index=False)
    blind.to_csv(out / BLIND_TEST_FILE, sep=";", index=False)
    labels = [TARGET_CODE, "FORCE_2020_LITHOFACIES_CONFIDENCE"]
    open_test.drop(columns=labels).to_csv(out / OPEN_TEST_FILES[0], sep=";", index=False)
    open_test[["WELL", "DEPTH_MD", TARGET_CODE]].to_csv(out / OPEN_TEST_FILES[1], sep=";", index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/sample")
    parser.add_argument("--train-wells", type=int, default=12)
    parser.add_argument("--samples-per-well", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    path = write_dataset(args.out, n_train=args.train_wells, n_samples=args.samples_per_well, seed=args.seed)
    print(f"Synthetic FORCE-format wells written to {path}/")


if __name__ == "__main__":
    main()
