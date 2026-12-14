"""Lithology classes, display colors and the FORCE 2020 penalty matrix.

The FORCE dataset stores lithology as 5-digit codes (for example 65000 = Shale).
The model works with class indices 0..11 in the order below, which is the order
used by the competition's penalty matrix.
"""

from __future__ import annotations

import numpy as np

# code -> (index, name, color for plots)
LITHOLOGIES: dict[int, tuple[int, str, str]] = {
    30000: (0, "Sandstone", "#f4d03f"),
    65030: (1, "Sandstone/Shale", "#d4ac0d"),
    65000: (2, "Shale", "#7d8c8c"),
    80000: (3, "Marl", "#a3d9a5"),
    74000: (4, "Dolomite", "#c39bd3"),
    70000: (5, "Limestone", "#5dade2"),
    70032: (6, "Chalk", "#d6eaf8"),
    88000: (7, "Halite", "#f5b7b1"),
    86000: (8, "Anhydrite", "#e59866"),
    99000: (9, "Tuff", "#a04000"),
    90000: (10, "Coal", "#17202a"),
    93000: (11, "Basement", "#e74c3c"),
}

N_CLASSES = len(LITHOLOGIES)
CODES: list[int] = sorted(LITHOLOGIES, key=lambda c: LITHOLOGIES[c][0])
NAMES: list[str] = [LITHOLOGIES[c][1] for c in CODES]
COLORS: list[str] = [LITHOLOGIES[c][2] for c in CODES]
CODE_TO_INDEX: dict[int, int] = {c: LITHOLOGIES[c][0] for c in CODES}

# Cost of predicting column j when the truth is row i (0 on the diagonal).
# Geologically close mistakes cost less: Shale -> Marl costs 2.0, Shale -> Anhydrite 4.0.
# Source: penalty_matrix.npy in github.com/bolgebrygg/Force-2020-Machine-Learning-competition
PENALTY_MATRIX = np.array(
    [
        [0.0, 2.0, 3.5, 3.0, 3.75, 3.5, 3.5, 4.0, 4.0, 2.5, 3.875, 3.25],
        [2.0, 0.0, 2.375, 2.75, 4.0, 3.75, 3.75, 3.875, 4.0, 3.0, 3.75, 3.0],
        [3.5, 2.375, 0.0, 2.0, 3.5, 3.5, 3.75, 4.0, 4.0, 2.75, 3.25, 3.0],
        [3.0, 2.75, 2.0, 0.0, 2.5, 2.0, 2.25, 4.0, 4.0, 3.375, 3.75, 3.25],
        [3.75, 4.0, 3.5, 2.5, 0.0, 2.625, 2.875, 3.75, 3.25, 3.0, 4.0, 3.625],
        [3.5, 3.75, 3.5, 2.0, 2.625, 0.0, 1.375, 4.0, 3.75, 3.5, 4.0, 3.625],
        [3.5, 3.75, 3.75, 2.25, 2.875, 1.375, 0.0, 4.0, 3.75, 3.125, 4.0, 3.75],
        [4.0, 3.875, 4.0, 4.0, 3.75, 4.0, 4.0, 0.0, 2.75, 3.75, 3.75, 4.0],
        [4.0, 4.0, 4.0, 4.0, 3.25, 3.75, 3.75, 2.75, 0.0, 4.0, 4.0, 3.875],
        [2.5, 3.0, 2.75, 3.375, 3.0, 3.5, 3.125, 3.75, 4.0, 0.0, 2.5, 3.25],
        [3.875, 3.75, 3.25, 3.75, 4.0, 4.0, 4.0, 3.75, 4.0, 2.5, 0.0, 4.0],
        [3.25, 3.0, 3.0, 3.25, 3.625, 3.625, 3.75, 4.0, 3.875, 3.25, 4.0, 0.0],
    ]
)


def codes_to_index(codes) -> np.ndarray:
    """Map FORCE lithology codes to class indices. Unknown codes raise KeyError."""
    return np.array([CODE_TO_INDEX[int(c)] for c in codes], dtype=np.int64)


def index_to_codes(index) -> np.ndarray:
    return np.array([CODES[int(i)] for i in index], dtype=np.int64)


def index_to_names(index) -> list[str]:
    return [NAMES[int(i)] for i in index]
