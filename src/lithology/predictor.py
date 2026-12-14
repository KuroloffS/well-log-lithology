"""Route each well to the right model.

Formation tops (GROUP / FORMATION) are the strongest inputs, but a LAS file from the field
usually has only curves. Two models are trained:

  with-tops  logs + engineered features + well location + GROUP / FORMATION
  logs-only  logs + engineered features only

A request that carries tops goes to `with-tops`; anything else goes to `logs-only`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from lithology.features import CATEGORICAL
from lithology.model import META_FILE, LithologyModel

VARIANTS = ("with-tops", "logs-only")


def has_tops(df: pd.DataFrame) -> bool:
    return any(col in df.columns and df[col].notna().any() for col in CATEGORICAL)


@dataclass
class Predictor:
    models: dict[str, LithologyModel]

    @classmethod
    def load(cls, root: str | Path) -> Predictor:
        root = Path(root)
        models = {v: LithologyModel.load(root / v) for v in VARIANTS if (root / v / META_FILE).exists()}
        return cls(models)

    def choose(self, df: pd.DataFrame) -> str:
        if not self.models:
            raise LookupError("no trained models found")
        if has_tops(df) and "with-tops" in self.models:
            return "with-tops"
        if "logs-only" in self.models:
            return "logs-only"
        return next(iter(self.models))

    def predict_proba(self, df: pd.DataFrame) -> tuple[str, object]:
        name = self.choose(df)
        return name, self.models[name].predict_proba(df)
