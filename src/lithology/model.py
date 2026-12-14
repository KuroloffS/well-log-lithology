"""LightGBM lithology classifier: training, prediction with depth smoothing, save and load.

The model is saved as LightGBM's plain-text format plus a JSON file with everything else
needed at prediction time (feature list, category vocabularies, smoothing window). No
pickle files, so a saved model can be inspected and loaded safely.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from lithology.data import TARGET
from lithology.features import CATEGORICAL, build_features
from lithology.labels import N_CLASSES
from lithology.metrics import penalty_score

DEFAULT_PARAMS: dict = {
    "objective": "multiclass",
    "num_class": N_CLASSES,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 1000,  # large leaves: wells differ, so avoid memorising one well
    "feature_fraction": 0.6,
    "bagging_fraction": 0.5,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "cat_l2": 10.0,  # regularise GROUP / FORMATION splits
    "cat_smooth": 50.0,
    "min_data_per_group": 1000,
    "max_bin": 255,
    "seed": 42,
    "deterministic": True,
    "force_row_wise": True,
    "metric": "None",  # early stopping uses the penalty score below
    "verbose": -1,
}

MODEL_FILE = "model.txt"
META_FILE = "model.json"


def class_weights(y: np.ndarray, power: float) -> np.ndarray:
    """Per-sample weights proportional to (class frequency) ** -power, with mean 1.

    power=0 means no weighting; power=1 means fully balanced classes. Values in between
    help rare rocks (coal, dolomite) without wrecking the common ones.
    """
    if power == 0:
        return np.ones(len(y))
    counts = np.bincount(y, minlength=N_CLASSES).astype(float)
    per_class = np.where(counts > 0, counts, 1.0) ** -power
    w = per_class[y]
    return w / w.mean()


def penalty_eval(preds: np.ndarray, data: lgb.Dataset) -> tuple[str, float, bool]:
    """LightGBM eval function: the FORCE penalty score of the argmax prediction."""
    proba = preds.reshape(len(data.get_label()), -1) if preds.ndim == 1 else preds
    return "penalty_score", penalty_score(data.get_label().astype(int), proba.argmax(axis=1)), True


def smooth_probabilities(proba: np.ndarray, wells: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average of class probabilities along depth, inside each well.

    Rock layers are thicker than one 15 cm sample, so single-sample flips are usually
    noise. Rows must already be sorted by well and depth.
    """
    if window <= 1:
        return proba
    out = np.empty_like(proba)
    half = window // 2
    boundaries = np.flatnonzero(np.r_[True, wells[1:] != wells[:-1], True])
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        block = proba[start:end]
        csum = np.vstack([np.zeros((1, block.shape[1])), np.cumsum(block, axis=0)])
        idx = np.arange(len(block))
        lo = np.clip(idx - half, 0, len(block))
        hi = np.clip(idx + half + 1, 0, len(block))
        out[start:end] = (csum[hi] - csum[lo]) / (hi - lo)[:, None]
    return out


@dataclass
class LithologyModel:
    booster: lgb.Booster
    feature_names: list[str]
    vocab: dict[str, list[str]]
    smoothing_window: int = 1
    metadata: dict = field(default_factory=dict)

    # ---------- features ----------
    @staticmethod
    def build_vocab(features: pd.DataFrame) -> dict[str, list[str]]:
        return {c: sorted(features[c].dropna().unique().tolist()) for c in CATEGORICAL}

    @staticmethod
    def encode(features: pd.DataFrame, vocab: dict[str, list[str]]) -> pd.DataFrame:
        """Turn text categories into integer codes; unseen or missing values become NaN."""
        out = features.copy()
        for col in CATEGORICAL:
            mapping = {v: i for i, v in enumerate(vocab[col])}
            out[col] = out[col].map(mapping).astype("float64")
        return out.astype("float64")

    def matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        feats = self.encode(build_features(df), self.vocab)
        return feats[self.feature_names]

    # ---------- training ----------
    @classmethod
    def fit(
        cls,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        params: dict | None = None,
        num_boost_round: int = 1000,
        early_stopping_rounds: int | None = 50,
        class_weight_power: float = 0.0,
        row_step: int = 1,
        drop_features: tuple[str, ...] = (),
        log_every: int = 50,
    ) -> LithologyModel:
        params = {**DEFAULT_PARAMS, **(params or {})}
        train_feats = build_features(train_df)
        val_feats = build_features(val_df)
        vocab = cls.build_vocab(train_feats)
        x_train = cls.encode(train_feats, vocab)
        x_val = cls.encode(val_feats, vocab)
        y_train = train_df[TARGET].to_numpy()
        y_val = val_df[TARGET].to_numpy()

        if row_step > 1:  # neighbouring samples are near-duplicates; thinning trains faster
            keep = np.arange(len(x_train)) % row_step == 0
            x_train, y_train = x_train[keep], y_train[keep]

        names = [c for c in x_train.columns if c not in set(drop_features)]
        categorical = [c for c in CATEGORICAL if c in names]
        x_train, x_val = x_train[names], x_val[names]
        dtrain = lgb.Dataset(
            x_train,
            label=y_train,
            weight=class_weights(y_train, class_weight_power),
            categorical_feature=categorical,
            free_raw_data=True,
        )
        dval = lgb.Dataset(x_val, label=y_val, reference=dtrain, categorical_feature=categorical)
        callbacks = []
        if early_stopping_rounds:
            callbacks.append(lgb.early_stopping(early_stopping_rounds, verbose=False))
        if log_every:
            callbacks.append(lgb.log_evaluation(log_every))
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=num_boost_round,
            valid_sets=[dval],
            valid_names=["validation"],
            feval=penalty_eval,
            callbacks=callbacks,
        )
        metadata = {
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "lightgbm_version": lgb.__version__,
            "best_iteration": int(booster.best_iteration or booster.current_iteration()),
            "params": params,
            "class_weight_power": class_weight_power,
            "row_step": row_step,
            "drop_features": list(drop_features),
            "train_wells": int(train_df["WELL"].nunique()),
            "train_samples": int(len(y_train)),
            "val_wells": int(val_df["WELL"].nunique()),
        }
        return cls(booster=booster, feature_names=names, vocab=vocab, metadata=metadata)

    def tune_smoothing(self, val_df: pd.DataFrame, windows=(1, 3, 5, 9, 15, 25, 41)) -> dict:
        """Pick the smoothing window with the best penalty score on validation wells."""
        y = val_df[TARGET].to_numpy()
        order, wells = self._order(val_df)
        proba = self._raw_proba(val_df)[order]
        scores = {}
        for w in windows:
            pred = smooth_probabilities(proba, wells, w).argmax(axis=1)
            scores[int(w)] = round(penalty_score(y[order], pred), 4)
        self.smoothing_window = max(scores, key=scores.get)
        self.metadata["smoothing_scores_validation"] = scores
        self.metadata["smoothing_window"] = self.smoothing_window
        return scores

    # ---------- prediction ----------
    @staticmethod
    def _order(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        wells = df["WELL"].astype(str).to_numpy() if "WELL" in df else np.full(len(df), "well")
        depth = pd.to_numeric(df["DEPTH_MD"], errors="coerce").to_numpy()
        order = np.lexsort((depth, wells))
        return order, wells[order]

    def _raw_proba(self, df: pd.DataFrame) -> np.ndarray:
        best = self.booster.best_iteration or None
        return self.booster.predict(self.matrix(df), num_iteration=best)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Class probabilities (n_rows x 12) in the input row order, after depth smoothing."""
        order, wells = self._order(df)
        proba_sorted = smooth_probabilities(self._raw_proba(df)[order], wells, self.smoothing_window)
        proba = np.empty_like(proba_sorted)
        proba[order] = proba_sorted
        return proba

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Class index 0..11 for every row, in the input row order."""
        return self.predict_proba(df).argmax(axis=1)

    def feature_importance(self, top: int = 15) -> pd.DataFrame:
        gain = self.booster.feature_importance(importance_type="gain")
        frame = pd.DataFrame({"feature": self.booster.feature_name(), "gain": gain})
        frame["share"] = (frame.gain / frame.gain.sum()).round(4)
        return frame.sort_values("gain", ascending=False).head(top).reset_index(drop=True)

    # ---------- persistence ----------
    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(directory / MODEL_FILE), num_iteration=self.booster.best_iteration or None)
        meta = {
            **self.metadata,
            "feature_names": self.feature_names,
            "vocab": self.vocab,
            "smoothing_window": self.smoothing_window,
        }
        (directory / META_FILE).write_text(json.dumps(meta, indent=2, default=str))
        return directory

    @classmethod
    def load(cls, directory: str | Path) -> LithologyModel:
        directory = Path(directory)
        meta = json.loads((directory / META_FILE).read_text())
        booster = lgb.Booster(model_file=str(directory / MODEL_FILE))
        return cls(
            booster=booster,
            feature_names=meta.pop("feature_names"),
            vocab=meta.pop("vocab"),
            smoothing_window=int(meta.get("smoothing_window", 1)),
            metadata=meta,
        )
