"""Evaluation metrics: the FORCE penalty score plus standard classification metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from lithology.labels import N_CLASSES, NAMES, PENALTY_MATRIX


def penalty_score(y_true, y_pred) -> float:
    """FORCE 2020 competition score: minus the mean penalty. 0 is perfect, higher is better.

    The competition winner scored -0.469 on the 10 blind wells.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same length")
    if len(y_true) == 0:
        raise ValueError("empty input")
    return float(-PENALTY_MATRIX[y_true, y_pred].mean())


def confusion(y_true, y_pred) -> np.ndarray:
    """Confusion matrix with rows = truth and columns = prediction, all 12 classes."""
    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64)), 1)
    return cm


def per_class_report(y_true, y_pred) -> pd.DataFrame:
    """Precision, recall, F1 and support for every class present in the truth or predictions."""
    cm = confusion(y_true, y_pred)
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        recall = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    report = pd.DataFrame(
        {
            "lithology": NAMES,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    )
    return report[(report.support > 0) | (predicted > 0)].reset_index(drop=True)


def summary(y_true, y_pred) -> dict[str, float]:
    """Headline metrics. Macro F1 averages only over classes present in the truth."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    report = per_class_report(y_true, y_pred)
    present = report[report.support > 0]
    return {
        "penalty_score": round(penalty_score(y_true, y_pred), 4),
        "accuracy": round(float((y_true == y_pred).mean()), 4),
        "macro_f1": round(float(present.f1.mean()), 4),
        "n_samples": int(len(y_true)),
    }


def per_well_scores(wells, y_true, y_pred) -> pd.DataFrame:
    """Penalty score and accuracy for each well, worst well first."""
    frame = pd.DataFrame({"well": wells, "y": y_true, "p": y_pred})
    rows = []
    for well, g in frame.groupby("well", sort=False):
        rows.append(
            {
                "well": well,
                "penalty_score": round(penalty_score(g.y, g.p), 4),
                "accuracy": round(float((g.y == g.p).mean()), 4),
                "n_samples": len(g),
            }
        )
    return pd.DataFrame(rows).sort_values("penalty_score").reset_index(drop=True)
