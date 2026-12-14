import numpy as np
import pytest

from lithology.labels import CODES, N_CLASSES, NAMES, PENALTY_MATRIX, codes_to_index, index_to_codes
from lithology.metrics import confusion, penalty_score, per_class_report, per_well_scores, summary

SHALE, MARL, ANHYDRITE = NAMES.index("Shale"), NAMES.index("Marl"), NAMES.index("Anhydrite")


def test_penalty_matrix_shape_and_values():
    assert PENALTY_MATRIX.shape == (N_CLASSES, N_CLASSES)
    assert np.all(np.diag(PENALTY_MATRIX) == 0)
    assert np.allclose(PENALTY_MATRIX, PENALTY_MATRIX.T)
    assert PENALTY_MATRIX.max() == 4.0


def test_codes_round_trip():
    idx = codes_to_index(CODES)
    assert idx.tolist() == list(range(N_CLASSES))
    assert index_to_codes(idx).tolist() == CODES
    with pytest.raises(KeyError):
        codes_to_index([12345])


def test_perfect_prediction_scores_zero():
    y = np.arange(N_CLASSES)
    assert penalty_score(y, y) == 0.0


def test_close_mistakes_cost_less_than_far_ones():
    y = np.array([SHALE, SHALE])
    assert penalty_score(y, np.array([SHALE, MARL])) == pytest.approx(-1.0)  # (0 + 2) / 2
    assert penalty_score(y, np.array([ANHYDRITE, ANHYDRITE])) == pytest.approx(-4.0)


def test_penalty_score_input_checks():
    with pytest.raises(ValueError):
        penalty_score([1, 2], [1])
    with pytest.raises(ValueError):
        penalty_score([], [])


def test_confusion_and_report():
    y = np.array([0, 0, 2, 2, 2])
    p = np.array([0, 2, 2, 2, 0])
    cm = confusion(y, p)
    assert cm.sum() == 5 and cm[0, 0] == 1 and cm[2, 2] == 2
    report = per_class_report(y, p).set_index("lithology")
    assert report.loc["Sandstone", "recall"] == pytest.approx(0.5)
    assert report.loc["Shale", "precision"] == pytest.approx(2 / 3)
    s = summary(y, p)
    assert s["accuracy"] == 0.6 and s["n_samples"] == 5


def test_per_well_scores_sorted_worst_first():
    wells = np.array(["A", "A", "B", "B"])
    y = np.array([2, 2, 2, 2])
    p = np.array([2, 2, 8, 8])
    table = per_well_scores(wells, y, p)
    assert table.well.tolist() == ["B", "A"]
    assert table.penalty_score.tolist() == [-4.0, 0.0]
