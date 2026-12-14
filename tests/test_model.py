import numpy as np
import pytest

from lithology.data import TARGET, load_blind_test
from lithology.metrics import penalty_score
from lithology.model import LithologyModel, class_weights, smooth_probabilities


def test_beats_majority_baseline_on_unseen_wells(trained_model, sample_dir):
    blind = load_blind_test(sample_dir)
    y = blind[TARGET].to_numpy()
    model_score = penalty_score(y, trained_model.predict(blind))
    baseline = penalty_score(y, np.full_like(y, 2))  # always Shale
    assert model_score > baseline + 0.3


def test_probabilities_are_valid(trained_model, sample_dir):
    blind = load_blind_test(sample_dir)
    proba = trained_model.predict_proba(blind)
    assert proba.shape == (len(blind), 12)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_prediction_does_not_depend_on_row_order(trained_model, sample_dir):
    blind = load_blind_test(sample_dir)
    shuffled = blind.sample(frac=1, random_state=1)
    np.testing.assert_array_equal(trained_model.predict(shuffled), trained_model.predict(blind)[shuffled.index])


def test_save_and_load_give_identical_predictions(trained_model, model_dir, sample_dir):
    blind = load_blind_test(sample_dir)
    loaded = LithologyModel.load(model_dir)
    assert loaded.smoothing_window == trained_model.smoothing_window
    np.testing.assert_allclose(loaded.predict_proba(blind), trained_model.predict_proba(blind), atol=1e-9)


def test_smoothing_stays_inside_each_well():
    proba = np.zeros((6, 12))
    proba[:3, 0] = 1.0  # well A: all class 0
    proba[3:, 2] = 1.0  # well B: all class 2
    wells = np.array(["A"] * 3 + ["B"] * 3)
    out = smooth_probabilities(proba, wells, window=5)
    assert out[:3].argmax(axis=1).tolist() == [0, 0, 0]
    assert out[3:].argmax(axis=1).tolist() == [2, 2, 2]
    assert np.allclose(out.sum(axis=1), 1.0)


def test_smoothing_removes_single_sample_flips():
    proba = np.zeros((9, 12))
    proba[:, 2] = 0.9
    proba[:, 0] = 0.1
    proba[4] = 0
    proba[4, 0] = 1.0  # one noisy sample
    out = smooth_probabilities(proba, np.array(["A"] * 9), window=5)
    assert (out.argmax(axis=1) == 2).all()


@pytest.mark.parametrize("power", [0.0, 0.5, 1.0])
def test_class_weights_have_mean_one(power):
    y = np.array([2] * 90 + [0] * 9 + [10])
    w = class_weights(y, power)
    assert w.mean() == pytest.approx(1.0)
    if power > 0:
        assert w[-1] > w[0]  # the rare class weighs more


def test_metadata_is_saved(model_dir):
    loaded = LithologyModel.load(model_dir)
    assert loaded.metadata["best_iteration"] >= 1
    assert "smoothing_scores_validation" in loaded.metadata
    assert set(loaded.vocab) == {"GROUP", "FORMATION"}
