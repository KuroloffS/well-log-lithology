from __future__ import annotations

import pytest

from lithology.data import load_open_test, load_train
from lithology.features import CATEGORICAL, LOCATION
from lithology.model import LithologyModel
from lithology.synthetic import write_dataset


@pytest.fixture(scope="session")
def sample_dir(tmp_path_factory):
    return write_dataset(tmp_path_factory.mktemp("data"), n_train=6, n_open=2, n_blind=2, n_samples=1500, seed=1)


@pytest.fixture(scope="session")
def trained_model(sample_dir) -> LithologyModel:
    model = LithologyModel.fit(
        load_train(sample_dir),
        load_open_test(sample_dir),
        num_boost_round=80,
        early_stopping_rounds=20,
        row_step=1,
        log_every=0,
    )
    model.tune_smoothing(load_open_test(sample_dir))
    return model


@pytest.fixture(scope="session")
def logs_only_model(sample_dir) -> LithologyModel:
    return LithologyModel.fit(
        load_train(sample_dir),
        load_open_test(sample_dir),
        num_boost_round=80,
        early_stopping_rounds=20,
        drop_features=tuple(CATEGORICAL + LOCATION),
        log_every=0,
    )


@pytest.fixture(scope="session")
def models_root(trained_model, logs_only_model, tmp_path_factory):
    root = tmp_path_factory.mktemp("models")
    trained_model.save(root / "with-tops")
    logs_only_model.save(root / "logs-only")
    return root


@pytest.fixture(scope="session")
def model_dir(models_root):
    return models_root / "with-tops"
