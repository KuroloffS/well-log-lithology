import pandas as pd
import pytest

from lithology.predictor import Predictor, has_tops


def test_has_tops():
    assert has_tops(pd.DataFrame({"GROUP": [None, "VIKING GP."]}))
    assert not has_tops(pd.DataFrame({"GROUP": [None, None], "GR": [1, 2]}))
    assert not has_tops(pd.DataFrame({"GR": [1, 2]}))


def test_routing(models_root):
    predictor = Predictor.load(models_root)
    logs = pd.DataFrame({"DEPTH_MD": [1000.0, 1000.152], "GR": [80.0, 40.0]})
    assert predictor.choose(logs) == "logs-only"
    assert predictor.choose(logs.assign(GROUP="VIKING GP.")) == "with-tops"


def test_falls_back_to_the_only_model(models_root):
    predictor = Predictor.load(models_root)
    only_tops = Predictor({"with-tops": predictor.models["with-tops"]})
    assert only_tops.choose(pd.DataFrame({"DEPTH_MD": [1.0], "GR": [50.0]})) == "with-tops"


def test_empty_predictor(tmp_path):
    with pytest.raises(LookupError):
        Predictor.load(tmp_path).choose(pd.DataFrame({"DEPTH_MD": [1.0], "GR": [50.0]}))


def test_logs_only_model_ignores_tops_and_location(models_root):
    model = Predictor.load(models_root).models["logs-only"]
    assert not {"GROUP", "FORMATION", "X_LOC", "Y_LOC", "Z_LOC"} & set(model.feature_names)
