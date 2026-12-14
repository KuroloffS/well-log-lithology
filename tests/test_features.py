import numpy as np
import pandas as pd
import pytest

from lithology.data import load_train
from lithology.features import CURVES, build_features


@pytest.fixture()
def two_wells(sample_dir):
    df = load_train(sample_dir)
    wells = df.WELL.unique()[:2]
    return df[df.WELL.isin(wells)].reset_index(drop=True)


def test_output_keeps_input_row_order(two_wells):
    shuffled = two_wells.sample(frac=1, random_state=0)
    base = build_features(two_wells)
    feats = build_features(shuffled)
    pd.testing.assert_frame_equal(
        feats.reset_index(drop=True),
        base.loc[shuffled.index].reset_index(drop=True),
    )


def test_wells_do_not_leak_into_each_other(two_wells):
    first = two_wells.WELL.iloc[0]
    alone = build_features(two_wells[two_wells.WELL == first].reset_index(drop=True))
    together = build_features(two_wells)
    pd.testing.assert_frame_equal(alone, together[two_wells.WELL == first].reset_index(drop=True))


def test_only_required_columns_is_enough():
    df = pd.DataFrame({"DEPTH_MD": np.arange(50) * 0.152 + 1000, "GR": np.linspace(20, 120, 50)})
    feats = build_features(df)
    assert len(feats) == 50
    assert feats["RHOB"].isna().all()
    assert feats["GR_well_scaled"].between(-0.2, 1.2).all()
    assert (feats["n_curves"] == 1).all()


def test_missing_required_column_raises():
    with pytest.raises(ValueError, match="GR"):
        build_features(pd.DataFrame({"DEPTH_MD": [1.0, 2.0]}))
    with pytest.raises(ValueError):
        build_features(pd.DataFrame(columns=["DEPTH_MD", "GR"]))


def test_resistivity_is_log_scaled_and_non_positive_becomes_nan():
    df = pd.DataFrame({"DEPTH_MD": [1.0, 2.0, 3.0], "GR": [50, 60, 70], "RDEP": [10.0, 0.0, -5.0]})
    feats = build_features(df)
    assert feats["log_RDEP"].iloc[0] == pytest.approx(1.0)
    assert feats["log_RDEP"].iloc[1:].isna().all()


def test_categories_are_normalised_text():
    df = pd.DataFrame({"DEPTH_MD": [1.0, 2.0], "GR": [50, 60], "GROUP": [" hordaland gp. ", None]})
    feats = build_features(df)
    assert feats["GROUP"].iloc[0] == "HORDALAND GP."
    assert pd.isna(feats["GROUP"].iloc[1])


def test_all_input_curves_become_features(two_wells):
    feats = build_features(two_wells)
    for curve in CURVES:
        assert curve in feats.columns or f"log_{curve}" in feats.columns
