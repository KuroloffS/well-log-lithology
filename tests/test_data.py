import pandas as pd
import pytest

from lithology.data import TARGET, load_blind_test, load_open_test, load_train, split_by_well


def test_loaders_add_class_index(sample_dir):
    for loader in (load_train, load_open_test, load_blind_test):
        df = loader(sample_dir)
        assert df[TARGET].between(0, 11).all()
        assert {"WELL", "DEPTH_MD", "GR"} <= set(df.columns)


def test_sets_share_no_wells(sample_dir):
    train, open_test, blind = load_train(sample_dir), load_open_test(sample_dir), load_blind_test(sample_dir)
    assert not set(train.WELL) & set(open_test.WELL)
    assert not set(train.WELL) & set(blind.WELL)


def test_split_by_well_keeps_wells_whole(sample_dir):
    df = load_train(sample_dir)
    train, val = split_by_well(df, val_fraction=0.34, seed=3)
    assert not set(train.WELL) & set(val.WELL)
    assert len(train) + len(val) == len(df)
    assert val.WELL.nunique() == 2


def test_split_needs_two_wells():
    with pytest.raises(ValueError):
        split_by_well(pd.DataFrame({"WELL": ["A", "A"]}))


def test_open_test_alignment_is_checked(sample_dir, tmp_path):
    for name in ("leaderboard_test_features.csv", "leaderboard_test_target.csv"):
        (tmp_path / name).write_text((sample_dir / name).read_text())
    target = pd.read_csv(tmp_path / "leaderboard_test_target.csv", sep=";")
    target.iloc[::-1].to_csv(tmp_path / "leaderboard_test_target.csv", sep=";", index=False)
    with pytest.raises(ValueError, match="aligned"):
        load_open_test(tmp_path)
