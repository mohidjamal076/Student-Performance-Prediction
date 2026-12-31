import numpy as np

from ml import preprocessing as prep
from conftest import make_raw


def test_dataset_loading(tmp_path):
    make_raw(10).to_csv(tmp_path / "m.csv", sep=";", index=False)
    make_raw(12, 1).to_csv(tmp_path / "p.csv", sep=";", index=False)
    df = prep.load_both(tmp_path / "m.csv", tmp_path / "p.csv")
    assert len(df) == 22
    assert set(df["subject"]) == {"Math", "Portuguese"}


def test_target_thresholds():
    import pandas as pd
    target = prep.make_target(pd.Series([0, 9, 10, 14, 15, 20]))
    assert target.tolist() == ["Poor", "Poor", "Average", "Average",
                               "Good", "Good"]


def test_preprocessing_has_no_missing_values(training_data, pipeline):
    X, _ = training_data
    broken = X.head(5).copy()
    broken["absences"] = broken["absences"].astype(float)
    broken.iloc[0, broken.columns.get_loc("absences")] = np.nan
    matrix = pipeline[:-1].transform(broken)
    assert not np.isnan(np.asarray(matrix, dtype=float)).any()


def test_feature_transformation(training_data):
    X, _ = training_data
    out = prep.FeatureEngineer(("grade_mean", "parent_edu")).fit_transform(X)
    assert np.allclose(out["grade_mean"], (X["G1"] + X["G2"]) / 2)
    assert np.allclose(out["parent_edu"], (X["Medu"] + X["Fedu"]) / 2)
    assert "grade_mean" not in X  # the input is not modified


def test_target_is_not_a_model_input():
    assert "G3" not in prep.INPUTS
