import joblib
import numpy as np


def test_model_training(pipeline, training_data):
    X, y = training_data
    assert set(pipeline.classes_) == {"Poor", "Average", "Good"}
    assert (pipeline.predict(X) == y).mean() > 0.7


def test_serialization_and_loading(pipeline, training_data, tmp_path):
    X, _ = training_data
    path = tmp_path / "model.joblib"
    joblib.dump(pipeline, path)
    loaded = joblib.load(path)
    assert np.allclose(loaded.predict_proba(X), pipeline.predict_proba(X))
