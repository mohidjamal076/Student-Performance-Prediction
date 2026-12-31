import joblib
import pandas as pd
import pytest

from conftest import ROOT, STUDENT


def test_prediction_generation(pipeline):
    probabilities = pipeline.predict_proba(pd.DataFrame([STUDENT]))[0]
    assert len(probabilities) == 3
    assert probabilities.sum() == pytest.approx(1)


def test_real_saved_model():
    """Checks your trained model, if there is one."""
    path = ROOT / "models" / "best_model.joblib"
    if not path.is_file():
        pytest.skip("Train the model first")
    model = joblib.load(path)
    assert model.predict(pd.DataFrame([STUDENT]))[0] in {"Poor", "Average",
                                                        "Good"}
