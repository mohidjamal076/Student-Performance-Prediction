"""Load the saved pipeline and predict. No training happens here.

    python -m ml.predict students.csv

The CSV needs these columns: G1, G2, failures, absences, studytime, Medu,
Fedu, internet, age, subject.
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "best_model.joblib"


def load_model(path=MODEL_PATH):
    # Only load model files that you created: joblib can execute code.
    return joblib.load(path)


def predict_records(model, records):
    """records: a list of dicts or a DataFrame."""
    frame = pd.DataFrame(records)
    missing = [c for c in model.feature_names_in_ if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing features: {missing}")
    results = []
    for row in model.predict_proba(frame[list(model.feature_names_in_)]):
        probs = {str(c): float(p) for c, p in zip(model.classes_, row)}
        results.append({"predicted_category": max(probs, key=probs.get),
                        "probabilities": probs})
    return results


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m ml.predict students.csv")
    data = pd.read_csv(sys.argv[1], sep=None, engine="python")
    for result in predict_records(load_model(), data):
        print(result)
