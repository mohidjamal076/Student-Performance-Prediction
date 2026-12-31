"""Loads the saved pipeline once and uses it for inference. Never trains."""
import csv
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
# The saved pipeline refers to code in ml/preprocessing.py, so it must be importable.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class PredictionService:
    def __init__(self, model_dir, reports_dir):
        model_dir = Path(model_dir)
        self.reports_dir = Path(reports_dir)
        self.metadata = json.loads(
            (model_dir / "metadata.json").read_text(encoding="utf-8"))
        # Only load model files you created: joblib can run code.
        self.model = joblib.load(model_dir / "best_model.joblib")
        self.features = list(self.model.feature_names_in_)

    def info(self):
        m = self.metadata
        return {"model_name": m["model_name"],
                "model_version": m["model_version"],
                "training_date": m["training_date"],
                "n_input_features": len(self.features),
                "input_features": self.features,
                "categories": m["categories"]}

    def metrics(self):
        m = self.metadata
        comparison = []
        path = self.reports_dir / "model_comparison.csv"
        if path.is_file():
            with path.open(newline="", encoding="utf-8") as f:
                comparison = list(csv.DictReader(f))
        return {"model_name": m["model_name"],
                "variant": m.get("variant"),
                "model_version": m["model_version"],
                "best_params": m.get("best_params", {}),
                "test_metrics": m["test_metrics"],
                "cv_metrics": m.get("cv_metrics", {}),
                "labels": m["categories"],
                "confusion_matrix": m["confusion_matrix"],
                "model_comparison": comparison}

    def predict(self, records):
        frame = pd.DataFrame(records)[self.features]
        results = []
        for row in self.model.predict_proba(frame):
            probabilities = {str(c): float(p)
                             for c, p in zip(self.model.classes_, row)}
            results.append({
                "predicted_category": max(probabilities,
                                          key=probabilities.get),
                "probabilities": probabilities})
        return results
