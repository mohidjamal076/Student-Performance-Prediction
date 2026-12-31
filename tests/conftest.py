"""Shared fixtures. Tests use a small model trained on made-up data, so they do
not depend on your dataset or change your real model, reports or history."""
import json
import socket
import sys
import threading
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "frontend")]

from ml import model_selection, preprocessing as prep  # noqa: E402

STUDENT = {"G1": 12, "G2": 13, "failures": 0, "absences": 4, "studytime": 2,
           "Medu": 3, "Fedu": 2, "internet": "yes", "age": 17,
           "subject": "Math"}


def make_raw(n=120, seed=0):
    """Made-up rows with the same columns as the UCI files."""
    rng = np.random.default_rng(seed)
    data = {c: rng.choice(["yes", "no"], n) for c in prep.EXPECTED}
    ranges = {"age": (15, 22), "Medu": (0, 4), "Fedu": (0, 4),
              "traveltime": (1, 4), "studytime": (1, 4), "failures": (0, 3),
              "famrel": (1, 5), "freetime": (1, 5), "goout": (1, 5),
              "Dalc": (1, 5), "Walc": (1, 5), "health": (1, 5),
              "absences": (0, 20)}
    for column, (low, high) in ranges.items():
        data[column] = rng.integers(low, high + 1, n)
    grade = rng.integers(2, 20, n)
    for column in ("G1", "G2", "G3"):
        data[column] = np.clip(grade + rng.integers(-1, 2, n), 0, 20)
    return pd.DataFrame(data)


@pytest.fixture(scope="session")
def training_data():
    df = make_raw().assign(subject=["Math", "Portuguese"] * 60)
    return df[prep.INPUTS], prep.make_target(df["G3"])


@pytest.fixture(scope="session")
def pipeline(training_data):
    X, y = training_data
    model = model_selection.get_models()["Logistic Regression"]
    return prep.build_pipeline(model, ["grade_mean"]).fit(X, y)


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory, pipeline):
    folder = tmp_path_factory.mktemp("artifacts")
    joblib.dump(pipeline, folder / "best_model.joblib")
    metrics = {k: 0.5 for k in ("accuracy", "macro_precision", "macro_recall",
                                "macro_f1", "weighted_f1", "poor_recall")}
    (folder / "metadata.json").write_text(json.dumps({
        "model_name": "Test model", "variant": "original",
        "model_version": "0.0-test", "training_date": "2026-01-01T00:00:00",
        "categories": prep.LABELS, "test_metrics": metrics,
        "confusion_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}))
    (folder / "model_comparison.csv").write_text(
        "model,variant,cv_macro_f1,test_macro_f1,test_accuracy\n"
        "Test model,original,0.5,0.5,0.5\n")
    return folder


@pytest.fixture
def api_env(artifacts, tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(artifacts))
    monkeypatch.setenv("REPORTS_DIR", str(artifacts))
    monkeypatch.setenv("DB_PATH", str(tmp_path / "history.db"))


@pytest.fixture
def client(api_env):
    from fastapi.testclient import TestClient
    from backend.main import app
    with TestClient(app) as test_client:  # "with" runs the model loading
        yield test_client


@pytest.fixture
def live_api(api_env, monkeypatch):
    """A real server on a free port, for the frontend integration tests."""
    import uvicorn
    from backend.main import app
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port,
                                           log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 20
    while not server.started:
        assert time.time() < deadline, "API did not start"
        time.sleep(0.05)
    monkeypatch.setenv("API_URL", f"http://127.0.0.1:{port}")
    yield
    server.should_exit = True
    thread.join(timeout=10)
