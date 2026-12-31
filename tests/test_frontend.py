"""Streamlit pages talking to a real running API."""
import io

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import api_client
import batch_utils
from conftest import ROOT, STUDENT

PAGES = ROOT / "frontend" / "pages"


def page(name):
    return AppTest.from_file(str(PAGES / name), default_timeout=30)


@pytest.mark.parametrize("name", [
    "dashboard.py", "model_evaluation.py", "prediction_history.py"])
def test_page_talks_to_api(live_api, name):
    at = page(name).run()
    assert not at.exception
    assert not at.error


def test_valid_input_gives_prediction(live_api):
    at = page("single_prediction.py").run()
    at.button[0].click().run()
    assert not at.exception
    assert not at.error
    assert at.metric[0].value in {"Poor", "Average", "Good"}


def test_invalid_input_gives_error(live_api):
    with pytest.raises(api_client.ApiError, match="G1"):
        api_client.call("POST", "/predict", json={**STUDENT, "G1": 99})


def test_backend_down_shows_error(monkeypatch):
    monkeypatch.setenv("API_URL", "http://127.0.0.1:1")
    at = page("dashboard.py").run()
    assert "Cannot reach the API" in at.error[0].value


def test_csv_upload_shows_results_and_download(live_api, monkeypatch):
    # AppTest cannot upload a file itself, so the uploader is replaced.
    csv = pd.DataFrame([STUDENT, STUDENT]).to_csv(index=False).encode()
    monkeypatch.setattr(st, "file_uploader", lambda *a, **k: io.BytesIO(csv))
    at = page("batch_prediction.py").run()
    at.button[0].click().run()
    assert not at.exception
    assert not at.error
    assert len(at.dataframe[0].value) == 2
    assert "predicted_category" in at.dataframe[0].value
    assert len(at.get("download_button")) == 1


def test_csv_validation():
    frame = batch_utils.read_csv(io.StringIO("G1;G2\n1;2\n"))
    records, errors = batch_utils.validate(frame)
    assert not records and "Missing columns" in errors[0]
    bad = pd.DataFrame([{**STUDENT, "G1": "abc"}])
    assert "G1" in batch_utils.validate(bad)[1][0]
    no_subject = pd.DataFrame([STUDENT]).drop(columns="subject")
    records, errors = batch_utils.validate(no_subject, "Math")
    assert records[0]["subject"] == "Math" and not errors


def test_download_content():
    prediction = {"prediction_id": 1, "predicted_category": "Good",
                  "probabilities": {"Good": 0.9, "Average": 0.1, "Poor": 0.0}}
    text = batch_utils.results_table([STUDENT], [prediction]).to_csv(index=False)
    assert "predicted_category" in text and "Good" in text
