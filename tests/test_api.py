import pytest

from conftest import STUDENT


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    body = client.get("/model/info").json()
    assert body["model_name"] == "Test model"
    assert body["n_input_features"] == 10
    assert body["categories"] == ["Poor", "Average", "Good"]


def test_single_prediction_is_saved(client):
    response = client.post("/predict", json=STUDENT)
    assert response.status_code == 200
    body = response.json()
    assert set(body["probabilities"]) == {"Poor", "Average", "Good"}
    assert sum(body["probabilities"].values()) == pytest.approx(1)
    history = client.get("/predictions/history").json()
    assert history[0]["prediction_id"] == body["prediction_id"]
    assert history[0]["input"] == STUDENT
    assert client.get("/predictions/stats").json()["total"] == 1


def test_batch_prediction(client):
    response = client.post("/predict/batch",
                           json={"records": [STUDENT, STUDENT]})
    assert response.status_code == 200
    assert response.json()["count"] == 2


def test_model_metrics(client):
    body = client.get("/model/metrics").json()
    assert "macro_f1" in body["test_metrics"]
    assert len(body["model_comparison"]) == 1


@pytest.mark.parametrize("change", [
    {"G1": 25}, {"age": 9}, {"subject": "History"}, {"G3": 10}])
def test_invalid_input(client, change):
    assert client.post("/predict", json={**STUDENT, **change}).status_code == 422


def test_missing_feature(client):
    data = {k: v for k, v in STUDENT.items() if k != "G2"}
    response = client.post("/predict", json=data)
    assert response.status_code == 422
    assert "G2" in str(response.json())


@pytest.mark.parametrize("value", ["twelve", "12", 12.5, None])
def test_wrong_data_type(client, value):
    response = client.post("/predict", json={**STUDENT, "G1": value})
    assert response.status_code == 422


def test_empty_batch(client):
    assert client.post("/predict/batch", json={"records": []}).status_code == 422


def test_model_not_loaded(api_env, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from backend.main import app
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "missing"))
    with TestClient(app) as client:
        assert client.get("/health").json()["model_loaded"] is False
        assert client.post("/predict", json=STUDENT).status_code == 503
