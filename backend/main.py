"""FastAPI backend.  Run from the project folder:

    uvicorn backend.main:app --reload
    Swagger UI: http://127.0.0.1:8000/docs
"""
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from backend.database import History
from backend.schemas import (BatchRequest, BatchResponse, Health, ModelInfo,
                             Prediction, StudentInput)
from backend.services.prediction_service import ROOT, PredictionService

log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app):
    """Load the model once, when the API starts."""
    model_dir = Path(os.getenv("MODEL_DIR", ROOT / "models"))
    reports_dir = Path(os.getenv("REPORTS_DIR", ROOT / "reports"))
    app.state.history = History(os.getenv("DB_PATH", ROOT / "data" / "history.db"))
    try:
        app.state.service = PredictionService(model_dir, reports_dir)
        log.info("Model loaded from %s", model_dir)
    except Exception:
        app.state.service = None
        log.exception("Could not load the model from %s", model_dir)
    yield


app = FastAPI(title="Student Performance Prediction API", version="1.0.0",
              description="Educational estimates only, not a judgment of a "
                          "student's ability or future.",
              lifespan=lifespan)


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    log.error("Unhandled error on %s", request.url.path, exc_info=exc)
    return JSONResponse(status_code=500,
                        content={"detail": "Internal server error"})


def get_service():
    if app.state.service is None:
        raise HTTPException(503, "Model is not loaded. See the server log.")
    return app.state.service


def run_predictions(students):
    service = get_service()
    inputs = [s.model_dump() for s in students]
    results = service.predict(inputs)
    name = service.metadata["model_name"]
    version = service.metadata["model_version"]
    ids = app.state.history.add_many(inputs, results, name, version)
    return [{"prediction_id": i, **r, "model_name": name,
             "model_version": version} for i, r in zip(ids, results)]


@app.get("/health", response_model=Health)
def health():
    loaded = app.state.service is not None
    return {"status": "ok" if loaded else "degraded", "model_loaded": loaded}


@app.get("/model/info", response_model=ModelInfo)
def model_info():
    return get_service().info()


@app.get("/model/metrics")
def model_metrics():
    return get_service().metrics()


@app.post("/predict", response_model=Prediction)
def predict(student: StudentInput):
    return run_predictions([student])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest):
    predictions = run_predictions(batch.records)
    return {"count": len(predictions), "predictions": predictions}


@app.get("/predictions/history")
def prediction_history(limit: int = Query(100, ge=1, le=1000),
                       offset: int = Query(0, ge=0)):
    return app.state.history.list(limit, offset)


@app.get("/predictions/stats")
def prediction_stats():
    return app.state.history.stats()
