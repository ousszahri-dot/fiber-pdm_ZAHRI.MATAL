"""
api.py
======
FastAPI application exposing the predictive-maintenance models.

Endpoints
---------
GET  /health             liveness + whether model artifacts are loaded
POST /predict            full pipeline: anomaly + fault + risk + recommendation
POST /anomaly-detection  IsolationForest only
POST /fault-classification  XGBoost fault class + probabilities

Run locally:
    uvicorn api.api:app --reload
Then open http://127.0.0.1:8000/docs for Swagger UI.
"""
from __future__ import annotations

import os
import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api import schemas
from src import config as C
from src import predict as P

VERSION = "1.0.0"

app = FastAPI(
    title="Fiber-Optic Predictive Maintenance API",
    description=(
        "Proof-of-concept REST API that detects anomalies, classifies faults "
        "and estimates 30-day failure risk for optical links, using models "
        "trained on **SIMULATED** OTDR + power-meter data."
    ),
    version=VERSION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _models_present() -> bool:
    return all(os.path.exists(p) for p in (
        C.SCALER_PATH, C.ANOMALY_MODEL_PATH, C.CLASSIFIER_PATH,
        C.RISK_MODEL_PATH, C.LABEL_ENCODER_PATH,
    ))


@app.get("/health", response_model=schemas.HealthResponse, tags=["system"])
def health():
    return schemas.HealthResponse(
        status="ok", models_loaded=_models_present(), version=VERSION
    )


def _require_models():
    if not _models_present():
        raise HTTPException(
            status_code=503,
            detail="Models not found. Run `python -m src.train` first.",
        )


@app.post("/predict", response_model=schemas.PredictResponse, tags=["inference"])
def predict(record: schemas.MeasurementRecord):
    _require_models()
    t0 = time.perf_counter()
    out = P.predict_all(record.model_dump())
    out["_latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return out


@app.post("/anomaly-detection", response_model=schemas.AnomalyResponse, tags=["inference"])
def anomaly_detection(record: schemas.MeasurementRecord):
    _require_models()
    return P.detect_anomaly(record.model_dump())


@app.post("/fault-classification", response_model=schemas.FaultResponse, tags=["inference"])
def fault_classification(record: schemas.MeasurementRecord):
    _require_models()
    return P.classify_fault(record.model_dump())
