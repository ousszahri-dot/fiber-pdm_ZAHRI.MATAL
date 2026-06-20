"""
test_api.py
===========
Smoke + contract tests. Requires models to be trained first:
    python -m src.train
    pytest -q
"""
from __future__ import annotations

import os

import pytest

from src import config as C

MODELS_READY = all(os.path.exists(p) for p in (
    C.SCALER_PATH, C.CLASSIFIER_PATH, C.RISK_MODEL_PATH,
    C.ANOMALY_MODEL_PATH, C.LABEL_ENCODER_PATH,
))

skip_no_models = pytest.mark.skipif(
    not MODELS_READY, reason="Run `python -m src.train` before testing."
)

HEALTHY = {
    "tx_power_dbm": 2.0, "rx_power_dbm": -10.0, "span_length_km": 40.0,
    "otdr_total_loss_db": 9.0, "otdr_reflectance_db": -46.0, "otdr_event_count": 3,
    "temperature_c": 22.0, "humidity_pct": 50.0, "error_count": 0,
    "alarm_count": 0, "hist_failures_12m": 0,
}
CUT = {
    "tx_power_dbm": 2.0, "rx_power_dbm": -40.0, "span_length_km": 40.0,
    "otdr_total_loss_db": 35.0, "otdr_reflectance_db": -14.0, "otdr_event_count": 6,
    "temperature_c": 22.0, "humidity_pct": 50.0, "error_count": 45,
    "alarm_count": 9, "hist_failures_12m": 1,
}


@skip_no_models
def test_predict_functions_shape():
    from src import predict as P
    out = P.predict_all(HEALTHY)
    assert set(out) >= {"anomaly", "fault", "risk", "recommendation"}
    assert 0.0 <= out["risk"]["failure_risk_30d"] <= 1.0
    assert out["fault"]["fault_type"] in C.FAULT_CLASSES


@skip_no_models
def test_cut_is_high_risk():
    from src import predict as P
    out = P.predict_all(CUT)
    assert out["risk"]["risk_band"] in {"medium", "high"}


@skip_no_models
def test_api_health_and_predict():
    from fastapi.testclient import TestClient
    from api.api import app

    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    r = client.post("/predict", json=HEALTHY)
    assert r.status_code == 200
    body = r.json()
    assert "fault" in body and "risk" in body

    r = client.post("/fault-classification", json=CUT)
    assert r.status_code == 200
    assert "fault_type" in r.json()


def test_preprocessing_handles_partial_record():
    from src import preprocessing
    df = preprocessing.clean_record({"tx_power_dbm": 2.0, "rx_power_dbm": -20.0,
                                     "span_length_km": 40.0, "otdr_total_loss_db": 9.0})
    assert len(df) == 1
    assert df["humidity_pct"].iloc[0] == 50.0  # default filled
