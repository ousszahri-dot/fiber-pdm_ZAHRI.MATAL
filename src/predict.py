"""
predict.py
==========
Inference layer. Loads the persisted artifacts once and exposes pure
functions used by both the CLI and the FastAPI app.

Public functions
----------------
detect_anomaly(record)        -> {"is_anomaly", "anomaly_score"}
classify_fault(record)        -> {"fault_type", "confidence", "probabilities"}
predict_risk(record)          -> {"failure_risk_30d", "risk_band"}
predict_all(record)           -> combined dict + a maintenance recommendation

A "record" is a plain dict of raw sensor values (see config.RAW_COLUMNS
minus link_id/timestamp). Cleaning + feature building are applied here so
callers pass raw numbers.
"""
from __future__ import annotations

import functools

import joblib
import numpy as np

from src import config as C
from src import feature_engineering as fe
from src import preprocessing


@functools.lru_cache(maxsize=1)
def _load():
    """Lazy-load all artifacts once (cached)."""
    return {
        "scaler": joblib.load(C.SCALER_PATH),
        "iso": joblib.load(C.ANOMALY_MODEL_PATH),
        "clf": joblib.load(C.CLASSIFIER_PATH),
        "reg": joblib.load(C.RISK_MODEL_PATH),
        "le": joblib.load(C.LABEL_ENCODER_PATH),
    }


def _features(record: dict) -> np.ndarray:
    cleaned = preprocessing.clean_record(record)
    X = fe.feature_matrix(cleaned)
    return _load()["scaler"].transform(X)


def detect_anomaly(record: dict) -> dict:
    iso = _load()["iso"]
    Xs = _features(record)
    pred = iso.predict(Xs)[0]            # -1 anomaly, 1 normal
    score = float(iso.decision_function(Xs)[0])  # higher = more normal
    return {
        "is_anomaly": bool(pred == -1),
        "anomaly_score": round(-score, 4),  # flip so higher = more anomalous
    }


def classify_fault(record: dict) -> dict:
    m = _load()
    Xs = _features(record)
    proba = m["clf"].predict_proba(Xs)[0]
    idx = int(np.argmax(proba))
    fault = m["le"].inverse_transform([idx])[0]
    return {
        "fault_type": str(fault),
        "confidence": round(float(proba[idx]), 4),
        "probabilities": {
            str(cls): round(float(p), 4)
            for cls, p in zip(m["le"].classes_, proba)
        },
    }


def _risk_band(r: float) -> str:
    if r < 0.33:
        return "low"
    if r < 0.66:
        return "medium"
    return "high"


def predict_risk(record: dict) -> dict:
    reg = _load()["reg"]
    Xs = _features(record)
    risk = float(np.clip(reg.predict(Xs)[0], 0, 1))
    return {"failure_risk_30d": round(risk, 4), "risk_band": _risk_band(risk)}


def _recommendation(fault: str, risk_band: str, is_anomaly: bool) -> str:
    if fault == "fiber_cut":
        return "Dispatch emergency repair crew immediately — link down."
    if risk_band == "high":
        return f"Schedule priority maintenance for suspected {fault}."
    if risk_band == "medium" or is_anomaly:
        return f"Add to watch-list; inspect {fault} at next maintenance window."
    return "No action required — link healthy."


def predict_all(record: dict) -> dict:
    anomaly = detect_anomaly(record)
    fault = classify_fault(record)
    risk = predict_risk(record)
    rec = _recommendation(fault["fault_type"], risk["risk_band"], anomaly["is_anomaly"])
    return {
        "anomaly": anomaly,
        "fault": fault,
        "risk": risk,
        "recommendation": rec,
    }


if __name__ == "__main__":
    # demo a contaminated-connector-ish record
    demo = {
        "tx_power_dbm": 2.0, "rx_power_dbm": -24.5, "span_length_km": 40,
        "otdr_total_loss_db": 12.3, "otdr_reflectance_db": -27.0,
        "otdr_event_count": 4, "temperature_c": 23, "humidity_pct": 55,
        "error_count": 6, "alarm_count": 1, "hist_failures_12m": 0,
    }
    import json
    print(json.dumps(predict_all(demo), indent=2))
