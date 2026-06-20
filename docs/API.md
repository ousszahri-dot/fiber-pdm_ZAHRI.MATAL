# API Reference

Base URL (local): `http://127.0.0.1:8000`
Interactive docs: `/docs` (Swagger UI) · `/redoc`

All POST endpoints accept the same JSON body — a `MeasurementRecord`.

## Request schema — `MeasurementRecord`
| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `tx_power_dbm` | float | ✓ | — | Transmit launch power (dBm) |
| `rx_power_dbm` | float | ✓ | — | Received power (dBm) |
| `span_length_km` | float | ✓ | — | Fibre span length (km) |
| `otdr_total_loss_db` | float | ✓ | — | OTDR end-to-end loss (dB) |
| `otdr_reflectance_db` | float | | −45.0 | Worst-event reflectance (dB) |
| `otdr_event_count` | int | | 3 | Number of OTDR events |
| `temperature_c` | float | | 22.0 | Ambient temperature (°C) |
| `humidity_pct` | float | | 50.0 | Relative humidity (%) |
| `error_count` | int | | 0 | Errored seconds / bit errors |
| `alarm_count` | int | | 0 | Hardware alarms in window |
| `hist_failures_12m` | int | | 0 | Failures on link in last 12 months |

---

## `GET /health`
Liveness + whether model artifacts are loaded.

**200**
```json
{ "status": "ok", "models_loaded": true, "version": "1.0.0" }
```

---

## `POST /predict`
Full pipeline: anomaly + fault + risk + recommendation.

**200**
```json
{
  "anomaly": { "is_anomaly": true, "anomaly_score": 0.1347 },
  "fault": {
    "fault_type": "connector_contamination",
    "confidence": 0.9975,
    "probabilities": {
      "healthy": 0.0, "fiber_cut": 0.0, "bending_loss": 0.0025,
      "connector_contamination": 0.9975, "splice_loss": 0.0,
      "progressive_attenuation": 0.0, "optical_power_degradation": 0.0
    }
  },
  "risk": { "failure_risk_30d": 0.421, "risk_band": "medium" },
  "recommendation": "Add to watch-list; inspect connector_contamination at next maintenance window.",
  "_latency_ms": 4.1
}
```
> Values above are illustrative from one simulated run; yours depend on the
> trained model and seed.

---

## `POST /anomaly-detection`
IsolationForest only.

**200**
```json
{ "is_anomaly": true, "anomaly_score": 0.1347 }
```
`anomaly_score`: higher = more anomalous.

---

## `POST /fault-classification`
XGBoost fault class + full probability vector.

**200**
```json
{
  "fault_type": "fiber_cut",
  "confidence": 0.99,
  "probabilities": { "fiber_cut": 0.99, "...": 0.0 }
}
```

---

## Errors
| Code | Meaning |
|---|---|
| 422 | Body failed validation (missing/typed field) — Pydantic detail |
| 503 | Models not found — run `python -m src.train` first |

---

## Measuring API performance for the report
**Response time:** read the `_latency_ms` field on `/predict`, or time a cURL:
```bash
curl -o /dev/null -s -w "%{time_total}\n" -X POST \
  http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d @postman/sample_connector.json
```
**Throughput:** use a load tester (install separately), e.g.:
```bash
# hey — 2000 requests, 50 concurrent
hey -n 2000 -c 50 -m POST -T application/json \
  -D postman/sample_connector.json http://127.0.0.1:8000/predict
```
Record requests/sec + p95 latency in your slides.
