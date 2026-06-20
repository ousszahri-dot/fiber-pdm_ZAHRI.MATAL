# AI-Driven Predictive Maintenance API for Fiber-Optic Networks

> Master in Informatics and Telecommunications — Proof-of-Concept
>
> **All data in this project is *simulated*.** There is no public, labelled
> OTDR + optical-power-meter fault dataset suitable for supervised learning,
> so the dataset is generated from physically-motivated rules plus noise
> (`src/simulate_data.py`). The pipeline, models and API are fully functional;
> the *numbers* describe how well the models learn the synthetic process, not
> field performance.

A predictive-maintenance system for optical links that:

- **Detects anomalies** in measurement snapshots (unsupervised IsolationForest)
- **Classifies the likely fault** among 7 conditions (XGBoost multi-class)
- **Estimates 30-day failure risk** as a probability (RandomForest regressor)
- Exposes everything through a **FastAPI REST API** with Swagger UI

The goal is to help technicians **prioritise maintenance**: which links to
inspect first, what fault to expect, and how urgent it is.

---

## Table of Contents
1. [Objectives](#objectives)
2. [Technologies](#technologies)
3. [Architecture](#architecture)
4. [Repository structure](#repository-structure)
5. [Installation](#installation)
6. [Dataset](#dataset)
7. [Training](#training)
8. [Running the API](#running-the-api)
9. [API usage](#api-usage)
10. [Testing](#testing)
11. [Evaluation metrics](#evaluation-metrics)
12. [Assumptions](#assumptions)
13. [Future improvements](#future-improvements)

---

## Objectives
- Monitor optical-network health from OTDR + power-meter measurements.
- Detect abnormal link behaviour without relying solely on labels.
- Classify the most probable fault type.
- Predict degradation/failure risk over a 30-day horizon.
- Serve predictions over HTTP so an OSS/dashboard could consume them.

**Fault taxonomy:** `healthy`, `fiber_cut`, `bending_loss`,
`connector_contamination`, `splice_loss`, `progressive_attenuation`,
`optical_power_degradation`.

> Fault **localisation** (distance-to-fault) is intentionally **out of scope**:
> the simulated dataset carries no labelled fault position. It is listed as
> future work.

---

## Technologies
Python · Pandas · NumPy · Scikit-learn · XGBoost · FastAPI · Uvicorn ·
Matplotlib · Joblib · Pydantic · Pytest · Git/GitHub · VS Code · Google Colab ·
Postman · Swagger UI · Draw.io.

Optional (future work): TensorFlow / PyTorch for an LSTM degradation forecaster.

---

## Architecture

```
        ┌─────────────────────────────────────────────┐
        │   OTDR traces  +  Optical power-meter data    │
        │            (SIMULATED snapshots)              │
        └───────────────────────┬───────────────────────┘
                                │
                                ▼
                    ┌───────────────────────┐
                    │   Preprocessing        │  preprocessing.py
                    │  clean · impute · clip │
                    └───────────┬───────────┘
                                ▼
                    ┌───────────────────────┐
                    │  Feature Engineering   │  feature_engineering.py
                    │ insertion loss, dB/km, │
                    │ excess loss, margin …  │
                    └───────────┬───────────┘
                                ▼
        ┌───────────────────────────────────────────────┐
        │                  ML Models                      │
        │  ┌───────────────┐ ┌──────────────┐ ┌────────┐ │
        │  │ IsolationForest│ │  XGBoost     │ │ Random │ │
        │  │  (anomaly)    │ │ (fault class)│ │ Forest │ │
        │  │               │ │              │ │ (risk) │ │
        │  └───────────────┘ └──────────────┘ └────────┘ │
        └───────────────────────┬───────────────────────┘
                                ▼
                    ┌───────────────────────┐
                    │   Prediction Engine    │  predict.py
                    │ combine + recommend    │
                    └───────────┬───────────┘
                                ▼
                    ┌───────────────────────┐
                    │     FastAPI REST       │  api/api.py
                    │ /health /predict …     │
                    └───────────┬───────────┘
                                ▼
                    ┌───────────────────────┐
                    │  Technician dashboard  │  (out of scope —
                    │   / OSS consumer       │   consumes JSON)
                    └───────────────────────┘
```

A higher-resolution version lives in `docs/architecture.drawio`
(open with [diagrams.net](https://app.diagrams.net)).

---

## Repository structure

```
fiber-pdm/
├── api/                 # FastAPI app + Pydantic schemas
│   ├── api.py
│   └── schemas.py
├── data/
│   ├── raw/             # raw/simulated CSVs (sample committed; full ignored)
│   └── processed/       # cleaned CSVs (generated)
├── docs/                # design docs + Draw.io diagram + API reference
├── models/              # trained .joblib artifacts (generated, git-ignored)
├── notebooks/           # Colab/Jupyter EDA + experiments
├── postman/             # Postman collection for the API
├── presentation/        # PPT content + exported slides
├── results/             # metrics JSON + plots (generated)
├── screenshots/         # images for the PPT/report
├── src/                 # all Python source (pipeline + models)
│   ├── config.py
│   ├── simulate_data.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluation.py
│   └── predict.py
├── tests/               # pytest suite
├── requirements.txt
├── .gitignore
└── README.md
```

**Folder purposes**

| Folder | Purpose |
|---|---|
| `api/` | HTTP layer: endpoints + request/response validation |
| `data/raw` | Input measurements. A 200-row sample is committed; full set is regenerated |
| `data/processed` | Cleaned output of `preprocessing.py` |
| `docs/` | Dataset/model/API design docs + editable architecture diagram |
| `models/` | Persisted scaler + 3 models + label encoder (created by training) |
| `notebooks/` | Exploratory analysis & training experiments (Colab-friendly) |
| `postman/` | Importable collection with example requests |
| `presentation/` | Slide content and exported deck |
| `results/` | Confusion matrix, feature importance, metrics JSON |
| `screenshots/` | Captures used in slides/report |
| `src/` | Reusable, importable pipeline code |
| `tests/` | Contract + smoke tests |

---

## Installation

**Requirements:** Python 3.10–3.12.

```bash
# 1. clone
git clone https://github.com/<your-username>/fiber-pdm.git
cd fiber-pdm

# 2. create + activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. install dependencies
pip install -r requirements.txt
```

> **Google Colab:** open `notebooks/01_explore_and_train.ipynb`, run the
> first cell (`!pip install -r requirements.txt` after cloning), then run all.

---

## Dataset

The dataset is **simulated** by `src/simulate_data.py`. Each row is one
measurement snapshot of one optical link.

| Column | Unit | Description |
|---|---|---|
| `link_id` | — | Synthetic link identifier |
| `timestamp` | ISO | Snapshot time |
| `tx_power_dbm` | dBm | Transmit launch power |
| `rx_power_dbm` | dBm | Received power |
| `span_length_km` | km | Fibre span length |
| `otdr_total_loss_db` | dB | OTDR end-to-end loss |
| `otdr_reflectance_db` | dB | Worst-event reflectance (more negative = better) |
| `otdr_event_count` | — | Number of OTDR events |
| `temperature_c` | °C | Ambient temperature |
| `humidity_pct` | % | Relative humidity |
| `error_count` | — | Errored seconds / bit errors in window |
| `alarm_count` | — | Hardware alarms in window |
| `hist_failures_12m` | — | Failures on this link in last 12 months |
| `fault_type` | label | Ground-truth condition (target 1) |
| `failure_risk_30d` | [0,1] | P(failure within 30 days) (target 2) |

**Engineered features** (added by `feature_engineering.py`): `insertion_loss_db`,
`attenuation_db_km`, `excess_loss_db_km`, `power_margin_db`,
`loss_per_event_db`, `error_alarm_ratio`.

Generate the full dataset:

```bash
python -m src.simulate_data --rows 6000
```

See `docs/DATASET.md` for the data-generating logic and example records.

---

## Training

```bash
# generates data if missing, cleans, trains 3 models, writes metrics+plots
python -m src.train
```

Outputs:
- `models/` → `scaler.joblib`, `anomaly_isoforest.joblib`,
  `fault_classifier_xgb.joblib`, `risk_regressor_rf.joblib`, `label_encoder.joblib`
- `results/` → `classification_report.json`, `regression_report.json`,
  `confusion_matrix.png`, `feature_importance.png`

---

## Running the API

```bash
uvicorn api.api:app --reload
```

- Swagger UI: <http://127.0.0.1:8000/docs>
- ReDoc: <http://127.0.0.1:8000/redoc>

---

## API usage

### `GET /health`
```json
{ "status": "ok", "models_loaded": true, "version": "1.0.0" }
```

### `POST /predict`
Request:
```json
{
  "tx_power_dbm": 2.0,
  "rx_power_dbm": -24.5,
  "span_length_km": 40.0,
  "otdr_total_loss_db": 12.3,
  "otdr_reflectance_db": -27.0,
  "otdr_event_count": 4,
  "temperature_c": 23.0,
  "humidity_pct": 55.0,
  "error_count": 6,
  "alarm_count": 1,
  "hist_failures_12m": 0
}
```
Response (illustrative shape — values depend on your trained model):
```json
{
  "anomaly": { "is_anomaly": true, "anomaly_score": 0.13 },
  "fault": {
    "fault_type": "connector_contamination",
    "confidence": 0.99,
    "probabilities": { "connector_contamination": 0.99, "...": 0.0 }
  },
  "risk": { "failure_risk_30d": 0.42, "risk_band": "medium" },
  "recommendation": "Add to watch-list; inspect connector_contamination at next maintenance window.",
  "_latency_ms": 4.1
}
```

Other endpoints: `POST /anomaly-detection`, `POST /fault-classification`
(same request body). Full reference: `docs/API.md`.

cURL example:
```bash
curl -X POST http://127.0.0.1:8000/fault-classification \
  -H "Content-Type: application/json" \
  -d @postman/sample_connector.json
```

---

## Testing

```bash
python -m src.train      # models must exist first
pytest -q
```

Tests cover prediction-function contracts, a sanity check that a fiber-cut
record yields elevated risk, partial-record handling, and the API endpoints
via FastAPI's `TestClient`.

---

## Evaluation metrics

Reported in `results/` after training:

- **Classification:** accuracy, macro precision/recall/F1, per-class F1,
  confusion matrix, one-vs-rest macro ROC-AUC.
- **Risk regression:** MAE, RMSE, R².
- **API:** response time (`_latency_ms` field) and throughput (measure with a
  load tool such as `hey` or Locust — see `docs/API.md`).

> Fill the actual numbers into your report/PPT **after running training on your
> machine**. They are not pre-filled here on purpose.

---

## Assumptions
- No real labelled OTDR fault dataset is available → data is simulated and
  clearly marked as such everywhere.
- Snapshots are treated as independent (no per-link time series), so the core
  models are tabular. This is why no LSTM is in the trained pipeline.
- Nominal fibre attenuation 0.20 dB/km @1550 nm; Rx sensitivity −28 dBm — used
  to derive features. These are illustrative PoC constants, easily changed in
  `config.py`.
- `failure_risk_30d` is a *defined* function of simulated state (a known
  ground truth the regressor approximates), not observed field outcomes.

---

## Future improvements
- Ingest real time-series per link and add an **LSTM/Autoencoder** degradation
  forecaster (scaffold + justification in `docs/MODELS.md`).
- **Fault localisation** (distance-to-fault) using full OTDR trace arrays.
- Model versioning + a lightweight technician **dashboard** (Streamlit).
- Containerise (Docker) and add CI (GitHub Actions) running `pytest`.
- Probability calibration + drift monitoring.

---

## License
Academic project — provided as-is for educational purposes.
