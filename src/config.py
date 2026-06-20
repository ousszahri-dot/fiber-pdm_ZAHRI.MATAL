"""
config.py
=========
Central configuration for the Fiber-Optic Predictive Maintenance PoC.

All paths, constants, feature lists, label mappings and model
hyper-parameters live here so that the rest of the code base never
hard-codes a magic string or a file path. Import `cfg` (the singleton)
or the individual constants.

NOTE: every dataset produced by this project is SIMULATED. See
src/simulate_data.py and docs/DATASET.md.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"

RAW_CSV = RAW_DIR / "fiber_measurements_raw.csv"
PROCESSED_CSV = PROCESSED_DIR / "fiber_measurements_processed.csv"

# Saved model / artifact filenames
SCALER_PATH = MODELS_DIR / "scaler.joblib"
ANOMALY_MODEL_PATH = MODELS_DIR / "anomaly_isoforest.joblib"
CLASSIFIER_PATH = MODELS_DIR / "fault_classifier_xgb.joblib"
RISK_MODEL_PATH = MODELS_DIR / "risk_regressor_rf.joblib"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.joblib"
FEATURE_LIST_PATH = MODELS_DIR / "feature_list.json"

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
RANDOM_SEED = 42

# --------------------------------------------------------------------------- #
# Domain constants  (illustrative, PoC-level values)
# --------------------------------------------------------------------------- #
# Standard single-mode fibre nominal attenuation @1550 nm is ~0.20 dB/km.
NOMINAL_ATTENUATION_DB_KM = 0.20
# Receiver sensitivity floor used to derive "power margin".
RX_SENSITIVITY_DBM = -28.0

# --------------------------------------------------------------------------- #
# Fault taxonomy
# --------------------------------------------------------------------------- #
# 0 is reserved for the healthy class; faults follow.
FAULT_CLASSES = [
    "healthy",
    "fiber_cut",
    "bending_loss",
    "connector_contamination",
    "splice_loss",
    "progressive_attenuation",
    "optical_power_degradation",
]

# --------------------------------------------------------------------------- #
# Raw measurement columns (what the "sensors" emit)
# --------------------------------------------------------------------------- #
RAW_COLUMNS = [
    "link_id",
    "timestamp",
    "tx_power_dbm",
    "rx_power_dbm",
    "span_length_km",
    "otdr_total_loss_db",
    "otdr_reflectance_db",
    "otdr_event_count",
    "temperature_c",
    "humidity_pct",
    "error_count",
    "alarm_count",
    "hist_failures_12m",
]

# --------------------------------------------------------------------------- #
# Engineered features fed to the models
# (must match feature_engineering.build_features output)
# --------------------------------------------------------------------------- #
FEATURE_COLUMNS = [
    "tx_power_dbm",
    "rx_power_dbm",
    "span_length_km",
    "otdr_total_loss_db",
    "otdr_reflectance_db",
    "otdr_event_count",
    "temperature_c",
    "humidity_pct",
    "error_count",
    "alarm_count",
    "hist_failures_12m",
    # derived
    "insertion_loss_db",       # tx - rx
    "attenuation_db_km",       # insertion_loss / span_length
    "excess_loss_db_km",       # attenuation - nominal
    "power_margin_db",         # rx - rx_sensitivity
    "loss_per_event_db",       # otdr_total_loss / (event_count+1)
    "error_alarm_ratio",       # error_count / (alarm_count+1)
]

TARGET_FAULT = "fault_type"          # categorical label
TARGET_RISK = "failure_risk_30d"     # float in [0, 1]: P(failure within 30 days)

# --------------------------------------------------------------------------- #
# Model hyper-parameters (kept small/sane for a solo PoC)
# --------------------------------------------------------------------------- #
ISOFOREST_PARAMS = {
    "n_estimators": 200,
    "contamination": 0.10,
    "random_state": RANDOM_SEED,
}

XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 5,
    "learning_rate": 0.1,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

RF_REGRESSOR_PARAMS = {
    "n_estimators": 300,
    "max_depth": 12,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

TEST_SIZE = 0.2


class _Cfg:
    """Tiny attribute-access wrapper so callers can do `cfg.RAW_CSV`."""

    def __getattr__(self, name):  # pragma: no cover - trivial
        return globals()[name]


cfg = _Cfg()
