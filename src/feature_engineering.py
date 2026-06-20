"""
feature_engineering.py
======================
Turns cleaned raw measurements into the model-ready feature matrix.

The derived features encode optical-domain knowledge so the models do not
have to rediscover physics from scratch:

* insertion_loss_db  = tx - rx                      (total link loss)
* attenuation_db_km  = insertion_loss / span        (loss density)
* excess_loss_db_km  = attenuation - nominal(0.20)  (loss above ideal fibre)
* power_margin_db    = rx - receiver_sensitivity    (how close to going dark)
* loss_per_event_db  = otdr_total_loss / (events+1) (avg loss per OTDR event)
* error_alarm_ratio  = errors / (alarms+1)          (noise vs hard alarms)

These are the same six derived columns listed in config.FEATURE_COLUMNS.
build_features() is used by train.py (batch) and predict.py (single row).
"""
from __future__ import annotations

import pandas as pd

from src import config as C


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived feature columns. Input must already be cleaned."""
    df = df.copy()

    df["insertion_loss_db"] = df["tx_power_dbm"] - df["rx_power_dbm"]
    df["attenuation_db_km"] = df["insertion_loss_db"] / df["span_length_km"].clip(lower=0.1)
    df["excess_loss_db_km"] = (df["attenuation_db_km"] - C.NOMINAL_ATTENUATION_DB_KM).clip(lower=0)
    df["power_margin_db"] = df["rx_power_dbm"] - C.RX_SENSITIVITY_DBM
    df["loss_per_event_db"] = df["otdr_total_loss_db"] / (df["otdr_event_count"] + 1)
    df["error_alarm_ratio"] = df["error_count"] / (df["alarm_count"] + 1)

    return df


def feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the columns in config.FEATURE_COLUMNS, in order."""
    df = build_features(df)
    return df[C.FEATURE_COLUMNS]


if __name__ == "__main__":
    # quick smoke test on processed data
    from src import preprocessing
    d = preprocessing.load_raw()
    d = preprocessing.clean(d)
    X = feature_matrix(d)
    print("[feature_engineering] feature matrix shape:", X.shape)
    print(X.head().to_string())
