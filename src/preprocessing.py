"""
preprocessing.py
================
Cleans raw measurement data and prepares it for feature engineering.

Responsibilities
----------------
* Load raw CSV (or accept a DataFrame / dict for the API path).
* Coerce dtypes, parse timestamps.
* Handle missing values (median impute for numerics).
* Clip physically impossible sensor values to sane bounds.
* Remove exact duplicate rows.

It deliberately does NOT create derived features — that is the job of
feature_engineering.py — so the same cleaning logic is reused at training
time (batch CSV) and at inference time (single JSON record from the API).
"""
from __future__ import annotations

import pandas as pd

from src import config as C

# Physical clip bounds for raw sensor columns
_BOUNDS = {
    "tx_power_dbm": (-10, 10),
    "rx_power_dbm": (-50, 5),
    "span_length_km": (0.1, 200),
    "otdr_total_loss_db": (0, 80),
    "otdr_reflectance_db": (-70, 0),
    "otdr_event_count": (0, 100),
    "temperature_c": (-40, 80),
    "humidity_pct": (0, 100),
    "error_count": (0, 100000),
    "alarm_count": (0, 100000),
    "hist_failures_12m": (0, 100),
}


def load_raw(path=None) -> pd.DataFrame:
    """Load the raw simulated CSV from disk."""
    path = path or C.RAW_CSV
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply cleaning steps. Returns a new DataFrame (does not mutate input)."""
    df = df.copy()

    # Parse timestamp if present
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    # Numeric coercion + median impute for the raw sensor columns we know about
    numeric_cols = [c for c in _BOUNDS if c in df.columns]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # Clip to physical bounds
    for col, (lo, hi) in _BOUNDS.items():
        if col in df.columns:
            df[col] = df[col].clip(lo, hi)

    # Drop exact duplicates (ignore timestamp/link to catch repeated readings)
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def clean_record(record: dict) -> pd.DataFrame:
    """
    Clean a single inbound API record (dict) into a 1-row DataFrame.
    Missing optional fields are filled with neutral defaults so the API
    never 500s on a partially-specified payload.
    """
    defaults = {
        "tx_power_dbm": 2.0,
        "rx_power_dbm": -20.0,
        "span_length_km": 40.0,
        "otdr_total_loss_db": 9.0,
        "otdr_reflectance_db": -45.0,
        "otdr_event_count": 3,
        "temperature_c": 22.0,
        "humidity_pct": 50.0,
        "error_count": 0,
        "alarm_count": 0,
        "hist_failures_12m": 0,
    }
    merged = {**defaults, **{k: v for k, v in record.items() if v is not None}}
    df = pd.DataFrame([merged])
    return clean(df)


def run(raw_path=None, out_path=None) -> pd.DataFrame:
    """Batch entry point: load -> clean -> save processed CSV."""
    out_path = out_path or C.PROCESSED_CSV
    df = clean(load_raw(raw_path))
    import os
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"[preprocessing] Cleaned {len(df)} rows -> {out_path}")
    return df


if __name__ == "__main__":
    run()
