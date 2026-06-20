"""
simulate_data.py
================
Generate a **SIMULATED** fiber-optic monitoring dataset for the PoC.

⚠️  THIS DATA IS NOT REAL.
There is no public, labelled OTDR + power-meter fault dataset that is
both free and large enough for supervised learning, so we synthesise one
from physically-motivated rules + noise. The goal is a dataset that is
*plausible* and *internally consistent* — good enough to demonstrate the
full ML + API pipeline — NOT a substitute for field data.

Each row = one measurement snapshot of one optical link at one timestamp.
A link is assigned a ground-truth condition (healthy or one fault type),
and the sensor readings are drawn from distributions conditioned on that
condition. A continuous `failure_risk_30d` target is derived from the
severity of the degradation plus history, then lightly noised.

Run:
    python -m src.simulate_data --rows 6000 --out data/raw/fiber_measurements_raw.csv
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src import config as C


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _base_healthy(n: int, rng) -> dict:
    """Healthy link baseline readings."""
    span = rng.uniform(5, 80, n)  # km
    tx = rng.normal(2.0, 0.4, n)  # dBm, typical Tx launch power
    nominal_loss = span * C.NOMINAL_ATTENUATION_DB_KM
    connector_splice_loss = rng.normal(1.2, 0.3, n)  # fixed component losses
    insertion_loss = nominal_loss + connector_splice_loss + rng.normal(0, 0.15, n)
    rx = tx - insertion_loss
    return {
        "span_length_km": span,
        "tx_power_dbm": tx,
        "rx_power_dbm": rx,
        "otdr_total_loss_db": insertion_loss + rng.normal(0, 0.1, n),
        "otdr_reflectance_db": rng.normal(-45, 3, n),  # good (very negative) reflectance
        "otdr_event_count": rng.integers(2, 6, n).astype(float),
        "temperature_c": rng.normal(22, 6, n),
        "humidity_pct": rng.normal(50, 15, n).clip(5, 99),
        "error_count": rng.poisson(1, n).astype(float),
        "alarm_count": rng.poisson(0.2, n).astype(float),
        "hist_failures_12m": rng.poisson(0.3, n).astype(float),
    }


def _apply_fault(d: dict, fault: str, mask: np.ndarray, rng) -> None:
    """Mutate dict arrays in-place where `mask` is True, per fault physics."""
    k = int(mask.sum())
    if k == 0:
        return

    if fault == "fiber_cut":
        # Catastrophic: huge loss, Rx collapses near noise floor, strong back-reflection
        d["otdr_total_loss_db"][mask] += rng.uniform(15, 40, k)
        d["rx_power_dbm"][mask] = rng.uniform(-45, -32, k)
        d["otdr_reflectance_db"][mask] = rng.normal(-14, 2, k)  # reflective break
        d["otdr_event_count"][mask] += rng.integers(1, 3, k)
        d["error_count"][mask] += rng.poisson(40, k)
        d["alarm_count"][mask] += rng.poisson(8, k)

    elif fault == "bending_loss":
        # Macro/micro-bend: moderate excess loss, NOT reflective
        extra = rng.uniform(1.5, 6.0, k)
        d["otdr_total_loss_db"][mask] += extra
        d["rx_power_dbm"][mask] -= extra
        d["otdr_event_count"][mask] += rng.integers(1, 2, k)
        d["error_count"][mask] += rng.poisson(6, k)
        d["alarm_count"][mask] += rng.poisson(2, k)

    elif fault == "connector_contamination":
        # Dirty connector: excess loss + degraded (less negative) reflectance
        extra = rng.uniform(0.8, 3.5, k)
        d["otdr_total_loss_db"][mask] += extra
        d["rx_power_dbm"][mask] -= extra
        d["otdr_reflectance_db"][mask] = rng.normal(-28, 3, k)
        d["otdr_event_count"][mask] += 1
        d["error_count"][mask] += rng.poisson(4, k)
        d["alarm_count"][mask] += rng.poisson(1, k)

    elif fault == "splice_loss":
        # Bad fusion splice: localized excess loss, low reflectance, +1 event
        extra = rng.uniform(0.5, 2.5, k)
        d["otdr_total_loss_db"][mask] += extra
        d["rx_power_dbm"][mask] -= extra
        d["otdr_reflectance_db"][mask] = rng.normal(-50, 3, k)
        d["otdr_event_count"][mask] += 1
        d["error_count"][mask] += rng.poisson(3, k)
        d["alarm_count"][mask] += rng.poisson(1, k)

    elif fault == "progressive_attenuation":
        # Slow ageing / water ingress: elevated dB/km, more history, warmer/humid
        extra = rng.uniform(2.0, 8.0, k)
        d["otdr_total_loss_db"][mask] += extra
        d["rx_power_dbm"][mask] -= extra
        d["humidity_pct"][mask] = (d["humidity_pct"][mask] + rng.uniform(15, 40, k)).clip(5, 99)
        d["hist_failures_12m"][mask] += rng.integers(1, 4, k)
        d["error_count"][mask] += rng.poisson(8, k)
        d["alarm_count"][mask] += rng.poisson(2, k)

    elif fault == "optical_power_degradation":
        # Tx/laser ageing: Tx droops, Rx follows, loss roughly normal
        droop = rng.uniform(2.0, 6.0, k)
        d["tx_power_dbm"][mask] -= droop
        d["rx_power_dbm"][mask] -= droop
        d["hist_failures_12m"][mask] += rng.integers(0, 2, k)
        d["error_count"][mask] += rng.poisson(5, k)
        d["alarm_count"][mask] += rng.poisson(1, k)


def _risk_from_state(df: pd.DataFrame, rng) -> np.ndarray:
    """
    Derive a continuous 30-day failure-risk target in [0,1].
    Higher excess loss, lower power margin, more history/alarms -> higher risk.
    This is a *defined* function of the simulated state plus noise — it is the
    'ground truth' the regressor learns to approximate.
    """
    insertion = df["tx_power_dbm"] - df["rx_power_dbm"]
    atten = insertion / df["span_length_km"].clip(lower=1)
    excess = (atten - C.NOMINAL_ATTENUATION_DB_KM).clip(lower=0)
    margin = (df["rx_power_dbm"] - C.RX_SENSITIVITY_DBM)

    z = (
        0.9 * excess
        + 0.10 * df["alarm_count"]
        + 0.06 * df["error_count"]
        + 0.35 * df["hist_failures_12m"]
        - 0.10 * margin
        - 1.2
    )
    risk = 1.0 / (1.0 + np.exp(-z))            # logistic squash to (0,1)
    risk = (risk + rng.normal(0, 0.04, len(df))).clip(0, 1)
    return risk


def generate(rows: int = 6000, seed: int = C.RANDOM_SEED) -> pd.DataFrame:
    rng = _rng(seed)

    # Class mix: mostly healthy, faults spread across the rest (realistic imbalance)
    fault_probs = {
        "healthy": 0.45,
        "fiber_cut": 0.05,
        "bending_loss": 0.10,
        "connector_contamination": 0.12,
        "splice_loss": 0.10,
        "progressive_attenuation": 0.10,
        "optical_power_degradation": 0.08,
    }
    classes = list(fault_probs.keys())
    probs = np.array(list(fault_probs.values()))
    probs = probs / probs.sum()
    labels = rng.choice(classes, size=rows, p=probs)

    d = _base_healthy(rows, rng)

    for fault in classes:
        if fault == "healthy":
            continue
        _apply_fault(d, fault, labels == fault, rng)

    # Clip Rx to a physical floor
    d["rx_power_dbm"] = np.clip(d["rx_power_dbm"], -50, 5)

    # Assemble frame
    df = pd.DataFrame(d)
    df[C.TARGET_FAULT] = labels

    # link ids + timestamps (hourly snapshots across ~N links)
    n_links = max(50, rows // 40)
    df["link_id"] = ["LINK-" + str(i).zfill(4) for i in rng.integers(1, n_links + 1, rows)]
    start = datetime(2025, 1, 1)
    df["timestamp"] = [start + timedelta(hours=int(h)) for h in rng.integers(0, 24 * 90, rows)]

    df[C.TARGET_RISK] = _risk_from_state(df, rng).round(4)

    # Order columns: raw schema first, then targets
    ordered = C.RAW_COLUMNS + [C.TARGET_FAULT, C.TARGET_RISK]
    df = df[ordered]

    # Round float sensor columns for readability
    float_cols = [
        "tx_power_dbm", "rx_power_dbm", "span_length_km", "otdr_total_loss_db",
        "otdr_reflectance_db", "temperature_c", "humidity_pct",
    ]
    df[float_cols] = df[float_cols].round(2)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate SIMULATED fiber dataset.")
    ap.add_argument("--rows", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=C.RANDOM_SEED)
    ap.add_argument("--out", type=str, default=str(C.RAW_CSV))
    args = ap.parse_args()

    df = generate(args.rows, args.seed)
    out = args.out
    import os
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[simulate_data] Wrote {len(df)} SIMULATED rows -> {out}")
    print(df[C.TARGET_FAULT].value_counts().to_string())


if __name__ == "__main__":
    main()
