"""
train.py
========
Trains and persists all three models of the PoC:

1. Anomaly detector   — IsolationForest (unsupervised). Flags measurements
   that deviate from the learned 'normal' manifold. Useful because real
   networks see novel failure modes that aren't in any label set.

2. Fault classifier   — XGBoost multi-class. Given a measurement, predict
   which of the 7 conditions (healthy + 6 faults) it is. Chosen over a
   single tree / logistic because the decision boundaries between fault
   types (e.g. splice vs connector) are non-linear and feature-interaction
   heavy; gradient boosting handles this with little tuning and gives
   feature importances for the report.

3. Risk regressor     — RandomForestRegressor. Predicts continuous
   failure_risk_30d in [0,1]. RF chosen for robustness to feature scaling,
   low tuning burden, and stable behaviour on a modest synthetic dataset.

Why not LSTM here: our PoC dataset is snapshot-based, not per-link long
sequences, so there is no temporal structure for an LSTM to exploit. We
document an LSTM degradation-forecaster as future work (see docs/MODELS.md).

Artifacts are written to models/ via joblib and metrics to results/.

Run:
    python -m src.train
"""
from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from src import config as C
from src import feature_engineering as fe
from src import preprocessing


def _ensure_dirs() -> None:
    for d in (C.MODELS_DIR, C.RESULTS_DIR):
        os.makedirs(d, exist_ok=True)


def load_dataset() -> pd.DataFrame:
    """Load raw (simulating if absent), clean, and return a labelled frame."""
    if not os.path.exists(C.RAW_CSV):
        print("[train] raw data missing — generating simulated dataset…")
        from src import simulate_data
        df = simulate_data.generate()
        os.makedirs(os.path.dirname(C.RAW_CSV), exist_ok=True)
        df.to_csv(C.RAW_CSV, index=False)
    df = preprocessing.clean(preprocessing.load_raw())
    return df


def main() -> None:
    _ensure_dirs()
    df = load_dataset()

    X = fe.feature_matrix(df)
    y_fault = df[C.TARGET_FAULT]
    y_risk = df[C.TARGET_RISK]

    # ---- shared scaler (fit on full feature matrix) ----------------------- #
    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)

    # ---- 1. anomaly detector (unsupervised, trained on healthy only) ------ #
    healthy_mask = (y_fault == "healthy").values
    iso = IsolationForest(**C.ISOFOREST_PARAMS)
    iso.fit(scaler.transform(X[healthy_mask]))

    # ---- 2. fault classifier (supervised) --------------------------------- #
    le = LabelEncoder().fit(C.FAULT_CLASSES)
    y_enc = le.transform(y_fault)
    Xtr, Xte, ytr, yte = train_test_split(
        X_scaled, y_enc, test_size=C.TEST_SIZE,
        random_state=C.RANDOM_SEED, stratify=y_enc,
    )
    clf = XGBClassifier(
        **C.XGB_PARAMS,
        num_class=len(C.FAULT_CLASSES),
        objective="multi:softprob",
        eval_metric="mlogloss",
    )
    clf.fit(Xtr, ytr)

    # ---- 3. risk regressor (supervised) ----------------------------------- #
    Xtr_r, Xte_r, rtr, rte = train_test_split(
        X_scaled, y_risk, test_size=C.TEST_SIZE, random_state=C.RANDOM_SEED,
    )
    reg = RandomForestRegressor(**C.RF_REGRESSOR_PARAMS)
    reg.fit(Xtr_r, rtr)

    # ---- persist artifacts ------------------------------------------------ #
    joblib.dump(scaler, C.SCALER_PATH)
    joblib.dump(iso, C.ANOMALY_MODEL_PATH)
    joblib.dump(clf, C.CLASSIFIER_PATH)
    joblib.dump(reg, C.RISK_MODEL_PATH)
    joblib.dump(le, C.LABEL_ENCODER_PATH)
    with open(C.FEATURE_LIST_PATH, "w") as f:
        json.dump(C.FEATURE_COLUMNS, f, indent=2)

    print("[train] artifacts saved to", C.MODELS_DIR)

    # ---- evaluate + persist metrics --------------------------------------- #
    from src import evaluation
    evaluation.evaluate_all(
        clf=clf, reg=reg, le=le,
        Xte=Xte, yte=yte, Xte_r=Xte_r, rte=rte,
    )
    print("[train] done. Metrics written to", C.RESULTS_DIR)


if __name__ == "__main__":
    main()
