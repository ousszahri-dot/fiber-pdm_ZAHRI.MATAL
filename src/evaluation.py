"""
evaluation.py
=============
Computes and persists evaluation metrics + plots for the trained models.

Classification (fault classifier):
    accuracy, precision/recall/F1 (macro + per-class), confusion matrix,
    one-vs-rest ROC-AUC (macro).

Regression (risk model):
    MAE, RMSE, R².

Outputs:
    results/classification_report.json
    results/regression_report.json
    results/confusion_matrix.png
    results/feature_importance.png

All numbers come from running on the SIMULATED held-out test set. Do not
quote these as real-world performance — they describe the model's ability
to learn the synthetic data-generating process.
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from src import config as C


def evaluate_all(clf, reg, le, Xte, yte, Xte_r, rte) -> dict:
    os.makedirs(C.RESULTS_DIR, exist_ok=True)

    # ---------------- classification ---------------- #
    y_pred = clf.predict(Xte)
    y_proba = clf.predict_proba(Xte)

    acc = accuracy_score(yte, y_pred)
    report = classification_report(
        yte, y_pred, target_names=le.classes_, output_dict=True, zero_division=0
    )
    try:
        auc = roc_auc_score(yte, y_proba, multi_class="ovr", average="macro")
    except ValueError:
        auc = None

    clf_metrics = {
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "macro_precision": round(float(report["macro avg"]["precision"]), 4),
        "macro_recall": round(float(report["macro avg"]["recall"]), 4),
        "roc_auc_ovr_macro": round(float(auc), 4) if auc is not None else None,
        "per_class": {
            cls: {
                "precision": round(report[cls]["precision"], 4),
                "recall": round(report[cls]["recall"], 4),
                "f1": round(report[cls]["f1-score"], 4),
                "support": int(report[cls]["support"]),
            }
            for cls in le.classes_
        },
        "note": "Metrics computed on SIMULATED held-out test set.",
    }
    with open(C.RESULTS_DIR / "classification_report.json", "w") as f:
        json.dump(clf_metrics, f, indent=2)

    # confusion matrix plot
    cm = confusion_matrix(yte, y_pred)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(le.classes_)))
    ax.set_yticks(range(len(le.classes_)))
    ax.set_xticklabels(le.classes_, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(le.classes_, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Fault Classifier — Confusion Matrix (simulated test set)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(C.RESULTS_DIR / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    # feature importance plot
    try:
        importances = clf.feature_importances_
        order = np.argsort(importances)[::-1]
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh([C.FEATURE_COLUMNS[i] for i in order][::-1],
                importances[order][::-1], color="#2b6cb0")
        ax.set_title("Fault Classifier — Feature Importance (XGBoost)")
        ax.set_xlabel("Importance")
        fig.tight_layout()
        fig.savefig(C.RESULTS_DIR / "feature_importance.png", dpi=130)
        plt.close(fig)
    except Exception as e:  # pragma: no cover
        print("[evaluation] importance plot skipped:", e)

    # ---------------- regression ---------------- #
    r_pred = reg.predict(Xte_r)
    reg_metrics = {
        "mae": round(float(mean_absolute_error(rte, r_pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(rte, r_pred))), 4),
        "r2": round(float(r2_score(rte, r_pred)), 4),
        "note": "Metrics computed on SIMULATED held-out test set.",
    }
    with open(C.RESULTS_DIR / "regression_report.json", "w") as f:
        json.dump(reg_metrics, f, indent=2)

    print("[evaluation] classification:", clf_metrics["accuracy"],
          "| macro-F1:", clf_metrics["macro_f1"])
    print("[evaluation] regression MAE:", reg_metrics["mae"],
          "| RMSE:", reg_metrics["rmse"])

    return {"classification": clf_metrics, "regression": reg_metrics}


if __name__ == "__main__":
    print("Run `python -m src.train` — evaluation runs at the end of training.")
