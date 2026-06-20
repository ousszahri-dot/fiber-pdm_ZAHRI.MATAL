# ML / DL Design

Three complementary models, each chosen for a specific job.

## 1. Anomaly detection — IsolationForest (unsupervised)
**Why:** Real networks see failure modes that are not in any label set. An
unsupervised detector flags "this measurement doesn't look like normal
operation" without needing a label, complementing the supervised classifier.
**How:** Trained on *healthy* rows only; isolates outliers by random
partitioning. We expose a flipped `decision_function` so higher = more
anomalous. `contamination=0.10`.
**Alternatives considered:** One-Class SVM (slower, scale-sensitive),
Autoencoder reconstruction error (needs more data + tuning — future work).

## 2. Fault classification — XGBoost (supervised, multi-class)
**Why:** Boundaries between faults are non-linear and interaction-heavy — e.g.
`splice_loss` vs `connector_contamination` differ mainly in **reflectance**
combined with **excess loss**, while `optical_power_degradation` shows a Tx
droop with near-normal dB/km. Gradient-boosted trees model these interactions
with little tuning and give **feature importances** for the report.
**How:** `multi:softprob`, 300 trees, depth 5, lr 0.1. Stratified 80/20 split.
**Alternatives:** Random Forest (strong baseline; XGBoost usually edges it on
tabular multi-class), SVM (kernel tuning burden, weaker with 7 classes),
Logistic Regression (too linear for these boundaries).

## 3. Failure-risk prediction — RandomForestRegressor (supervised)
**Why:** Predicts continuous `failure_risk_30d ∈ [0,1]`. RF is robust to
feature scaling, resists overfitting on a modest synthetic set, and needs
minimal tuning — ideal for a solo PoC. Output is clipped to [0,1] and bucketed
into low/medium/high bands for technician triage.
**Alternatives:** XGBoost regressor (also fine; RF chosen for stability/
simplicity), linear regression (can't capture the logistic-shaped target).

## Why no LSTM in the trained pipeline
The PoC dataset is **snapshot-based**: independent measurement rows, not long
per-link sequences. There is no temporal axis for an LSTM to exploit, so
adding one would be cargo-cult complexity. Forcing it would risk a fragile,
hard-to-train model that adds nothing to the metrics.

### Where an LSTM *would* belong (future work)
If we collected, say, hourly measurements per link over months, an
**LSTM (or Temporal CNN / Autoencoder)** could forecast the **degradation
trend** of `attenuation_db_km` or `rx_power_dbm` and predict *when* a link
crosses a failure threshold — a true time-series task. Scaffold:

```python
# pseudo-code, future work
# X: (n_links, timesteps, n_features)  y: future attenuation or time-to-failure
model = Sequential([
    LSTM(64, return_sequences=False, input_shape=(T, F)),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(1)               # regression: forecasted dB/km (or TTF)
])
model.compile(optimizer="adam", loss="mse", metrics=["mae"])
```
Enable `tensorflow` in `requirements.txt` to pursue this.

## Shared scaling
A single `StandardScaler` is fit on the full feature matrix and reused by all
three models and at inference time (persisted to `models/scaler.joblib`),
guaranteeing train/serve consistency.

## Metrics (filled after you run training)
- Classification: accuracy, macro P/R/F1, per-class F1, ROC-AUC (OvR macro),
  confusion matrix → `results/classification_report.json`, `confusion_matrix.png`.
- Regression: MAE, RMSE, R² → `results/regression_report.json`.

> Reminder: all metrics reflect performance on **simulated** data.
