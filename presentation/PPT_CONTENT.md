# PowerPoint Content — Fiber-Optic Predictive Maintenance (PoC)

Target: 13 slides. For each: Title · Content · Diagram/visual · Speaker notes.
Build in PowerPoint/Google Slides yourself. Replace every `[fill in]` with the
numbers from your own `results/` after training. **Keep the "SIMULATED data"
disclaimer on the dataset and results slides.**

---

## Slide 1 — Title
**Content:** "AI-Driven Predictive Maintenance API for Fiber-Optic Networks".
Your name, Master in Informatics and Telecommunications, supervisor, date.
**Visual:** Fibre-optic strand / network background image.
**Notes:** "This is a proof-of-concept showing how machine learning can help a
telecom operator predict optical-link faults before they cause outages.
A quick note up front: all data is simulated — I'll explain why."

## Slide 2 — Problem & Motivation
**Content:** Fibre faults (cuts, bends, dirty connectors, bad splices, ageing)
cause outages and SLA penalties. Today maintenance is largely reactive.
Goal: prioritise which links to inspect, and when.
**Visual:** "Reactive vs Predictive maintenance" comparison.
**Notes:** "Operators monitor thousands of links. The question isn't *can* we
measure them — it's *which* ones need a technician first. That's a prediction
problem."

## Slide 3 — Objectives & Scope
**Content:** Detect anomalies · classify fault · predict 30-day risk · serve via
REST API. In scope: the 7-class taxonomy. **Out of scope:** carrier-grade
deployment and fault localisation (no labelled position data).
**Visual:** In-scope / out-of-scope two-column.
**Notes:** "I deliberately scoped this for a single student. I'm honest about
what I'm *not* doing — localisation needs data I don't have."

## Slide 4 — System Architecture
**Content:** Data → Preprocessing → Features → 3 Models → Prediction Engine →
FastAPI → Consumer.
**Visual:** Export `docs/architecture.drawio` as PNG.
**Notes:** "Everything is modular. Each box is one Python module, which made it
testable and easy to demo."

## Slide 5 — Dataset (SIMULATED)
**Content:** Why simulated (no public labelled OTDR+power dataset). Schema
table. ~6000 rows, ~45% healthy. Fault signatures injected from physics.
**Visual:** Schema table + class-distribution bar chart.
**Notes:** "This is the most important honesty slide. There's no suitable real
dataset, so I generate one from optical physics rules plus noise — and I label
it as simulated everywhere. The pipeline is real; the data is synthetic."

## Slide 6 — Feature Engineering
**Content:** Raw sensors + 6 derived features (insertion loss, dB/km, excess
loss, power margin, loss-per-event, error/alarm ratio).
**Visual:** Diagram raw → derived; small correlation heatmap.
**Notes:** "I encode optical domain knowledge as features so the models don't
have to rediscover physics — e.g. excess loss above the 0.20 dB/km ideal."

## Slide 7 — ML Strategy
**Content:** IsolationForest (anomaly, unsupervised) · XGBoost (fault class) ·
RandomForest (risk). One line on *why each*. Why no LSTM (snapshot data).
**Visual:** 3-column model card.
**Notes:** "Three models, three jobs. I considered an LSTM but my data is
snapshots, not sequences — so it's future work, not forced complexity."

## Slide 8 — Results: Classification
**Content:** Accuracy `[fill in]`, macro-F1 `[fill in]`, ROC-AUC `[fill in]`.
Confusion matrix.
**Visual:** `results/confusion_matrix.png`.
**Notes:** "Strong diagonal. The confusions that do happen are between
physically similar low-loss faults — bending vs splice — which is reassuring.
Reminder: this is performance on simulated data."

## Slide 9 — Results: Risk Regression
**Content:** MAE `[fill in]`, RMSE `[fill in]`, R² `[fill in]`. Risk bands
low/medium/high.
**Visual:** Predicted-vs-actual scatter (optional) or a bar of the metrics.
**Notes:** "The risk score drives triage. I bucket it into three bands so a
technician gets an actionable label, not just a number."

## Slide 10 — API Design
**Content:** `GET /health`, `POST /predict`, `/anomaly-detection`,
`/fault-classification`. Pydantic validation, Swagger UI.
**Visual:** Swagger UI screenshot.
**Notes:** "FastAPI gives me validation and interactive docs for free. Any OSS
or dashboard could consume these JSON responses."

## Slide 11 — Live Demo (placeholder)
**Content:** "Demo: send a contaminated-connector record → get fault + risk +
recommendation."
**Visual:** Postman screenshot of request+response.
**Notes:** Switch to the live demo here (or play the recorded clip).

## Slide 12 — Roadmap & Future Work
**Content:** Real time-series + LSTM forecaster · fault localisation · Streamlit
dashboard · Docker + CI · drift monitoring.
**Visual:** Simple timeline.
**Notes:** "The honest next steps. The biggest unlock is real per-link
time-series data, which opens up true degradation forecasting."

## Slide 13 — Conclusion
**Content:** Built an end-to-end PoC: simulated data → 3 models → tested REST
API, helping prioritise maintenance. Reproducible on GitHub.
**Visual:** Architecture thumbnail + GitHub URL + QR code.
**Notes:** "To summarise: a complete, reproducible pipeline that turns optical
measurements into a maintenance priority. Thank you — questions?"

---

### Screenshots to capture for the deck
1. Swagger UI at `/docs` (endpoint list expanded).
2. Postman `POST /predict` request + JSON response (fiber-cut and connector).
3. `results/confusion_matrix.png`.
4. `results/feature_importance.png`.
5. Terminal showing `python -m src.train` output (accuracy/MAE lines).
6. `GET /health` returning `models_loaded: true`.
7. VS Code project tree (shows clean structure).
8. Class-distribution bar chart from the notebook.
