# Video Script, Roadmap, Demo & Submission Checklist

---

## 1. Video Script (max 7:00)

Total budget 7 min. Times are targets — rehearse once and trim.

### [0:00–0:40] Introduction (40s)
"Hi, I'm [name]. This is my Master project: an AI-driven predictive-maintenance
API for fiber-optic networks. The idea: take optical measurements, and predict
which links are about to fail so technicians can fix them first. One thing up
front — all data here is simulated, and I'll explain why."

### [0:40–1:30] Problem statement (50s)
"Operators run thousands of optical links. Faults — cuts, bends, dirty
connectors, bad splices, ageing fibre, laser droop — cause outages and SLA
penalties. Today this is mostly reactive. My system scores each link so
maintenance becomes proactive and prioritised."

### [1:30–2:30] Dataset (60s)
"There's no public, labelled dataset pairing OTDR traces and power-meter
readings with fault labels. So I generate one from optical physics: each link
gets a ground-truth condition, and I inject the right signature — for example a
fiber cut collapses received power and shows a reflective break. It's clearly
labelled simulated everywhere. About 6000 rows, realistically imbalanced toward
healthy."  *(Show class-distribution chart.)*

### [2:30–3:15] Architecture (45s)
*(Show architecture diagram.)* "The flow is modular: preprocessing, feature
engineering — where I add optical features like excess loss per km — then three
models, a prediction engine, and a FastAPI layer. Each box is one tested Python
module."

### [3:15–4:00] Models (45s)
"Three models for three jobs: IsolationForest flags anomalies without labels,
XGBoost classifies the fault type, and a RandomForest predicts 30-day failure
risk. I considered an LSTM, but my data is snapshots, not sequences — so that's
future work, not forced complexity."

### [4:00–4:45] Environment setup (45s)
*(Screen: terminal.)* "Setup is three commands: create a venv, pip install
requirements, then `python -m src.train`. That generates the simulated data,
trains all three models, and writes metrics and plots."  *(Show training output
with accuracy + MAE lines.)*

### [4:45–6:00] API demo (75s)
*(Screen: `uvicorn api.api:app --reload`, then Swagger or Postman.)*
"I'll start the API and hit `/health` — models loaded. Now I send a
contaminated-connector measurement to `/predict`." *(Send request.)* "It returns:
anomaly true, fault connector_contamination with high confidence, a medium risk
band, and a recommendation to add it to the watch-list. Now a fiber-cut record —
notice risk jumps to high and it recommends an emergency crew."

### [6:00–6:40] Results (40s)
*(Show confusion matrix + metrics.)* "On the simulated test set: accuracy
[fill in], macro-F1 [fill in], risk MAE [fill in]. The few confusions are
between physically similar low-loss faults, which makes sense."

### [6:40–7:00] Conclusion (20s)
"In short: a complete, reproducible PoC that turns optical measurements into a
maintenance priority. Code and docs are on GitHub. Thanks for watching."

---

## 2. Development Roadmap & Weekly Milestones (6 weeks)

| Week | Milestone | Output |
|---|---|---|
| 1 | Problem framing, repo skeleton, `config.py`, dataset schema | Repo + DATASET.md draft |
| 2 | Data simulator + preprocessing + EDA notebook | `simulate_data.py`, `preprocessing.py`, charts |
| 3 | Feature engineering + train all 3 models + evaluation | `train.py`, `results/` |
| 4 | FastAPI app + schemas + tests | `api/`, `tests/`, Swagger working |
| 5 | Postman collection, Draw.io diagram, screenshots, README polish | docs complete |
| 6 | PPT, record video, final QA, submit | All deliverables |

### Git commit milestones (suggested messages)
```
chore: scaffold repo structure and config
feat(data): add simulated OTDR + power-meter generator
feat(prep): add preprocessing and cleaning pipeline
feat(features): add optical-domain feature engineering
feat(models): train anomaly, fault, and risk models
feat(eval): add metrics, confusion matrix, importance plots
feat(api): add FastAPI endpoints and Pydantic schemas
test: add API and prediction contract tests
docs: add README, dataset/model/API docs, architecture diagram
docs: add Postman collection and sample requests
chore: add example results and screenshots for report
docs: finalize presentation content and video script
```

---

## 3. Testing Workflow
1. `python -m src.train` to produce artifacts.
2. `pytest -q` — contract + smoke tests (incl. FastAPI TestClient).
3. Manual: start API, hit each endpoint via Swagger/Postman.
4. Edge cases: partial body (defaults fill), invalid type (expect 422),
   no models (expect 503).

## 4. API Validation Procedure
- `/health` returns `models_loaded: true` after training.
- Each endpoint returns the documented schema (check in Swagger).
- Validation: omit a required field → 422 with a clear Pydantic message.
- Latency: read `_latency_ms`; throughput via a load tool (see docs/API.md).

## 5. Model Validation Procedure
- Stratified 80/20 split (classification).
- Report macro-F1 (handles class imbalance) + per-class F1 + confusion matrix.
- Sanity checks: fiber-cut → high risk; healthy → low risk (covered in tests).
- Inspect feature importances for plausibility (loss/reflectance should rank high).
- State clearly: metrics are on **simulated** data.

## 6. Demonstration Scenario (for live demo / video)

**Setup:** API running (`uvicorn api.api:app --reload`), Postman open.

**Step 1 — Health.** `GET /health` → `{ "status":"ok", "models_loaded":true }`.

**Step 2 — Sample OTDR/power-meter record (connector contamination):**
```json
{ "tx_power_dbm": 2.0, "rx_power_dbm": -24.5, "span_length_km": 40.0,
  "otdr_total_loss_db": 12.3, "otdr_reflectance_db": -27.0, "otdr_event_count": 4,
  "temperature_c": 23.0, "humidity_pct": 55.0, "error_count": 6,
  "alarm_count": 1, "hist_failures_12m": 0 }
```
`POST /predict` → fault `connector_contamination` (high confidence), risk band
`medium`, recommendation to inspect at next window.

**Step 3 — Fiber cut record:**
```json
{ "tx_power_dbm": 2.0, "rx_power_dbm": -40.0, "span_length_km": 40.0,
  "otdr_total_loss_db": 35.0, "otdr_reflectance_db": -14.0, "otdr_event_count": 6,
  "temperature_c": 22.0, "humidity_pct": 50.0, "error_count": 45,
  "alarm_count": 9, "hist_failures_12m": 1 }
```
`POST /predict` → fault `fiber_cut`, risk band `high`, recommendation: dispatch
emergency crew. Contrast the two to show prioritisation.

**Step 4 — Healthy record** (`postman/sample_healthy.json`) → low risk, "no
action required."

> The exact probability/risk values depend on your trained model — describe the
> *behaviour* (band changes), not memorised numbers.

## 7. Demo Preparation Checklist
- [ ] `pip install -r requirements.txt` in a clean venv works.
- [ ] `python -m src.train` completes; `results/` populated.
- [ ] API starts; `/health` shows `models_loaded: true`.
- [ ] Postman collection imported; all 5 requests return 200.
- [ ] Screenshots captured (see PPT_CONTENT.md list).
- [ ] Metrics copied from `results/` into PPT/report (replace all `[fill in]`).
- [ ] Video under 7:00; audio clear; screen text legible.

---

## 8. Final Submission Checklist
- [ ] **GitHub repo** public/shared: source, README, requirements, .gitignore, docs.
- [ ] README renders correctly on GitHub (diagram, tables).
- [ ] **PPTX** (10–15 slides) built from `presentation/PPT_CONTENT.md`, numbers filled.
- [ ] **Video** (≤7 min): overview + setup + live demo, exported as MP4 / link.
- [ ] `pytest` passes; training reproducible from clean clone.
- [ ] "SIMULATED data" disclaimer present in README, dataset doc, results, slides.
- [ ] No invented real datasets; no fabricated metric numbers.
- [ ] Architecture diagram exported to PNG and embedded in PPT.
- [ ] Postman collection + sample JSONs committed.
