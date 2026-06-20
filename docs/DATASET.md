# Dataset Design (SIMULATED)

> ⚠️ Every record is synthetic, produced by `src/simulate_data.py`.
> No real telecom data is used or claimed.

## Why simulated
No free, labelled dataset pairs OTDR traces and optical-power-meter readings
with fault-type labels at the scale supervised learning needs. We therefore
generate physically-plausible data: each link is assigned a ground-truth
condition, and sensor readings are drawn from distributions conditioned on
that condition.

## Generating process (per row)
1. Draw a **healthy baseline**: span length, Tx power, nominal fibre loss
   (`0.20 dB/km`), fixed connector/splice loss, derived Rx, good reflectance,
   low errors/alarms.
2. Assign a **condition** by sampling the class mix (≈45% healthy, rest spread
   across 6 faults — a realistic imbalance).
3. **Apply fault physics** to the affected rows:

| Fault | Signature injected |
|---|---|
| `fiber_cut` | +15–40 dB loss, Rx collapses to noise floor, **reflective** break (≈ −14 dB), error/alarm spike |
| `bending_loss` | +1.5–6 dB loss, non-reflective, mild errors |
| `connector_contamination` | +0.8–3.5 dB loss, **degraded reflectance** (≈ −28 dB) |
| `splice_loss` | +0.5–2.5 dB localized loss, very low reflectance, +1 event |
| `progressive_attenuation` | +2–8 dB loss, higher humidity, more history/alarms |
| `optical_power_degradation` | Tx droops 2–6 dB (laser ageing), Rx follows, loss ~normal |

4. Derive the **risk target** `failure_risk_30d ∈ [0,1]` from a logistic
   function of excess loss, alarms, errors, history and power margin, plus
   small Gaussian noise. This is a *defined* ground truth — the regressor
   learns to approximate it.

## Schema
See the table in `README.md` → Dataset. Raw columns are emitted by the
"sensors"; engineered features are added downstream by
`feature_engineering.py`.

## Example records (from a sample run — your values will differ by seed)

Healthy:
```
LINK-0014, tx=1.08, rx=-0.85, span=6.05, otdr_loss=2.02, refl=-40.4,
events=4, temp=18.3, hum=42.0, err=0, alarm=0, hist=0
→ fault_type=healthy, failure_risk_30d≈0.06
```

Fiber cut:
```
LINK-0112, tx=1.46, rx=-35.44, span=69.29, otdr_loss=30.51, refl=-13.78,
events=7, temp=12.0, hum=62.0, err=39, alarm=8, hist=0
→ fault_type=fiber_cut, failure_risk_30d≈0.94
```

Connector contamination:
```
LINK-0052, tx=1.74, rx=-3.55, span=16.73, otdr_loss=5.41, refl=-29.32,
events=6, temp=10.6, hum=53.5, err=3, alarm=2, hist=0
→ fault_type=connector_contamination
```

## Example OTDR + power-meter "raw" records (JSON, as the API receives them)

OTDR-centric record:
```json
{
  "tx_power_dbm": 2.0, "rx_power_dbm": -35.4, "span_length_km": 69.3,
  "otdr_total_loss_db": 30.5, "otdr_reflectance_db": -13.8, "otdr_event_count": 7,
  "temperature_c": 12.0, "humidity_pct": 62.0,
  "error_count": 39, "alarm_count": 8, "hist_failures_12m": 0
}
```

Power-meter-centric record (OTDR fields left at neutral defaults):
```json
{
  "tx_power_dbm": -3.0, "rx_power_dbm": -27.0, "span_length_km": 40.0,
  "otdr_total_loss_db": 9.0, "otdr_reflectance_db": -45.0, "otdr_event_count": 3,
  "temperature_c": 24.0, "humidity_pct": 50.0,
  "error_count": 5, "alarm_count": 1, "hist_failures_12m": 1
}
```

## Preprocessing pipeline
`preprocessing.clean()`:
1. Parse timestamps.
2. Coerce numerics, **median-impute** missing sensor values.
3. **Clip** to physical bounds (e.g. Rx ∈ [−50, 5] dBm).
4. Drop exact duplicates.

`feature_engineering.build_features()` then adds the six derived features and
`feature_matrix()` selects the model input columns in fixed order.
