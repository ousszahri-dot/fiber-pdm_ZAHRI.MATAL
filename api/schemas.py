"""
schemas.py
==========
Pydantic models defining the API request/response contracts. These drive
the automatic Swagger UI docs at /docs and validate every payload.
"""
from __future__ import annotations

from typing import Dict, Optional

from pydantic import BaseModel, Field


class MeasurementRecord(BaseModel):
    """One optical-link measurement snapshot (raw sensor values)."""
    tx_power_dbm: float = Field(..., examples=[2.0], description="Transmit launch power (dBm)")
    rx_power_dbm: float = Field(..., examples=[-20.0], description="Received power (dBm)")
    span_length_km: float = Field(..., examples=[40.0], description="Fibre span length (km)")
    otdr_total_loss_db: float = Field(..., examples=[9.0], description="OTDR end-to-end loss (dB)")
    otdr_reflectance_db: float = Field(-45.0, examples=[-45.0], description="Worst-event reflectance (dB)")
    otdr_event_count: int = Field(3, examples=[3], description="Number of OTDR events")
    temperature_c: float = Field(22.0, examples=[22.0], description="Ambient temperature (°C)")
    humidity_pct: float = Field(50.0, examples=[50.0], description="Relative humidity (%)")
    error_count: int = Field(0, examples=[0], description="Errored seconds / bit errors in window")
    alarm_count: int = Field(0, examples=[0], description="Hardware alarms raised in window")
    hist_failures_12m: int = Field(0, examples=[0], description="Failures on this link in last 12 months")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "tx_power_dbm": 2.0,
                    "rx_power_dbm": -24.5,
                    "span_length_km": 40.0,
                    "otdr_total_loss_db": 12.3,
                    "otdr_reflectance_db": -27.0,
                    "otdr_event_count": 4,
                    "temperature_c": 23.0,
                    "humidity_pct": 55.0,
                    "error_count": 6,
                    "alarm_count": 1,
                    "hist_failures_12m": 0
                }
            ]
        }
    }


class HealthResponse(BaseModel):
    status: str = "ok"
    models_loaded: bool
    version: str


class AnomalyResponse(BaseModel):
    is_anomaly: bool
    anomaly_score: float


class FaultResponse(BaseModel):
    fault_type: str
    confidence: float
    probabilities: Dict[str, float]


class RiskResponse(BaseModel):
    failure_risk_30d: float
    risk_band: str


class PredictResponse(BaseModel):
    anomaly: AnomalyResponse
    fault: FaultResponse
    risk: RiskResponse
    recommendation: str
