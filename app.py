"""
app.py — Sentinel Fraud Detection  ·  FastAPI Serving Layer
============================================================
Endpoints
---------
  POST /predict      — Score a transaction; returns probability, alert flag,
                       and top-3 SHAP risk factors.
  GET  /health       — Liveness probe.
  GET  /model-info   — Bundle metadata (threshold, model type, feature count).
  GET  /metrics      — Prometheus metrics (text/plain).

SHAP note
---------
SHAP values are derived from the *uncalibrated* base model (XGBoost / LightGBM
tree explainer) which gives exact Shapley values in O(T * D) time.  The
calibrated wrapper only adjusts the final probability; feature attributions
remain valid for ranking the top risk factors.

Prometheus metrics tracked
--------------------------
  sentinel_predictions_total    Counter   — every /predict call
  sentinel_alerts_total         Counter   — predictions above threshold
  sentinel_predict_latency_secs Histogram — per-request inference latency
  sentinel_fraud_probability    Histogram — distribution of output scores
  sentinel_alert_rate           Gauge     — rolling 1000-request alert rate

Run
---
  uvicorn app:app --reload --port 8000
"""

from __future__ import annotations

import os
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

# ── Prometheus metric definitions ─────────────────────────────────────────────
PRED_COUNTER = Counter(
    "sentinel_predictions_total",
    "Total number of /predict requests processed",
)
ALERT_COUNTER = Counter(
    "sentinel_alerts_total",
    "Total number of fraud alerts triggered (score ≥ threshold)",
)
LATENCY_HIST = Histogram(
    "sentinel_predict_latency_secs",
    "End-to-end /predict latency in seconds",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0),
)
SCORE_HIST = Histogram(
    "sentinel_fraud_probability",
    "Distribution of raw fraud probability scores",
    buckets=(0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
ALERT_RATE_GAUGE = Gauge(
    "sentinel_alert_rate",
    "Rolling alert rate over the last 1 000 predictions",
)

# Rolling window for alert-rate gauge
_recent_alerts: deque[int] = deque(maxlen=1_000)

# ── Application state ─────────────────────────────────────────────────────────
_bundle: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model bundle once at startup."""
    bundle_path = os.getenv("MODEL_BUNDLE_PATH", "models/model_bundle.pkl")
    if not os.path.exists(bundle_path):
        raise RuntimeError(
            f"Model bundle not found at '{bundle_path}'. "
            "Run `python train.py` first."
        )
    print(f"[app] Loading model bundle from {bundle_path} …")
    bundle = joblib.load(bundle_path)
    _bundle.update(bundle)

    # Build SHAP explainer from the base (uncalibrated) tree model
    print("[app] Initialising SHAP TreeExplainer …")
    _bundle["explainer"] = shap.TreeExplainer(_bundle["base_model"])
    print(
        f"[app] Model ready.  Type={_bundle['model_type']}  "
        f"Threshold={_bundle['threshold']:.4f}  "
        f"Features={len(_bundle['feature_names'])}"
    )
    yield
    _bundle.clear()


app = FastAPI(
    title="Sentinel Fraud Detection API",
    description=(
        "Real-time e-commerce transaction scoring with XGBoost/LightGBM, "
        "probability calibration, and SHAP explainability."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic models ───────────────────────────────────────────────────────────

class TransactionRequest(BaseModel):
    """
    Raw transaction payload.  Velocity / lag features are optional; in
    production they would be pre-computed by a feature-store service.
    Sensible defaults represent a 'cold-start' user with no prior history.
    """
    transaction_id:         str   = Field(...,  example="TXN0001234")
    user_id:                int   = Field(...,  ge=0, example=42)
    merchant_id:            int   = Field(...,  ge=0, example=17)
    merchant_category:      str   = Field(...,  example="electronics")
    amount:                 float = Field(...,  gt=0, example=299.99)
    timestamp:              str   = Field(...,  example="2024-03-15T02:47:00")
    card_present:           int   = Field(...,  ge=0, le=1, example=0)
    country_code:           str   = Field(...,  example="US")
    device_type:            str   = Field(...,  example="desktop")
    ip_risk_score:          float = Field(...,  ge=0.0, le=1.0, example=0.72)
    billing_zip_mismatch:   int   = Field(...,  ge=0, le=1, example=1)

    # Pre-computed velocity / lag features (from feature store in production)
    time_since_last_txn_secs: float = Field(default=86400.0, ge=0,
                                            example=120.0)
    txn_count_1h:   float = Field(default=0.0, ge=0, example=3.0)
    txn_sum_1h:     float = Field(default=0.0, ge=0, example=897.50)
    txn_count_6h:   float = Field(default=0.0, ge=0, example=5.0)
    txn_sum_6h:     float = Field(default=0.0, ge=0, example=1450.00)
    txn_count_24h:  float = Field(default=0.0, ge=0, example=6.0)
    txn_sum_24h:    float = Field(default=0.0, ge=0, example=1750.00)
    amount_vs_user_avg: float = Field(default=1.0, ge=0, example=4.2)


class RiskFactor(BaseModel):
    feature:     str
    shap_value:  float
    direction:   str   # "increases_risk" | "decreases_risk"
    description: str


class PredictionResponse(BaseModel):
    transaction_id:     str
    fraud_probability:  float
    is_alert:           bool
    decision_threshold: float
    risk_factors:       list[RiskFactor]
    model_type:         str
    latency_ms:         float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    model_type:       str
    threshold:        float
    alert_rate:       float
    cv_pr_auc:        float
    feature_count:    int
    feature_names:    list[str]


# ── Feature vector builder ────────────────────────────────────────────────────

_FEATURE_DESCRIPTIONS: dict[str, str] = {
    "amount":                   "Transaction amount (USD)",
    "card_present":             "Card physically present (1) vs CNP (0)",
    "ip_risk_score":            "IP address reputation risk (0–1)",
    "billing_zip_mismatch":     "Billing/shipping ZIP code mismatch",
    "merchant_id":              "Merchant identifier",
    "country_code":             "Transaction country",
    "device_type":              "Device used for transaction",
    "merchant_category":        "Merchant business category",
    "hour_of_day":              "Hour of transaction (0–23)",
    "day_of_week":              "Day of week (0=Mon, 6=Sun)",
    "is_weekend":               "Transaction on a weekend",
    "is_night":                 "Transaction between 22:00–05:59",
    "time_since_last_txn_secs": "Seconds since user's last transaction",
    "txn_count_1h":             "User's transaction count in past 1 hour",
    "txn_sum_1h":               "User's spend total in past 1 hour",
    "txn_count_6h":             "User's transaction count in past 6 hours",
    "txn_sum_6h":               "User's spend total in past 6 hours",
    "txn_count_24h":            "User's transaction count in past 24 hours",
    "txn_sum_24h":              "User's spend total in past 24 hours",
    "amount_vs_user_avg":       "Amount relative to user's historical average",
}


def _safe_encode(encoder, value: str) -> int:
    """Encode a categorical value; fall back to 0 for unseen categories."""
    try:
        if value in encoder.classes_:
            return int(encoder.transform([value])[0])
    except Exception:
        pass
    return 0


def build_feature_vector(req: TransactionRequest) -> np.ndarray:
    """
    Construct the ordered feature vector expected by the model.
    Feature order must match FEATURE_COLS defined in train.py.
    """
    encoders = _bundle["encoders"]
    ts       = pd.to_datetime(req.timestamp)

    hour_of_day = ts.hour
    day_of_week = ts.dayofweek
    is_weekend  = int(day_of_week >= 5)
    is_night    = int(hour_of_day >= 22 or hour_of_day <= 5)

    cc_enc  = _safe_encode(encoders["country_code"],    req.country_code)
    dt_enc  = _safe_encode(encoders["device_type"],     req.device_type)
    mc_enc  = _safe_encode(encoders["merchant_category"], req.merchant_category)

    return np.array([
        req.amount,
        req.card_present,
        req.ip_risk_score,
        req.billing_zip_mismatch,
        req.merchant_id,
        cc_enc,
        dt_enc,
        mc_enc,
        hour_of_day,
        day_of_week,
        is_weekend,
        is_night,
        req.time_since_last_txn_secs,
        req.txn_count_1h,
        req.txn_sum_1h,
        req.txn_count_6h,
        req.txn_sum_6h,
        req.txn_count_24h,
        req.txn_sum_24h,
        req.amount_vs_user_avg,
    ], dtype=float)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Ops"])
def health_check():
    return {"status": "ok", "model_loaded": bool(_bundle)}


@app.get("/model-info", response_model=ModelInfoResponse, tags=["Ops"])
def model_info():
    if not _bundle:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "model_type":    _bundle["model_type"],
        "threshold":     round(_bundle["threshold"], 6),
        "alert_rate":    round(_bundle.get("alert_rate", 0.0), 4),
        "cv_pr_auc":     round(_bundle.get("cv_pr_auc", 0.0), 4),
        "feature_count": len(_bundle["feature_names"]),
        "feature_names": _bundle["feature_names"],
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Scoring"])
def predict(transaction: TransactionRequest):
    """
    Score a single transaction.

    Returns the calibrated fraud probability, alert flag, and top-3 SHAP
    risk factors driving the score.  SHAP values are signed: positive values
    push towards fraud, negative values push towards legitimate.
    """
    if not _bundle:
        raise HTTPException(status_code=503, detail="Model not loaded")

    t0 = time.perf_counter()

    # ── Build feature vector ──────────────────────────────────────────────
    try:
        x = build_feature_vector(transaction)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Feature build error: {exc}")

    feature_names = _bundle["feature_names"]
    X_df = pd.DataFrame([x], columns=feature_names)

    # ── Calibrated probability ────────────────────────────────────────────
    fraud_prob = float(_bundle["calibrated_model"].predict_proba(X_df)[0, 1])
    threshold  = float(_bundle["threshold"])
    is_alert   = fraud_prob >= threshold

    # ── SHAP explanation (base model, tree-exact) ─────────────────────────
    shap_vals = _bundle["explainer"].shap_values(X_df)
    if isinstance(shap_vals, list):
        sv = shap_vals[1][0]   # binary classification positive class
    else:
        sv = shap_vals[0]

    # Rank features by absolute SHAP value, pick top 3
    indexed = sorted(enumerate(sv), key=lambda t: abs(t[1]), reverse=True)
    risk_factors: list[RiskFactor] = []
    for feat_idx, shap_val in indexed[:3]:
        fname = feature_names[feat_idx]
        risk_factors.append(
            RiskFactor(
                feature=fname,
                shap_value=round(float(shap_val), 6),
                direction=(
                    "increases_risk" if shap_val > 0 else "decreases_risk"
                ),
                description=_FEATURE_DESCRIPTIONS.get(fname, fname),
            )
        )

    latency_ms = (time.perf_counter() - t0) * 1_000

    # ── Prometheus telemetry ──────────────────────────────────────────────
    PRED_COUNTER.inc()
    LATENCY_HIST.observe(latency_ms / 1_000)
    SCORE_HIST.observe(fraud_prob)
    _recent_alerts.append(int(is_alert))

    if is_alert:
        ALERT_COUNTER.inc()

    # Update rolling alert-rate gauge
    if _recent_alerts:
        ALERT_RATE_GAUGE.set(sum(_recent_alerts) / len(_recent_alerts))

    return PredictionResponse(
        transaction_id=transaction.transaction_id,
        fraud_probability=round(fraud_prob, 6),
        is_alert=is_alert,
        decision_threshold=round(threshold, 6),
        risk_factors=risk_factors,
        model_type=_bundle["model_type"],
        latency_ms=round(latency_ms, 2),
    )


@app.get("/metrics", tags=["Ops"])
def prometheus_metrics():
    """Expose Prometheus metrics in text/plain format."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ── Dev entrypoint ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
