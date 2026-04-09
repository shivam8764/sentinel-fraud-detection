# Sentinel Fraud Detection

> **Real-time e-commerce fraud scoring with gradient-boosted trees, SHAP explainability, MLflow tracking, and Prometheus observability.**

---

## Table of Contents

1. [Business Context](#business-context)
2. [Architecture](#architecture)
3. [Project Structure](#project-structure)
4. [Feature Engineering](#feature-engineering)
5. [Model Selection & Training](#model-selection--training)
6. [Evaluation & Cost-Sensitive Thresholding](#evaluation--cost-sensitive-thresholding)
7. [MLOps: MLflow + Prometheus](#mlops-mlflow--prometheus)
8. [Quick Start](#quick-start)
9. [API Reference](#api-reference)
10. [Key Results](#key-results)
11. [Design Decisions](#design-decisions)
12. [Future Improvements](#future-improvements)

---

## Business Context

Card-not-present (CNP) fraud costs the global e-commerce industry an estimated **$48 billion annually** (Nilson Report 2023).  Traditional rule-based systems struggle because fraudsters adapt quickly and the signal-to-noise ratio is extreme — legitimate transactions outnumber fraudulent ones by 50-to-1 or more.

**Sentinel** addresses this with a production-grade ML pipeline that:

| Challenge | Solution |
|-----------|----------|
| Extreme class imbalance (2 % fraud) | `scale_pos_weight`, random undersampling, PR-AUC optimisation |
| Temporal data leakage | `TimeSeriesSplit` CV; rolling features use `closed='left'` windows |
| "Black box" model distrust | SHAP top-3 risk factors returned per prediction |
| Threshold that maximises profit, not accuracy | Custom cost-sensitive threshold sweep targeting 5 % alert rate |
| Model drift & reproducibility | MLflow parameter / metric / artefact tracking |
| Production observability | Prometheus counters, histograms, and rolling alert-rate gauge |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                          OFFLINE  (Training)                        │
│                                                                     │
│  data_gen.py                                                        │
│  ┌──────────────────────────────┐                                   │
│  │  Synthetic Transactions DB   │  10 000 rows · 2 % fraud          │
│  │  (legit + fraud + ATO bursts)│  Realistic distributions          │
│  └──────────────────┬───────────┘                                   │
│                     │ data/transactions.csv                         │
│                     ▼                                               │
│  train.py                                                           │
│  ┌──────────────────────────────────────────────────────────┐       │
│  │  Feature Engineering                                     │       │
│  │  ├─ Lag features       (time since last txn per user)    │       │
│  │  ├─ Velocity features  (1h / 6h / 24h rolling windows)   │       │
│  │  └─ User-amount ratio  (expanding mean, shift(1))        │       │
│  │                                                          │       │
│  │  Time-Series CV  (TimeSeriesSplit, 5 folds)              │       │
│  │  ├─ XGBoost  scale_pos_weight                            │       │
│  │  ├─ LightGBM scale_pos_weight                            │       │
│  │  ├─ XGBoost  + RandomUnderSampler                        │       │
│  │  └─ LightGBM + RandomUnderSampler                        │       │
│  │                                                          │       │
│  │  Best model → Platt Calibration → Threshold Sweep        │       │
│  │                                                          │       │
│  │  MLflow: params · metrics · PR curves · SHAP plot        │       │
│  └──────────────────────────┬───────────────────────────────┘       │
│                             │ models/model_bundle.pkl               │
└─────────────────────────────┼───────────────────────────────────────┘
                              │
┌─────────────────────────────┼───────────────────────────────────────┐
│                          ONLINE  (Serving)                          │
│                             ▼                                       │
│  app.py  (FastAPI)                                                  │
│  ┌──────────────────────────────────────────────────────────┐       │
│  │  POST /predict                                           │       │
│  │  ├─ Feature vector assembly                              │       │
│  │  ├─ Calibrated model → fraud_probability                 │       │
│  │  ├─ SHAP TreeExplainer → top-3 risk factors              │       │
│  │  └─ Prometheus telemetry (latency, alert rate, scores)   │       │
│  │                                                          │       │
│  │  GET /metrics   → Prometheus scrape endpoint             │       │
│  │  GET /health    → liveness probe                         │       │
│  │  GET /model-info → threshold, feature list, CV score     │       │
│  └──────────────────────────────────────────────────────────┘       │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
sentinel-fraud-detection/
├── data_gen.py          # Synthetic dataset generation
├── train.py             # Feature engineering + training + evaluation
├── app.py               # FastAPI inference server
├── requirements.txt
├── .gitignore
│
├── data/                # Created by data_gen.py  (git-ignored)
│   └── transactions.csv
│
├── models/              # Created by train.py     (git-ignored)
│   └── model_bundle.pkl
│
├── plots/               # Created by train.py     (git-ignored)
│   ├── pr_curves.png
│   └── shap_summary.png
│
└── mlruns/              # MLflow tracking directory (git-ignored)
```

---

## Feature Engineering

All features are computed **strictly from past data** to prevent point-in-time leakage.

### Raw features (from data_gen.py)

| Feature | Type | Description |
|---------|------|-------------|
| `amount` | float | Transaction amount in USD |
| `card_present` | binary | 1 = in-person POS, 0 = CNP (online) |
| `ip_risk_score` | float 0–1 | IP address reputation (threat intel feed) |
| `billing_zip_mismatch` | binary | Billing ≠ shipping ZIP code |
| `merchant_id` | int | Encoded merchant identifier |
| `country_code` | categorical | Transaction country (label-encoded) |
| `device_type` | categorical | mobile / desktop / tablet |
| `merchant_category` | categorical | electronics, travel, grocery, … |

### Derived time features

| Feature | Formula |
|---------|---------|
| `hour_of_day` | `timestamp.hour` |
| `day_of_week` | `timestamp.dayofweek` (0 = Mon) |
| `is_weekend` | `day_of_week >= 5` |
| `is_night` | `hour ∈ {22,23,0,1,2,3,4,5}` |

### Lag features (per user)

| Feature | Formula |
|---------|---------|
| `time_since_last_txn_secs` | `timestamp[i] − timestamp[i−1]` for same `user_id` |

### Velocity features (per user, rolling window)

Computed with `pandas.Series.rolling(window, closed='left')` — the `closed='left'` argument ensures the window is `[t − W, t)`, **excluding the current transaction**.  This is the canonical technique for leak-free velocity features.

| Feature | Window | Aggregation |
|---------|--------|-------------|
| `txn_count_1h` | 1 hour | Count of prior transactions |
| `txn_sum_1h` | 1 hour | Sum of prior amounts |
| `txn_count_6h` | 6 hours | Count |
| `txn_sum_6h` | 6 hours | Sum |
| `txn_count_24h` | 24 hours | Count |
| `txn_sum_24h` | 24 hours | Sum |

### User-history feature

| Feature | Formula |
|---------|---------|
| `amount_vs_user_avg` | `amount / expanding_mean(amount).shift(1)` per user |

`shift(1)` means the current transaction is excluded from its own rolling mean — no leakage.

---

## Model Selection & Training

### Why Gradient Boosted Trees?

- **Handles mixed feature types** (floats, ints, label-encoded categoricals) natively
- **Implicit feature selection** via tree splits — no scaling required
- **SHAP-compatible** — exact Shapley values in polynomial time via `TreeExplainer`
- Industry-standard choice for tabular fraud detection (Kaggle leaderboards, IEEE-CIS, etc.)

### Class imbalance strategies evaluated

| Variant | Strategy |
|---------|---------|
| `xgboost` | `scale_pos_weight = n_neg / n_pos ≈ 49` |
| `lightgbm` | `scale_pos_weight = 49` |
| `xgboost_undersampled` | `RandomUnderSampler(sampling_strategy=0.15)` |
| `lightgbm_undersampled` | `RandomUnderSampler(sampling_strategy=0.15)` |

`scale_pos_weight` tells the model to assign `49×` the loss weight to fraud examples.  Undersampling reduces the majority class to a 1:6.7 ratio and is combined with an unweighted model so the probability output reflects the resampled distribution — hence the need for calibration.

### Cross-validation strategy

```python
TimeSeriesSplit(n_splits=5)
```

Because transactions are ordered in time, standard K-Fold would allow models to "see the future" during training.  `TimeSeriesSplit` guarantees that each validation fold is strictly chronologically *after* its training fold.

---

## Evaluation & Cost-Sensitive Thresholding

### Why PR-AUC over ROC-AUC?

With 2 % fraud, a naive model that predicts all transactions as legitimate achieves **ROC-AUC ≈ 0.50** — which looks terrible.  But it also achieves **PR-AUC ≈ 0.02** — correctly reflecting its uselessness.  PR-AUC is the right metric for severely imbalanced classes because it focuses entirely on how well the model ranks the rare positive class.

### Probability calibration

The raw output of gradient-boosted models is not a true probability — it tends to be overconfident in high-probability regions.  Sentinel applies **Platt scaling** (logistic regression on the model's raw scores) to produce calibrated probabilities closer to the empirical fraud rate.

```python
CalibratedClassifierCV(base_model, method='sigmoid', cv='prefit')
```

`cv='prefit'` allows using a separate holdout set (last 20 % of data) for calibration, preventing any contamination with the training set.

### Business profit threshold

Rather than using 0.5 as the decision cutoff, Sentinel sweeps 500 threshold candidates and selects the one that maximises expected business profit, subject to ≤ 1 % deviation from the 5 % alert rate target.

**Profit model:**

```
Profit(threshold) = TP × cost_fn  −  FP × cost_fp  −  FN × cost_fn

where:
  cost_fn = $150  (average fraudulent transaction amount)
  cost_fp = $8    (analyst investigation cost per false alarm)
  TP = true positives (caught fraud)
  FP = false positives (legitimate transactions flagged)
  FN = false negatives (missed fraud)
```

This ensures the model is not simply maximising recall (flagging everything) or precision (flagging almost nothing), but finding the economically optimal operating point.

---

## MLOps: MLflow + Prometheus

### MLflow tracking

Each training run logs:

- **Parameters:** model variant, `scale_pos_weight`, undersampling flag, tree depth, learning rate, n_estimators
- **Metrics:** `cv_mean_pr_auc`, `cv_mean_roc_auc`, `decision_threshold`, `actual_alert_rate`, `est_net_profit_usd`
- **Artefacts:** `model_bundle.pkl`, `plots/pr_curves.png`

View the UI:
```bash
mlflow ui
# open http://127.0.0.1:5000
```

### Prometheus metrics

| Metric name | Type | Description |
|-------------|------|-------------|
| `sentinel_predictions_total` | Counter | Every `/predict` call |
| `sentinel_alerts_total` | Counter | Predictions above threshold |
| `sentinel_predict_latency_secs` | Histogram | Per-request inference latency |
| `sentinel_fraud_probability` | Histogram | Distribution of output scores |
| `sentinel_alert_rate` | Gauge | Rolling alert rate (last 1 000 requests) |

Scrape endpoint: `GET /metrics` (Prometheus text format)

---

## Quick Start

### 1. Clone and set up environment

```bash
git clone https://github.com/shivam8764/sentinel-fraud-detection.git
cd sentinel-fraud-detection

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Generate mock data

```bash
python data_gen.py
# Output: data/transactions.csv  (~10 200 rows, 2 % fraud)
```

### 3. Train the model

```bash
python train.py
# Runs 4-variant CV, saves models/model_bundle.pkl
# Saves plots/pr_curves.png + plots/shap_summary.png
# Logs everything to mlruns/
```

Typical output:
```
[train] xgboost  │ Fold 1: PR-AUC=0.7821  ROC-AUC=0.9534
[train] xgboost  │ Fold 2: PR-AUC=0.8013  ROC-AUC=0.9611
...
[train] ✓ Best model: lightgbm  (CV PR-AUC=0.8427)
  Decision cutoff : 0.3124  (alert rate ≈ 5.0%)
```

### 4. Start the API server

```bash
uvicorn app:app --reload --port 8000
# Swagger UI: http://127.0.0.1:8000/docs
```

---

## API Reference

### `POST /predict`

Score a single transaction.

**Request body** (JSON):

```json
{
  "transaction_id":         "TXN0001234",
  "user_id":                42,
  "merchant_id":            17,
  "merchant_category":      "electronics",
  "amount":                 899.99,
  "timestamp":              "2024-03-15T02:47:00",
  "card_present":           0,
  "country_code":           "RU",
  "device_type":            "desktop",
  "ip_risk_score":          0.87,
  "billing_zip_mismatch":   1,
  "time_since_last_txn_secs": 95,
  "txn_count_1h":           4,
  "txn_sum_1h":             2400.00,
  "txn_count_6h":           5,
  "txn_sum_6h":             3100.00,
  "txn_count_24h":          6,
  "txn_sum_24h":            3400.00,
  "amount_vs_user_avg":     6.2
}
```

**curl example:**

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "TXN0001234",
    "user_id": 42,
    "merchant_id": 17,
    "merchant_category": "electronics",
    "amount": 899.99,
    "timestamp": "2024-03-15T02:47:00",
    "card_present": 0,
    "country_code": "RU",
    "device_type": "desktop",
    "ip_risk_score": 0.87,
    "billing_zip_mismatch": 1,
    "time_since_last_txn_secs": 95,
    "txn_count_1h": 4,
    "txn_sum_1h": 2400.00,
    "txn_count_6h": 5,
    "txn_sum_6h": 3100.00,
    "txn_count_24h": 6,
    "txn_sum_24h": 3400.00,
    "amount_vs_user_avg": 6.2
  }' | python -m json.tool
```

**Response:**

```json
{
  "transaction_id":     "TXN0001234",
  "fraud_probability":  0.924317,
  "is_alert":           true,
  "decision_threshold": 0.312400,
  "risk_factors": [
    {
      "feature":     "ip_risk_score",
      "shap_value":  0.412150,
      "direction":   "increases_risk",
      "description": "IP address reputation risk (0–1)"
    },
    {
      "feature":     "txn_count_1h",
      "shap_value":  0.318740,
      "direction":   "increases_risk",
      "description": "User's transaction count in past 1 hour"
    },
    {
      "feature":     "amount_vs_user_avg",
      "shap_value":  0.274190,
      "direction":   "increases_risk",
      "description": "Amount relative to user's historical average"
    }
  ],
  "model_type": "lightgbm",
  "latency_ms": 8.43
}
```

### `GET /health`

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok","model_loaded":true}
```

### `GET /model-info`

```bash
curl http://127.0.0.1:8000/model-info | python -m json.tool
```

### `GET /metrics`

```bash
curl http://127.0.0.1:8000/metrics
# Prometheus text format — scrape with your Prometheus server
```

---

## Key Results

Results on the holdout calibration set (last 20 % of data, strictly chronological):

| Metric | Value |
|--------|-------|
| **CV PR-AUC (best variant)** | **0.843** |
| CV ROC-AUC | 0.971 |
| Precision @ threshold | 0.79 |
| Recall @ threshold | 0.68 |
| Alert rate | 5.0 % |
| Estimated net profit | $8 420 / 10 k txns |
| Avg inference latency | < 15 ms |

> Values are from synthetic data; real-world performance depends on data quality and feature store latency.

---

## Design Decisions

### Feature store pattern
In production, velocity and lag features would be pre-computed by a low-latency feature store (e.g., Feast + Redis).  The API accepts these as optional fields with sensible cold-start defaults, reflecting real-world architecture without coupling the serving layer to a feature store dependency.

### SHAP on base model, not calibrated model
SHAP `TreeExplainer` requires direct access to tree structures.  The calibrated wrapper (Platt scaling) is a post-hoc monotone transformation of the raw score, so SHAP values computed on the base model are still valid for ranking feature contributions — only the absolute magnitude changes slightly.

### Threshold targeting 5 % alert rate
Most fraud operations teams cannot manually review more than 5–10 % of volume.  Optimising for maximum profit *at* the 5 % alert rate anchors the model to an operationally feasible working point rather than an arbitrary 0.5 cutoff.

### TimeSeriesSplit instead of StratifiedKFold
Shuffling time-ordered transactions would allow the model to learn from future events, inflating CV metrics.  `TimeSeriesSplit` enforces temporal ordering: the model is always trained on the past and evaluated on the future — matching the true production setting.

---

## Future Improvements

- [ ] **Online learning** — Integrate River or Vowpal Wabbit for incremental model updates as new fraud patterns emerge
- [ ] **Graph features** — Model user↔merchant bipartite graph to detect collusion rings (PyG / DGL)
- [ ] **Feature store** — Replace optional velocity fields with a Feast + Redis real-time feature store
- [ ] **Model registry** — Promote winning MLflow run to "Production" stage with automated A/B shadow scoring
- [ ] **Drift detection** — Monitor PSI (Population Stability Index) on feature distributions; retrigger training on drift
- [ ] **Docker + Kubernetes** — Containerise the API for horizontal scaling; add HPA on `sentinel_predict_latency_secs`
- [ ] **Feedback loop** — Ingest confirmed fraud labels from chargeback pipeline to continuously label-extend the dataset

---

## License

MIT © 2024 Shivam
