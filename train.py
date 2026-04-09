"""
train.py — Sentinel Fraud Detection
=====================================
Full ML pipeline:
  1. Feature engineering  — lag features, rolling velocity, user-amount ratio
  2. Time-series CV       — TimeSeriesSplit (5 folds) to prevent leakage
  3. Model training       — XGBoost & LightGBM with scale_pos_weight + undersampling variants
  4. Probability calibration — Platt scaling (cv='prefit')
  5. Cost-sensitive thresholding — maximise business profit at ≈5 % alert rate
  6. MLflow tracking      — parameters, fold metrics, final artefacts
  7. Model persistence    — joblib bundle (calibrated model + base model + metadata)

Run:
    python data_gen.py          # generate data first
    python train.py
"""

from __future__ import annotations

import json
import os
import warnings
import joblib
from typing import Optional

import matplotlib
matplotlib.use("Agg")          # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
import shap
import xgboost as xgb
import lightgbm as lgb

from imblearn.under_sampling import RandomUnderSampler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ── Constants ─────────────────────────────────────────────────────────────────

TARGET_COL = "is_fraud"
ID_COLS    = ["transaction_id", "user_id", "timestamp"]

FEATURE_COLS: list[str] = [
    # Raw features
    "amount", "card_present", "ip_risk_score", "billing_zip_mismatch", "merchant_id",
    # Encoded categoricals
    "country_code", "device_type", "merchant_category",
    # Time-derived
    "hour_of_day", "day_of_week", "is_weekend", "is_night",
    # Lag features
    "time_since_last_txn_secs",
    # Velocity features (rolling per-user window)
    "txn_count_1h",  "txn_sum_1h",
    "txn_count_6h",  "txn_sum_6h",
    "txn_count_24h", "txn_sum_24h",
    # User-history features
    "amount_vs_user_avg",
]

CAT_COLS   = ["country_code", "device_type", "merchant_category"]

# ── Feature Engineering ───────────────────────────────────────────────────────

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour_of_day"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_weekend"]  = (df["day_of_week"] >= 5).astype(int)
    df["is_night"]    = ((df["hour_of_day"] >= 22) | (df["hour_of_day"] <= 5)).astype(int)
    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Time (seconds) since the same user's previous transaction."""
    df = df.copy().sort_values("timestamp")
    df["prev_time"] = df.groupby("user_id")["timestamp"].shift(1)
    df["time_since_last_txn_secs"] = (
        df["timestamp"] - df["prev_time"]
    ).dt.total_seconds()
    # First transaction per user → impute with dataset median
    median_val = df["time_since_last_txn_secs"].median()
    df["time_since_last_txn_secs"] = df["time_since_last_txn_secs"].fillna(median_val)
    df.drop(columns=["prev_time"], inplace=True)
    return df


def add_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-user rolling count & sum of transaction amounts over 1 h, 6 h, 24 h windows.

    closed='left'  ⟹  window is [t − W, t)  — current transaction excluded.
    This is the canonical way to prevent point-in-time leakage for velocity
    features: the model only sees activity that occurred *before* the current
    transaction.
    """
    df = df.copy().sort_values(["user_id", "timestamp"])

    vel_cols: dict[str, list] = {
        "txn_count_1h": [], "txn_sum_1h":   [],
        "txn_count_6h": [], "txn_sum_6h":   [],
        "txn_count_24h":[], "txn_sum_24h":  [],
    }
    group_indices: list[int] = []

    for uid, grp in df.groupby("user_id", sort=False):
        g = grp.set_index("timestamp").sort_index()
        for hours in (1, 6, 24):
            roll = g["amount"].rolling(window=f"{hours}h", closed="left", min_periods=0)
            vel_cols[f"txn_count_{hours}h"].extend(roll.count().values)
            vel_cols[f"txn_sum_{hours}h"].extend(roll.sum().fillna(0).values)
        group_indices.extend(grp.index.tolist())

    for col, vals in vel_cols.items():
        df.loc[group_indices, col] = vals

    return df.sort_values("timestamp").reset_index(drop=True)


def add_user_amount_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ratio of the current amount to that user's expanding mean of past amounts.
    shift(1) prevents current transaction from influencing its own ratio.
    """
    df = df.copy().sort_values("timestamp")
    global_mean = df["amount"].mean()
    df["user_avg_amount"] = (
        df.groupby("user_id")["amount"]
        .transform(lambda x: x.expanding().mean().shift(1))
    ).fillna(global_mean)
    df["amount_vs_user_avg"] = df["amount"] / df["user_avg_amount"].clip(lower=1.0)
    df.drop(columns=["user_avg_amount"], inplace=True)
    return df


def encode_categoricals(
    df: pd.DataFrame,
    cat_cols: list[str],
    encoders: Optional[dict] = None,
) -> tuple[pd.DataFrame, dict]:
    df      = df.copy()
    enc_out = {}
    for col in cat_cols:
        if encoders and col in encoders:
            le = encoders[col]
            # Handle unseen categories gracefully
            known = set(le.classes_)
            df[col] = df[col].apply(lambda v: v if v in known else le.classes_[0])
            df[col] = le.transform(df[col].astype(str))
        else:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
        enc_out[col] = le
    return df, enc_out


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Full feature engineering pipeline (fit-mode — no external state needed)."""
    print("[train] Engineering features …")
    df = add_time_features(df)
    df = add_lag_features(df)
    df = add_velocity_features(df)
    df = add_user_amount_ratio(df)
    df, encoders = encode_categoricals(df, CAT_COLS)
    return df, encoders


# ── Cost-Sensitive Thresholding ───────────────────────────────────────────────

def find_optimal_threshold(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    cost_fn: float = 150.0,   # $ lost per missed fraud (avg fraud ticket ~$150)
    cost_fp: float = 8.0,     # $ spent per false-alarm investigation
    target_alert_rate: float = 0.05,
    tolerance: float = 0.01,
) -> tuple[float, float, float]:
    """
    Sweep probability thresholds and return the one that maximises
    expected business profit while staying within ±tolerance of the
    target alert rate.

    Profit model
    ────────────
      TP  →  +cost_fn   (fraud caught, loss avoided)
      FP  →  −cost_fp   (analyst time wasted)
      FN  →  −cost_fn   (fraud missed, full loss incurred)
      TN  →  0

    Returns
    -------
    threshold, actual_alert_rate, profit
    """
    thresholds   = np.linspace(0.01, 0.99, 500)
    profits      = np.empty(len(thresholds))
    alert_rates  = np.empty(len(thresholds))

    for i, thresh in enumerate(thresholds):
        y_pred = (y_scores >= thresh).astype(int)
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        profits[i]     = tp * cost_fn - fp * cost_fp - fn * cost_fn
        alert_rates[i] = float(y_pred.mean())

    near_target = np.abs(alert_rates - target_alert_rate) <= tolerance
    if near_target.sum() > 0:
        masked = np.where(near_target, profits, -np.inf)
        best_idx = int(np.argmax(masked))
    else:
        best_idx = int(np.argmin(np.abs(alert_rates - target_alert_rate)))

    return (
        float(thresholds[best_idx]),
        float(alert_rates[best_idx]),
        float(profits[best_idx]),
    )


# ── Plotting Helpers ──────────────────────────────────────────────────────────

def plot_pr_curves(
    results: dict[str, tuple[np.ndarray, np.ndarray]],
    save_path: str = "plots/pr_curves.png",
) -> None:
    """Plot precision-recall curves for all evaluated models."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for label, (y_true, y_scores) in results.items():
        prec, rec, _ = precision_recall_curve(y_true, y_scores)
        ap = average_precision_score(y_true, y_scores)
        ax.plot(rec, prec, lw=2, label=f"{label}  (AP={ap:.3f})")
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curves — Sentinel Fraud Detection", fontsize=13)
    ax.legend()
    ax.grid(alpha=0.3)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[train] PR curves saved → {save_path}")


def plot_shap_summary(
    model,
    X_sample: np.ndarray,
    feature_names: list[str],
    save_path: str = "plots/shap_summary.png",
) -> None:
    """Generate and save a SHAP beeswarm summary plot."""
    explainer  = shap.TreeExplainer(model)
    shap_vals  = explainer.shap_values(X_sample)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]   # positive class

    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(
        shap_vals, X_sample,
        feature_names=feature_names,
        show=False, plot_type="dot",
    )
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[train] SHAP summary saved → {save_path}")


# ── Training Loop ─────────────────────────────────────────────────────────────

def _fresh_model(name: str, scale_pos_weight: float):
    """Return a freshly initialised estimator."""
    xgb_kw  = dict(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr", random_state=42, tree_method="hist",
    )
    lgb_kw  = dict(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42, verbose=-1,
    )
    lgb_us_kw = {**lgb_kw, "scale_pos_weight": 1, "is_unbalance": False}
    xgb_us_kw = {**xgb_kw, "scale_pos_weight": 1}

    mapping = {
        "xgboost":             xgb.XGBClassifier(**xgb_kw),
        "lightgbm":            lgb.LGBMClassifier(**lgb_kw),
        "xgboost_undersampled":xgb.XGBClassifier(**xgb_us_kw),
        "lightgbm_undersampled":lgb.LGBMClassifier(**lgb_us_kw),
    }
    return mapping[name]


def run_cv(
    X: np.ndarray,
    y: np.ndarray,
    model_name: str,
    scale_pos_weight: float,
    n_splits: int = 5,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """
    Run time-series cross-validation for one model variant.
    Returns mean PR-AUC, mean ROC-AUC, last-fold y_true, last-fold y_scores.
    """
    undersample = "undersampled" in model_name
    tscv        = TimeSeriesSplit(n_splits=n_splits)
    pr_aucs, roc_aucs = [], []
    last_y_true, last_y_scores = None, None

    for fold, (tr_idx, val_idx) in enumerate(tscv.split(X)):
        X_tr, y_tr   = X[tr_idx], y[tr_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        if y_val.sum() == 0:       # no positives in this fold — skip
            print(f"  [{model_name}] Fold {fold+1}: skipped (no fraud in val)")
            continue

        if undersample:
            rus = RandomUnderSampler(sampling_strategy=0.15, random_state=42)
            X_tr, y_tr = rus.fit_resample(X_tr, y_tr)

        m = _fresh_model(model_name, scale_pos_weight)
        m.fit(X_tr, y_tr)

        y_scores = m.predict_proba(X_val)[:, 1]
        pr_auc   = average_precision_score(y_val, y_scores)
        roc_auc  = roc_auc_score(y_val, y_scores)
        pr_aucs.append(pr_auc)
        roc_aucs.append(roc_auc)
        print(
            f"  [{model_name}] Fold {fold+1}: "
            f"PR-AUC={pr_auc:.4f}  ROC-AUC={roc_auc:.4f}"
        )
        last_y_true, last_y_scores = y_val, y_scores

    return float(np.mean(pr_aucs)), float(np.mean(roc_aucs)), last_y_true, last_y_scores


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    os.makedirs("models", exist_ok=True)
    os.makedirs("plots",  exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    print("[train] Loading data/transactions.csv …")
    df = pd.read_csv("data/transactions.csv")
    print(f"[train] Rows: {len(df):,}  |  Fraud rate: {df[TARGET_COL].mean():.2%}")

    # ── Feature engineering ───────────────────────────────────────────────────
    df, encoders = build_features(df)

    X = df[FEATURE_COLS].astype(float).values
    y = df[TARGET_COL].values

    n_pos            = int(y.sum())
    n_neg            = int(len(y) - n_pos)
    scale_pos_weight = n_neg / n_pos
    print(f"[train] Class ratio (neg/pos): {scale_pos_weight:.1f}  →  scale_pos_weight")

    # ── Cross-validation ──────────────────────────────────────────────────────
    mlflow.set_experiment("sentinel-fraud-detection")

    candidates = [
        "xgboost", "lightgbm",
        "xgboost_undersampled", "lightgbm_undersampled",
    ]
    cv_results:  dict[str, tuple] = {}
    pr_curve_data: dict[str, tuple] = {}
    best_name, best_pr_auc = "", -1.0

    for name in candidates:
        print(f"\n[train] ── {name} ──")
        with mlflow.start_run(run_name=name):
            m_sample = _fresh_model(name, scale_pos_weight)
            mlflow.log_params(
                {k: v for k, v in m_sample.get_params().items() if v is not None}
            )
            mlflow.log_param("model_variant", name)
            mlflow.log_param("undersampling", "undersampled" in name)

            mean_pr, mean_roc, y_true_last, y_scores_last = run_cv(
                X, y, name, scale_pos_weight
            )
            mlflow.log_metric("cv_mean_pr_auc",  mean_pr)
            mlflow.log_metric("cv_mean_roc_auc", mean_roc)

        cv_results[name] = (mean_pr, mean_roc)
        if y_true_last is not None:
            pr_curve_data[name] = (y_true_last, y_scores_last)

        print(
            f"[train] {name}: mean PR-AUC={mean_pr:.4f}  "
            f"mean ROC-AUC={mean_roc:.4f}"
        )
        if mean_pr > best_pr_auc:
            best_pr_auc = mean_pr
            best_name   = name

    print(f"\n[train] ✓ Best model: {best_name}  (CV PR-AUC={best_pr_auc:.4f})")

    # ── Plot PR curves (all candidates, last fold) ────────────────────────────
    plot_pr_curves(pr_curve_data, "plots/pr_curves.png")

    # ── Retrain best model on 80 % of data ───────────────────────────────────
    split = int(0.80 * len(X))
    X_train_final, X_cal = X[:split],  X[split:]
    y_train_final, y_cal = y[:split],  y[split:]

    print(f"\n[train] Retraining {best_name} on {len(X_train_final):,} samples …")
    final_model = _fresh_model(best_name, scale_pos_weight)

    if "undersampled" in best_name:
        rus = RandomUnderSampler(sampling_strategy=0.15, random_state=42)
        X_train_final, y_train_final = rus.fit_resample(X_train_final, y_train_final)

    final_model.fit(X_train_final, y_train_final)

    # ── Probability calibration (Platt scaling) ───────────────────────────────
    print("[train] Calibrating probabilities (Platt scaling, cv='prefit') …")
    calibrated = CalibratedClassifierCV(final_model, method="sigmoid", cv="prefit")
    calibrated.fit(X_cal, y_cal)

    # ── Cost-sensitive thresholding ───────────────────────────────────────────
    print("[train] Optimising decision threshold (target alert rate = 5 %) …")
    y_cal_proba = calibrated.predict_proba(X_cal)[:, 1]
    threshold, actual_alert_rate, profit = find_optimal_threshold(
        y_cal, y_cal_proba, target_alert_rate=0.05
    )
    print(f"  Optimal threshold  : {threshold:.4f}")
    print(f"  Actual alert rate  : {actual_alert_rate:.2%}")
    print(f"  Est. net profit    : ${profit:,.0f}")

    # ── SHAP summary (on calibration set for speed) ───────────────────────────
    print("[train] Computing SHAP values …")
    try:
        plot_shap_summary(
            final_model,
            X_cal[:500],          # sample for speed
            FEATURE_COLS,
            "plots/shap_summary.png",
        )
    except Exception as exc:
        print(f"[train] SHAP plot skipped: {exc}")

    # ── Save model bundle ─────────────────────────────────────────────────────
    model_bundle = {
        "calibrated_model": calibrated,
        "base_model":       final_model,       # used for SHAP in app.py
        "feature_names":    FEATURE_COLS,
        "threshold":        threshold,
        "alert_rate":       actual_alert_rate,
        "model_type":       "lightgbm" if "lightgbm" in best_name else "xgboost",
        "encoders":         encoders,
        "label_map": {
            col: list(enc.classes_) for col, enc in encoders.items()
        },
        "cv_pr_auc":        best_pr_auc,
    }
    bundle_path = "models/model_bundle.pkl"
    joblib.dump(model_bundle, bundle_path)
    print(f"[train] Model bundle saved → {bundle_path}")

    # ── Final MLflow artefact run ─────────────────────────────────────────────
    with mlflow.start_run(run_name=f"final__{best_name}"):
        mlflow.log_param("winning_variant",    best_name)
        mlflow.log_param("calibration_method", "platt_sigmoid")
        mlflow.log_param("threshold_strategy", "profit_maximisation_5pct_alert")
        mlflow.log_metric("cv_best_pr_auc",    best_pr_auc)
        mlflow.log_metric("decision_threshold", threshold)
        mlflow.log_metric("actual_alert_rate",  actual_alert_rate)
        mlflow.log_metric("est_net_profit_usd", profit)
        mlflow.log_artifact(bundle_path)
        mlflow.log_artifact("plots/pr_curves.png")

    print("\n[train] ✓ Training complete.")
    print(f"  Best variant    : {best_name}")
    print(f"  CV PR-AUC       : {best_pr_auc:.4f}")
    print(f"  Decision cutoff : {threshold:.4f}  (alert rate ≈ {actual_alert_rate:.1%})")
    print("  Run `python app.py` to start the FastAPI server.")


if __name__ == "__main__":
    main()
