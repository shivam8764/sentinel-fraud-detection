"""
data_gen.py — Sentinel Fraud Detection
=======================================
Generates a synthetic e-commerce transaction dataset (~10 000 rows) with realistic
fraud patterns (account takeover, CNP fraud, burst velocity). Saves the raw dataset
to data/transactions.csv for downstream feature engineering and model training.

Fraud characteristics deliberately baked in:
  - Higher amounts  (lognormal with elevated mean)
  - Night-time bias (00:00–06:00, 22:00–23:59)
  - Card-not-present dominance  (85 % CNP vs 25 % for legit)
  - High-risk IP scores          (beta(5, 2) vs beta(1, 9))
  - Billing / shipping mismatch  (70 % vs 5 %)
  - Diverse / high-risk countries (RU, CN, NG vs US-dominated legit)
  - Electronics & travel merchant categories over-indexed
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)

# ── Simulation parameters ────────────────────────────────────────────────────
N_TRANSACTIONS = 10_000
FRAUD_RATE     = 0.02          # 2 % → 200 fraud rows
N_USERS        = 500
N_MERCHANTS    = 200
DAYS_OF_DATA   = 90
START_DATE     = datetime(2024, 1, 1)

MERCHANT_CATEGORIES = [
    "electronics", "grocery", "travel", "entertainment",
    "retail",      "restaurant", "gas_station", "healthcare",
]

COUNTRIES_LEGIT  = ["US", "UK", "CA", "AU", "DE"]
COUNTRIES_FRAUD  = ["US", "UK", "CA", "RU", "CN", "NG", "BR", "UA"]
DEVICES          = ["mobile", "desktop", "tablet"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _biased_timestamps(n: int, hour_weights: np.ndarray) -> list[datetime]:
    """Return n sorted datetime objects with hours sampled from hour_weights."""
    hour_weights = hour_weights / hour_weights.sum()
    days    = np.random.randint(0, DAYS_OF_DATA, n)
    hours   = np.random.choice(24, n, p=hour_weights)
    minutes = np.random.randint(0, 60, n)
    seconds = np.random.randint(0, 60, n)
    ts = [
        START_DATE + timedelta(
            days=int(d), hours=int(h), minutes=int(m), seconds=int(s)
        )
        for d, h, m, s in zip(days, hours, minutes, seconds)
    ]
    return sorted(ts)


# ── Legitimate transactions ───────────────────────────────────────────────────

def generate_legitimate(n: int) -> pd.DataFrame:
    hw = np.ones(24)
    hw[[10, 11, 12, 13, 14, 15, 16, 17, 18, 19]] = 3   # business-hours peak
    timestamps = _biased_timestamps(n, hw)

    return pd.DataFrame({
        "transaction_id":       [f"TXN{i:07d}" for i in range(n)],
        "user_id":              np.random.randint(0, N_USERS, n),
        "merchant_id":          np.random.randint(0, N_MERCHANTS, n),
        "merchant_category":    np.random.choice(
                                    MERCHANT_CATEGORIES, n,
                                    p=[0.15, 0.20, 0.10, 0.10, 0.20, 0.15, 0.05, 0.05],
                                ),
        "amount":               np.round(
                                    np.random.lognormal(3.5, 1.1, n).clip(1, 3_000), 2
                                ),
        "timestamp":            timestamps,
        "card_present":         np.random.choice([0, 1], n, p=[0.25, 0.75]),
        "country_code":         np.random.choice(
                                    COUNTRIES_LEGIT, n,
                                    p=[0.60, 0.15, 0.10, 0.10, 0.05],
                                ),
        "device_type":          np.random.choice(DEVICES, n, p=[0.50, 0.40, 0.10]),
        "ip_risk_score":        np.round(np.random.beta(1, 9, n), 4),
        "billing_zip_mismatch": np.random.choice([0, 1], n, p=[0.95, 0.05]),
        "is_fraud":             0,
    })


# ── Fraudulent transactions ───────────────────────────────────────────────────

def generate_fraudulent(n: int) -> pd.DataFrame:
    # Night / early-morning heavy for account-takeover pattern
    hw = np.ones(24)
    hw[[0, 1, 2, 3, 4, 5, 22, 23]] = 6
    hw[[6, 7, 8, 20, 21]]          = 2
    timestamps = _biased_timestamps(n, hw)

    return pd.DataFrame({
        "transaction_id":       [f"FRD{i:07d}" for i in range(n)],
        # Re-use existing user_ids to simulate account-takeover scenario
        "user_id":              np.random.randint(0, N_USERS, n),
        "merchant_id":          np.random.randint(0, N_MERCHANTS, n),
        "merchant_category":    np.random.choice(
                                    MERCHANT_CATEGORIES, n,
                                    p=[0.35, 0.05, 0.20, 0.10, 0.20, 0.03, 0.03, 0.04],
                                ),
        "amount":               np.round(
                                    np.random.lognormal(5.0, 1.3, n).clip(50, 10_000), 2
                                ),
        "timestamp":            timestamps,
        "card_present":         np.random.choice([0, 1], n, p=[0.85, 0.15]),
        "country_code":         np.random.choice(
                                    COUNTRIES_FRAUD, n,
                                    p=[0.20, 0.10, 0.05, 0.20, 0.20, 0.10, 0.08, 0.07],
                                ),
        "device_type":          np.random.choice(DEVICES, n, p=[0.30, 0.65, 0.05]),
        "ip_risk_score":        np.round(np.random.beta(5, 2, n), 4),
        "billing_zip_mismatch": np.random.choice([0, 1], n, p=[0.30, 0.70]),
        "is_fraud":             1,
    })


# ── Burst fraud injection ─────────────────────────────────────────────────────

def inject_burst_fraud(df: pd.DataFrame, n_accounts: int = 8) -> pd.DataFrame:
    """
    Simulate account-takeover bursts: for n_accounts random user_ids, inject
    3–6 additional fraud transactions clustered within a 2-hour window.
    These stress-test velocity features during training.
    """
    burst_rows = []
    ato_users = np.random.choice(df["user_id"].unique(), n_accounts, replace=False)

    for uid in ato_users:
        n_burst = np.random.randint(3, 7)
        burst_start = START_DATE + timedelta(
            seconds=int(np.random.randint(0, (DAYS_OF_DATA - 1) * 86400))
        )
        for j in range(n_burst):
            ts = burst_start + timedelta(minutes=int(np.random.randint(0, 120)))
            burst_rows.append({
                "transaction_id":       f"BURST_{uid}_{j:02d}",
                "user_id":              uid,
                "merchant_id":          np.random.randint(0, N_MERCHANTS),
                "merchant_category":    np.random.choice(
                                            ["electronics", "travel", "retail"],
                                        ),
                "amount":               round(float(np.random.lognormal(5.5, 0.8)), 2),
                "timestamp":            ts,
                "card_present":         0,
                "country_code":         np.random.choice(["RU", "CN", "NG"]),
                "device_type":          "desktop",
                "ip_risk_score":        round(float(np.random.beta(8, 2)), 4),
                "billing_zip_mismatch": 1,
                "is_fraud":             1,
            })

    burst_df = pd.DataFrame(burst_rows)
    return pd.concat([df, burst_df], ignore_index=True)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    n_fraud = int(N_TRANSACTIONS * FRAUD_RATE)
    n_legit = N_TRANSACTIONS - n_fraud

    print(f"[data_gen] Generating {n_legit:,} legitimate + {n_fraud:,} fraudulent transactions …")

    legit = generate_legitimate(n_legit)
    fraud = generate_fraudulent(n_fraud)

    df = (
        pd.concat([legit, fraud], ignore_index=True)
        .pipe(inject_burst_fraud)
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    # ── Sanity checks ─────────────────────────────────────────────────────────
    assert df.isnull().sum().sum() == 0, "Null values detected in generated data"
    assert df["transaction_id"].is_unique,  "Duplicate transaction IDs found"

    actual_fraud_rate = df["is_fraud"].mean()
    print(f"[data_gen] Total rows   : {len(df):,}")
    print(f"[data_gen] Fraud rate   : {actual_fraud_rate:.2%}")
    print(f"[data_gen] Date range   : {df['timestamp'].min()} → {df['timestamp'].max()}")

    os.makedirs("data", exist_ok=True)
    out_path = "data/transactions.csv"
    df.to_csv(out_path, index=False)
    print(f"[data_gen] Saved → {out_path}")

    print("\nAmount statistics by label:")
    print(df.groupby("is_fraud")["amount"].describe().round(2))


if __name__ == "__main__":
    main()
