"""
features/feature_engineering.py
Automated feature engineering for fraud detection.
Works on both real datasets (PaySim, ULB) and synthetic Faker output.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def engineer_features(df: pd.DataFrame, dataset_type: str = "paysim") -> pd.DataFrame:
    """
    Build fraud detection features from raw transaction data.

    Args:
        df:            Raw (normalized) transaction DataFrame
        dataset_type:  "paysim" | "ulb" | "banksim" | "ieee_cis" | "synthetic"

    Returns:
        Feature-engineered DataFrame ready for modeling
    """
    df = df.copy()

    # ── 1. Amount-based features ─────────────────────────────────────────────
    if "amount" in df.columns:
        df["log_amount"] = np.log1p(df["amount"])
        df["amount_is_round"] = (df["amount"] % 100 == 0).astype(int)
        df["amount_gt_10k"] = (df["amount"] > 10_000).astype(int)

    # ── 2. Balance-drain features (PaySim / synthetic) ───────────────────────
    if all(c in df.columns for c in ["old_balance_orig", "new_balance_orig", "amount"]):
        df["balance_drain_pct"] = np.where(
            df["old_balance_orig"] > 0,
            (df["old_balance_orig"] - df["new_balance_orig"]) / df["old_balance_orig"],
            0
        )
        df["zero_new_balance"] = (df["new_balance_orig"] == 0).astype(int)
        df["expected_new_balance"] = df["old_balance_orig"] - df["amount"]
        df["balance_discrepancy"] = abs(
            df["new_balance_orig"] - df["expected_new_balance"]
        )

    # ── 3. Transaction type encoding ─────────────────────────────────────────
    if "type" in df.columns:
        type_risk = {
            "TRANSFER": 3, "CASH_OUT": 2, "DEBIT": 1,
            "PAYMENT": 0, "CASH_IN": 0
        }
        df["type_risk_score"] = df["type"].map(type_risk).fillna(0)
        # One-hot encode
        type_dummies = pd.get_dummies(df["type"], prefix="type")
        df = pd.concat([df, type_dummies], axis=1)

    # ── 4. Merchant category risk ─────────────────────────────────────────────
    if "merchant_category" in df.columns:
        high_risk = {"atm", "gambling", "online_retail", "electronics"}
        df["high_risk_merchant"] = df["merchant_category"].isin(high_risk).astype(int)

    # ── 5. Device / behavioral features (synthetic + IEEE-CIS) ───────────────
    if "device_type" in df.columns:
        device_risk = {"pos_terminal": 0, "mobile": 1, "tablet": 1, "desktop": 2, "atm": 3}
        df["device_risk"] = df["device_type"].map(device_risk).fillna(1)

    if "ip_country_mismatch" in df.columns:
        df["ip_country_mismatch"] = df["ip_country_mismatch"].astype(int)

    if "ip_proxy" in df.columns:
        df["ip_proxy"] = df["ip_proxy"].astype(int)

    if "new_device" in df.columns:
        df["new_device"] = df["new_device"].astype(int)

    # ── 6. Velocity features (if transaction history available) ──────────────
    if "customer_id" in df.columns and "amount" in df.columns:
        df = df.sort_values("step") if "step" in df.columns else df
        cust_stats = df.groupby("customer_id")["amount"].agg(
            cust_mean_amount="mean",
            cust_std_amount="std",
            cust_txn_count="count"
        ).reset_index()
        df = df.merge(cust_stats, on="customer_id", how="left")
        df["amount_vs_mean"] = np.where(
            df["cust_mean_amount"] > 0,
            df["amount"] / df["cust_mean_amount"],
            1
        )
        df["is_amount_outlier"] = (
            df["amount"] > df["cust_mean_amount"] + 3 * df["cust_std_amount"].fillna(0)
        ).astype(int)

    # ── 7. Time features ──────────────────────────────────────────────────────
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df["hour"] = df["timestamp"].dt.hour
        df["day_of_week"] = df["timestamp"].dt.dayofweek
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        df["is_night"] = ((df["hour"] < 6) | (df["hour"] >= 22)).astype(int)

    # ── 8. Fill NaN ────────────────────────────────────────────────────────────
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(0)

    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return the list of numeric feature columns suitable for training."""
    exclude = {
        "is_fraud", "fraud_type", "transaction_id", "customer_id",
        "merchant_id", "timestamp", "is_flagged_fraud"
    }
    # Also exclude object columns (encode them before calling this)
    feature_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c not in exclude
    ]
    return feature_cols


if __name__ == "__main__":
    # Quick test on dummy data
    sample = pd.DataFrame({
        "step": range(10),
        "type": ["TRANSFER", "PAYMENT", "CASH_OUT"] * 3 + ["DEBIT"],
        "amount": [100, 5000, 50000, 200, 300, 80000, 150, 9999, 1, 250000],
        "customer_id": [f"C{i%3}" for i in range(10)],
        "old_balance_orig": [5000] * 10,
        "new_balance_orig": [4900, 0, 0, 4800, 4700, 0, 4850, 1, 4999, 0],
        "old_balance_dest": [0] * 10,
        "new_balance_dest": [100, 5000, 50000, 200, 300, 80000, 150, 9999, 1, 250000],
        "is_fraud": [0, 0, 1, 0, 0, 1, 0, 0, 0, 1],
    })
    features = engineer_features(sample)
    cols = get_feature_columns(features)
    print(f"Feature count: {len(cols)}")
    print(features[cols + ["is_fraud"]].head())
