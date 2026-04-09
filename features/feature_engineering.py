"""
features/feature_engineering.py  — FraudShield v2.0
Key fixes:
  - high_risk_merchant now includes wire_transfer + crypto_exchange
  - fraud_signal_score composite added (ip_proxy+new_device+drain etc)
  - amount_vs_credit ratio added (bust-out signal)
  - near_credit_limit flag added
  - very_high_risk_merchant separate from high_risk_merchant
  - is_wire_or_crypto flag added
  - fillna(0) guaranteed on every numeric column at end
"""

import numpy as np
import pandas as pd
from datetime import datetime


def engineer_features(df: pd.DataFrame,
                      dataset_type: str = "paysim") -> pd.DataFrame:
    df = df.copy()

    # 1. Amount
    if "amount" in df.columns:
        df["log_amount"]      = np.log1p(df["amount"])
        df["amount_is_round"] = ((df["amount"] % 100 == 0) & (df["amount"] > 0)).astype(int)
        df["amount_gt_10k"]   = (df["amount"] > 10_000).astype(int)
        df["amount_gt_50k"]   = (df["amount"] > 50_000).astype(int)

    # 2. Balance
    if all(c in df.columns for c in ["old_balance_orig","new_balance_orig","amount"]):
        df["balance_drain_pct"] = np.where(
            df["old_balance_orig"] > 0,
            (df["old_balance_orig"] - df["new_balance_orig"]) / (df["old_balance_orig"] + 1e-9),
            0).clip(0, 1)
        df["zero_new_balance"]  = (df["new_balance_orig"] == 0).astype(int)
        df["expected_balance"]  = (df["old_balance_orig"] - df["amount"]).clip(lower=0)
        df["balance_discrepancy"] = (df["new_balance_orig"] - df["expected_balance"]).abs()

    # 3. Amount vs credit limit (bust-out signal)
    if "credit_limit" in df.columns and "amount" in df.columns:
        df["amount_vs_credit"] = np.where(
            df["credit_limit"] > 0,
            df["amount"] / (df["credit_limit"] + 1e-9), 0).clip(0, 1)
        df["near_credit_limit"]= (df["amount_vs_credit"] > 0.85).astype(int)

    # 4. Transaction type
    if "type" in df.columns:
        type_risk = {"TRANSFER":3,"CASH_OUT":2,"DEBIT":1,"PAYMENT":0,"CASH_IN":0}
        df["type_risk_score"] = df["type"].map(type_risk).fillna(0)
        for t in ["TRANSFER","CASH_OUT","PAYMENT","CASH_IN","DEBIT"]:
            df[f"type_{t}"] = (df["type"] == t).astype(int)

    # 5. Merchant category — FIX: wire_transfer + crypto are highest risk
    if "merchant_category" in df.columns:
        very_high = {"wire_transfer","crypto_exchange","atm","gambling"}
        high      = {"electronics","online_retail","travel"}
        df["high_risk_merchant"]       = df["merchant_category"].isin(very_high|high).astype(int)
        df["very_high_risk_merchant"]  = df["merchant_category"].isin(very_high).astype(int)
        df["is_wire_or_crypto"]        = df["merchant_category"].isin(
                                          {"wire_transfer","crypto_exchange"}).astype(int)

    # 6. Device
    if "device_type" in df.columns:
        device_risk = {"pos_terminal":0,"mobile":1,"tablet":1,"desktop":2,"atm":3}
        df["device_risk"] = df["device_type"].map(device_risk).fillna(1)

    # 7. Behavioral flags
    for flag in ["ip_country_mismatch","ip_proxy","new_device"]:
        if flag in df.columns:
            df[flag] = df[flag].astype(int)

    # 8. Velocity
    if "txn_count_1h" in df.columns:
        df["txn_count_1h"]  = df["txn_count_1h"].fillna(1)
        df["high_velocity"] = (df["txn_count_1h"] > 8).astype(int)
        df["velocity_score"]= np.log1p(df["txn_count_1h"])

    # 9. Composite fraud signal score (no labels — observable only)
    parts = []
    for col, w in [("ip_proxy",0.25),("new_device",0.20),("ip_country_mismatch",0.20),
                   ("zero_new_balance",0.15),("very_high_risk_merchant",0.10),
                   ("near_credit_limit",0.10)]:
        if col in df.columns:
            parts.append(df[col].fillna(0) * w)
    if parts:
        df["fraud_signal_score"] = sum(parts)

    # 10. Customer history (batch training)
    if "customer_id" in df.columns and "amount" in df.columns:
        if "step" in df.columns:
            df = df.sort_values("step")
        cust = df.groupby("customer_id")["amount"].agg(
            cust_mean_amount="mean", cust_std_amount="std",
            cust_txn_count="count", cust_max_amount="max"
        ).reset_index()
        df = df.merge(cust, on="customer_id", how="left")
        df["amount_vs_mean"]    = np.where(
            df["cust_mean_amount"] > 0,
            df["amount"] / (df["cust_mean_amount"] + 1e-9), 1).clip(0, 100)
        df["is_amount_outlier"] = (
            df["amount"] > df["cust_mean_amount"] + 3 * df["cust_std_amount"].fillna(0)
        ).astype(int)

    # 11. Time features
    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        df["hour"]        = ts.dt.hour.fillna(12)
        df["day_of_week"] = ts.dt.dayofweek.fillna(0)
        df["is_weekend"]  = (df["day_of_week"] >= 5).astype(int)
        df["is_night"]    = ((df["hour"] < 6) | (df["hour"] >= 22)).astype(int)
    else:
        now = datetime.now()
        df["hour"]        = now.hour
        df["day_of_week"] = now.weekday()
        df["is_weekend"]  = int(now.weekday() >= 5)
        df["is_night"]    = int(now.hour < 6 or now.hour >= 22)

    # 12. Guarantee fillna(0) on all numeric
    num = df.select_dtypes(include=[np.number]).columns
    df[num] = df[num].fillna(0)

    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    exclude = {"is_fraud","fraud_type","transaction_id","customer_id",
               "merchant_id","timestamp","is_flagged_fraud",
               "confirmed_fraud","confirmed_at","is_injected_fraud"}
    return [c for c in df.select_dtypes(include=[np.number]).columns
            if c not in exclude]
