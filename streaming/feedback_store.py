"""
streaming/feedback_store.py  — FraudShield
Captures every scored transaction and stores it for retraining.

In production fraud systems, this is called the "label store" or
"feedback loop". It solves the core problem: the model scores
transactions but never learns from what actually happened.

How it works:
  1. Every scored transaction is written to feedback_store.csv
  2. The confirmed_fraud column starts as -1 (unknown)
  3. When a fraud is confirmed (chargeback, manual review), it's updated to 1
  4. When a transaction is confirmed legit, it's updated to 0
  5. The continuous learner reads confirmed labels and retrains on them
  6. This closes the feedback loop — the model learns from production

Storage:
  data/feedback/feedback_store.csv   — all scored transactions
  data/feedback/confirmed_fraud.csv  — confirmed labels only
  data/feedback/pattern_counts.json  — fraud pattern frequencies
"""

import os, sys, json, threading
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timezone

ROOT      = Path(__file__).resolve().parent.parent
FEED_DIR  = ROOT / "data" / "feedback"
FEED_DIR.mkdir(parents=True, exist_ok=True)

STORE_PATH    = FEED_DIR / "feedback_store.csv"
CONFIRM_PATH  = FEED_DIR / "confirmed_fraud.csv"
PATTERN_PATH  = FEED_DIR / "pattern_counts.json"
DRIFT_PATH    = FEED_DIR / "drift_log.json"

_lock = threading.Lock()

# ── Schema ─────────────────────────────────────────────────────────────────────
STORE_COLS = [
    "transaction_id", "timestamp", "amount", "txn_type",
    "merchant_category", "device_type",
    "ip_country_mismatch", "ip_proxy", "new_device",
    "txn_count_1h", "credit_limit",
    "old_balance_orig", "new_balance_orig",
    "fraud_probability", "xgb_score", "lgbm_score",
    "is_fraud_predicted", "risk_level",
    "is_injected_fraud", "fraud_type",
    "confirmed_fraud",   # -1=unknown, 0=confirmed legit, 1=confirmed fraud
    "confirmed_at",
]


def log_transaction(txn: dict, score: dict):
    """
    Write a scored transaction to the feedback store.
    Called by the API after every prediction.
    """
    row = {
        "transaction_id":    txn.get("transaction_id", ""),
        "timestamp":         txn.get("timestamp", datetime.now(timezone.utc).isoformat()),
        "amount":            txn.get("amount", 0),
        "txn_type":          txn.get("type", txn.get("txn_type", "")),
        "merchant_category": txn.get("merchant_category", ""),
        "device_type":       txn.get("device_type", ""),
        "ip_country_mismatch": int(txn.get("ip_country_mismatch", False)),
        "ip_proxy":          int(txn.get("ip_proxy", False)),
        "new_device":        int(txn.get("new_device", False)),
        "txn_count_1h":      txn.get("txn_count_1h", 1),
        "credit_limit":      txn.get("credit_limit", 0),
        "old_balance_orig":  txn.get("old_balance_orig", 0),
        "new_balance_orig":  txn.get("new_balance_orig", 0),
        "fraud_probability": score.get("fraud_probability", 0),
        "xgb_score":         score.get("xgb_score", 0),
        "lgbm_score":        score.get("lgbm_score", 0),
        "is_fraud_predicted":int(score.get("is_fraud", False)),
        "risk_level":        score.get("risk_level", "LOW"),
        "is_injected_fraud": int(txn.get("is_injected_fraud", txn.get("is_fraud", -1))),
        "fraud_type":        txn.get("fraud_type", "none"),
        "confirmed_fraud":   -1,     # unknown until confirmed
        "confirmed_at":      "",
    }

    with _lock:
        df_new = pd.DataFrame([row])
        if STORE_PATH.exists():
            df_new.to_csv(STORE_PATH, mode="a", header=False, index=False)
        else:
            df_new.to_csv(STORE_PATH, index=False)

    # Update pattern counts
    _update_pattern_counts(row)


def confirm_fraud(transaction_id: str, is_fraud: bool):
    """
    Mark a transaction as confirmed fraud or confirmed legit.
    Called when a chargeback is received or manual review completes.
    """
    if not STORE_PATH.exists():
        return False

    with _lock:
        df = pd.read_csv(STORE_PATH)
        mask = df["transaction_id"] == transaction_id
        if not mask.any():
            return False

        df.loc[mask, "confirmed_fraud"] = int(is_fraud)
        df.loc[mask, "confirmed_at"]    = datetime.now(timezone.utc).isoformat()
        df.to_csv(STORE_PATH, index=False)

        # Write to confirmed-only file for fast retraining
        confirmed = df[df["confirmed_fraud"] >= 0]
        confirmed.to_csv(CONFIRM_PATH, index=False)

    return True


def confirm_batch(df_confirmations: pd.DataFrame):
    """
    Bulk-confirm fraud labels.
    df_confirmations must have columns: transaction_id, is_fraud
    Used for simulated feedback in continuous learner.
    """
    if not STORE_PATH.exists():
        return 0

    with _lock:
        df = pd.read_csv(STORE_PATH)
        updated = 0
        for _, row in df_confirmations.iterrows():
            mask = df["transaction_id"] == row["transaction_id"]
            if mask.any():
                df.loc[mask, "confirmed_fraud"] = int(row["is_fraud"])
                df.loc[mask, "confirmed_at"]    = datetime.now(timezone.utc).isoformat()
                updated += 1
        df.to_csv(STORE_PATH, index=False)
        confirmed = df[df["confirmed_fraud"] >= 0]
        confirmed.to_csv(CONFIRM_PATH, index=False)

    return updated


def auto_confirm_injected(max_rows: int = 10000):
    """
    For the demo: auto-confirm transactions where is_injected_fraud is known.
    In production this would come from chargeback systems.
    Returns number of rows confirmed.
    """
    if not STORE_PATH.exists():
        return 0

    with _lock:
        df = pd.read_csv(STORE_PATH)
        # Only auto-confirm rows where we know ground truth
        mask = (df["confirmed_fraud"] == -1) & (df["is_injected_fraud"] >= 0)
        df.loc[mask, "confirmed_fraud"] = df.loc[mask, "is_injected_fraud"]
        df.loc[mask, "confirmed_at"]    = datetime.now(timezone.utc).isoformat()
        confirmed_count = mask.sum()
        df.to_csv(STORE_PATH, index=False)
        confirmed = df[df["confirmed_fraud"] >= 0]
        confirmed.to_csv(CONFIRM_PATH, index=False)

    return int(confirmed_count)


def get_confirmed_for_training(min_rows: int = 500) -> pd.DataFrame:
    """
    Return confirmed labeled rows ready for retraining.
    Returns None if not enough confirmed labels yet.
    """
    if not CONFIRM_PATH.exists():
        return None

    df = pd.read_csv(CONFIRM_PATH)
    df = df[df["confirmed_fraud"] >= 0]

    if len(df) < min_rows:
        return None

    return df


def _update_pattern_counts(row: dict):
    """Track fraud pattern frequencies over time."""
    if row.get("is_injected_fraud", 0) != 1:
        return
    pattern = row.get("fraud_type", "unknown")
    if not pattern or pattern == "none":
        return

    with _lock:
        counts = {}
        if PATTERN_PATH.exists():
            counts = json.loads(PATTERN_PATH.read_text())
        counts[pattern] = counts.get(pattern, 0) + 1
        PATTERN_PATH.write_text(json.dumps(counts, indent=2))


def get_store_stats() -> dict:
    """Return summary statistics of the feedback store."""
    if not STORE_PATH.exists():
        return {"total": 0, "confirmed": 0, "fraud_confirmed": 0,
                "legit_confirmed": 0, "unknown": 0}

    df = pd.read_csv(STORE_PATH)
    confirmed    = df[df["confirmed_fraud"] >= 0]
    fraud_conf   = df[df["confirmed_fraud"] == 1]
    legit_conf   = df[df["confirmed_fraud"] == 0]
    unknown      = df[df["confirmed_fraud"] == -1]

    pattern_counts = {}
    if PATTERN_PATH.exists():
        pattern_counts = json.loads(PATTERN_PATH.read_text())

    return {
        "total":            len(df),
        "confirmed":        len(confirmed),
        "fraud_confirmed":  len(fraud_conf),
        "legit_confirmed":  len(legit_conf),
        "unknown":          len(unknown),
        "fraud_rate":       round(len(fraud_conf)/max(len(confirmed),1), 4),
        "avg_fraud_prob":   round(df["fraud_probability"].mean(), 4),
        "pattern_counts":   pattern_counts,
    }
