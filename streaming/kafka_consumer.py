"""
streaming/kafka_consumer.py
Consumes 'transactions_raw', scores every transaction with the ensemble model,
publishes results to 'transactions_scored', and broadcasts fraud alerts
to all connected WebSocket clients in real time.

Run alongside the FastAPI server:
  python streaming/kafka_consumer.py
"""

import json
import asyncio
import threading
import importlib.util
import sys
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent.parent
for p in [ROOT, ROOT/"features", ROOT/"models", ROOT/"api"]:
    s = str(p); s not in sys.path and sys.path.insert(0, s)

import joblib
import numpy as np
import pandas as pd
from kafka import KafkaConsumer, KafkaProducer

# ── Load models ────────────────────────────────────────────────────────────────
MODELS_DIR = ROOT / "models" / "saved"

def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT/rel)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod; spec.loader.exec_module(mod); return mod

fe = _load("feature_engineering", "features/feature_engineering.py")

try:
    xgb_model    = joblib.load(MODELS_DIR / "xgb_model.pkl")
    lgbm_model   = joblib.load(MODELS_DIR / "lgbm_model.pkl")
    feature_cols = joblib.load(MODELS_DIR / "feature_cols.pkl")
    print("[✓] Models loaded")
except Exception as e:
    print(f"[!] Could not load models: {e}")
    print("    Run: python pipeline/run_all.py --skip-download --no-api first")
    sys.exit(1)

TOPIC_IN  = "transactions_raw"
TOPIC_OUT = "transactions_scored"

# ── WebSocket broadcast registry (populated by FastAPI) ───────────────────────
# FastAPI imports and populates this set with active WebSocket connections
ws_clients: set = set()
ws_lock = threading.Lock()


def score_transaction(raw: dict) -> dict:
    """Run the ensemble model on a raw transaction dict."""
    row = {
        "step":                 raw.get("step", 0),
        "type":                 raw.get("type", "PAYMENT"),
        "amount":               raw.get("amount", 0),
        "customer_id":          raw.get("customer_id", "unknown"),
        "old_balance_orig":     raw.get("old_balance_orig", 0),
        "new_balance_orig":     raw.get("new_balance_orig", 0),
        "old_balance_dest":     raw.get("old_balance_dest", 0),
        "new_balance_dest":     raw.get("new_balance_dest", 0),
        "merchant_category":    raw.get("merchant_category", "other"),
        "device_type":          raw.get("device_type", "desktop"),
        "ip_country_mismatch":  raw.get("ip_country_mismatch", False),
        "ip_proxy":             raw.get("ip_proxy", False),
        "new_device":           raw.get("new_device", False),
        "txn_count_1h":         raw.get("txn_count_1h", 1),
        "credit_limit":         raw.get("credit_limit", 10000),
        "is_fraud":             0,
    }

    df = pd.DataFrame([row])
    df = fe.engineer_features(df)
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0
    X = df[feature_cols]

    xgb_p  = float(xgb_model.predict_proba(X)[0, 1])
    lgbm_p = float(lgbm_model.predict_proba(X)[0, 1])
    prob   = (xgb_p + lgbm_p) / 2.0

    risk = "LOW"
    if prob >= 0.8:   risk = "CRITICAL"
    elif prob >= 0.5: risk = "HIGH"
    elif prob >= 0.2: risk = "MEDIUM"

    return {
        **raw,
        "fraud_probability": round(prob, 4),
        "xgb_score":         round(xgb_p, 4),
        "lgbm_score":        round(lgbm_p, 4),
        "is_fraud_predicted": prob >= 0.5,
        "risk_level":        risk,
        "scored_at":         datetime.now(timezone.utc).isoformat(),
    }


def run_consumer(bootstrap: str = "localhost:9092"):
    consumer = KafkaConsumer(
        TOPIC_IN,
        bootstrap_servers=bootstrap,
        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
        group_id="fraudshield-scorer",
        auto_offset_reset="latest",
        enable_auto_commit=True,
    )
    producer = KafkaProducer(
        bootstrap_servers=bootstrap,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )

    print(f"[✓] Consumer connected to {bootstrap}")
    print(f"[→] Reading from '{TOPIC_IN}', writing scored to '{TOPIC_OUT}'\n")

    scored_count = 0
    fraud_count  = 0

    for msg in consumer:
        raw    = msg.value
        result = score_transaction(raw)
        scored_count += 1

        # Publish scored result
        producer.send(TOPIC_OUT, value=result,
                      key=result["customer_id"].encode())

        if result["is_fraud_predicted"]:
            fraud_count += 1
            alert = {
                "type":       "FRAUD_ALERT",
                "transaction_id":   result["transaction_id"],
                "customer_id":      result["customer_id"],
                "amount":           result["amount"],
                "fraud_probability":result["fraud_probability"],
                "risk_level":       result["risk_level"],
                "fraud_type":       result.get("fraud_type", "unknown"),
                "timestamp":        result["scored_at"],
            }
            print(f"  [🚨] FRAUD | {alert['risk_level']:8s} | "
                  f"${alert['amount']:>10.2f} | prob={alert['fraud_probability']:.3f} "
                  f"| {alert['fraud_type']}")

            # Broadcast to WebSocket clients
            with ws_lock:
                dead = set()
                for ws in ws_clients:
                    try:
                        # Non-async push via thread-safe queue (handled in api/main.py)
                        if hasattr(ws, "_fraudshield_queue"):
                            ws._fraudshield_queue.put_nowait(alert)
                    except Exception:
                        dead.add(ws)
                ws_clients -= dead

        if scored_count % 500 == 0:
            print(f"  [stats] scored={scored_count:,} | "
                  f"fraud={fraud_count} ({100*fraud_count/scored_count:.1f}%)")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", default="localhost:9092")
    args = parser.parse_args()
    run_consumer(bootstrap=args.bootstrap)
