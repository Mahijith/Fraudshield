"""
models/online_learner.py  — FraudShield
Incremental SGD model that updates on every scored transaction.

Why this complements XGBoost/LightGBM:
  Batch models: excellent accuracy, but only update every 30 mins
  Online model: lower accuracy alone, but catches NEW patterns instantly

The ensemble strategy:
  final_score = (xgb * 0.40) + (lgbm * 0.40) + (online * 0.20)

The online model gets 20% weight — enough to influence the score when
it's very confident about a new pattern, not enough to cause false positives
when it's uncertain.

Adapts to:
  - New merchant categories becoming high-risk
  - Shifting fraud velocity patterns
  - Emerging device/IP combinations
  - Seasonal fraud pattern changes
"""

import sys, json, joblib, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

ROOT      = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "saved"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

ONLINE_MODEL_PATH = MODEL_DIR / "online_model.pkl"

# Features the online model uses — simple, fast to compute at inference time
ONLINE_FEATURES = [
    "log_amount", "balance_drain_pct", "zero_new_balance",
    "type_risk_score", "device_risk", "ip_country_mismatch",
    "ip_proxy", "new_device", "txn_count_1h",
    "amount_gt_10k", "amount_is_round", "high_risk_merchant",
    "is_night", "is_weekend",
    # velocity features (added at inference time)
    "cust_txn_count_1h", "cust_amount_mean_1h", "cust_amount_max_1h",
]


def build_online_model() -> Pipeline:
    """Create a fresh SGD classifier pipeline."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("sgd",    SGDClassifier(
            loss            = "log_loss",    # outputs probabilities
            penalty         = "elasticnet",  # L1+L2 combined
            alpha           = 0.0001,
            l1_ratio        = 0.15,
            learning_rate   = "adaptive",
            eta0            = 0.01,
            class_weight    = {0: 1, 1: 9},  # handles imbalance
            random_state    = 42,
            warm_start      = True,          # key: keeps existing weights
            max_iter        = 1,             # single pass per batch
        ))
    ])


def load_or_create() -> Pipeline:
    """Load existing online model or create a fresh one."""
    if ONLINE_MODEL_PATH.exists():
        model = joblib.load(ONLINE_MODEL_PATH)
        print(f"[✓] Online model loaded from {ONLINE_MODEL_PATH}")
        return model
    model = build_online_model()
    print("[✓] New online model created")
    return model


def prepare_features(txn_dict: dict) -> np.ndarray:
    """
    Extract online feature vector from a transaction dict.
    Must be fast — called on every single transaction.
    """
    amount  = float(txn_dict.get("amount", 0))
    cl      = float(txn_dict.get("credit_limit", 10000)) or 10000
    ob      = float(txn_dict.get("old_balance_orig", 0))
    nb      = float(txn_dict.get("new_balance_orig", 0))

    type_risk = {
        "TRANSFER": 3, "CASH_OUT": 2, "DEBIT": 1,
        "PAYMENT": 0, "CASH_IN": 0
    }
    device_risk = {
        "atm": 3, "desktop": 2, "tablet": 1,
        "mobile": 1, "pos_terminal": 0
    }
    cat_risk = {
        "gambling": 1, "wire_transfer": 1, "crypto_exchange": 1,
        "atm": 1, "electronics": 0, "online_retail": 0,
    }

    hour = datetime.now().hour

    features = [
        np.log1p(amount),                                        # log_amount
        (ob - nb) / max(ob, 1),                                  # balance_drain_pct
        int(nb == 0),                                            # zero_new_balance
        type_risk.get(txn_dict.get("type","PAYMENT"), 0),        # type_risk_score
        device_risk.get(txn_dict.get("device_type","desktop"),1),# device_risk
        int(txn_dict.get("ip_country_mismatch", False)),         # ip_country_mismatch
        int(txn_dict.get("ip_proxy", False)),                    # ip_proxy
        int(txn_dict.get("new_device", False)),                  # new_device
        float(txn_dict.get("txn_count_1h", 1)),                  # txn_count_1h
        int(amount > 10000),                                     # amount_gt_10k
        int(amount % 100 == 0 and amount > 0),                   # amount_is_round
        cat_risk.get(txn_dict.get("merchant_category",""), 0),   # high_risk_merchant
        int(hour < 6 or hour >= 22),                             # is_night
        int(datetime.now().weekday() >= 5),                      # is_weekend
        float(txn_dict.get("cust_txn_count_1h", 1)),             # velocity: count
        float(txn_dict.get("cust_amount_mean_1h", amount)),      # velocity: mean
        float(txn_dict.get("cust_amount_max_1h", amount)),       # velocity: max
    ]

    return np.array(features, dtype=np.float32).reshape(1, -1)


def predict(model: Pipeline, txn_dict: dict) -> float:
    """Return fraud probability from the online model. Fast path."""
    try:
        X = prepare_features(txn_dict)
        # Check if model has been fitted
        if not hasattr(model.named_steps["sgd"], "classes_"):
            return 0.0
        proba = model.predict_proba(X)[0]
        # proba[1] = P(fraud)
        return float(proba[1]) if len(proba) > 1 else 0.0
    except Exception:
        return 0.0


def update(model: Pipeline, txn_dict: dict, true_label: int) -> Pipeline:
    """
    Update model weights with a single confirmed transaction.
    This is the core of online learning — called after every confirmation.
    """
    try:
        X = prepare_features(txn_dict)
        y = np.array([true_label])

        # First update needs classes_ initialized
        if not hasattr(model.named_steps["sgd"], "classes_"):
            model.named_steps["sgd"].classes_ = np.array([0, 1])

        # Partial fit — updates weights without forgetting
        model.named_steps["scaler"].partial_fit(X)
        X_scaled = model.named_steps["scaler"].transform(X)
        model.named_steps["sgd"].partial_fit(X_scaled, y, classes=[0, 1])

        return model
    except Exception as e:
        print(f"[OnlineLearner] Update error: {e}")
        return model


def batch_update(model: Pipeline, df: pd.DataFrame) -> tuple:
    """
    Update on a batch of confirmed transactions.
    More efficient than single updates for the continuous learner.
    Returns (updated_model, n_updated)
    """
    if "confirmed_fraud" not in df.columns:
        return model, 0

    df = df[df["confirmed_fraud"] >= 0].copy()
    if len(df) == 0:
        return model, 0

    updated = 0
    for _, row in df.iterrows():
        txn = row.to_dict()
        # Map feedback store columns back to transaction format
        if "txn_type" in txn:
            txn["type"] = txn["txn_type"]
        label = int(row["confirmed_fraud"])
        model = update(model, txn, label)
        updated += 1

    # Save after batch update
    joblib.dump(model, ONLINE_MODEL_PATH)
    return model, updated


def warmup(model: Pipeline, n_legit: int = 5000, n_fraud: int = 500) -> Pipeline:
    """
    Warm up the online model with synthetic examples so it can
    make predictions immediately without waiting for real confirmations.
    """
    print(f"[+] Warming up online model ({n_legit} legit + {n_fraud} fraud)...")

    import random

    def make_fake(is_fraud: bool) -> dict:
        if is_fraud:
            return {
                "amount": random.uniform(5000, 50000),
                "type": random.choice(["TRANSFER", "CASH_OUT"]),
                "old_balance_orig": random.uniform(5000, 50000),
                "new_balance_orig": 0,
                "ip_country_mismatch": True,
                "ip_proxy": random.random() < 0.5,
                "new_device": True,
                "txn_count_1h": random.randint(8, 20),
                "credit_limit": random.uniform(5000, 50000),
                "device_type": "desktop",
                "merchant_category": random.choice(["atm","wire_transfer","gambling"]),
            }
        else:
            return {
                "amount": random.uniform(10, 500),
                "type": random.choice(["PAYMENT","DEBIT"]),
                "old_balance_orig": random.uniform(500, 10000),
                "new_balance_orig": random.uniform(0, 9500),
                "ip_country_mismatch": False,
                "ip_proxy": False,
                "new_device": False,
                "txn_count_1h": random.randint(1, 3),
                "credit_limit": random.uniform(2000, 20000),
                "device_type": random.choice(["mobile","pos_terminal"]),
                "merchant_category": random.choice(["grocery","restaurant","pharmacy"]),
            }

    examples = (
        [(make_fake(False), 0) for _ in range(n_legit)] +
        [(make_fake(True),  1) for _ in range(n_fraud)]
    )
    random.shuffle(examples)

    # Initialize scaler with all examples first
    X_all = np.vstack([prepare_features(t) for t, _ in examples])
    model.named_steps["scaler"].fit(X_all)

    # Then do SGD passes
    for txn, label in examples:
        X = prepare_features(txn)
        X_scaled = model.named_steps["scaler"].transform(X)
        model.named_steps["sgd"].partial_fit(
            X_scaled, [label], classes=[0, 1])

    joblib.dump(model, ONLINE_MODEL_PATH)
    print(f"[✓] Online model warmed up and saved")
    return model


def get_stats(model: Pipeline) -> dict:
    """Return model statistics."""
    sgd = model.named_steps["sgd"]
    fitted = hasattr(sgd, "classes_")
    return {
        "fitted":      fitted,
        "n_features":  len(ONLINE_FEATURES),
        "model_path":  str(ONLINE_MODEL_PATH),
        "exists":      ONLINE_MODEL_PATH.exists(),
    }


if __name__ == "__main__":
    model = load_or_create()
    model = warmup(model)
    test_txn = {
        "amount": 49999, "type": "TRANSFER",
        "old_balance_orig": 50000, "new_balance_orig": 0,
        "ip_country_mismatch": True, "ip_proxy": True,
        "new_device": True, "txn_count_1h": 15,
        "credit_limit": 50000, "device_type": "desktop",
        "merchant_category": "wire_transfer",
    }
    prob = predict(model, test_txn)
    print(f"\nTest fraud transaction → online prob: {prob:.4f}")

    legit_txn = {
        "amount": 45, "type": "PAYMENT",
        "old_balance_orig": 5000, "new_balance_orig": 4955,
        "ip_country_mismatch": False, "ip_proxy": False,
        "new_device": False, "txn_count_1h": 1,
        "credit_limit": 10000, "device_type": "pos_terminal",
        "merchant_category": "grocery",
    }
    prob2 = predict(model, legit_txn)
    print(f"Test legit transaction  → online prob: {prob2:.4f}")
