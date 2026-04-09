"""
generators/faker_generator.py  — FraudShield v3.0
Realistic synthetic transaction data for fraud detection training.

Key design principle:
  Fraud patterns are PROBABILISTIC, not deterministic.
  Real fraud: fraudster is sloppy, doesn't always use proxy,
              legitimate customer sometimes uses VPN, travels abroad.
  
  This creates realistic OVERLAP between fraud and legit in feature
  space — forcing the model to learn COMBINATIONS of signals rather
  than a single perfect discriminator (which causes AUC=1.0).

Target AUC after training: 0.88-0.95 (not 1.0)
Target score spread:
  Legit: 0.02-0.20 (low risk)
  Suspicious: 0.20-0.50 (medium)  
  Fraud: 0.55-0.95 (high/critical)
"""

import random, uuid
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    from faker import Faker
    fake = Faker(); Faker.seed(42)
except ImportError:
    fake = None

random.seed(42)
np.random.seed(42)

TRANSACTION_TYPES    = ["PAYMENT","TRANSFER","CASH_OUT","CASH_IN","DEBIT"]
MERCHANT_CATEGORIES  = ["grocery","electronics","travel","entertainment",
                        "gas_station","restaurant","pharmacy","online_retail",
                        "atm","gambling","wire_transfer","crypto_exchange"]
DEVICES  = ["mobile","desktop","tablet","pos_terminal","atm"]

# Realistic base fraud rates per type (industry figures)
FRAUD_RATES = {
    "TRANSFER": 0.031, "CASH_OUT": 0.018,
    "PAYMENT":  0.003, "CASH_IN":  0.000, "DEBIT": 0.002,
}

# ── Realistic noise on LEGIT transactions ────────────────────────────────────
# These rates reflect real-world false-positive triggers
LEGIT_NOISE = {
    "ip_proxy":            0.06,   # 6% of legit use VPN
    "new_device":          0.04,   # 4% use a new device
    "ip_country_mismatch": 0.03,   # 3% are abroad
    "high_txn_count":      0.02,   # 2% have genuinely busy hours
}


def _generate_customer(cid: str) -> dict:
    return {
        "customer_id":  cid,
        "credit_limit": round(random.uniform(2_000, 50_000), 2),
        "avg_amount":   round(random.uniform(50, 2000), 2),
    }


def _add_legit_noise(txn: dict) -> dict:
    """
    Add realistic noise to legitimate transactions.
    Makes the model work harder — can't just look for one signal.
    """
    if random.random() < LEGIT_NOISE["ip_proxy"]:
        txn["ip_proxy"] = True
    if random.random() < LEGIT_NOISE["new_device"]:
        txn["new_device"] = True
    if random.random() < LEGIT_NOISE["ip_country_mismatch"]:
        txn["ip_country_mismatch"] = True
    if random.random() < LEGIT_NOISE["high_txn_count"]:
        txn["txn_count_1h"] = random.randint(5, 10)
    return txn


def _inject_fraud_pattern(txn: dict, pattern: str) -> dict:
    """
    Inject fraud signals with REALISTIC probabilities, not 100%.
    Each pattern sets signals with varying confidence — some fraudsters
    are sophisticated (use proxy), some are not (no proxy).
    """
    cl = txn.get("credit_limit", 10000)

    if pattern == "account_takeover":
        # Fraudster logs in from different location/device
        # NOT always using proxy — some are unsophisticated
        txn["new_device"]           = True                          # always
        txn["ip_country_mismatch"]  = random.random() < 0.75       # 75%
        txn["ip_proxy"]             = random.random() < 0.45       # 45%
        txn["type"]                 = random.choice(["TRANSFER","CASH_OUT","PAYMENT"])
        txn["amount"]               = round(cl * random.uniform(0.60, 0.95), 2)
        txn["old_balance_orig"]     = txn["amount"] * random.uniform(1.0, 1.3)
        txn["new_balance_orig"]     = max(0, txn["old_balance_orig"] - txn["amount"])
        # Sometimes full drain, sometimes partial
        if random.random() < 0.55:
            txn["new_balance_orig"] = 0.0
        txn["txn_count_1h"]         = random.randint(3, 10)
        txn["merchant_category"]    = random.choice(
            ["wire_transfer","atm","crypto_exchange","online_retail"])

    elif pattern == "card_not_present":
        # Card stolen and used online — often with proxy
        txn["ip_proxy"]             = random.random() < 0.70       # 70%
        txn["ip_country_mismatch"]  = random.random() < 0.55       # 55%
        txn["new_device"]           = random.random() < 0.40       # 40%
        txn["device_type"]          = random.choice(["desktop","mobile"])
        txn["type"]                 = "PAYMENT"
        txn["amount"]               = round(random.uniform(300, 3500), 2)
        txn["merchant_category"]    = random.choice(
            ["electronics","crypto_exchange","online_retail","travel"])
        txn["txn_count_1h"]         = random.randint(2, 7)

    elif pattern == "bust_out":
        # Max out credit and vanish — high amount, often drains balance
        txn["amount"]               = round(cl * random.uniform(0.80, 1.00), 2)
        txn["old_balance_orig"]     = txn["amount"] * random.uniform(0.95, 1.10)
        # 65% chance of full drain
        txn["new_balance_orig"]     = 0.0 if random.random() < 0.65 \
                                      else round(txn["old_balance_orig"] - txn["amount"], 2)
        txn["type"]                 = random.choice(["CASH_OUT","TRANSFER","PAYMENT"])
        txn["merchant_category"]    = random.choice(
            ["atm","wire_transfer","gambling","crypto_exchange"])
        txn["txn_count_1h"]         = random.randint(3, 12)
        txn["new_device"]           = random.random() < 0.40
        txn["ip_country_mismatch"]  = random.random() < 0.30
        txn["ip_proxy"]             = random.random() < 0.25

    elif pattern == "velocity_attack":
        # Rapid-fire transactions — velocity is the main signal
        txn["txn_count_1h"]         = random.randint(12, 30)       # always high
        txn["amount"]               = round(random.uniform(30, 800), 2)
        txn["ip_proxy"]             = random.random() < 0.55
        txn["ip_country_mismatch"]  = random.random() < 0.40
        txn["new_device"]           = random.random() < 0.35
        txn["type"]                 = random.choice(["PAYMENT","CASH_OUT"])
        txn["merchant_category"]    = random.choice(
            ["online_retail","gambling","electronics","atm"])

    elif pattern == "synthetic_identity":
        # Fake identity — all flags high but amount moderate
        txn["new_device"]           = True                          # always
        txn["ip_country_mismatch"]  = True                          # always
        txn["ip_proxy"]             = random.random() < 0.65
        txn["txn_count_1h"]         = random.randint(5, 18)
        txn["amount"]               = round(cl * random.uniform(0.65, 0.95), 2)
        txn["old_balance_orig"]     = txn["amount"] * 1.05
        txn["new_balance_orig"]     = 0.0 if random.random() < 0.70 \
                                      else round(txn["amount"] * 0.05, 2)
        txn["type"]                 = random.choice(["TRANSFER","PAYMENT"])
        txn["merchant_category"]    = random.choice(
            ["wire_transfer","crypto_exchange","online_retail"])

    elif pattern == "money_mule":
        # Round-number transfers — amount is suspicious, sometimes geo mismatch
        amounts = [500,1000,2000,2500,5000,7500,10000,15000]
        txn["type"]                 = "TRANSFER"
        txn["amount"]               = float(random.choice(amounts))
        txn["ip_country_mismatch"]  = random.random() < 0.65
        txn["new_device"]           = random.random() < 0.35
        txn["ip_proxy"]             = random.random() < 0.45
        txn["old_balance_orig"]     = txn["amount"] * random.uniform(1.0, 1.5)
        txn["new_balance_orig"]     = max(0, txn["old_balance_orig"] - txn["amount"])
        txn["merchant_category"]    = random.choice(
            ["wire_transfer","crypto_exchange","atm"])
        txn["txn_count_1h"]         = random.randint(1, 5)

    elif pattern == "merchant_collusion":
        # Inflated charges — moderate signals, harder to detect
        txn["amount"]               = round(random.uniform(1500, 8000), 2)
        txn["txn_count_1h"]         = random.randint(3, 9)
        txn["new_device"]           = random.random() < 0.30
        txn["ip_proxy"]             = random.random() < 0.20
        txn["ip_country_mismatch"]  = random.random() < 0.15
        txn["merchant_category"]    = random.choice(
            ["electronics","online_retail","travel"])
        txn["type"]                 = "PAYMENT"
        # Balance NOT fully drained — partial charge
        ob = txn.get("old_balance_orig", txn["amount"] * 2)
        txn["old_balance_orig"]     = ob
        txn["new_balance_orig"]     = max(0, ob - txn["amount"])

    return txn


def generate_transactions(
    n_customers:      int   = 1_000,
    n_transactions:   int   = 100_000,
    fraud_multiplier: float = 1.0,
    start_date:       str   = "2023-01-01",
    output_path:      str   = "data/generated/synthetic_transactions.csv",
) -> pd.DataFrame:
    print(f"[+] Generating {n_transactions:,} transactions "
          f"(fraud_multiplier={fraud_multiplier}x)...")

    customers    = {f"C{str(i).zfill(6)}": _generate_customer(f"C{str(i).zfill(6)}")
                   for i in range(n_customers)}
    customer_ids = list(customers.keys())
    sim_start    = datetime.strptime(start_date, "%Y-%m-%d")

    FRAUD_PATTERNS = [
        "account_takeover","card_not_present","bust_out",
        "velocity_attack","synthetic_identity","money_mule","merchant_collusion"
    ]
    records = []

    for step in tqdm(range(n_transactions), desc="Generating"):
        cid      = random.choice(customer_ids)
        cust     = customers[cid]
        cl       = cust["credit_limit"]
        txn_type = random.choice(TRANSACTION_TYPES)
        # Log-normal amount distribution — realistic
        amount   = min(round(np.random.lognormal(4.5, 1.5), 2), cl)
        old_bal  = round(random.uniform(amount * 0.5, cl), 2)
        new_bal  = round(max(0, old_bal - amount), 2)
        ts       = sim_start + timedelta(hours=step * (8760 / n_transactions))
        cat      = random.choice(MERCHANT_CATEGORIES)

        txn = {
            "transaction_id":    str(uuid.uuid4()),
            "step":              step,
            "timestamp":         ts.isoformat(),
            "customer_id":       cid,
            "merchant_id":       f"M{random.randint(1000,9999)}",
            "merchant_category": cat,
            "type":              txn_type,
            "amount":            amount,
            "device_type":       random.choice(DEVICES),
            "ip_country_mismatch": False,
            "ip_proxy":          False,
            "new_device":        False,
            "txn_count_1h":      random.randint(1, 4),
            "old_balance_orig":  old_bal,
            "new_balance_orig":  new_bal,
            "old_balance_dest":  round(random.uniform(0, 50_000), 2),
            "new_balance_dest":  round(random.uniform(0, 50_000) + amount, 2),
            "credit_limit":      cl,
            "is_fraud":          0,
            "fraud_type":        "none",
        }

        # Inject realistic noise on legit
        txn = _add_legit_noise(txn)

        # Fraud injection
        base_rate = FRAUD_RATES.get(txn_type, 0.0) * fraud_multiplier
        if random.random() < base_rate:
            pattern = random.choice(FRAUD_PATTERNS)
            txn     = _inject_fraud_pattern(txn, pattern)
            txn["is_fraud"]   = 1
            txn["fraud_type"] = pattern

        records.append(txn)

    df = pd.DataFrame(records)
    n_fraud = df["is_fraud"].sum()
    print(f"[✓] {len(df):,} rows | fraud={n_fraud} ({100*n_fraud/len(df):.2f}%)")
    print(df[df["is_fraud"]==1]["fraud_type"].value_counts().to_string())
    print(f"\nSignal rates in training data:")
    for col in ["ip_proxy","new_device","ip_country_mismatch"]:
        f_rate = df[df["is_fraud"]==1][col].mean()
        l_rate = df[df["is_fraud"]==0][col].mean()
        print(f"  {col:<25}: fraud={f_rate:.2f}  legit={l_rate:.2f}  "
              f"ratio={f_rate/(l_rate+1e-6):.1f}x")

    import os
    os.makedirs(str(output_path).rsplit("/",1)[0], exist_ok=True) \
        if "/" in str(output_path) else None
    df.to_csv(output_path, index=False)
    print(f"[✓] Saved → {output_path}")
    return df


if __name__ == "__main__":
    df = generate_transactions(
        n_customers=8_000, n_transactions=300_000,
        fraud_multiplier=3.0,
        output_path="data/generated/synthetic_transactions.csv")
