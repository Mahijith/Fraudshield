"""
generators/faker_generator.py
Generates realistic synthetic transaction data using Faker.
Matches PaySim + IEEE-CIS schema. Injects configurable fraud patterns.
"""

import random
import uuid
from datetime import datetime, timedelta

import pandas as pd
from faker import Faker
from tqdm import tqdm

fake = Faker()
Faker.seed(42)
random.seed(42)

# ─── Config ────────────────────────────────────────────────────────────────────
TRANSACTION_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
MERCHANT_CATEGORIES = [
    "grocery", "electronics", "travel", "entertainment", "gas_station",
    "restaurant", "pharmacy", "online_retail", "atm", "gambling"
]
DEVICES = ["mobile", "desktop", "tablet", "pos_terminal", "atm"]
BROWSERS = ["Chrome", "Safari", "Firefox", "Edge", "App"]
CARD_TYPES = ["Visa", "Mastercard", "Amex", "Discover"]

# Fraud rates per transaction type (realistic industry figures)
FRAUD_RATES = {
    "TRANSFER":   0.031,
    "CASH_OUT":   0.018,
    "PAYMENT":    0.003,
    "CASH_IN":    0.0,
    "DEBIT":      0.002,
}


def _generate_customer(customer_id: str) -> dict:
    return {
        "customer_id": customer_id,
        "age": random.randint(18, 80),
        "gender": random.choice(["M", "F"]),
        "country": fake.country_code(),
        "zip_origin": fake.zipcode(),
        "credit_limit": round(random.uniform(1_000, 50_000), 2),
    }


def _inject_fraud_pattern(txn: dict, pattern: str) -> dict:
    """Modify a normal transaction to look like a known fraud pattern."""
    if pattern == "account_takeover":
        txn["new_device"] = True
        txn["ip_country_mismatch"] = True
        txn["amount"] = round(txn["credit_limit"] * random.uniform(0.8, 1.0), 2)
    elif pattern == "card_not_present":
        txn["device_type"] = "desktop"
        txn["browser"] = random.choice(["Tor", "Unknown"])
        txn["ip_proxy"] = True
    elif pattern == "bust_out":
        txn["amount"] = round(txn["credit_limit"] * random.uniform(0.95, 1.0), 2)
        txn["merchant_category"] = "atm"
    elif pattern == "velocity":
        txn["txn_count_1h"] = random.randint(8, 20)
    return txn


def generate_transactions(
    n_customers: int = 1_000,
    n_transactions: int = 100_000,
    fraud_multiplier: float = 1.0,
    start_date: str = "2023-01-01",
    output_path: str = "data/generated/synthetic_transactions.csv",
) -> pd.DataFrame:
    """
    Generate a realistic synthetic transaction dataset.

    Args:
        n_customers:       Number of unique customers to simulate
        n_transactions:    Total transactions to generate
        fraud_multiplier:  Scale fraud rate up (>1) or down (<1) vs. realistic baseline
        start_date:        Simulation start date
        output_path:       Where to save the CSV

    Returns:
        pd.DataFrame
    """
    print(f"[+] Generating {n_transactions:,} transactions for {n_customers:,} customers...")

    # Build customer pool
    customers = {f"C{str(i).zfill(8)}": _generate_customer(f"C{str(i).zfill(8)}")
                 for i in range(n_customers)}
    customer_ids = list(customers.keys())

    sim_start = datetime.strptime(start_date, "%Y-%m-%d")
    records = []

    for step in tqdm(range(n_transactions)):
        cid = random.choice(customer_ids)
        customer = customers[cid]
        txn_type = random.choice(TRANSACTION_TYPES)
        amount = round(random.lognormvariate(4.5, 1.5), 2)  # log-normal like real txns
        amount = min(amount, customer["credit_limit"])

        old_balance = round(random.uniform(0, customer["credit_limit"]), 2)
        new_balance = round(max(0, old_balance - amount), 2)

        timestamp = sim_start + timedelta(hours=step * (8760 / n_transactions))

        txn = {
            "transaction_id":       str(uuid.uuid4()),
            "step":                 step,
            "timestamp":            timestamp.isoformat(),
            "customer_id":          cid,
            "age":                  customer["age"],
            "gender":               customer["gender"],
            "country":              customer["country"],
            "type":                 txn_type,
            "amount":               amount,
            "merchant_id":          f"M{random.randint(1000, 9999)}",
            "merchant_category":    random.choice(MERCHANT_CATEGORIES),
            "card_type":            random.choice(CARD_TYPES),
            "device_type":          random.choice(DEVICES),
            "browser":              random.choice(BROWSERS),
            "ip_country_mismatch":  False,
            "ip_proxy":             False,
            "new_device":           False,
            "txn_count_1h":         random.randint(1, 5),
            "old_balance_orig":     old_balance,
            "new_balance_orig":     new_balance,
            "old_balance_dest":     round(random.uniform(0, 100_000), 2),
            "new_balance_dest":     0,  # filled below
            "credit_limit":         customer["credit_limit"],
            "is_fraud":             0,
            "fraud_type":           "none",
        }
        txn["new_balance_dest"] = round(txn["old_balance_dest"] + amount, 2)

        # ── Fraud injection ────────────────────────────────────────────────────
        fraud_rate = FRAUD_RATES.get(txn_type, 0.0) * fraud_multiplier
        if random.random() < fraud_rate:
            pattern = random.choice([
                "account_takeover", "card_not_present", "bust_out", "velocity"
            ])
            txn = _inject_fraud_pattern(txn, pattern)
            txn["is_fraud"] = 1
            txn["fraud_type"] = pattern

        records.append(txn)

    df = pd.DataFrame(records)

    fraud_count = df["is_fraud"].sum()
    print(f"[✓] Generated {len(df):,} transactions | Fraud: {fraud_count:,} ({100*fraud_count/len(df):.2f}%)")

    df.to_csv(output_path, index=False)
    print(f"[✓] Saved to {output_path}")
    return df


if __name__ == "__main__":
    df = generate_transactions(
        n_customers=5_000,
        n_transactions=500_000,
        fraud_multiplier=1.5,
        output_path="data/generated/synthetic_transactions.csv",
    )
    print(df.head())
    print(df["fraud_type"].value_counts())
