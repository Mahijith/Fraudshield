"""
streaming/kafka_producer.py
Streams synthetic transactions to Kafka topic 'transactions_raw'.
Simulates a real payment processor emitting events.

Usage:
  python streaming/kafka_producer.py                  # 10 txns/sec
  python streaming/kafka_producer.py --rate 50        # 50 txns/sec
  python streaming/kafka_producer.py --burst          # burst mode (random spikes)
"""

import json
import time
import random
import argparse
import uuid
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "generators"))

from kafka import KafkaProducer
from faker import Faker

fake = Faker()
Faker.seed(None)  # random seed for live simulation

TOPIC = "transactions_raw"

TRANSACTION_TYPES  = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
MERCHANT_CATS      = ["grocery","electronics","travel","entertainment",
                      "gas_station","restaurant","pharmacy","online_retail","atm","gambling"]
DEVICES            = ["mobile","desktop","tablet","pos_terminal","atm"]
BROWSERS           = ["Chrome","Safari","Firefox","Edge","App"]
CARD_TYPES         = ["Visa","Mastercard","Amex","Discover"]
FRAUD_RATES        = {"TRANSFER":0.031,"CASH_OUT":0.018,"PAYMENT":0.003,"CASH_IN":0.0,"DEBIT":0.002}

FRAUD_PATTERNS = ["account_takeover","card_not_present","bust_out","velocity","synthetic_identity"]


def make_transaction(step: int = 0) -> dict:
    txn_type   = random.choice(TRANSACTION_TYPES)
    credit_lim = round(random.uniform(1_000, 50_000), 2)
    amount     = min(round(random.lognormvariate(4.5, 1.5), 2), credit_lim)
    old_bal    = round(random.uniform(0, credit_lim), 2)
    new_bal    = round(max(0, old_bal - amount), 2)

    txn = {
        "transaction_id":       str(uuid.uuid4()),
        "step":                 step,
        "timestamp":            datetime.now(timezone.utc).isoformat(),
        "customer_id":          f"C{random.randint(1000, 9999)}",
        "age":                  random.randint(18, 80),
        "gender":               random.choice(["M", "F"]),
        "country":              fake.country_code(),
        "type":                 txn_type,
        "amount":               amount,
        "merchant_id":          f"M{random.randint(1000, 9999)}",
        "merchant_category":    random.choice(MERCHANT_CATS),
        "card_type":            random.choice(CARD_TYPES),
        "device_type":          random.choice(DEVICES),
        "browser":              random.choice(BROWSERS),
        "ip_country_mismatch":  False,
        "ip_proxy":             False,
        "new_device":           False,
        "txn_count_1h":         random.randint(1, 5),
        "old_balance_orig":     old_bal,
        "new_balance_orig":     new_bal,
        "old_balance_dest":     round(random.uniform(0, 100_000), 2),
        "new_balance_dest":     0,
        "credit_limit":         credit_lim,
        "is_fraud":             0,
        "fraud_type":           "none",
    }
    txn["new_balance_dest"] = round(txn["old_balance_dest"] + amount, 2)

    # Inject fraud
    fraud_rate = FRAUD_RATES.get(txn_type, 0.0)
    if random.random() < fraud_rate:
        pattern = random.choice(FRAUD_PATTERNS)
        if pattern == "account_takeover":
            txn.update({"new_device": True, "ip_country_mismatch": True,
                        "amount": round(credit_lim * random.uniform(0.8, 1.0), 2)})
        elif pattern == "card_not_present":
            txn.update({"device_type": "desktop", "browser": "Unknown", "ip_proxy": True})
        elif pattern == "bust_out":
            txn.update({"amount": round(credit_lim * 0.98, 2),
                        "merchant_category": "atm", "new_balance_orig": 0.0})
        elif pattern == "velocity":
            txn["txn_count_1h"] = random.randint(10, 25)
        elif pattern == "synthetic_identity":
            txn.update({"ip_country_mismatch": True, "ip_proxy": True,
                        "new_device": True, "txn_count_1h": random.randint(8, 20)})
        txn["is_fraud"]   = 1
        txn["fraud_type"] = pattern

    return txn


def run_producer(rate: int = 10, burst: bool = False, bootstrap: str = "localhost:9092"):
    producer = KafkaProducer(
        bootstrap_servers=bootstrap,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        acks="all",
        retries=3,
    )

    print(f"[✓] Connected to Kafka at {bootstrap}")
    print(f"[→] Streaming to topic '{TOPIC}' at ~{rate} txns/sec")
    print(f"[→] Press Ctrl+C to stop\n")

    step      = 0
    sent      = 0
    frauds    = 0
    start     = time.time()

    try:
        while True:
            # Burst mode: random spikes every ~30s
            current_rate = rate
            if burst and random.random() < 0.03:
                current_rate = rate * random.randint(5, 15)
                print(f"[!] BURST: {current_rate} txns/sec for 3s")
                burst_end = time.time() + 3
                while time.time() < burst_end:
                    txn = make_transaction(step)
                    producer.send(TOPIC, value=txn, key=txn["customer_id"].encode())
                    step += 1; sent += 1
                    if txn["is_fraud"]: frauds += 1
                continue

            txn = make_transaction(step)
            producer.send(TOPIC, value=txn, key=txn["customer_id"].encode())
            step += 1; sent += 1
            if txn["is_fraud"]: frauds += 1

            # Progress log every 100 txns
            if sent % 100 == 0:
                elapsed = time.time() - start
                fraud_pct = 100 * frauds / sent
                print(f"  [{sent:>6}] sent | fraud={frauds} ({fraud_pct:.1f}%) | "
                      f"{sent/elapsed:.1f} txns/s")

            time.sleep(1.0 / current_rate)

    except KeyboardInterrupt:
        print(f"\n[✓] Stopped. Sent {sent:,} transactions, {frauds:,} fraud.")
    finally:
        producer.flush()
        producer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate",      type=int,  default=10,             help="Txns per second")
    parser.add_argument("--burst",     action="store_true",                help="Random burst spikes")
    parser.add_argument("--bootstrap", type=str,  default="localhost:9092",help="Kafka bootstrap server")
    args = parser.parse_args()
    run_producer(rate=args.rate, burst=args.burst, bootstrap=args.bootstrap)
