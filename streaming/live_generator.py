"""
streaming/live_generator.py  — FraudShield
Generates realistic transactions across all categories with
configurable fraud injection. Sends directly to the scoring API
via HTTP and broadcasts results through WebSocket.

Fraud patterns injected:
  - Account takeover      (new device + IP mismatch + high amount)
  - Card not present      (online, proxy IP, unusual browser)
  - Bust out              (max credit, ATM withdrawal, zero balance)
  - Velocity attack       (many txns in short time from same card)
  - Synthetic identity    (new account, high spend, mismatch signals)
  - Money mule transfer   (round amounts, cross-border, TRANSFER type)
  - Merchant collusion    (same merchant, multiple cards, inflated amount)

Run:
  python streaming/live_generator.py
  python streaming/live_generator.py --rate 2 --fraud-pct 30
"""

import sys, time, random, uuid, json, argparse, importlib.util
import requests
import numpy as np
from pathlib import Path
from datetime import datetime, timezone
from faker import Faker

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

fake = Faker()
Faker.seed(None)

API_URL = "http://localhost:8000"

# ── Transaction blueprints per category ───────────────────────────────────────
# Each category has typical amount range, device, and merchant type

CATEGORIES = {
    # ── High volume everyday categories (low risk, make up most transactions) ──
    "grocery": {
        "amount_range": (10, 250),
        "devices":      ["mobile", "pos_terminal"],
        "types":        ["PAYMENT", "DEBIT"],
        "fraud_risk":   "low",
        "weight":       12,   # very common
    },
    "restaurant": {
        "amount_range": (10, 150),
        "devices":      ["pos_terminal", "mobile"],
        "types":        ["PAYMENT", "DEBIT"],
        "fraud_risk":   "low",
        "weight":       10,
    },
    "gas_station": {
        "amount_range": (20, 120),
        "devices":      ["pos_terminal"],
        "types":        ["PAYMENT", "DEBIT"],
        "fraud_risk":   "low",
        "weight":       8,
    },
    "pharmacy": {
        "amount_range": (10, 400),
        "devices":      ["pos_terminal", "mobile"],
        "types":        ["PAYMENT", "DEBIT"],
        "fraud_risk":   "low",
        "weight":       6,
    },
    "entertainment": {
        "amount_range": (10, 300),
        "devices":      ["mobile", "desktop"],
        "types":        ["PAYMENT"],
        "fraud_risk":   "low",
        "weight":       5,
    },
    # ── Medium volume ecommerce (moderate risk) ──────────────────────────────
    "online_retail": {
        "amount_range": (20, 1500),
        "devices":      ["desktop", "mobile", "tablet"],
        "types":        ["PAYMENT"],
        "fraud_risk":   "medium",
        "weight":       10,
    },
    "electronics": {
        "amount_range": (100, 2500),
        "devices":      ["desktop", "mobile"],
        "types":        ["PAYMENT"],
        "fraud_risk":   "medium",
        "weight":       6,
    },
    "travel": {
        "amount_range": (200, 4000),
        "devices":      ["desktop", "mobile"],
        "types":        ["PAYMENT"],
        "fraud_risk":   "medium",
        "weight":       5,
    },
    # ── Low volume high-risk categories ──────────────────────────────────────
    "atm": {
        "amount_range": (100, 1500),
        "devices":      ["atm"],
        "types":        ["CASH_OUT"],
        "fraud_risk":   "high",
        "weight":       4,
    },
    "gambling": {
        "amount_range": (50, 3000),
        "devices":      ["desktop", "mobile"],
        "types":        ["PAYMENT", "TRANSFER"],
        "fraud_risk":   "high",
        "weight":       3,
    },
    "wire_transfer": {
        "amount_range": (500, 30000),
        "devices":      ["desktop"],
        "types":        ["TRANSFER"],
        "fraud_risk":   "very_high",
        "weight":       2,
    },
    "crypto_exchange": {
        "amount_range": (200, 15000),
        "devices":      ["desktop", "mobile"],
        "types":        ["TRANSFER", "CASH_OUT"],
        "fraud_risk":   "very_high",
        "weight":       2,
    },
}

# ── Fraud pattern injectors ────────────────────────────────────────────────────

def inject_account_takeover(txn: dict) -> dict:
    """Fraudster logs into victim account from new device."""
    txn["new_device"]           = True
    txn["ip_country_mismatch"]  = True
    txn["ip_proxy"]             = random.random() < 0.4
    txn["txn_count_1h"]         = random.randint(3, 8)
    txn["amount"]               = round(txn["credit_limit"] * random.uniform(0.7, 1.0), 2)
    txn["new_balance_orig"]     = 0.0
    txn["type"]                 = random.choice(["TRANSFER", "CASH_OUT"])
    txn["merchant_category"]    = random.choice(["wire_transfer", "atm", "crypto_exchange"])
    txn["fraud_type"]           = "account_takeover"
    return txn

def inject_card_not_present(txn: dict) -> dict:
    """Stolen card used online — no physical card present."""
    txn["device_type"]          = "desktop"
    txn["ip_proxy"]             = True
    txn["ip_country_mismatch"]  = random.random() < 0.7
    txn["new_device"]           = random.random() < 0.50
    txn["merchant_category"]    = random.choice(["online_retail","electronics","crypto_exchange"])
    txn["type"]                 = "PAYMENT"
    txn["amount"]               = round(random.uniform(500, 3000), 2)
    txn["fraud_type"]           = "card_not_present"
    return txn

def inject_bust_out(txn: dict) -> dict:
    """Max out credit then disappear."""
    txn["amount"]               = round(txn["credit_limit"] * random.uniform(0.9, 1.0), 2)
    txn["merchant_category"]    = random.choice(["atm","wire_transfer","gambling"])
    txn["new_balance_orig"]     = 0.0
    txn["old_balance_orig"]     = txn["amount"]
    txn["txn_count_1h"]         = random.randint(5, 15)
    txn["new_device"]           = True                          # almost always new device
    txn["ip_country_mismatch"]  = random.random() < 0.55       # often cross-border
    txn["ip_proxy"]             = random.random() < 0.30       # sometimes proxy
    txn["type"]                 = random.choice(["CASH_OUT","TRANSFER"])
    txn["fraud_type"]           = "bust_out"
    return txn

def inject_velocity_attack(txn: dict) -> dict:
    """Many small transactions in rapid succession."""
    txn["txn_count_1h"]         = random.randint(15, 30)
    txn["amount"]               = round(random.uniform(50, 500), 2)
    txn["ip_proxy"]             = random.random() < 0.55
    txn["ip_country_mismatch"]  = random.random() < 0.5
    txn["new_device"]           = random.random() < 0.40
    txn["type"]                 = random.choice(["PAYMENT", "CASH_OUT"])
    txn["merchant_category"]    = random.choice(["online_retail", "atm", "gambling"])
    txn["fraud_type"]           = "velocity_attack"
    return txn

def inject_synthetic_identity(txn: dict) -> dict:
    """Fake identity created to commit fraud."""
    txn["new_device"]           = True
    txn["ip_country_mismatch"]  = True
    txn["ip_proxy"]             = True
    txn["txn_count_1h"]         = random.randint(8, 20)
    txn["amount"]               = round(txn["credit_limit"] * random.uniform(0.8, 1.0), 2)
    txn["new_balance_orig"]     = 0.0
    txn["type"]                 = "TRANSFER"
    txn["merchant_category"]    = random.choice(["wire_transfer", "crypto_exchange"])
    txn["fraud_type"]           = "synthetic_identity"
    return txn

def inject_money_mule(txn: dict) -> dict:
    """Round-number transfers to money mule accounts."""
    cl = txn["credit_limit"]
    # Use amounts that will actually drain the account meaningfully
    round_amounts = [a for a in [500,1000,2000,5000,10000,15000,20000] if a <= cl]
    txn["type"]                 = "TRANSFER"
    txn["amount"]               = float(random.choice(round_amounts) if round_amounts
                                        else round(cl * 0.6, 2))
    txn["ip_country_mismatch"]  = True
    txn["ip_proxy"]             = random.random() < 0.50
    txn["new_device"]           = random.random() < 0.40
    txn["merchant_category"]    = "wire_transfer"
    txn["old_balance_orig"]     = txn["amount"]   # account holds exactly this amount
    txn["new_balance_orig"]     = 0.0             # fully drained
    txn["fraud_type"]           = "money_mule"
    return txn

def inject_merchant_collusion(txn: dict) -> dict:
    """Merchant and cardholder working together — inflated charges."""
    txn["amount"]               = round(random.uniform(1500, 8000), 2)
    txn["txn_count_1h"]         = random.randint(4, 9)
    txn["new_device"]           = random.random() < 0.40
    txn["ip_proxy"]             = random.random() < 0.25
    # Same merchant receives inflated amounts repeatedly
    txn["merchant_id"]          = "M999"   # fixed merchant = detectable pattern
    txn["new_balance_dest"]     = txn["amount"] * random.uniform(15, 60)
    txn["merchant_category"]    = random.choice(["electronics","online_retail","travel"])
    txn["type"]                 = "PAYMENT"
    txn["fraud_type"]           = "merchant_collusion"
    return txn

FRAUD_INJECTORS = [
    inject_account_takeover,
    inject_card_not_present,
    inject_bust_out,
    inject_velocity_attack,
    inject_synthetic_identity,
    inject_money_mule,
    inject_merchant_collusion,
]

# ── Transaction builder ────────────────────────────────────────────────────────

def make_transaction(step: int, fraud_pct: float = 0.25) -> dict:
    """
    Build one realistic transaction.
    fraud_pct = probability this transaction is a fraud attempt.
    """
    # Pick category — weight toward high-risk for more interesting data
    # Use explicit weights — realistic transaction mix
    cats    = list(CATEGORIES.keys())
    weights = [CATEGORIES[c].get("weight", 1) for c in cats]
    total   = sum(weights)
    weights = [w/total for w in weights]

    cat     = random.choices(cats, weights=weights)[0]
    profile = CATEGORIES[cat]

    credit_limit = round(random.uniform(2000, 50000), 2)
    lo, hi       = profile["amount_range"]
    amount       = round(random.uniform(lo, hi), 2)
    amount       = min(amount, credit_limit)
    old_bal      = round(random.uniform(amount, credit_limit), 2)
    new_bal      = round(old_bal - amount, 2)
    txn_type     = random.choice(profile["types"])
    device       = random.choice(profile["devices"])

    txn = {
        "transaction_id":       str(uuid.uuid4()),
        "timestamp":            datetime.now(timezone.utc).isoformat(),
        "step":                 step,
        "customer_id":          f"C{random.randint(1000,9999)}",
        "merchant_id":          f"M{random.randint(100,999)}",
        "merchant_category":    cat,
        "amount":               amount,
        "type":                 txn_type,
        "device_type":          device,
        "ip_country_mismatch":  False,
        "ip_proxy":             False,
        "new_device":           False,
        "txn_count_1h":         random.randint(1, 4),
        "old_balance_orig":     old_bal,
        "new_balance_orig":     new_bal,
        "old_balance_dest":     round(random.uniform(0, 10000), 2),
        "new_balance_dest":     round(random.uniform(0, 10000) + amount, 2),
        "credit_limit":         credit_limit,
        "is_fraud":             0,
        "fraud_type":           "none",
    }

    # Inject fraud
    is_fraud = random.random() < fraud_pct
    if is_fraud:
        injector = random.choice(FRAUD_INJECTORS)
        txn      = injector(txn)
        txn["is_fraud"] = 1

    # ── Blind separation ──────────────────────────────────────────────────
    # The model NEVER sees: is_fraud, fraud_type
    # Your terminal DOES see: is_fraud, fraud_type (for monitoring only)
    # The API strips these before passing to any model
    return txn, is_fraud


# Fields that are ONLY for your monitoring terminal
# These are NEVER sent to the model
_MONITOR_ONLY_FIELDS = {
    "is_fraud", "fraud_type", "is_injected_fraud",
    "confirmed_fraud", "confirmed_at",
}

def score_transaction(txn: dict) -> dict:
    """
    Send transaction to FastAPI /predict and return scored result.

    The model receives ONLY observable transaction mechanics.
    Your terminal sees the full txn dict including fraud_type for monitoring.
    The model never sees fraud_type or is_fraud — it figures it out itself.
    """
    # Build clean payload — strip all monitoring-only fields
    payload = {
        "amount":               txn["amount"],
        "type":                 txn["type"],
        "old_balance_orig":     txn["old_balance_orig"],
        "new_balance_orig":     txn["new_balance_orig"],
        "old_balance_dest":     txn["old_balance_dest"],
        "new_balance_dest":     txn["new_balance_dest"],
        "merchant_category":    txn["merchant_category"],
        "device_type":          txn["device_type"],
        "ip_country_mismatch":  txn["ip_country_mismatch"],
        "ip_proxy":             txn["ip_proxy"],
        "new_device":           txn["new_device"],
        "txn_count_1h":         txn["txn_count_1h"],
        "credit_limit":         txn["credit_limit"],
        "step":                 txn["step"],
        "customer_id":          txn["customer_id"],
        # NO fraud_type, NO is_fraud, NO is_injected_fraud
    }
    try:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
        if r.status_code == 200:
            result = r.json()
            # Use v6 API field names: live_score/ieee_score not xgb/lgbm
            return {
                **txn,
                "fraud_probability":  result["fraud_probability"],
                "is_fraud_predicted": result["is_fraud"],
                "risk_level":         result["risk_level"],
                "signal_type":        result.get("signal_type", "mixed"),
                "routing_path":       result.get("routing_path", ""),
                "live_score":         result.get("live_score", 0.0),
                "ieee_score":         result.get("ieee_score", 0.0),
                "online_score":       result.get("online_score", 0.0),
                "rule_fired":         result.get("rule_fired", False),
                "rule_name":          result.get("rule_name", ""),
                "explanation":        result.get("explanation_summary", ""),
                "confidence":         result.get("confidence", 1.0),
            }
        else:
            print(f"[!] API error {r.status_code}: {r.text[:100]}")
    except requests.exceptions.ConnectionError:
        print("[!] Cannot reach API — is it running on port 8000?")
    except Exception as e:
        print(f"[!] score_transaction error: {type(e).__name__}: {e}")
    return {**txn, "fraud_probability": 0.0,
            "is_fraud_predicted": False, "risk_level": "LOW",
            "live_score": 0.0, "ieee_score": 0.0, "online_score": 0.0}


def run(rate: float = 1.0, fraud_pct: float = 0.25,
        total: int = 0, verbose: bool = True):
    """
    Main generator loop.

    rate      : transactions per second
    fraud_pct : fraction that are fraud attempts (0.0–1.0)
    total     : stop after N transactions (0 = run forever)
    verbose   : print each transaction
    """
    print(f"\n{'='*55}")
    print(f"  FraudShield Live Generator")
    print(f"  Rate       : {rate} txns/sec")
    print(f"  Fraud pct  : {fraud_pct*100:.0f}%")
    print(f"  Stop after : {'∞' if total==0 else total} transactions")
    print(f"  API        : {API_URL}")
    print(f"{'='*55}\n")

    step        = 0
    sent        = 0
    fraud_sent  = 0
    detected    = 0
    missed      = 0
    false_pos   = 0
    start       = time.time()

    try:
        while True:
            if total > 0 and sent >= total:
                break

            txn, is_fraud = make_transaction(step, fraud_pct)
            result        = score_transaction(txn)

            step  += 1
            sent  += 1
            if is_fraud: fraud_sent += 1

            predicted = result.get("is_fraud_predicted", False)
            prob      = result.get("fraud_probability", 0)
            risk      = result.get("risk_level", "LOW")
            cat       = txn["merchant_category"]
            ftype     = txn.get("fraud_type","none")

            if is_fraud and predicted:    detected   += 1
            elif is_fraud and not predicted: missed  += 1
            elif not is_fraud and predicted: false_pos += 1

            if verbose:
                flag  = "🚨 FRAUD" if is_fraud else "   legit"
                pred  = "✅ caught" if predicted else ("❌ missed" if is_fraud else "✅ ok")
                print(f"  [{sent:>4}] {flag} | {pred} | "
                      f"prob={prob:.3f} | risk={risk:8s} | "
                      f"${txn['amount']:>8.0f} | {cat:<18} | {ftype}")

            if sent % 20 == 0:
                elapsed  = time.time() - start
                det_rate = 100*detected/max(fraud_sent,1)
                fp_rate  = 100*false_pos/max(sent-fraud_sent,1)
                print(f"\n  ── Stats @ {sent} txns ──")
                print(f"  Fraud injected : {fraud_sent} ({100*fraud_sent/sent:.1f}%)")
                print(f"  Detected       : {detected} ({det_rate:.1f}% recall)")
                print(f"  Missed         : {missed}")
                print(f"  False positives: {false_pos} ({fp_rate:.1f}% FP rate)")
                print(f"  Throughput     : {sent/elapsed:.1f} txns/sec\n")

            time.sleep(1.0 / rate)

    except KeyboardInterrupt:
        pass

    elapsed = time.time() - start
    print(f"\n{'='*55}")
    print(f"  GENERATOR SUMMARY")
    print(f"{'='*55}")
    print(f"  Total sent     : {sent}")
    print(f"  Fraud injected : {fraud_sent} ({100*fraud_sent/max(sent,1):.1f}%)")
    print(f"  Detected       : {detected} ({100*detected/max(fraud_sent,1):.1f}% recall)")
    print(f"  Missed         : {missed}")
    print(f"  False positives: {false_pos}")
    print(f"  Runtime        : {elapsed:.1f}s")
    print(f"{'='*55}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FraudShield Live Generator")
    parser.add_argument("--rate",      type=float, default=1.0,
                        help="Transactions per second (default: 1.0)")
    parser.add_argument("--fraud-pct", type=float, default=0.25,
                        help="Fraud percentage 0-1 (default: 0.25 = 25%%)")
    parser.add_argument("--total",     type=int,   default=0,
                        help="Stop after N transactions (default: 0 = forever)")
    parser.add_argument("--quiet",     action="store_true",
                        help="Suppress per-transaction output")
    args = parser.parse_args()

    run(
        rate      = args.rate,
        fraud_pct = args.fraud_pct,
        total     = args.total,
        verbose   = not args.quiet,
    )
