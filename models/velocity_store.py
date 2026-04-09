"""
models/velocity_store.py  — FraudShield
In-memory rolling window velocity features for real-time scoring.

Why this matters:
  A single transaction with amount=$5000 might be normal.
  The same customer making 12 transactions totaling $48,000 in one hour
  is almost certainly fraud — but only if you KNOW about the other 11.

  Velocity features are what allow models to catch:
    - Velocity attacks (many small txns in short time)
    - Account takeover sequences (sudden unusual spend pattern)
    - Bust-out patterns (rapidly approaching credit limit)
    - Smurfing (breaking large fraudulent amounts into smaller ones)

Features computed per customer (rolling 1h, 6h, 24h windows):
  - txn_count        : number of transactions
  - total_amount     : sum of amounts
  - mean_amount      : average amount
  - max_amount       : largest single transaction
  - unique_merchants : distinct merchants visited
  - unique_devices   : distinct devices used
  - fraud_flag_count : times flagged as fraud (not confirmed, just flagged)
  - amount_velocity  : rate of spend increase

This is an in-memory store — it resets on restart.
For production, back this with Redis.
"""

import time
import threading
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Optional

import numpy as np


class VelocityStore:
    """
    Thread-safe in-memory rolling window velocity tracker.
    Stores recent transactions per customer in a deque.
    """

    def __init__(self,
                 windows_seconds: list = None,
                 max_customers: int = 100_000):
        """
        windows_seconds: list of rolling window sizes in seconds
                         default: [3600, 21600, 86400] = 1h, 6h, 24h
        max_customers:   maximum number of customers to track
                         (oldest customers evicted when exceeded)
        """
        self.windows    = windows_seconds or [3600, 21600, 86400]
        self.max_cust   = max_customers
        self._store     = defaultdict(deque)   # customer_id → deque of events
        self._lock      = threading.RLock()
        self._evict_ctr = 0

    def record(self, customer_id: str, amount: float,
               merchant_id: str = "", device_type: str = "",
               is_fraud_predicted: bool = False):
        """Record a transaction event for velocity tracking."""
        now = time.time()
        event = {
            "ts":       now,
            "amount":   float(amount),
            "merchant": str(merchant_id),
            "device":   str(device_type),
            "flagged":  int(is_fraud_predicted),
        }

        with self._lock:
            dq = self._store[str(customer_id)]
            dq.append(event)

            # Evict events older than the largest window
            max_window = max(self.windows)
            while dq and (now - dq[0]["ts"]) > max_window:
                dq.popleft()

            # Evict oldest customers if store is too large
            self._evict_ctr += 1
            if self._evict_ctr % 1000 == 0 and len(self._store) > self.max_cust:
                self._evict_oldest(keep=int(self.max_cust * 0.9))

    def get_features(self, customer_id: str) -> dict:
        """
        Compute velocity features for a customer across all windows.
        Returns a flat dict of features ready to merge into the transaction.
        """
        now = time.time()
        features = {}

        with self._lock:
            dq = self._store.get(str(customer_id), deque())
            events = list(dq)  # snapshot

        for window_sec in self.windows:
            label    = self._window_label(window_sec)
            cutoff   = now - window_sec
            recent   = [e for e in events if e["ts"] >= cutoff]

            if not recent:
                features[f"v_txn_count_{label}"]     = 0
                features[f"v_total_amount_{label}"]  = 0.0
                features[f"v_mean_amount_{label}"]   = 0.0
                features[f"v_max_amount_{label}"]    = 0.0
                features[f"v_unique_merch_{label}"]  = 0
                features[f"v_unique_dev_{label}"]    = 0
                features[f"v_fraud_flags_{label}"]   = 0
                features[f"v_amount_accel_{label}"]  = 0.0
            else:
                amounts  = [e["amount"]  for e in recent]
                merchants= [e["merchant"]for e in recent]
                devices  = [e["device"]  for e in recent]
                flags    = [e["flagged"] for e in recent]

                features[f"v_txn_count_{label}"]     = len(recent)
                features[f"v_total_amount_{label}"]  = round(sum(amounts), 2)
                features[f"v_mean_amount_{label}"]   = round(np.mean(amounts), 2)
                features[f"v_max_amount_{label}"]    = round(max(amounts), 2)
                features[f"v_unique_merch_{label}"]  = len(set(merchants))
                features[f"v_unique_dev_{label}"]    = len(set(devices))
                features[f"v_fraud_flags_{label}"]   = sum(flags)

                # Amount acceleration: is spend rate increasing?
                if len(recent) >= 4:
                    half    = len(recent) // 2
                    early   = np.mean([e["amount"] for e in recent[:half]])
                    late    = np.mean([e["amount"] for e in recent[half:]])
                    accel   = (late - early) / max(early, 1)
                else:
                    accel   = 0.0
                features[f"v_amount_accel_{label}"]  = round(float(accel), 4)

        # Cross-window derived features
        c_1h = features.get("v_txn_count_1h", 0)
        c_6h = features.get("v_txn_count_6h", 0)
        if c_6h > 0:
            features["v_txn_burst_ratio"] = round(c_1h / c_6h, 4)
        else:
            features["v_txn_burst_ratio"] = 0.0

        # Shorthand aliases for online learner compatibility
        features["cust_txn_count_1h"]   = features.get("v_txn_count_1h", 0)
        features["cust_amount_mean_1h"] = features.get("v_mean_amount_1h", 0.0)
        features["cust_amount_max_1h"]  = features.get("v_max_amount_1h", 0.0)

        return features

    def get_risk_flags(self, customer_id: str) -> dict:
        """
        Return simple boolean risk flags for quick pre-screening.
        These are used for rule-based pre-filters before the ML model.
        """
        feats = self.get_features(customer_id)
        return {
            "velocity_flag":  feats.get("v_txn_count_1h", 0) > 10,
            "burst_flag":     feats.get("v_txn_burst_ratio", 0) > 3.0,
            "amount_flag":    feats.get("v_amount_accel_1h", 0) > 2.0,
            "device_flag":    feats.get("v_unique_dev_1h", 0) > 2,
            "fraud_hist_flag":feats.get("v_fraud_flags_24h", 0) > 0,
        }

    def _window_label(self, seconds: int) -> str:
        if seconds == 3600:   return "1h"
        if seconds == 21600:  return "6h"
        if seconds == 86400:  return "24h"
        return f"{seconds}s"

    def _evict_oldest(self, keep: int):
        """Remove oldest customers to free memory."""
        if len(self._store) <= keep:
            return
        # Sort by most recent event timestamp
        sorted_custs = sorted(
            self._store.items(),
            key=lambda x: x[1][-1]["ts"] if x[1] else 0
        )
        to_remove = len(self._store) - keep
        for cid, _ in sorted_custs[:to_remove]:
            del self._store[cid]

    @property
    def customer_count(self) -> int:
        return len(self._store)

    def stats(self) -> dict:
        with self._lock:
            total_events = sum(len(dq) for dq in self._store.values())
        return {
            "customers_tracked": self.customer_count,
            "total_events":      total_events,
            "windows_seconds":   self.windows,
        }


# ── Global singleton ───────────────────────────────────────────────────────────
# Imported by the API to enrich every transaction
_velocity_store: Optional[VelocityStore] = None


def get_store() -> VelocityStore:
    """Get or create the global velocity store singleton."""
    global _velocity_store
    if _velocity_store is None:
        _velocity_store = VelocityStore(
            windows_seconds=[3600, 21600, 86400],
            max_customers=100_000,
        )
        print("[✓] Velocity store initialized")
    return _velocity_store


if __name__ == "__main__":
    import random

    store = VelocityStore()
    print("Testing velocity store...\n")

    # Simulate normal customer
    for i in range(3):
        store.record("C001", amount=random.uniform(10, 200),
                     merchant_id=f"M{i}", device_type="mobile")
        time.sleep(0.01)

    # Simulate velocity attack
    for i in range(15):
        store.record("C002", amount=random.uniform(100, 500),
                     merchant_id="M999", device_type="desktop",
                     is_fraud_predicted=True)
        time.sleep(0.01)

    print("Normal customer C001:")
    f = store.get_features("C001")
    print(f"  txn_count_1h={f['v_txn_count_1h']} | "
          f"mean_amount={f['v_mean_amount_1h']}")

    print("\nVelocity attack C002:")
    f = store.get_features("C002")
    print(f"  txn_count_1h={f['v_txn_count_1h']} | "
          f"fraud_flags={f['v_fraud_flags_1h']} | "
          f"burst_ratio={f['v_txn_burst_ratio']}")

    flags = store.get_risk_flags("C002")
    print(f"  risk flags: {flags}")

    print(f"\nStore stats: {store.stats()}")
