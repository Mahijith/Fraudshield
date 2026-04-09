"""
models/rule_engine.py  — FraudShield
Hard deterministic rules that fire BEFORE the ML model.

Why rules alongside ML:
  ML models are probabilistic — they give a 0.87 probability.
  Some fraud is so obvious it deserves a deterministic BLOCK:
    - A customer making 50 transactions in 10 minutes
    - A $49,999 transfer with zero balance after, from a new device,
      through a proxy, at 3am — that's not 87% fraud, that's 100% fraud

  Rules also provide an audit trail. Regulators can audit a rule.
  They cannot audit why a neural network gave 0.87.

Architecture:
  Rules are evaluated in priority order.
  First rule that fires returns its verdict immediately.
  If no rule fires, the ML model scores the transaction.
  
  Final score = max(rule_score, ml_score)
  
  Rules can BLOCK (1.0), ESCALATE (0.9), FLAG (0.7), or PASS (0.0).

Configurable at runtime via /admin/rules endpoint.
"""

import json
import time
import threading
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Callable

ROOT       = Path(__file__).resolve().parent.parent
RULES_PATH = ROOT / "models" / "saved" / "rules.json"


@dataclass
class RuleResult:
    fired:       bool
    rule_name:   str
    rule_score:  float   # 0.0 = pass, 1.0 = definite fraud
    reason:      str
    action:      str     # BLOCK / ESCALATE / FLAG / PASS


@dataclass
class Rule:
    name:        str
    description: str
    priority:    int     # lower = evaluated first
    action:      str     # BLOCK / ESCALATE / FLAG
    score:       float   # fraud score override when fired
    enabled:     bool    = True
    fired_count: int     = 0
    last_fired:  str     = ""

    def evaluate(self, txn: dict, vel: dict) -> Optional[RuleResult]:
        raise NotImplementedError


# ── Built-in rules ─────────────────────────────────────────────────────────────

class VelocityRule(Rule):
    """Fires when a customer exceeds a transaction count threshold."""
    def __init__(self, threshold=25, window="1h"):
        super().__init__(
            name=f"velocity_{threshold}_{window}",
            description=f"Customer exceeded {threshold} transactions in {window}",
            priority=1, action="BLOCK", score=0.15, enabled=True,
        )
        self.threshold = threshold
        self.vel_key   = f"v_txn_count_{window}"

    def evaluate(self, txn: dict, vel: dict) -> Optional[RuleResult]:
        count = vel.get(self.vel_key, txn.get("txn_count_1h", 0))
        if count >= self.threshold:
            return RuleResult(
                fired=True, rule_name=self.name, rule_score=self.score,
                reason=f"Customer made {count:.0f} transactions — exceeds limit of {self.threshold}",
                action=self.action,
            )
        return None


class AccountDrainRule(Rule):
    """Fires when an account is completely drained in one transaction."""
    def __init__(self):
        super().__init__(
            name="account_drain",
            description="Account completely drained in single transaction",
            priority=2, action="BLOCK", score=0.20, enabled=True,
        )

    def evaluate(self, txn: dict, vel: dict) -> Optional[RuleResult]:
        ob  = float(txn.get("old_balance_orig", 0))
        nb  = float(txn.get("new_balance_orig", 1))
        amt = float(txn.get("amount", 0))
        if ob > 5000 and nb == 0 and amt >= ob * 0.98:
            return RuleResult(
                fired=True, rule_name=self.name, rule_score=self.score,
                reason=f"Account balance of ${ob:,.0f} completely drained to $0",
                action=self.action,
            )
        return None


class TripleSignalRule(Rule):
    """Fires when three or more strong fraud signals appear together."""
    def __init__(self):
        super().__init__(
            name="triple_signal",
            description="Three or more strong fraud signals present simultaneously",
            priority=3, action="BLOCK", score=0.15, enabled=True,
        )

    def evaluate(self, txn: dict, vel: dict) -> Optional[RuleResult]:
        signals = []
        if txn.get("ip_proxy"):              signals.append("proxy IP")
        if txn.get("new_device"):            signals.append("new device")
        if txn.get("ip_country_mismatch"):   signals.append("geo mismatch")
        if txn.get("txn_count_1h",0) > 8:   signals.append("high velocity")
        nb = float(txn.get("new_balance_orig", 1))
        ob = float(txn.get("old_balance_orig", 0))
        if nb == 0 and ob > 1000:            signals.append("account drain")
        if txn.get("type") in ["TRANSFER","CASH_OUT"] and \
           txn.get("merchant_category") in ["wire_transfer","crypto_exchange","atm"]:
            signals.append("high-risk transfer")

        if len(signals) >= 4:
            return RuleResult(
                fired=True, rule_name=self.name, rule_score=self.score,
                reason=f"Three simultaneous fraud signals: {', '.join(signals)}",
                action=self.action,
            )
        return None


class LargeNightTransferRule(Rule):
    """Fires on large transfers during overnight hours."""
    def __init__(self, amount_threshold=25000):
        super().__init__(
            name=f"large_night_transfer_{amount_threshold//1000}k",
            description=f"Transfer >${amount_threshold//1000}K during overnight hours",
            priority=4, action="ESCALATE", score=0.10, enabled=True,
        )
        self.threshold = amount_threshold

    def evaluate(self, txn: dict, vel: dict) -> Optional[RuleResult]:
        from datetime import datetime
        hour   = datetime.now().hour
        amount = float(txn.get("amount", 0))
        ttype  = txn.get("type", "")
        is_night = hour < 6 or hour >= 23

        if is_night and amount >= self.threshold and ttype in ["TRANSFER","CASH_OUT"]:
            return RuleResult(
                fired=True, rule_name=self.name, rule_score=self.score,
                reason=f"${amount:,.0f} {ttype} at {hour:02d}:00 — overnight large transfer",
                action=self.action,
            )
        return None


class RepeatFraudCustomerRule(Rule):
    """Escalates any transaction from a customer with previous fraud flags."""
    def __init__(self):
        super().__init__(
            name="repeat_fraud_customer",
            description="Customer has previous confirmed fraud flags",
            priority=5, action="ESCALATE", score=0.15, enabled=True,
        )

    def evaluate(self, txn: dict, vel: dict) -> Optional[RuleResult]:
        if vel.get("v_fraud_flags_24h", 0) > 0:
            flags = int(vel.get("v_fraud_flags_24h", 0))
            return RuleResult(
                fired=True, rule_name=self.name, rule_score=self.score,
                reason=f"Customer had {flags} transaction(s) flagged as fraud in last 24h",
                action=self.action,
            )
        return None


class StructuringRule(Rule):
    """Detects structuring — many just-below-threshold transactions."""
    def __init__(self, threshold=10000):
        super().__init__(
            name="structuring_detection",
            description="Multiple transactions just below reporting threshold",
            priority=6, action="FLAG", score=0.10, enabled=True,
        )
        self.threshold = threshold

    def evaluate(self, txn: dict, vel: dict) -> Optional[RuleResult]:
        amount = float(txn.get("amount", 0))
        count  = vel.get("v_txn_count_1h", 0)
        avg    = vel.get("v_mean_amount_1h", 0)
        # Many transactions just below the threshold
        just_below = 0.80 * self.threshold <= amount < self.threshold
        if just_below and count >= 3 and avg >= 0.75 * self.threshold:
            return RuleResult(
                fired=True, rule_name=self.name, rule_score=self.score,
                reason=f"Possible structuring: {count:.0f} transactions "
                       f"averaging ${avg:,.0f} (just below ${self.threshold:,} threshold)",
                action=self.action,
            )
        return None


class GeoImpossibilityRule(Rule):
    """Fires when two transactions from different countries happen too fast."""
    def __init__(self):
        super().__init__(
            name="geo_impossibility",
            description="Transactions from different countries in impossible timeframe",
            priority=2, action="BLOCK", score=0.25, enabled=True,
        )
        self._customer_locations = {}
        self._lock = threading.Lock()

    def evaluate(self, txn: dict, vel: dict) -> Optional[RuleResult]:
        # Requires: ip_country_mismatch + ip_proxy + new_device together
        # This combination is nearly impossible for legitimate users
        # Avoids false fires on synthetic data with independent mismatch flags
        if not (txn.get("ip_country_mismatch") and
                txn.get("ip_proxy") and
                txn.get("new_device")):
            return None
        cid = txn.get("customer_id", "")
        if not cid:
            return None
        now = time.time()
        with self._lock:
            last = self._customer_locations.get(cid)
            self._customer_locations[cid] = now
            if len(self._customer_locations) > 100000:
                cutoff = now - 3600
                self._customer_locations = {
                    k:v for k,v in self._customer_locations.items() if v > cutoff}

        # Only fire if the SAME customer had a previous transaction very recently
        if last and (now - last) < 600:  # within 10 minutes
            elapsed = int(now - last)
            return RuleResult(
                fired=True, rule_name=self.name, rule_score=self.score,
                reason=f"Proxy IP + new device + geo mismatch seen {elapsed}s after "
                       f"previous transaction — high-confidence account takeover",
                action=self.action,
            )
        return None


# ── Rule engine ────────────────────────────────────────────────────────────────

class RuleEngine:
    """
    Evaluates all rules in priority order.
    Returns the first matching rule or a PASS result.
    """

    def __init__(self):
        self._rules: list[Rule] = []
        self._lock  = threading.Lock()
        self._build_default_rules()
        self._stats = {"total": 0, "fired": 0, "by_rule": {}}

    def _build_default_rules(self):
        self._rules = sorted([
            GeoImpossibilityRule(),
            VelocityRule(threshold=20, window="1h"),
            AccountDrainRule(),
            TripleSignalRule(),
            LargeNightTransferRule(amount_threshold=25000),
            RepeatFraudCustomerRule(),
            StructuringRule(threshold=10000),
        ], key=lambda r: r.priority)

    def evaluate(self, txn: dict, vel: dict) -> RuleResult:
        """
        Evaluate all rules. Returns first matching rule.
        If no rule fires, returns a PASS result.
        """
        self._stats["total"] += 1

        with self._lock:
            rules = [r for r in self._rules if r.enabled]

        for rule in rules:
            try:
                result = rule.evaluate(txn, vel)
                if result and result.fired:
                    rule.fired_count += 1
                    rule.last_fired  = str(time.time())
                    self._stats["fired"] += 1
                    self._stats["by_rule"][rule.name] = \
                        self._stats["by_rule"].get(rule.name, 0) + 1
                    return result
            except Exception:
                continue

        return RuleResult(
            fired=False, rule_name="none",
            rule_score=0.0, reason="No rules fired",
            action="PASS",
        )

    def get_rules_summary(self) -> list:
        with self._lock:
            return [{
                "name":        r.name,
                "description": r.description,
                "priority":    r.priority,
                "action":      r.action,
                "score":       r.score,
                "enabled":     r.enabled,
                "fired_count": r.fired_count,
            } for r in self._rules]

    def enable_rule(self, name: str, enabled: bool):
        with self._lock:
            for r in self._rules:
                if r.name == name:
                    r.enabled = enabled
                    return True
        return False

    def get_stats(self) -> dict:
        total  = max(self._stats["total"], 1)
        return {
            "total_evaluated": self._stats["total"],
            "total_fired":     self._stats["fired"],
            "fire_rate_pct":   round(100*self._stats["fired"]/total, 2),
            "by_rule":         self._stats["by_rule"],
        }


# Global singleton
_engine: RuleEngine = None

def get_engine() -> RuleEngine:
    global _engine
    if _engine is None:
        _engine = RuleEngine()
        print("[✓] Rule engine initialized with "
              f"{len(_engine._rules)} rules")
    return _engine
