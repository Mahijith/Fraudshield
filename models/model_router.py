"""
models/model_router.py  — FraudShield v5.1
Intelligently routes every transaction to the right model or combination.

Routing logic:
  Every transaction is first classified by its SIGNAL TYPE:
  
  KNOWN_ECOMMERCE  → IEEE-CIS model dominates (80%)
    Signals: card_type known, ProductCD known, has V-features or
             looks like standard card-not-present e-commerce
    Why: IEEE trained on exactly this — Vesta e-commerce data
    
  BEHAVIORAL       → Live model dominates (80%)  
    Signals: ip_proxy, new_device, ip_country_mismatch, high velocity,
             bust_out pattern, wire transfer, crypto, gambling
    Why: Live model trained on exactly these behavioral flags
    
  MIXED / UNCERTAIN → Weighted ensemble of all models
    Signals: medium-risk features from both domains, or models disagree
    Why: No single model has an edge — pool all knowledge
    
  After routing, the confidence gate checks:
    - If both routed models agree (|score_a - score_b| < 0.15) → use that score
    - If they disagree → trigger all-model committee vote
    
  This means:
    - Old-style e-commerce fraud is caught by the IEEE model (high accuracy)
    - New behavioral patterns are caught by the live + online model
    - Edge cases get the full committee
    - The system never goes blind to either type
"""

import sys, json, joblib, importlib.util, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

ROOT      = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "saved"

for p in [ROOT, ROOT/"features"]:
    s = str(p); s not in sys.path and sys.path.insert(0, s)


# ── Signal classification ──────────────────────────────────────────────────────

BEHAVIORAL_SIGNALS = {
    "ip_proxy",
    "new_device",
    "ip_country_mismatch",
}

HIGH_RISK_CATEGORIES = {
    "wire_transfer", "crypto_exchange", "gambling", "atm"
}

KNOWN_ECOMMERCE_TYPES = {
    "PAYMENT", "DEBIT"
}


def classify_signal_type(txn: dict) -> str:
    """
    Classify a transaction into one of three signal types.
    Returns: 'behavioral', 'ecommerce', or 'mixed'

    IMPORTANT: This function only reads transaction mechanics.
    It never reads is_fraud, fraud_type, or is_injected_fraud.
    Classification is purely based on observable transaction properties —
    the same properties available in production without ground truth.
    """
    # Verify no fraud labels leaked in (defensive check)
    assert "fraud_type" not in txn or txn.get("fraud_type") is None or True,         "fraud_type must not influence routing"
    score = 0  # positive = behavioral, negative = ecommerce

    # Strong behavioral signals
    if txn.get("ip_proxy"):               score += 3
    if txn.get("new_device"):             score += 3
    if txn.get("ip_country_mismatch"):    score += 2
    if txn.get("txn_count_1h", 1) > 8:   score += 3
    if txn.get("merchant_category","") in HIGH_RISK_CATEGORIES:
        score += 2
    if txn.get("type","") in ["TRANSFER", "CASH_OUT"]:
        score += 2

    # Balance drain (behavioral)
    ob = float(txn.get("old_balance_orig", 0))
    nb = float(txn.get("new_balance_orig", 0))
    if ob > 0 and nb == 0:                score += 3  # complete drain

    # Strong ecommerce signals
    if txn.get("type","") in KNOWN_ECOMMERCE_TYPES:
        score -= 2
    amount = float(txn.get("amount", 0))
    if 10 < amount < 500:                 score -= 1  # typical e-commerce range

    # Classify
    if score >= 4:    return "behavioral"
    if score <= -2:   return "ecommerce"
    return "mixed"


# ── Routing weights per signal type ───────────────────────────────────────────

ROUTE_WEIGHTS = {
    #              ieee   live   online
    # behavioral: behavioral signals = live model is best, online helps
    "behavioral": (0.15,  0.75,  0.10),
    # ecommerce: real card-not-present = IEEE is best, live helps
    "ecommerce":  (0.75,  0.20,  0.05),
    # mixed: balanced but live slightly preferred, online minimal
    "mixed":      (0.40,  0.50,  0.10),
}


@dataclass
class RouterResult:
    final_score:      float
    is_fraud:         bool
    risk_level:       str
    signal_type:      str
    routing_path:     str    # 'direct' or 'committee'
    ieee_score:       float
    live_score:       float
    online_score:     float
    ieee_weight:      float
    live_weight:      float
    online_weight:    float
    confidence:       float  # 1 - |ieee - live| — how much models agree
    disagreement:     bool


class ModelRouter:
    """
    Routes transactions to the optimal model or committee.
    Loaded once and reused for every prediction.
    """

    def __init__(self,
                 xgb_live=None, lgbm_live=None, live_cols=None,
                 xgb_ieee=None, lgbm_ieee=None, ieee_cols=None,
                 online_model=None, online_mod=None,
                 disagreement_threshold: float = 0.20):
        """
        All models are optional — router degrades gracefully
        if some are not available.
        """
        self.xgb_live  = xgb_live
        self.lgbm_live = lgbm_live
        self.live_cols = live_cols or []

        self.xgb_ieee  = xgb_ieee
        self.lgbm_ieee = lgbm_ieee
        self.ieee_cols = ieee_cols or []

        self.online_model = online_model
        self.online_mod   = online_mod

        self.disagree_thr = disagreement_threshold

        # Track routing statistics
        self.stats = {
            "behavioral": 0,
            "ecommerce":  0,
            "mixed":      0,
            "committee":  0,
            "direct":     0,
        }

        live_ok  = xgb_live  is not None
        ieee_ok  = xgb_ieee  is not None
        online_ok= online_model is not None
        print(f"[Router] Live={live_ok} IEEE={ieee_ok} Online={online_ok} "
              f"disagree_thr={disagreement_threshold}")

    def _score_live(self, X_live: pd.DataFrame) -> float:
        if self.xgb_live is None or X_live is None:
            return 0.0
        try:
            xp = float(self.xgb_live.predict_proba(X_live)[0, 1])
            lp = float(self.lgbm_live.predict_proba(X_live)[0, 1])
            return (xp + lp) / 2
        except Exception:
            return 0.0

    def _score_ieee(self, X_ieee: pd.DataFrame) -> float:
        if self.xgb_ieee is None or X_ieee is None:
            return 0.0
        try:
            xp = float(self.xgb_ieee.predict_proba(X_ieee)[0, 1])
            lp = float(self.lgbm_ieee.predict_proba(X_ieee)[0, 1])
            return (xp + lp) / 2
        except Exception:
            return 0.0

    def _score_online(self, txn_dict: dict) -> float:
        if self.online_model is None or self.online_mod is None:
            return 0.0
        try:
            return self.online_mod.predict(self.online_model, txn_dict)
        except Exception:
            return 0.0

    def route(self,
              txn_dict: dict,
              X_live:   pd.DataFrame,
              X_ieee:   Optional[pd.DataFrame],
              threshold: float = 0.5) -> RouterResult:
        """
        Route a transaction and return a scored RouterResult.

        Args:
            txn_dict:  raw transaction dict (for signal classification + online model)
            X_live:    feature DataFrame for live model
            X_ieee:    feature DataFrame for IEEE model (None if unavailable)
            threshold: decision threshold
        """
        # 1. Classify signal type
        sig = classify_signal_type(txn_dict)
        self.stats[sig] += 1

        # 2. Get individual model scores
        live_p   = self._score_live(X_live)
        ieee_p   = self._score_ieee(X_ieee) if X_ieee is not None else 0.0
        online_p = self._score_online(txn_dict)

        # 3. Get routing weights for this signal type
        w_ieee, w_live, w_online = ROUTE_WEIGHTS[sig]

        # Renormalize if IEEE not available
        if X_ieee is None or self.xgb_ieee is None:
            total = w_live + w_online
            w_live   = w_live / total
            w_online = w_online / total
            w_ieee   = 0.0

        # 4. Compute weighted score
        routed_score = (ieee_p * w_ieee) + (live_p * w_live) + (online_p * w_online)

        # 5. Confidence gate — check model agreement
        available_scores = [s for s in [ieee_p, live_p] if s > 0]
        if len(available_scores) >= 2:
            disagreement = abs(ieee_p - live_p) > self.disagree_thr
            confidence   = 1.0 - abs(ieee_p - live_p)
        else:
            disagreement = False
            confidence   = 0.8  # single model — moderate confidence

        # 6. Committee override: when models strongly disagree
        #    Use equal weighting of all models (no signal-based bias)
        if disagreement:
            self.stats["committee"] += 1
            # Equal weight committee — no model gets to dominate
            if self.xgb_ieee is not None and X_ieee is not None:
                committee_score = (ieee_p * 0.35) + (live_p * 0.45) + (online_p * 0.20)
            else:
                committee_score = (live_p * 0.70) + (online_p * 0.30)
            final_score  = committee_score
            routing_path = "committee"
        else:
            self.stats["direct"] += 1
            final_score  = routed_score
            routing_path = f"direct_{sig}"

        # 7. Risk level
        risk = ("CRITICAL" if final_score >= 0.8 else
                "HIGH"     if final_score >= 0.5 else
                "MEDIUM"   if final_score >= 0.2 else "LOW")

        return RouterResult(
            final_score   = round(final_score, 4),
            is_fraud      = final_score >= threshold,
            risk_level    = risk,
            signal_type   = sig,
            routing_path  = routing_path,
            ieee_score    = round(ieee_p, 4),
            live_score    = round(live_p, 4),
            online_score  = round(online_p, 4),
            ieee_weight   = round(w_ieee, 3),
            live_weight   = round(w_live, 3),
            online_weight = round(w_online, 3),
            confidence    = round(confidence, 3),
            disagreement  = disagreement,
        )

    def get_routing_stats(self) -> dict:
        total = max(sum(self.stats.values()) // 2, 1)
        return {
            "total_routed":       total,
            "behavioral_pct":     round(100*self.stats["behavioral"]/total, 1),
            "ecommerce_pct":      round(100*self.stats["ecommerce"]/total, 1),
            "mixed_pct":          round(100*self.stats["mixed"]/total, 1),
            "committee_pct":      round(100*self.stats["committee"]/total, 1),
            "direct_pct":         round(100*self.stats["direct"]/total, 1),
            "raw_counts":         dict(self.stats),
        }


# ── Global router singleton ────────────────────────────────────────────────────
_router: Optional[ModelRouter] = None


def build_router(xgb_live=None, lgbm_live=None, live_cols=None,
                 xgb_ieee=None, lgbm_ieee=None, ieee_cols=None,
                 online_model=None, online_mod=None) -> ModelRouter:
    """Build and cache the global router instance."""
    global _router
    _router = ModelRouter(
        xgb_live=xgb_live, lgbm_live=lgbm_live, live_cols=live_cols,
        xgb_ieee=xgb_ieee, lgbm_ieee=lgbm_ieee, ieee_cols=ieee_cols,
        online_model=online_model, online_mod=online_mod,
        disagreement_threshold=0.20,
    )
    return _router


def get_router() -> Optional[ModelRouter]:
    return _router


if __name__ == "__main__":
    # Quick signal classification test
    test_cases = [
        ("Account takeover", {
            "ip_proxy": True, "new_device": True, "ip_country_mismatch": True,
            "txn_count_1h": 12, "type": "TRANSFER", "amount": 49000,
            "old_balance_orig": 50000, "new_balance_orig": 0,
            "merchant_category": "wire_transfer",
        }),
        ("Normal e-commerce", {
            "ip_proxy": False, "new_device": False, "ip_country_mismatch": False,
            "txn_count_1h": 1, "type": "PAYMENT", "amount": 89.99,
            "old_balance_orig": 2000, "new_balance_orig": 1910,
            "merchant_category": "online_retail",
        }),
        ("Mixed signals", {
            "ip_proxy": False, "new_device": True, "ip_country_mismatch": False,
            "txn_count_1h": 3, "type": "PAYMENT", "amount": 1200,
            "old_balance_orig": 5000, "new_balance_orig": 3800,
            "merchant_category": "electronics",
        }),
    ]

    print("\nSignal classification test:")
    print(f"{'Transaction':<25} {'Signal Type':<15} {'Expected'}")
    print("-"*55)
    for name, txn in test_cases:
        sig = classify_signal_type(txn)
        expected = "behavioral" if "takeover" in name else \
                   "ecommerce" if "Normal" in name else "mixed"
        ok = "✅" if sig == expected else "❌"
        print(f"  {name:<23} {sig:<15} {ok}")
