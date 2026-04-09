"""
models/explainer.py  — FraudShield
Translates model scores and SHAP values into plain English explanations
that a compliance officer, fraud analyst, or customer service agent
can read and act on immediately.

Example output:
  "This transfer was flagged as HIGH RISK (84% fraud probability).
   The primary concern is a complete balance drain — the sender's
   $49,000 account was emptied in a single transaction. This was
   compounded by a new device never seen before for this customer,
   an IP address from a different country, and 12 transactions
   in the last hour. Individually these signals are moderate;
   together they form a strong bust-out pattern."
"""

import sys, importlib.util
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
for p in [ROOT, ROOT/"models"]: 
    s = str(p); s not in sys.path and sys.path.insert(0, s)


# ── Feature templates ──────────────────────────────────────────────────────────
# Maps feature names to human-readable sentences based on their value

FEATURE_SENTENCES = {
    "balance_drain_pct": {
        "high":   "the sender's account balance was completely drained ({val:.0%})",
        "medium": "a large portion of the account balance was transferred ({val:.0%})",
        "low":    None,
        "thresholds": (0.95, 0.5),
    },
    "zero_new_balance": {
        "high":   "the sender's account was left at exactly zero",
        "medium": None,
        "low":    None,
        "thresholds": (0.5, 0.0),
    },
    "ip_country_mismatch": {
        "high":   "the IP address originates from a different country than the cardholder",
        "medium": None,
        "low":    None,
        "thresholds": (0.5, 0.0),
    },
    "ip_proxy": {
        "high":   "a proxy or VPN was detected — the true location is hidden",
        "medium": None,
        "low":    None,
        "thresholds": (0.5, 0.0),
    },
    "new_device": {
        "high":   "this device has never been associated with this customer before",
        "medium": None,
        "low":    None,
        "thresholds": (0.5, 0.0),
    },
    "txn_count_1h": {
        "high":   "{val:.0f} transactions were made in the last hour — far above normal",
        "medium": "{val:.0f} transactions in the last hour — elevated activity",
        "low":    None,
        "thresholds": (10, 5),
    },
    "type_risk_score": {
        "high":   "the transaction type (TRANSFER/CASH_OUT) carries the highest fraud risk",
        "medium": "the transaction type carries elevated fraud risk",
        "low":    None,
        "thresholds": (2.5, 1.5),
    },
    "log_amount": {
        "high":   "the transaction amount (${amt:,.0f}) is unusually large",
        "medium": "the transaction amount (${amt:,.0f}) is above average",
        "low":    None,
        "thresholds": (9.5, 8.0),   # log scale: e^9.5 ≈ $13K, e^8 ≈ $3K
    },
    "amount_gt_10k": {
        "high":   "the amount exceeds $10,000 — a common threshold for structuring detection",
        "medium": None,
        "low":    None,
        "thresholds": (0.5, 0.0),
    },
    "device_risk": {
        "high":   "the device type (ATM/desktop) is associated with higher fraud rates",
        "medium": "the device type shows moderate risk",
        "low":    None,
        "thresholds": (2.5, 1.5),
    },
    "v_txn_count_1h": {
        "high":   "{val:.0f} transactions in the last hour from this customer",
        "medium": "{val:.0f} recent transactions — elevated velocity",
        "low":    None,
        "thresholds": (10, 5),
    },
    "v_txn_burst_ratio": {
        "high":   "transaction rate spiked {val:.1f}x compared to the prior 6 hours",
        "medium": "transaction rate increased {val:.1f}x recently",
        "low":    None,
        "thresholds": (3.0, 1.5),
    },
    "graph_neighbor_fraud_rate": {
        "high":   "this customer's transaction counterparties have a high fraud history",
        "medium": "some of this customer's counterparties have fraud history",
        "low":    None,
        "thresholds": (0.3, 0.1),
    },
    "graph_hub_node": {
        "high":   "this account is a hub connecting many other accounts — potential mule network",
        "medium": None,
        "low":    None,
        "thresholds": (0.5, 0.0),
    },
    "isolation_forest_score": {
        "high":   "the transaction is a statistical outlier compared to all recent activity",
        "medium": "the transaction shows some anomalous characteristics",
        "low":    None,
        "thresholds": (0.7, 0.5),
    },
    "high_risk_merchant": {
        "high":   "the merchant category (gambling/crypto/wire transfer) is high-risk",
        "medium": None,
        "low":    None,
        "thresholds": (0.5, 0.0),
    },
    "is_night": {
        "high":   "this transaction occurred in the early hours (2-5am) — unusual timing",
        "medium": None,
        "low":    None,
        "thresholds": (0.5, 0.0),
    },
    "amount_is_round": {
        "high":   "the amount is an unusually round number — common in structured fraud",
        "medium": None,
        "low":    None,
        "thresholds": (0.5, 0.0),
    },
}

# Risk level narrative openers
RISK_OPENERS = {
    "CRITICAL": "This transaction has been blocked as CRITICAL RISK",
    "HIGH":     "This transaction has been flagged as HIGH RISK",
    "MEDIUM":   "This transaction has been flagged for MEDIUM RISK review",
    "LOW":      "This transaction passed screening with LOW RISK",
}

# Signal type context
SIGNAL_CONTEXT = {
    "behavioral": "The risk profile is driven by behavioral anomalies — "
                  "unusual patterns in how and where this transaction was made.",
    "ecommerce":  "The risk profile matches known e-commerce fraud patterns — "
                  "card-not-present indicators and suspicious transaction characteristics.",
    "mixed":      "The transaction shows a mixture of behavioral and transactional risk signals.",
}

# Routing path context
ROUTING_CONTEXT = {
    "direct_behavioral": "Scored primarily by the behavioral detection model.",
    "direct_ecommerce":  "Scored primarily by the e-commerce fraud detection model.",
    "direct_mixed":      "Scored by a weighted combination of detection models.",
    "committee":         "Models disagreed — a full committee vote was used for this decision.",
}


def _get_sentence(feature: str, value: float,
                  extra: dict = None) -> Optional[str]:
    """Get a human-readable sentence for a feature value."""
    if feature not in FEATURE_SENTENCES:
        return None
    cfg = FEATURE_SENTENCES[feature]
    hi_thr, mid_thr = cfg["thresholds"]

    if value >= hi_thr and cfg["high"]:
        template = cfg["high"]
    elif value >= mid_thr and cfg["medium"]:
        template = cfg["medium"]
    else:
        return None

    try:
        fmt_args = {"val": value}
        if extra: fmt_args.update(extra)
        return template.format(**fmt_args)
    except Exception:
        return template


def explain(score_result: dict,
            txn: dict,
            shap_values: Optional[dict] = None,
            top_n: int = 5) -> dict:
    """
    Generate a complete natural language explanation for a fraud score.

    Args:
        score_result:  the FraudScore dict from the API
        txn:           the raw transaction dict (no fraud labels)
        shap_values:   optional SHAP values dict {feature: value}
        top_n:         number of top contributing factors to explain

    Returns:
        dict with keys: summary, factors, risk_sentence, recommendation, tags
    """
    prob        = score_result.get("fraud_probability", 0)
    risk        = score_result.get("risk_level", "LOW")
    signal_type = score_result.get("signal_type", "mixed")
    routing     = score_result.get("routing_path", "")
    disagreed   = score_result.get("disagreement", False)
    confidence  = score_result.get("confidence", 1.0)
    vel_flags   = score_result.get("velocity_flags", {})
    explanation = score_result.get("explanation", {})  # top SHAP features from API

    amount      = float(txn.get("amount", 0))

    # ── Gather evidence ────────────────────────────────────────────────────────
    factors = []

    # From SHAP or top feature importances
    feature_source = shap_values if shap_values else explanation
    for feat, val in sorted(feature_source.items(),
                             key=lambda x: abs(x[1]), reverse=True)[:top_n]:
        sentence = _get_sentence(feat, float(val), {"amt": amount})
        if sentence:
            factors.append(sentence)

    # From velocity flags (always check these)
    if vel_flags.get("velocity_flag"):
        factors.append("this customer's transaction velocity is critically elevated")
    if vel_flags.get("burst_flag"):
        factors.append("transaction rate spiked suddenly in the last hour")
    if vel_flags.get("device_flag"):
        factors.append("multiple different devices used recently by this customer")
    if vel_flags.get("fraud_hist_flag"):
        factors.append("previous transactions from this customer were flagged as suspicious")
    if vel_flags.get("amount_flag"):
        factors.append("spending amounts are escalating rapidly")

    # From transaction fields directly
    if txn.get("ip_proxy") and "proxy" not in str(factors):
        factors.append("a proxy or VPN was detected")
    if txn.get("new_device") and "device" not in str(factors):
        factors.append("unrecognised device used for this transaction")
    if txn.get("ip_country_mismatch") and "country" not in str(factors):
        factors.append("IP address does not match the cardholder's country")

    # Deduplicate
    seen = set()
    unique_factors = []
    for f in factors:
        key = f[:30]
        if key not in seen:
            seen.add(key)
            unique_factors.append(f)
    factors = unique_factors[:top_n]

    # ── Build narrative ────────────────────────────────────────────────────────
    opener  = RISK_OPENERS.get(risk, "This transaction was reviewed")
    sig_ctx = SIGNAL_CONTEXT.get(signal_type, "")
    rout_ctx= ROUTING_CONTEXT.get(routing, "")

    # Probability sentence
    prob_sentence = (
        f"The ensemble model assigned a fraud probability of "
        f"{prob:.1%} (threshold: {score_result.get('dynamic_threshold',0.5):.1%})."
    )

    # Factor narrative
    if factors:
        if len(factors) == 1:
            factor_narrative = f"The key concern is {factors[0]}."
        elif len(factors) == 2:
            factor_narrative = (
                f"Two concerns were identified: {factors[0]}, "
                f"and {factors[1]}."
            )
        else:
            factor_list = "; ".join(factors[:-1])
            factor_narrative = (
                f"Multiple concerns were identified: {factor_list}; "
                f"and {factors[-1]}. "
                f"Individually these signals may be explainable, "
                f"but together they form a strong anomaly."
            )
    else:
        factor_narrative = (
            "The statistical profile of this transaction deviates "
            "significantly from normal behaviour patterns."
        )

    # Confidence note
    if disagreed:
        confidence_note = (
            f"Note: the detection models disagreed on this transaction "
            f"(confidence: {confidence:.0%}). A committee vote was used — "
            f"manual review is recommended."
        )
    elif confidence < 0.7:
        confidence_note = (
            f"Model confidence is moderate ({confidence:.0%}). "
            f"Consider manual review."
        )
    else:
        confidence_note = ""

    # ── Recommendation ─────────────────────────────────────────────────────────
    if risk == "CRITICAL":
        recommendation = (
            "RECOMMENDED ACTION: Block transaction immediately. "
            "Freeze account and contact cardholder to verify identity. "
            "File SAR if transaction cannot be verified within 24 hours."
        )
    elif risk == "HIGH":
        recommendation = (
            "RECOMMENDED ACTION: Hold transaction for manual review. "
            "Send step-up authentication challenge to cardholder. "
            "Do not release until identity is confirmed."
        )
    elif risk == "MEDIUM":
        recommendation = (
            "RECOMMENDED ACTION: Allow transaction but monitor closely. "
            "Flag account for enhanced monitoring for the next 24 hours. "
            "Review if further suspicious activity occurs."
        )
    else:
        recommendation = (
            "Transaction appears normal. No action required."
        )

    # ── Full summary ───────────────────────────────────────────────────────────
    parts = [
        f"{opener} ({prob:.1%} probability).",
        prob_sentence,
        sig_ctx,
        factor_narrative,
    ]
    if confidence_note:
        parts.append(confidence_note)
    parts.append(rout_ctx)

    summary = " ".join(p for p in parts if p)

    # ── Tags for UI display ────────────────────────────────────────────────────
    tags = []
    if txn.get("ip_proxy"):              tags.append("proxy_ip")
    if txn.get("new_device"):            tags.append("new_device")
    if txn.get("ip_country_mismatch"):   tags.append("geo_mismatch")
    if txn.get("txn_count_1h",0) > 8:   tags.append("velocity")
    if float(txn.get("new_balance_orig",1)) == 0: tags.append("account_drain")
    if txn.get("merchant_category","") in \
       {"gambling","wire_transfer","crypto_exchange","atm"}: tags.append("high_risk_merchant")
    if disagreed:                        tags.append("model_disagreement")
    if vel_flags.get("fraud_hist_flag"): tags.append("repeat_customer")

    return {
        "summary":        summary,
        "factors":        factors,
        "risk_sentence":  f"{opener} ({prob:.1%})",
        "recommendation": recommendation,
        "tags":           tags,
        "confidence":     round(confidence, 3),
        "disagreement":   disagreed,
        "signal_type":    signal_type,
        "routing_path":   routing,
    }


def explain_batch(scores: list, txns: list) -> list:
    """Explain a batch of transactions."""
    return [explain(s, t) for s, t in zip(scores, txns)]
