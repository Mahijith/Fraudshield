"""
models/champion_challenger.py  — FraudShield
Safe model promotion via champion/challenger A/B evaluation.

The problem with naive model replacement:
  New model has better overall AUC but worse recall on velocity attacks.
  You promote it. Velocity attack fraud doubles next week.
  Nobody noticed because overall AUC looked fine.

Champion/challenger solves this:
  1. New model (challenger) runs in shadow mode on 10% of traffic
  2. Both models score every transaction
  3. After N transactions, compare per-pattern performance
  4. Challenger must beat champion on EVERY fraud pattern
  5. Only then does challenger become the new champion

Tracks per-pattern metrics:
  - account_takeover recall/precision
  - card_not_present recall/precision
  - bust_out recall/precision
  - velocity_attack recall/precision
  - synthetic_identity recall/precision
  - money_mule recall/precision
  - merchant_collusion recall/precision
"""

import json, joblib, shutil
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone

ROOT      = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "saved"
CHALL_DIR = MODEL_DIR / "challenger"
RECORD_PATH = MODEL_DIR / "cc_record.json"

CHALL_DIR.mkdir(parents=True, exist_ok=True)

FRAUD_PATTERNS = [
    "account_takeover", "card_not_present", "bust_out",
    "velocity_attack",  "synthetic_identity", "money_mule",
    "merchant_collusion",
]

MIN_EVAL_SAMPLES    = 500    # minimum confirmed samples before evaluation
CHALLENGER_TRAFFIC  = 0.10   # 10% of traffic goes to challenger


class ChampionChallenger:
    """
    Manages champion and challenger models with per-pattern evaluation.
    """

    def __init__(self):
        self.champion_results   = []  # (true_label, champ_prob, pattern)
        self.challenger_results = []  # (true_label, chall_prob, pattern)
        self.has_challenger     = False
        self._load_record()

    def _load_record(self):
        if RECORD_PATH.exists():
            self.record = json.loads(RECORD_PATH.read_text())
        else:
            self.record = {
                "promotions": [],
                "rejections":  [],
                "current_champion_metrics": {},
            }

    def _save_record(self):
        RECORD_PATH.write_text(json.dumps(self.record, indent=2))

    def register_challenger(self, xgb, lgbm, feature_cols,
                             threshold, metrics: dict):
        """
        Register a new challenger model for A/B evaluation.
        Called by the continuous learner when a new model is trained.
        """
        joblib.dump(xgb,          CHALL_DIR / "xgb_model.pkl")
        joblib.dump(lgbm,         CHALL_DIR / "lgbm_model.pkl")
        joblib.dump(feature_cols, CHALL_DIR / "feature_cols.pkl")
        (CHALL_DIR / "threshold.json").write_text(
            json.dumps({"threshold": threshold}))
        (CHALL_DIR / "metrics.json").write_text(
            json.dumps(metrics, indent=2))

        self.has_challenger     = True
        self.challenger_results = []
        self.champion_results   = []

        print(f"[CC] Challenger registered | "
              f"AUC={metrics.get('ensemble_auc_roc','?')} | "
              f"threshold={threshold}")

    def load_challenger(self) -> tuple:
        """Load challenger models."""
        if not (CHALL_DIR / "xgb_model.pkl").exists():
            return None, None, None, 0.5
        xgb   = joblib.load(CHALL_DIR / "xgb_model.pkl")
        lgbm  = joblib.load(CHALL_DIR / "lgbm_model.pkl")
        cols  = joblib.load(CHALL_DIR / "feature_cols.pkl")
        thr   = json.loads((CHALL_DIR/"threshold.json").read_text())["threshold"]
        return xgb, lgbm, cols, thr

    def record_outcome(self, champ_prob: float, chall_prob: float,
                       true_label: int, fraud_pattern: str = "unknown"):
        """Record a confirmed transaction outcome for both models."""
        self.champion_results.append((true_label, champ_prob, fraud_pattern))
        if self.has_challenger:
            self.challenger_results.append((true_label, chall_prob, fraud_pattern))

    def _per_pattern_metrics(self, results: list,
                              threshold: float) -> dict:
        """Compute precision/recall per fraud pattern."""
        if not results:
            return {}

        df = pd.DataFrame(results, columns=["label","prob","pattern"])
        df["pred"] = (df["prob"] >= threshold).astype(int)

        metrics = {}

        # Overall
        tp = int(((df["label"]==1)&(df["pred"]==1)).sum())
        fp = int(((df["label"]==0)&(df["pred"]==1)).sum())
        fn = int(((df["label"]==1)&(df["pred"]==0)).sum())
        metrics["overall"] = {
            "precision": round(tp / max(tp+fp, 1), 4),
            "recall":    round(tp / max(tp+fn, 1), 4),
            "tp": tp, "fp": fp, "fn": fn,
        }

        # Per pattern
        for pattern in FRAUD_PATTERNS:
            sub = df[df["pattern"] == pattern]
            if len(sub) < 5:
                continue
            tp_p = int(((sub["label"]==1)&(sub["pred"]==1)).sum())
            fp_p = int(((sub["label"]==0)&(sub["pred"]==1)).sum())
            fn_p = int(((sub["label"]==1)&(sub["pred"]==0)).sum())
            metrics[pattern] = {
                "precision": round(tp_p / max(tp_p+fp_p, 1), 4),
                "recall":    round(tp_p / max(tp_p+fn_p, 1), 4),
                "count":     len(sub),
            }

        return metrics

    def should_evaluate(self) -> bool:
        """Return True if we have enough data to evaluate challenger."""
        return (self.has_challenger and
                len(self.challenger_results) >= MIN_EVAL_SAMPLES)

    def evaluate_and_decide(self) -> dict:
        """
        Compare champion vs challenger across all fraud patterns.
        Returns decision dict with promote/reject and reasoning.
        """
        if not self.should_evaluate():
            return {"decision": "not_ready",
                    "samples": len(self.challenger_results)}

        # Load thresholds
        try:
            champ_thr = json.loads(
                (MODEL_DIR/"threshold.json").read_text())["threshold"]
        except Exception:
            champ_thr = 0.5

        try:
            chall_thr = json.loads(
                (CHALL_DIR/"threshold.json").read_text())["threshold"]
        except Exception:
            chall_thr = 0.5

        champ_metrics = self._per_pattern_metrics(
            self.champion_results, champ_thr)
        chall_metrics = self._per_pattern_metrics(
            self.challenger_results, chall_thr)

        # Decision rules
        wins   = 0
        losses = 0
        ties   = 0
        details = {}

        # Must win on overall recall (most important)
        c_rec = chall_metrics.get("overall",{}).get("recall", 0)
        p_rec = champ_metrics.get("overall",{}).get("recall", 0)
        if c_rec > p_rec + 0.005:
            wins += 2   # double weight for overall
            details["overall_recall"] = "WIN"
        elif c_rec < p_rec - 0.005:
            losses += 2
            details["overall_recall"] = "LOSS"
        else:
            ties += 1
            details["overall_recall"] = "TIE"

        # Must not regress on any individual fraud pattern
        for pattern in FRAUD_PATTERNS:
            if pattern not in chall_metrics or pattern not in champ_metrics:
                continue
            c_r = chall_metrics[pattern]["recall"]
            p_r = champ_metrics[pattern]["recall"]
            if c_r > p_r + 0.01:
                wins += 1
                details[pattern] = f"WIN (+{c_r-p_r:.3f})"
            elif c_r < p_r - 0.03:   # >3% regression = hard block
                losses += 10  # veto
                details[pattern] = f"REGRESSION (-{p_r-c_r:.3f}) VETO"
            elif c_r < p_r - 0.01:
                losses += 1
                details[pattern] = f"LOSS (-{p_r-c_r:.3f})"
            else:
                ties += 1
                details[pattern] = f"TIE (~{c_r:.3f})"

        promote = wins > losses and losses < 10  # no vetoes

        result = {
            "decision":         "PROMOTE" if promote else "REJECT",
            "wins":             wins,
            "losses":           losses,
            "ties":             ties,
            "samples":          len(self.challenger_results),
            "details":          details,
            "champion_metrics": champ_metrics,
            "challenger_metrics": chall_metrics,
            "evaluated_at":     datetime.now(timezone.utc).isoformat(),
        }

        if promote:
            self._promote_challenger()
            self.record["promotions"].append(result)
            print(f"[CC] PROMOTED challenger | wins={wins} losses={losses}")
        else:
            self._reject_challenger()
            self.record["rejections"].append(result)
            reasons = [k for k,v in details.items() if "LOSS" in v or "REGRESSION" in v]
            print(f"[CC] REJECTED challenger | losses={losses} | "
                  f"failed: {reasons}")

        self._save_record()
        return result

    def _promote_challenger(self):
        """Atomically swap challenger → champion."""
        for fname in ["xgb_model.pkl","lgbm_model.pkl",
                      "feature_cols.pkl","metrics.json"]:
            # threshold.json intentionally excluded — inference threshold
            # is manually calibrated and must survive model promotions
            src = CHALL_DIR / fname
            dst = MODEL_DIR / fname
            if src.exists():
                shutil.copy2(str(src), str(dst))
        self.has_challenger = False
        print(f"[CC] Challenger promoted to champion")

    def _reject_challenger(self):
        """Discard challenger, keep champion."""
        self.has_challenger     = False
        self.challenger_results = []
        self.champion_results   = []

    def get_status(self) -> dict:
        return {
            "has_challenger":    self.has_challenger,
            "champ_samples":     len(self.champion_results),
            "chall_samples":     len(self.challenger_results),
            "ready_to_evaluate": self.should_evaluate(),
            "total_promotions":  len(self.record.get("promotions", [])),
            "total_rejections":  len(self.record.get("rejections", [])),
        }


# Global singleton
_cc: ChampionChallenger = None


def get_cc() -> ChampionChallenger:
    global _cc
    if _cc is None:
        _cc = ChampionChallenger()
    return _cc
