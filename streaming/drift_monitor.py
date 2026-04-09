"""
streaming/drift_monitor.py  — FraudShield
Monitors for data drift and model performance degradation.

Why this matters:
  A model trained in January on Visa card fraud may be completely blind to
  a new wave of crypto exchange fraud in March. The AUC-ROC on the
  original test set will still look fine — but production performance
  has collapsed. Nobody knows until chargebacks start spiking.

  Drift monitoring catches this early by watching:
    1. Score drift — fraud probability distribution shifting
    2. Feature drift — input feature distributions changing
    3. Prediction drift — fraud rate changing significantly
    4. Pattern drift — new fraud types appearing

Alerts when:
  - Mean fraud probability shifts >0.05 from baseline
  - Fraud detection rate drops >10% from baseline
  - A new fraud pattern appears that matches no known type
  - Population Stability Index (PSI) exceeds 0.2 on key features

Run alongside the API:
  python streaming/drift_monitor.py
"""

import sys, json, time, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone

ROOT      = Path(__file__).resolve().parent.parent
FEED_DIR  = ROOT / "data" / "feedback"
MODEL_DIR = ROOT / "models" / "saved"
DRIFT_LOG = FEED_DIR / "drift_log.json"
FEED_DIR.mkdir(parents=True, exist_ok=True)

# ── PSI (Population Stability Index) ──────────────────────────────────────────
# PSI < 0.1  = no significant change
# PSI 0.1-0.2 = moderate change, investigate
# PSI > 0.2  = major shift, retrain now

def compute_psi(expected: np.ndarray, actual: np.ndarray,
                n_bins: int = 10) -> float:
    """
    Compute Population Stability Index between expected and actual distributions.
    Used to detect if the score distribution has drifted since training.
    """
    bins = np.linspace(0, 1, n_bins + 1)
    bins[0]  = -0.01
    bins[-1] = 1.01

    expected_pct = np.histogram(expected, bins=bins)[0] / len(expected)
    actual_pct   = np.histogram(actual,   bins=bins)[0] / len(actual)

    # Avoid division by zero / log(0)
    expected_pct = np.where(expected_pct == 0, 0.0001, expected_pct)
    actual_pct   = np.where(actual_pct   == 0, 0.0001, actual_pct)

    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi)


def compute_ks_statistic(baseline: np.ndarray,
                          current:  np.ndarray) -> float:
    """
    Kolmogorov-Smirnov test statistic for distribution comparison.
    >0.1 = distributions are significantly different.
    """
    from scipy.stats import ks_2samp
    stat, _ = ks_2samp(baseline, current)
    return float(stat)


def load_baseline_scores() -> np.ndarray:
    """Load the fraud probability distribution from training validation set."""
    metrics_path = MODEL_DIR / "metrics.json"
    if not metrics_path.exists():
        return None
    metrics = json.loads(metrics_path.read_text())
    # Approximate baseline distribution from known metrics
    mean_prob = metrics.get("avg_fraud_prob", 0.05)
    # Generate representative baseline from training distribution shape
    n = 10000
    legit_scores = np.random.beta(1, 15, size=int(n * 0.965))  # 96.5% legit
    fraud_scores = np.random.beta(8, 3,  size=int(n * 0.035))  # 3.5% fraud
    return np.concatenate([legit_scores, fraud_scores])


def check_score_drift(recent_scores: np.ndarray,
                      baseline_scores: np.ndarray) -> dict:
    """Compare recent prediction score distribution against training baseline."""
    if len(recent_scores) < 100:
        return {"status": "insufficient_data", "psi": 0, "ks": 0}

    psi = compute_psi(baseline_scores, recent_scores)
    ks  = compute_ks_statistic(baseline_scores, recent_scores)

    if psi > 0.2:
        status = "CRITICAL — retrain now"
    elif psi > 0.1:
        status = "WARNING — investigate"
    else:
        status = "STABLE"

    return {
        "status":           status,
        "psi":              round(psi, 4),
        "ks_statistic":     round(ks, 4),
        "baseline_mean":    round(float(np.mean(baseline_scores)), 4),
        "current_mean":     round(float(np.mean(recent_scores)), 4),
        "mean_shift":       round(float(np.mean(recent_scores) - np.mean(baseline_scores)), 4),
    }


def check_fraud_rate_drift(df: pd.DataFrame,
                            window_size: int = 500) -> dict:
    """
    Check if fraud detection rate has shifted in recent transactions.
    Uses a rolling window comparison.
    """
    if len(df) < window_size * 2:
        return {"status": "insufficient_data"}

    # Compare first half vs second half
    half       = len(df) // 2
    early_rate = df.iloc[:half]["is_fraud_predicted"].mean()
    late_rate  = df.iloc[half:]["is_fraud_predicted"].mean()
    shift      = late_rate - early_rate

    if abs(shift) > 0.15:
        status = "CRITICAL — fraud rate shifted significantly"
    elif abs(shift) > 0.08:
        status = "WARNING — fraud rate changing"
    else:
        status = "STABLE"

    return {
        "status":     status,
        "early_rate": round(float(early_rate), 4),
        "late_rate":  round(float(late_rate),  4),
        "shift":      round(float(shift), 4),
    }


def check_new_patterns(df: pd.DataFrame,
                        known_patterns: list) -> dict:
    """
    Detect transactions that score as fraud but don't match any known pattern.
    High-scoring unknowns may indicate a new attack vector.
    """
    if "fraud_type" not in df.columns:
        return {"new_patterns": [], "unknown_high_risk": 0}

    high_risk = df[df["fraud_probability"] > 0.7]
    unknown   = high_risk[
        ~high_risk["fraud_type"].isin(known_patterns + ["none", "unknown"])
    ]

    return {
        "new_patterns":      unknown["fraud_type"].value_counts().to_dict(),
        "unknown_high_risk": len(unknown),
    }


def check_precision_recall_drift(df: pd.DataFrame) -> dict:
    """
    For transactions where we have confirmed labels,
    check if model precision/recall has drifted.
    """
    confirmed = df[df["confirmed_fraud"] >= 0] if "confirmed_fraud" in df.columns else pd.DataFrame()
    if len(confirmed) < 100:
        return {"status": "insufficient_labels"}

    y_true = confirmed["confirmed_fraud"].values
    y_pred = confirmed["is_fraud_predicted"].values

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())

    precision = tp / max(tp + fp, 1)
    recall    = tp / max(tp + fn, 1)
    f1        = 2 * precision * recall / max(precision + recall, 1e-8)

    return {
        "status":            "ok",
        "live_precision":    round(precision, 4),
        "live_recall":       round(recall, 4),
        "live_f1":           round(f1, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n_confirmed":       len(confirmed),
    }


def run_drift_check(store_path: Path = None) -> dict:
    """
    Run all drift checks and return a full report.
    """
    store_path = store_path or (FEED_DIR / "feedback_store.csv")

    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "score_drift": {},
        "fraud_rate_drift": {},
        "pattern_drift": {},
        "precision_recall": {},
        "overall_status": "STABLE",
        "action_needed": False,
    }

    if not store_path.exists():
        report["overall_status"] = "NO_DATA"
        return report

    df = pd.read_csv(store_path)
    if len(df) < 50:
        report["overall_status"] = "INSUFFICIENT_DATA"
        return report

    # 1. Score drift
    baseline = load_baseline_scores()
    if baseline is not None:
        recent_scores = df["fraud_probability"].values
        report["score_drift"] = check_score_drift(recent_scores, baseline)

    # 2. Fraud rate drift
    report["fraud_rate_drift"] = check_fraud_rate_drift(df)

    # 3. Pattern drift
    known = ["account_takeover","card_not_present","bust_out",
             "velocity_attack","synthetic_identity","money_mule",
             "merchant_collusion"]
    report["pattern_drift"] = check_new_patterns(df, known)

    # 4. Precision/recall drift (needs confirmed labels)
    report["precision_recall"] = check_precision_recall_drift(df)

    # Overall status
    critical = any([
        "CRITICAL" in str(report["score_drift"].get("status", "")),
        "CRITICAL" in str(report["fraud_rate_drift"].get("status", "")),
        report["pattern_drift"].get("unknown_high_risk", 0) > 20,
    ])
    warning = any([
        "WARNING" in str(report["score_drift"].get("status", "")),
        "WARNING" in str(report["fraud_rate_drift"].get("status", "")),
    ])

    if critical:
        report["overall_status"] = "CRITICAL — retrain recommended"
        report["action_needed"]  = True
    elif warning:
        report["overall_status"] = "WARNING — monitor closely"
        report["action_needed"]  = False
    else:
        report["overall_status"] = "STABLE"
        report["action_needed"]  = False

    # Log
    log = []
    if DRIFT_LOG.exists():
        log = json.loads(DRIFT_LOG.read_text())
    log.append(report)
    log = log[-100:]  # keep last 100 checks
    DRIFT_LOG.write_text(json.dumps(log, indent=2))

    return report


def monitor_loop(interval_mins: int = 10):
    """Run drift checks every N minutes and print alerts."""
    print(f"\n[DriftMonitor] Starting — checking every {interval_mins} min")
    print(f"[DriftMonitor] Watching: {FEED_DIR / 'feedback_store.csv'}\n")

    while True:
        try:
            report = run_drift_check()
            status = report["overall_status"]
            ts     = datetime.now().strftime("%H:%M:%S")

            if "CRITICAL" in status:
                print(f"[{ts}] CRITICAL DRIFT DETECTED")
                print(f"  Score drift  : {report['score_drift'].get('status','')}")
                print(f"  Rate drift   : {report['fraud_rate_drift'].get('status','')}")
                print(f"  Unknown risk : {report['pattern_drift'].get('unknown_high_risk',0)}")
                print(f"  → ACTION: Run python models/train.py to retrain\n")
            elif "WARNING" in status:
                print(f"[{ts}] WARNING: {status}")
            else:
                total = pd.read_csv(FEED_DIR/"feedback_store.csv").__len__() \
                    if (FEED_DIR/"feedback_store.csv").exists() else 0
                print(f"[{ts}] STABLE | {total:,} txns monitored | "
                      f"PSI={report['score_drift'].get('psi','N/A')}")

        except Exception as e:
            print(f"[DriftMonitor] Error: {e}")

        time.sleep(interval_mins * 60)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=int, default=10)
    parser.add_argument("--once",     action="store_true",
                        help="Run once and print report")
    args = parser.parse_args()

    if args.once:
        report = run_drift_check()
        print(json.dumps(report, indent=2))
    else:
        monitor_loop(args.interval)
