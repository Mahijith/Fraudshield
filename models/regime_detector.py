"""
models/regime_detector.py  — FraudShield
Unsupervised regime detection — finds emerging fraud clusters
before the supervised model has learned about them.

How it works:
  1. Collects all high-scoring transactions (prob > 0.4)
  2. Embeds them into a 2D feature space using UMAP or PCA
  3. Clusters them using HDBSCAN (density-based, finds arbitrary shapes)
  4. Compares new clusters against known historical clusters
  5. Flags clusters that are NEW — not matching any historical pattern
  6. Surfaces these as "emerging regime" alerts

Why this matters:
  Supervised models catch what they were trained on.
  When fraudsters change tactics, the supervised model goes partially blind.
  The regime detector catches the change BEFORE the model does —
  it sees "there is a new dense cluster in feature space that wasn't
  here last week" and raises an alert, giving you time to label and retrain.

Runs every 15 minutes on the feedback store.
"""

import sys, json, warnings, joblib
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

ROOT     = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "feedback"
MODEL_DIR= ROOT / "models" / "saved"
REGIME_PATH = MODEL_DIR / "regimes.json"

for p in [ROOT, ROOT/"features"]:
    s = str(p); s not in sys.path and sys.path.insert(0, s)


# ── Features used for regime clustering ───────────────────────────────────────
# These are purely statistical — no labels
CLUSTER_FEATURES = [
    "amount", "old_balance_orig", "new_balance_orig",
    "ip_country_mismatch", "ip_proxy", "new_device",
    "txn_count_1h", "credit_limit",
    "fraud_probability", "xgb_score", "lgbm_score",
]


def _load_high_risk(store_path: Path,
                    min_prob: float = 0.35,
                    max_rows: int = 5000) -> pd.DataFrame:
    """Load recent high-scoring transactions for clustering."""
    if not store_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(store_path)
    df = df[df["fraud_probability"] >= min_prob].copy()
    if len(df) > max_rows:
        df = df.tail(max_rows)
    return df


def _embed(df: pd.DataFrame, n_components: int = 10) -> Optional[np.ndarray]:
    """Reduce to lower-dimensional space for clustering."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    cols = [c for c in CLUSTER_FEATURES if c in df.columns]
    if len(cols) < 3:
        return None

    X = df[cols].fillna(0).values
    X = StandardScaler().fit_transform(X)

    n_comp = min(n_components, X.shape[1], X.shape[0] - 1)
    pca = PCA(n_components=n_comp, random_state=42)
    return pca.fit_transform(X)


def _cluster(X: np.ndarray) -> np.ndarray:
    """
    Cluster using HDBSCAN if available, else fallback to KMeans.
    HDBSCAN is preferred — it finds natural clusters without needing k.
    """
    try:
        from sklearn.cluster import HDBSCAN
        model = HDBSCAN(min_cluster_size=max(5, len(X)//20),
                        min_samples=3)
        return model.fit_predict(X)
    except ImportError:
        pass

    try:
        import hdbscan
        model = hdbscan.HDBSCAN(
            min_cluster_size=max(5, len(X)//20),
            min_samples=3,
        )
        return model.fit_predict(X)
    except ImportError:
        pass

    # Fallback: KMeans with auto k selection via silhouette
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    best_k, best_score, best_labels = 3, -1, None
    for k in range(2, min(8, len(X)//10 + 1)):
        km = KMeans(n_clusters=k, random_state=42, n_init=5)
        labels = km.fit_predict(X)
        if len(set(labels)) < 2: continue
        try:
            s = silhouette_score(X, labels, sample_size=min(1000, len(X)))
            if s > best_score:
                best_k, best_score, best_labels = k, s, labels
        except Exception:
            pass

    return best_labels if best_labels is not None else np.zeros(len(X), dtype=int)


def _describe_cluster(df_cluster: pd.DataFrame) -> dict:
    """Generate a statistical description of a cluster."""
    desc = {
        "size":         len(df_cluster),
        "avg_prob":     round(df_cluster["fraud_probability"].mean(), 3),
        "avg_amount":   round(df_cluster["amount"].mean(), 2) if "amount" in df_cluster else 0,
        "ip_proxy_rate":round(df_cluster["ip_proxy"].mean(), 3) if "ip_proxy" in df_cluster else 0,
        "new_device_rate": round(df_cluster["new_device"].mean(), 3) if "new_device" in df_cluster else 0,
        "ip_mismatch_rate": round(df_cluster["ip_country_mismatch"].mean(), 3) if "ip_country_mismatch" in df_cluster else 0,
        "drain_rate":   round((df_cluster["new_balance_orig"] == 0).mean(), 3) if "new_balance_orig" in df_cluster else 0,
        "high_vel_rate":round((df_cluster["txn_count_1h"] > 8).mean(), 3) if "txn_count_1h" in df_cluster else 0,
    }

    # Auto-label the cluster based on dominant signals
    signals = []
    if desc["drain_rate"] > 0.6:             signals.append("account_drain")
    if desc["ip_proxy_rate"] > 0.5:          signals.append("proxy_usage")
    if desc["new_device_rate"] > 0.5:        signals.append("device_takeover")
    if desc["ip_mismatch_rate"] > 0.5:       signals.append("geo_anomaly")
    if desc["high_vel_rate"] > 0.4:          signals.append("velocity_spike")
    if desc["avg_amount"] > 20000:           signals.append("large_amount")
    if desc["avg_prob"] > 0.75:              signals.append("high_confidence")
    if not signals:                           signals.append("statistical_outlier")

    desc["dominant_signals"] = signals
    desc["auto_label"] = "_".join(signals[:2])
    return desc


def _is_new_regime(cluster_desc: dict, known_regimes: list,
                   similarity_threshold: float = 0.4) -> bool:
    """
    Determine if a cluster represents a new regime not seen before.
    Uses signal overlap to measure similarity to known regimes.
    """
    if not known_regimes:
        return True

    new_signals = set(cluster_desc.get("dominant_signals", []))

    for known in known_regimes:
        known_signals = set(known.get("dominant_signals", []))
        if not known_signals:
            continue
        overlap = len(new_signals & known_signals) / max(len(new_signals | known_signals), 1)
        if overlap >= similarity_threshold:
            return False  # Similar to a known regime

    return True  # No match found — this is new


def run_regime_detection(store_path: Path = None) -> dict:
    """
    Run full regime detection pipeline.
    Returns a report dict with discovered regimes and any new ones.
    """
    store_path = store_path or (DATA_DIR / "feedback_store.csv")

    report = {
        "run_at":        datetime.now(timezone.utc).isoformat(),
        "total_analyzed":0,
        "n_clusters":    0,
        "new_regimes":   [],
        "known_regimes": [],
        "noise_points":  0,
        "action_needed": False,
    }

    # Load high-risk transactions
    df = _load_high_risk(store_path)
    if len(df) < 20:
        report["status"] = "insufficient_data"
        return report

    report["total_analyzed"] = len(df)

    # Embed and cluster
    X = _embed(df)
    if X is None:
        report["status"] = "embedding_failed"
        return report

    labels = _cluster(X)
    df["_cluster"] = labels

    # Load known regimes
    known_regimes = []
    if REGIME_PATH.exists():
        saved = json.loads(REGIME_PATH.read_text())
        known_regimes = saved.get("regimes", [])

    report["noise_points"] = int((labels == -1).sum())
    unique_clusters = [l for l in set(labels) if l != -1]
    report["n_clusters"] = len(unique_clusters)

    new_regimes   = []
    known_matched = []

    for cluster_id in unique_clusters:
        cluster_df   = df[df["_cluster"] == cluster_id]
        cluster_desc = _describe_cluster(cluster_df)
        cluster_desc["cluster_id"] = int(cluster_id)
        cluster_desc["detected_at"]= datetime.now(timezone.utc).isoformat()

        if _is_new_regime(cluster_desc, known_regimes):
            cluster_desc["is_new"] = True
            new_regimes.append(cluster_desc)
        else:
            cluster_desc["is_new"] = False
            known_matched.append(cluster_desc)

    report["new_regimes"]    = new_regimes
    report["known_regimes"]  = known_matched
    report["action_needed"]  = len(new_regimes) > 0

    # Persist all regimes for future comparison
    all_regimes = known_regimes + new_regimes
    REGIME_PATH.write_text(json.dumps({
        "regimes":    all_regimes,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }, indent=2))

    if new_regimes:
        print(f"\n[RegimeDetector] {len(new_regimes)} NEW REGIME(S) DETECTED")
        for r in new_regimes:
            print(f"  Cluster {r['cluster_id']}: {r['auto_label']} | "
                  f"size={r['size']} avg_prob={r['avg_prob']} | "
                  f"signals={r['dominant_signals']}")
        print(f"  ACTION: Review these transactions and consider retraining\n")
    else:
        print(f"[RegimeDetector] {len(unique_clusters)} clusters | "
              f"all match known patterns | no new regimes")

    return report


def get_regime_summary() -> dict:
    """Get the current regime inventory."""
    if not REGIME_PATH.exists():
        return {"regimes": [], "n_regimes": 0}
    data = json.loads(REGIME_PATH.read_text())
    new  = [r for r in data.get("regimes", []) if r.get("is_new")]
    return {
        "n_regimes":     len(data.get("regimes", [])),
        "n_new":         len(new),
        "new_regimes":   new,
        "updated_at":    data.get("updated_at"),
    }


def monitor_loop(interval_mins: int = 15):
    """Run regime detection continuously."""
    import time
    print(f"[RegimeDetector] Starting — checking every {interval_mins} min")

    while True:
        try:
            run_regime_detection()
        except Exception as e:
            print(f"[RegimeDetector] Error: {e}")
        time.sleep(interval_mins * 60)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=int, default=15)
    parser.add_argument("--once",     action="store_true")
    args = parser.parse_args()

    if args.once:
        report = run_regime_detection()
        print(json.dumps(report, indent=2, default=str))
    else:
        monitor_loop(args.interval)
