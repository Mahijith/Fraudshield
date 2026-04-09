"""
streaming/continuous_learner.py  — FraudShield v2.0
Full closed-loop continuous learning pipeline.

What it does every cycle:
  1. Auto-confirms injected fraud labels from the feedback store
  2. Loads IEEE-CIS base data (keeps real fraud patterns)
  3. Merges with confirmed feedback transactions (production patterns)
  4. Merges with fresh synthetic batch (new fraud variants)
  5. Checks drift report — skips retraining if model is STABLE
  6. Retrains XGBoost + LightGBM with leakage-safe split
  7. Evaluates on held-out validation set
  8. Promotes only if metrics improve (no regression)
  9. Hot-reloads API without restart
  10. Logs everything to MLflow

Run:
  python streaming/continuous_learner.py --interval 30 --batch 20000
"""

import sys, os, json, time, joblib, shutil, argparse, importlib.util, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import requests
import mlflow
from pathlib import Path
from datetime import datetime, timezone
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, f1_score, precision_score,
                             recall_score, average_precision_score)
from sklearn.metrics import precision_recall_curve
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

ROOT = Path(__file__).resolve().parent.parent
for p in [ROOT, ROOT/"generators", ROOT/"features",
          ROOT/"models",  ROOT/"streaming"]:
    s = str(p); s not in sys.path and sys.path.insert(0, s)

def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT/rel)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod; spec.loader.exec_module(mod); return mod

fe  = _load("feature_engineering", "features/feature_engineering.py")
gf  = _load("graph_features",      "features/graph_features.py")
gen = _load("faker_generator",     "generators/faker_generator.py")

try:
    fb  = _load("feedback_store",  "streaming/feedback_store.py")
    dm  = _load("drift_monitor",   "streaming/drift_monitor.py")
    HAS_FEEDBACK = True
except Exception as e:
    HAS_FEEDBACK = False
    print(f"[!] Feedback store not available: {e}")

MODELS_DIR  = ROOT / "models" / "saved"
STAGING_DIR = MODELS_DIR / "staging"
DATA_DIR    = ROOT / "data"
IEEE_DIR    = DATA_DIR / "raw" / "ieee_cis"
WINDOW_PATH = DATA_DIR / "generated" / "sliding_window.csv"
API_URL     = "http://localhost:8000"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
STAGING_DIR.mkdir(parents=True, exist_ok=True)
(DATA_DIR / "generated").mkdir(parents=True, exist_ok=True)

# ── Model params — same as train.py ───────────────────────────────────────────
XGB_PARAMS = {
    "n_estimators": 600, "max_depth": 4, "learning_rate": 0.03,
    "subsample": 0.65, "colsample_bytree": 0.65, "colsample_bylevel": 0.65,
    "min_child_weight": 20, "gamma": 2.0,
    "reg_alpha": 0.5, "reg_lambda": 2.0,
    "scale_pos_weight": 9, "eval_metric": "aucpr",
    "random_state": 42, "n_jobs": -1, "tree_method": "hist",
    "early_stopping_rounds": 30,
}
LGBM_PARAMS = {
    "n_estimators": 600, "max_depth": 4, "learning_rate": 0.03,
    "subsample": 0.65, "colsample_bytree": 0.65,
    "min_child_samples": 100, "min_split_gain": 0.05,
    "reg_alpha": 0.5, "reg_lambda": 2.0, "num_leaves": 24,
    "is_unbalance": True, "metric": "average_precision",
    "random_state": 42, "n_jobs": -1, "verbose": -1,
}


def banner(msg):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"\n[{ts}] {'='*50}")
    print(f"[{ts}]   {msg}")
    print(f"[{ts}] {'='*50}")


def load_ieee_sample(n_rows: int = 100_000) -> pd.DataFrame:
    """Load a random sample of IEEE-CIS for base knowledge retention."""
    txn_path = IEEE_DIR / "train_transaction.csv"
    if not txn_path.exists():
        return pd.DataFrame()

    txn = pd.read_csv(txn_path)
    # Stratified sample to preserve fraud rate
    fraud    = txn[txn["isFraud"] == 1]
    legit    = txn[txn["isFraud"] == 0]
    n_fraud  = min(len(fraud), int(n_rows * 0.035))
    n_legit  = min(len(legit), n_rows - n_fraud)
    sample   = pd.concat([
        fraud.sample(n_fraud,  random_state=int(time.time())),
        legit.sample(n_legit,  random_state=int(time.time())),
    ]).sample(frac=1).reset_index(drop=True)

    # Rename to unified schema
    sample = sample.rename(columns={
        "TransactionID": "transaction_id", "TransactionDT": "step",
        "TransactionAmt": "amount",        "isFraud": "is_fraud",
        "ProductCD": "merchant_category",  "card4": "card_type",
        "DeviceType": "device_type",
    })
    for col, val in [("type","PAYMENT"),("old_balance_orig",0.0),
                     ("new_balance_orig",0.0),("old_balance_dest",0.0),
                     ("ip_country_mismatch",False),("ip_proxy",False),
                     ("new_device",False),("txn_count_1h",1)]:
        if col not in sample.columns: sample[col] = val
    if "new_balance_dest" not in sample.columns:
        sample["new_balance_dest"] = sample["amount"]
    if "credit_limit" not in sample.columns:
        sample["credit_limit"] = sample["amount"] * 2
    if "customer_id" not in sample.columns:
        sample["customer_id"] = "C" + sample.get("card1",
            pd.Series(range(len(sample)), index=sample.index)).astype(str)
    if "merchant_id" not in sample.columns:
        sample["merchant_id"] = "M" + sample.get("merchant_category",
            pd.Series(range(len(sample)), index=sample.index)).astype(str)

    print(f"  [✓] IEEE-CIS sample: {len(sample):,} rows | "
          f"fraud={100*sample['is_fraud'].mean():.2f}%")
    return sample


def load_feedback_data(min_confirmed: int = 200) -> pd.DataFrame:
    """Load confirmed labeled transactions from the feedback store."""
    if not HAS_FEEDBACK:
        return pd.DataFrame()

    df = fb.get_confirmed_for_training(min_rows=min_confirmed)
    if df is None or len(df) == 0:
        print("  [→] Not enough confirmed labels yet — skipping feedback data")
        return pd.DataFrame()

    # Map feedback store columns to training schema
    df = df.rename(columns={
        "txn_type":       "type",
        "confirmed_fraud":"is_fraud",
    })
    df["is_fraud"] = df["is_fraud"].astype(int)

    # Add columns expected by feature engineering
    for col, val in [("step",0),("old_balance_orig",0.0),
                     ("new_balance_orig",0.0),("old_balance_dest",0.0),
                     ("new_balance_dest",0.0),("credit_limit",10000.0),
                     ("customer_id","unknown"),("merchant_id","unknown")]:
        if col not in df.columns: df[col] = val

    print(f"  [✓] Feedback data: {len(df):,} confirmed rows | "
          f"fraud={100*df['is_fraud'].mean():.2f}%")
    return df


def generate_synthetic_batch(n: int, cycle: int) -> pd.DataFrame:
    """Generate fresh synthetic transactions with escalating fraud complexity."""
    fraud_mult = min(1.5 + (cycle * 0.15), 4.0)
    out_path   = str(DATA_DIR / "generated" / f"cl_batch_{cycle % 10}.csv")
    df = gen.generate_transactions(
        n_customers=1000, n_transactions=n,
        fraud_multiplier=fraud_mult, output_path=out_path)
    print(f"  [✓] Synthetic batch: {len(df):,} rows | "
          f"fraud={100*df['is_fraud'].mean():.2f}% | "
          f"multiplier={fraud_mult:.1f}x")
    return df


def build_training_set(ieee_sample: pd.DataFrame,
                        feedback:    pd.DataFrame,
                        synthetic:   pd.DataFrame,
                        max_rows:    int = 300_000) -> pd.DataFrame:
    """
    Merge all data sources with priority weighting.
    IEEE-CIS: 60% (real patterns, ground truth)
    Feedback:  20% (production confirmed labels)
    Synthetic: 20% (new fraud variants)
    """
    parts = []

    if len(ieee_sample) > 0:
        n_ieee = min(len(ieee_sample), int(max_rows * 0.60))
        parts.append(ieee_sample.sample(n_ieee, replace=len(ieee_sample)<n_ieee,
                                         random_state=42))

    if len(feedback) > 0:
        n_feed = min(len(feedback), int(max_rows * 0.20))
        parts.append(feedback.sample(n_feed, replace=len(feedback)<n_feed,
                                      random_state=42))

    if len(synthetic) > 0:
        n_syn = min(len(synthetic), int(max_rows * 0.20))
        parts.append(synthetic.sample(n_syn, replace=len(synthetic)<n_syn,
                                       random_state=42))

    if not parts:
        return pd.DataFrame()

    combined = pd.concat(parts, ignore_index=True)
    combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"  [✓] Training set: {len(combined):,} rows | "
          f"fraud={100*combined['is_fraud'].mean():.2f}%")
    return combined


def engineer_features_safe(df_train: pd.DataFrame,
                             df_val:   pd.DataFrame,
                             existing_cols: list) -> tuple:
    """Feature engineering with leakage prevention."""
    df_train = fe.engineer_features(df_train)
    df_val   = fe.engineer_features(df_val)
    df_train = gf.add_graph_features_fast(df_train)
    df_val   = gf.add_graph_features_fast(df_val)

    drop_cols = {
        "transaction_id","customer_id","merchant_id","timestamp",
        "is_fraud","fraud_type","device_info","card_type","is_flagged_fraud",
        "type","merchant_category","device_type","gender","country","browser",
        "card1","card2","card3","card5","card6","confirmed_at","confirmed_fraud",
        "is_injected_fraud","risk_level","is_fraud_predicted",
    }

    # Use existing feature cols if available (consistency with production model)
    if existing_cols:
        feature_cols = [c for c in existing_cols
                       if c in df_train.columns and c not in drop_cols]
        # Add any new graph/anomaly features not in existing set
        new_cols = [c for c in df_train.select_dtypes(include=[np.number]).columns
                   if c not in drop_cols and c not in feature_cols
                   and c.startswith("graph_")]
        feature_cols = feature_cols + new_cols
    else:
        feature_cols = [c for c in df_train.select_dtypes(include=[np.number]).columns
                       if c not in drop_cols]

    for col in feature_cols:
        if col not in df_train.columns: df_train[col] = 0
        if col not in df_val.columns:   df_val[col]   = 0

    X_train = df_train[feature_cols].fillna(-999)
    X_val   = df_val[feature_cols].fillna(-999)
    y_train = df_train["is_fraud"].astype(int)
    y_val   = df_val["is_fraud"].astype(int)

    return X_train, X_val, y_train, y_val, feature_cols


def find_threshold(y_true, y_proba) -> float:
    p, r, t = precision_recall_curve(y_true, y_proba)
    f1 = np.where((p+r)==0, 0, 2*p*r/(p+r+1e-8))
    return float(t[np.argmax(f1[:-1])])


def retrain(df: pd.DataFrame, existing_cols: list) -> tuple:
    """Retrain on merged dataset with leakage-safe split."""
    # Time-based split if step column available
    if "step" in df.columns and df["step"].nunique() > 10:
        thr   = df["step"].quantile(0.8)
        train = df[df["step"] <= thr].reset_index(drop=True)
        val   = df[df["step"] >  thr].reset_index(drop=True)
    else:
        train, val = train_test_split(df, test_size=0.2,
                                       random_state=42, stratify=df["is_fraud"])
        train = train.reset_index(drop=True)
        val   = val.reset_index(drop=True)

    X_train, X_val, y_train, y_val, feature_cols = \
        engineer_features_safe(train, val, existing_cols)

    print(f"  [→] Train={len(X_train):,} Val={len(X_val):,} "
          f"Features={len(feature_cols)}")

    # SMOTE
    if y_train.mean() < 0.08:
        sm = SMOTE(sampling_strategy=0.12, random_state=42)
        X_train, y_train = sm.fit_resample(X_train, y_train)

    # Train
    xgb = XGBClassifier(**XGB_PARAMS)
    xgb.fit(X_train, y_train,
            eval_set=[(X_train, y_train), (X_val, y_val)],
            verbose=False)

    lgbm = LGBMClassifier(**LGBM_PARAMS)
    lgbm.fit(X_train, y_train,
             eval_set=[(X_val, y_val)],
             callbacks=[
                 __import__("lightgbm").early_stopping(30, verbose=False),
                 __import__("lightgbm").log_evaluation(9999),
             ])

    # Evaluate
    xgb_p  = xgb.predict_proba(X_val)[:,1]
    lgbm_p = lgbm.predict_proba(X_val)[:,1]
    ens_p  = (xgb_p + lgbm_p) / 2
    thr    = find_threshold(y_val, ens_p)
    pred   = (ens_p >= thr).astype(int)

    metrics = {
        "ensemble_auc_roc":   round(roc_auc_score(y_val, ens_p), 4),
        "ensemble_auc_pr":    round(average_precision_score(y_val, ens_p), 4),
        "ensemble_f1":        round(f1_score(y_val, pred, zero_division=0), 4),
        "ensemble_precision": round(precision_score(y_val, pred, zero_division=0), 4),
        "ensemble_recall":    round(recall_score(y_val, pred, zero_division=0), 4),
        "optimal_threshold":  round(thr, 4),
        "train_rows":         int(len(X_train)),
        "val_rows":           int(len(X_val)),
        "n_features":         int(len(feature_cols)),
        "retrained_at":       datetime.now(timezone.utc).isoformat(),
    }

    return xgb, lgbm, feature_cols, thr, metrics


def promote(xgb, lgbm, feature_cols, threshold, metrics, cycle):
    """Atomically promote new models to production."""
    joblib.dump(xgb,          STAGING_DIR / "xgb_model.pkl")
    joblib.dump(lgbm,         STAGING_DIR / "lgbm_model.pkl")
    joblib.dump(feature_cols, STAGING_DIR / "feature_cols.pkl")
    (STAGING_DIR / "threshold.json").write_text(
        json.dumps({"threshold": threshold}))
    (STAGING_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2))

    for fname in ["xgb_model.pkl","lgbm_model.pkl","feature_cols.pkl",
                  "threshold.json","metrics.json"]:
        shutil.move(str(STAGING_DIR/fname), str(MODELS_DIR/fname))

    # Hot-reload API
    try:
        r = requests.post(f"{API_URL}/admin/reload", timeout=5)
        status = "reloaded" if r.status_code == 200 else f"HTTP {r.status_code}"
    except Exception:
        status = "API not reachable"

    print(f"  [✓] Promoted cycle={cycle} | API: {status}")


def print_comparison(current: dict, new: dict):
    print(f"\n  {'Metric':<22} {'Before':>9} {'After':>9} {'Change':>9}")
    print(f"  {'-'*53}")
    for key, label in [
        ("ensemble_auc_roc",   "AUC-ROC"),
        ("ensemble_auc_pr",    "AUC-PR"),
        ("ensemble_f1",        "F1"),
        ("ensemble_precision", "Precision"),
        ("ensemble_recall",    "Recall"),
    ]:
        before = current.get(key, 0)
        after  = new.get(key, 0)
        delta  = after - before
        sign   = "↑" if delta > 0 else "↓" if delta < 0 else "="
        ok     = "✅" if delta >= 0 else "⚠️"
        print(f"  {label:<22} {before:>9.4f} {after:>9.4f} "
              f"{sign}{abs(delta):>7.4f} {ok}")


def run(interval_mins: int = 30, batch_size: int = 20_000,
        min_improvement: float = 0.001, ieee_sample_size: int = 80_000):

    banner("FraudShield Continuous Learner v2.0")
    print(f"  Interval      : {interval_mins} min")
    print(f"  Batch size    : {batch_size:,} synthetic txns")
    print(f"  IEEE-CIS      : {ieee_sample_size:,} rows per cycle")
    print(f"  Min improve   : {min_improvement} AUC-ROC")
    print(f"  Feedback loop : {'✅ enabled' if HAS_FEEDBACK else '❌ disabled'}")

    # Load current feature cols
    try:
        current_cols = joblib.load(MODELS_DIR / "feature_cols.pkl")
        print(f"  Current feats : {len(current_cols)}")
    except Exception:
        current_cols = None
        print("  No existing model — will create from scratch")

    cycle = 0

    while True:
        cycle += 1
        banner(f"Cycle {cycle} — {datetime.now().strftime('%Y-%m-%d %H:%M')}")

        try:
            # Step 1: Auto-confirm feedback labels
            if HAS_FEEDBACK:
                confirmed = fb.auto_confirm_injected(max_rows=5000)
                stats     = fb.get_store_stats()
                print(f"  [→] Feedback store: {stats['total']:,} total | "
                      f"{stats['confirmed']:,} confirmed | "
                      f"auto-confirmed {confirmed} this cycle")

            # Step 2: Check drift — skip retraining if stable and not forced
            if HAS_FEEDBACK and cycle > 1:
                drift = dm.run_drift_check()
                print(f"  [→] Drift status: {drift['overall_status']}")
                if not drift["action_needed"] and cycle % 3 != 0:
                    print(f"  [→] Model is STABLE — skipping retrain "
                          f"(forced every 3rd cycle)")
                    time.sleep(interval_mins * 60)
                    continue

            # Step 3: Build dataset
            print("\n  [→] Building training set...")
            ieee_sample = load_ieee_sample(n_rows=ieee_sample_size)
            feedback_df = load_feedback_data(min_confirmed=200) \
                if HAS_FEEDBACK else pd.DataFrame()
            synthetic   = generate_synthetic_batch(batch_size, cycle)

            df = build_training_set(
                ieee_sample, feedback_df, synthetic, max_rows=200_000)

            if len(df) < 1000:
                print("  [!] Not enough data — skipping cycle")
                time.sleep(interval_mins * 60)
                continue

            # Step 4: Retrain
            print("\n  [→] Retraining...")
            xgb, lgbm, feat_cols, thr, new_metrics = \
                retrain(df, current_cols)

            print(f"\n  [✓] New model: "
                  f"AUC-ROC={new_metrics['ensemble_auc_roc']} | "
                  f"F1={new_metrics['ensemble_f1']} | "
                  f"Prec={new_metrics['ensemble_precision']} | "
                  f"Recall={new_metrics['ensemble_recall']}")

            # Step 5: Compare and promote
            try:
                curr = json.loads((MODELS_DIR/"metrics.json").read_text())
            except Exception:
                curr = {"ensemble_auc_roc": 0}

            print_comparison(curr, new_metrics)

            delta = new_metrics["ensemble_auc_roc"] - curr.get("ensemble_auc_roc",0)
            if delta >= min_improvement or curr.get("ensemble_auc_roc",0) == 0:
                promote(xgb, lgbm, feat_cols, thr, new_metrics, cycle)
                current_cols = feat_cols
                # Log to MLflow
                try:
                    mlflow.set_experiment("fraudshield_continuous")
                    with mlflow.start_run(run_name=f"cycle_{cycle}"):
                        mlflow.log_params({"cycle": cycle, "batch": batch_size,
                                           "ieee_rows": len(ieee_sample),
                                           "feedback_rows": len(feedback_df)})
                        mlflow.log_metrics(
                            {k:v for k,v in new_metrics.items()
                             if isinstance(v,(int,float))})
                except Exception:
                    pass
            else:
                print(f"\n  [→] Not promoted (delta={delta:+.4f} < {min_improvement})")

        except Exception as e:
            import traceback
            print(f"\n  [!] Cycle {cycle} error: {e}")
            traceback.print_exc()

        print(f"\n  [→] Sleeping {interval_mins} min...")
        time.sleep(interval_mins * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval",      type=int,   default=30)
    parser.add_argument("--batch",         type=int,   default=20_000)
    parser.add_argument("--min-improve",   type=float, default=0.001)
    parser.add_argument("--ieee-rows",     type=int,   default=80_000)
    args = parser.parse_args()
    run(interval_mins     = args.interval,
        batch_size        = args.batch,
        min_improvement   = args.min_improve,
        ieee_sample_size  = args.ieee_rows)
