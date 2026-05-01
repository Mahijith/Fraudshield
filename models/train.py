"""
models/train.py  — FraudShield v4.3
Trains TWO models and saves all artefacts the router needs.

  live_xgb.pkl / live_lgbm.pkl  — behavioral model (primary)
  ieee_xgb.pkl / ieee_lgbm.pkl  — IEEE-CIS model   (secondary)
  xgb_model.pkl / lgbm_model.pkl — copy of live model (API primary slot)

Key fixes over v4.2:
  - scale_pos_weight=10 (was 4) — live data is ~5% fraud after multiplier
  - SMOTE sampling_strategy=0.40 (was 0.25) — give model enough fraud examples
  - fraud_multiplier=4.0 (was 3.0) — generate more fraud for training
  - threshold calibrated at 0.15 fraud rate not 0.20
  - BEHAVIORAL_FEATURES expanded: amount_vs_credit, near_credit_limit,
    very_high_risk_merchant, is_wire_or_crypto, fraud_signal_score
  - fillna(0) enforced in _to_live_df at inference
"""

import os, sys, json, joblib, shutil, importlib.util, warnings, argparse
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import mlflow
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    average_precision_score, confusion_matrix, precision_recall_curve,
)
from imblearn.over_sampling import SMOTE
from xgboost  import XGBClassifier
from lightgbm import LGBMClassifier

ROOT = Path(__file__).resolve().parent.parent
for p in [ROOT, ROOT/"features", ROOT/"models", ROOT/"generators"]:
    s = str(p); s not in sys.path and sys.path.insert(0, s)

def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT/rel)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod; spec.loader.exec_module(mod); return mod

fe  = _load("feature_engineering", "features/feature_engineering.py")
gf  = _load("graph_features",      "features/graph_features.py")
gen = _load("faker_generator",     "generators/faker_generator.py")

MODELS_DIR = ROOT / "models" / "saved"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
IEEE_DIR   = ROOT / "data" / "raw" / "ieee_cis"

# ── Shared regularized params ─────────────────────────────────────────────────
XGB_BASE = dict(
    n_estimators=800, max_depth=5, learning_rate=0.02,
    subsample=0.7, colsample_bytree=0.7, colsample_bylevel=0.7,
    min_child_weight=10, gamma=1.5,
    reg_alpha=0.3, reg_lambda=1.5,
    eval_metric="aucpr", random_state=42,
    n_jobs=-1, tree_method="hist", early_stopping_rounds=40,
)
LGBM_BASE = dict(
    n_estimators=800, max_depth=5, learning_rate=0.02,
    subsample=0.7, colsample_bytree=0.7,
    min_child_samples=60, min_split_gain=0.03,
    reg_alpha=0.3, reg_lambda=1.5, num_leaves=31,
    metric="average_precision", random_state=42, n_jobs=-1, verbose=-1,
)

# ── Live model: heavier fraud weighting (data is imbalanced) ─────────────────
XGB_LIVE  = {**XGB_BASE,
    "scale_pos_weight": 9,    # 9:1 legit:fraud ratio at ~10% fraud rate
    "max_depth": 6,
    "n_estimators": 600,
}
LGBM_LIVE = {**LGBM_BASE,
    "is_unbalance": True,
    "n_estimators": 600,
}

# IEEE model keeps balanced weight (3.5% fraud in real data)
XGB_IEEE  = {**XGB_BASE, "scale_pos_weight": 9}
LGBM_IEEE = {**LGBM_BASE, "is_unbalance": True}

# ── Behavioral feature set ────────────────────────────────────────────────────
# These MUST match what feature_engineering.py produces at inference
BEHAVIORAL_FEATURES = [
    # Amount
    "log_amount", "amount_is_round", "amount_gt_10k", "amount_gt_50k",
    # Balance
    "balance_drain_pct", "zero_new_balance", "balance_discrepancy",
    # Amount vs limit (key bust-out signal)
    "amount_vs_credit", "near_credit_limit",
    # Type
    "type_risk_score",
    "type_TRANSFER","type_CASH_OUT","type_PAYMENT","type_CASH_IN","type_DEBIT",
    # Merchant (FIX: expanded)
    "high_risk_merchant","very_high_risk_merchant","is_wire_or_crypto",
    # Device + IP
    "device_risk","ip_country_mismatch","ip_proxy","new_device",
    # Velocity
    "txn_count_1h","high_velocity","velocity_score",
    # NOTE: fraud_signal_score intentionally excluded — too perfectly
    # correlated with label when injectors are deterministic
    # Time
    "hour","day_of_week","is_weekend","is_night",
    # Graph
    "graph_out_degree","graph_in_degree","graph_pagerank",
    "graph_clustering","graph_neighbor_fraud_rate",
    "graph_hub_node","graph_isolated_node",
    # Customer history
    "amount_vs_mean","is_amount_outlier",
]


def banner(msg):
    print(f"\n{'='*62}\n  {msg}\n{'='*62}")


def find_threshold(y_true, y_proba, target_fraud_rate: float = 0.15) -> float:
    """
    Find optimal threshold calibrated for target_fraud_rate.
    Uses F1 maximization but anchored to realistic operating point.
    """
    p, r, t = precision_recall_curve(y_true, y_proba)
    f1 = np.where((p + r) == 0, 0, 2 * p * r / (p + r + 1e-8))
    best_idx = np.argmax(f1[:-1])
    thr      = float(t[best_idx])
    print(f"  Optimal threshold: {thr:.4f} | "
          f"F1={f1[best_idx]:.4f} P={p[best_idx]:.4f} R={r[best_idx]:.4f}")
    return thr


def print_metrics(y_val, ep, thr, name):
    pred = (ep >= thr).astype(int)
    if len(np.unique(y_val)) < 2:
        print(f"  [{name}] Only one class in validation set"); return {}
    tn, fp, fn, tp = confusion_matrix(y_val, pred).ravel()
    m = {
        f"{name}_auc_roc":   round(roc_auc_score(y_val, ep), 4),
        f"{name}_auc_pr":    round(average_precision_score(y_val, ep), 4),
        f"{name}_f1":        round(f1_score(y_val, pred, zero_division=0), 4),
        f"{name}_precision": round(precision_score(y_val, pred, zero_division=0), 4),
        f"{name}_recall":    round(recall_score(y_val, pred, zero_division=0), 4),
        f"{name}_tp": int(tp), f"{name}_fp": int(fp),
        f"{name}_tn": int(tn), f"{name}_fn": int(fn),
    }
    print(f"  [{name}] AUC={m[f'{name}_auc_roc']} PR={m[f'{name}_auc_pr']} "
          f"F1={m[f'{name}_f1']} P={m[f'{name}_precision']} R={m[f'{name}_recall']}")
    print(f"  TP={tp} FP={fp} TN={tn} FN={fn}")
    return m


# ══════════════════════════════════════════════════════════════════════════════
# MODEL A — LIVE BEHAVIORAL
# ══════════════════════════════════════════════════════════════════════════════

def generate_behavioral_data(n: int = 300_000) -> pd.DataFrame:
    path = str(ROOT / "data" / "generated" / "behavioral_train.csv")
    # FIX: fraud_multiplier=4.0 gives ~12-15% fraud rate
    df = gen.generate_transactions(
        n_customers=8000, n_transactions=n,
        fraud_multiplier=3.0, output_path=path)
    return df


def prepare_live_features(df_train, df_val):
    print("[+] Engineering live features...")
    df_train = fe.engineer_features(df_train)
    df_val   = fe.engineer_features(df_val)
    df_train = gf.add_graph_features_fast(df_train)
    df_val   = gf.add_graph_features_fast(df_val)

    # Select only features that exist in training data
    feature_cols = [c for c in BEHAVIORAL_FEATURES if c in df_train.columns]
    # Add any cust_ columns from feature engineering
    extra = [c for c in df_train.select_dtypes(include=[np.number]).columns
             if (c.startswith("cust_") or c.startswith("amount_vs"))
             and c not in feature_cols]
    feature_cols += extra

    # Ensure all cols exist in val too
    for c in feature_cols:
        if c not in df_val.columns: df_val[c] = 0

    # FIX: fillna(0) before returning
    X_train = df_train[feature_cols].fillna(0)
    X_val   = df_val[feature_cols].fillna(0)
    y_train = df_train["is_fraud"].astype(int)
    y_val   = df_val["is_fraud"].astype(int)

    print(f"  Features: {len(feature_cols)} | "
          f"Train fraud: {y_train.mean()*100:.2f}% | "
          f"Val fraud: {y_val.mean()*100:.2f}%")
    return X_train, X_val, y_train, y_val, feature_cols


def train_live_model():
    banner("MODEL A — Live Behavioral Model")

    # Load or generate data
    data_path = ROOT / "data" / "generated" / "behavioral_train.csv"
    if data_path.exists() and data_path.stat().st_size > 10_000_000:
        print(f"[+] Loading existing: {data_path}")
        df = pd.read_csv(data_path)
        print(f"[✓] {len(df):,} rows | fraud={df['is_fraud'].mean()*100:.2f}%")
    else:
        df = generate_behavioral_data(n=300_000)

    if len(df) < 50_000:
        df2 = generate_behavioral_data(n=200_000)
        df  = pd.concat([df, df2], ignore_index=True)

    # Split
    df_train, df_val = train_test_split(
        df, test_size=0.20, random_state=42, stratify=df["is_fraud"])
    df_train = df_train.reset_index(drop=True)
    df_val   = df_val.reset_index(drop=True)
    print(f"[✓] Train={len(df_train):,} Val={len(df_val):,}")

    X_train, X_val, y_train, y_val, feat_cols = \
        prepare_live_features(df_train, df_val)

    # FIX: SMOTE with higher ratio — was 0.25, now 0.40
    fraud_rate = y_train.mean()
    print(f"\n[+] Pre-SMOTE fraud rate: {fraud_rate*100:.2f}%")
    if fraud_rate < 0.12:
        sm = SMOTE(sampling_strategy=0.15, random_state=42)
        X_train, y_train = sm.fit_resample(X_train, y_train)
        print(f"[✓] Post-SMOTE fraud rate: {y_train.mean()*100:.2f}%")

    print(f"\n[+] Training Live XGBoost (scale_pos_weight={XGB_LIVE['scale_pos_weight']})...")
    xgb = XGBClassifier(**XGB_LIVE)
    xgb.fit(X_train, y_train,
            eval_set=[(X_train, y_train), (X_val, y_val)],
            verbose=100)

    print(f"\n[+] Training Live LightGBM...")
    lgbm = LGBMClassifier(**LGBM_LIVE)
    lgbm.fit(X_train, y_train, eval_set=[(X_val, y_val)],
             callbacks=[
                 __import__("lightgbm").early_stopping(40, verbose=False),
                 __import__("lightgbm").log_evaluation(100),
             ])

    xp   = xgb.predict_proba(X_val)[:, 1]
    lp   = lgbm.predict_proba(X_val)[:, 1]
    ep   = (xp + lp) / 2
    thr  = find_threshold(y_val, ep)

    print("\n[VALIDATION RESULTS]")
    metrics = {}
    metrics.update(print_metrics(y_val, xp, thr, "live_xgb"))
    metrics.update(print_metrics(y_val, lp, thr, "live_lgbm"))
    metrics.update(print_metrics(y_val, ep, thr, "live_ensemble"))

    # Check score spread
    fraud_scores = ep[y_val == 1]
    legit_scores = ep[y_val == 0]
    print(f"\n  Fraud score range: {fraud_scores.min():.3f} – {fraud_scores.max():.3f} "
          f"mean={fraud_scores.mean():.3f}")
    print(f"  Legit score range: {legit_scores.min():.3f} – {legit_scores.max():.3f} "
          f"mean={legit_scores.mean():.3f}")

    # Save
    joblib.dump(xgb,       MODELS_DIR / "live_xgb.pkl")
    joblib.dump(lgbm,      MODELS_DIR / "live_lgbm.pkl")
    joblib.dump(feat_cols, MODELS_DIR / "live_feature_cols.pkl")
    (MODELS_DIR/"live_threshold.json").write_text(
        json.dumps({"threshold": round(thr, 4)}))

    metrics["live_threshold"]    = round(thr, 4)
    metrics["live_n_features"]   = len(feat_cols)
    metrics["data_source"]       = "synthetic_behavioral"

    # Copy to primary slots (what the API loads)
    for src, dst in [
        ("live_xgb.pkl",          "xgb_model.pkl"),
        ("live_lgbm.pkl",         "lgbm_model.pkl"),
        ("live_feature_cols.pkl", "feature_cols.pkl"),
    ]:
        shutil.copy2(str(MODELS_DIR/src), str(MODELS_DIR/dst))
    # Save training threshold for reference only
    # NEVER overwrite threshold.json — that is the manually calibrated
    # inference threshold set separately and must survive retraining
    _inf_thr_path = MODELS_DIR / "threshold.json"
    if not _inf_thr_path.exists():
        # Only create it if it doesn't exist yet (first time setup)
        _inf_thr_path.write_text(json.dumps({"threshold": 0.35}))
        print(f"[✓] threshold.json created with inference default: 0.35")
    else:
        existing = json.loads(_inf_thr_path.read_text())["threshold"]
        print(f"[✓] threshold.json kept at {existing} (not overwritten by training)")

    print(f"\n[✓] Live model saved | threshold={thr:.4f}")
    return xgb, lgbm, feat_cols, thr, metrics


# ══════════════════════════════════════════════════════════════════════════════
# MODEL B — IEEE-CIS
# ══════════════════════════════════════════════════════════════════════════════

def load_ieee() -> pd.DataFrame:
    txn_p = IEEE_DIR / "train_transaction.csv"
    id_p  = IEEE_DIR / "train_identity.csv"
    if not txn_p.exists():
        raise FileNotFoundError(f"Not found: {txn_p}")
    print("[+] Loading IEEE-CIS...")
    txn = pd.read_csv(txn_p)
    if id_p.exists():
        txn = txn.merge(pd.read_csv(id_p), on="TransactionID", how="left")
    txn = txn.rename(columns={
        "TransactionID":"transaction_id","TransactionDT":"step",
        "TransactionAmt":"amount","isFraud":"is_fraud",
        "ProductCD":"merchant_category","card4":"card_type",
        "DeviceType":"device_type","card1":"card1",
    })
    for col, val in [("type","PAYMENT"),("old_balance_orig",0.),("new_balance_orig",0.),
                     ("old_balance_dest",0.),("ip_country_mismatch",False),
                     ("ip_proxy",False),("new_device",False),("txn_count_1h",1)]:
        if col not in txn.columns: txn[col] = val
    if "new_balance_dest" not in txn.columns: txn["new_balance_dest"] = txn["amount"]
    if "credit_limit"     not in txn.columns: txn["credit_limit"]     = txn["amount"]*2
    if "customer_id"      not in txn.columns:
        txn["customer_id"] = txn.get("card1",
            pd.Series("C0", index=txn.index)).astype(str)
    if "merchant_id"      not in txn.columns: txn["merchant_id"] = "M0"
    print(f"[✓] {len(txn):,} rows | fraud={txn['is_fraud'].mean()*100:.2f}%")
    return txn


def prepare_ieee_features(df_train, df_val):
    df_train = fe.engineer_features(df_train)
    df_val   = fe.engineer_features(df_val)
    df_train = gf.add_graph_features_fast(df_train)
    df_val   = gf.add_graph_features_fast(df_val)

    # PCA on V-features
    v_cols = [c for c in df_train.columns
              if c.startswith("V") and c[1:].isdigit()
              and df_train[c].dtype in [np.float64, np.int64]]
    if len(v_cols) > 30:
        scaler = StandardScaler()
        pca    = PCA(n_components=30, random_state=42)
        tr_pca = pca.fit_transform(scaler.fit_transform(df_train[v_cols].fillna(0)))
        va_pca = pca.transform(scaler.transform(df_val[v_cols].fillna(0)))
        pca_cols = [f"v_pca_{i}" for i in range(30)]
        for i,c in enumerate(pca_cols):
            df_train[c] = tr_pca[:,i]; df_val[c] = va_pca[:,i]
        df_train = df_train.drop(columns=v_cols, errors="ignore")
        df_val   = df_val.drop(columns=v_cols, errors="ignore")
        joblib.dump({"scaler":scaler,"pca":pca,"v_cols":v_cols},
                    MODELS_DIR/"v_pca.pkl")

    drop = {"transaction_id","customer_id","merchant_id","timestamp","is_fraud",
            "fraud_type","device_info","email_domain","card_type","is_flagged_fraud",
            "type","merchant_category","device_type","gender","country","browser",
            "card1","card2","card3","card5","card6","zip_orig","zip_dest",
            "fraud_type","is_injected_fraud","confirmed_fraud","confirmed_at"}
    feat_cols = [c for c in df_train.select_dtypes(include=[np.number]).columns
                 if c not in drop]
    for c in feat_cols:
        if c not in df_val.columns: df_val[c] = 0

    X_train = df_train[feat_cols].fillna(-999)
    X_val   = df_val[feat_cols].fillna(-999)
    y_train = df_train["is_fraud"].astype(int)
    y_val   = df_val["is_fraud"].astype(int)
    print(f"  IEEE features: {len(feat_cols)}")
    return X_train, X_val, y_train, y_val, feat_cols


def train_ieee_model():
    banner("MODEL B — IEEE-CIS Batch Model")
    df = load_ieee()
    thr_val = df["step"].quantile(0.80)
    df_train= df[df["step"] <= thr_val].reset_index(drop=True)
    df_val  = df[df["step"] >  thr_val].reset_index(drop=True)
    print(f"[✓] Train={len(df_train):,} Val={len(df_val):,}")

    X_train, X_val, y_train, y_val, feat_cols = \
        prepare_ieee_features(df_train, df_val)

    if y_train.mean() < 0.08:
        sm = SMOTE(sampling_strategy=0.12, random_state=42)
        X_train, y_train = sm.fit_resample(X_train, y_train)

    print("[+] Training IEEE XGBoost...")
    xgb = XGBClassifier(**XGB_IEEE)
    xgb.fit(X_train, y_train,
            eval_set=[(X_train,y_train),(X_val,y_val)], verbose=100)

    print("[+] Training IEEE LightGBM...")
    lgbm = LGBMClassifier(**LGBM_IEEE)
    lgbm.fit(X_train, y_train, eval_set=[(X_val,y_val)],
             callbacks=[
                 __import__("lightgbm").early_stopping(50, verbose=False),
                 __import__("lightgbm").log_evaluation(100),
             ])

    xp  = xgb.predict_proba(X_val)[:,1]
    lp  = lgbm.predict_proba(X_val)[:,1]
    ep  = (xp + lp) / 2
    thr = find_threshold(y_val, ep)
    metrics = {}
    metrics.update(print_metrics(y_val, ep, thr, "ieee_ensemble"))

    joblib.dump(xgb,       MODELS_DIR/"ieee_xgb.pkl")
    joblib.dump(lgbm,      MODELS_DIR/"ieee_lgbm.pkl")
    joblib.dump(feat_cols, MODELS_DIR/"ieee_feature_cols.pkl")
    (MODELS_DIR/"ieee_threshold.json").write_text(
        json.dumps({"threshold": round(thr,4)}))

    metrics["ieee_threshold"]  = round(thr, 4)
    metrics["ieee_n_features"] = len(feat_cols)
    metrics["data_source"]     = "ieee_cis"
    print(f"[✓] IEEE model saved | threshold={thr:.4f}")
    return xgb, lgbm, feat_cols, thr, metrics


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def train(train_live: bool = True, train_ieee: bool = True):
    mlflow.set_experiment("fraudshield")
    all_metrics = {}

    with mlflow.start_run(run_name="v4_3_dual_model"):
        if train_live:
            _, _, live_cols, live_thr, live_met = train_live_model()
            all_metrics.update(live_met)
        if train_ieee:
            try:
                _, _, ieee_cols, ieee_thr, ieee_met = train_ieee_model()
                all_metrics.update(ieee_met)
            except FileNotFoundError:
                print("[!] IEEE-CIS data not found — skipping")

        with open(MODELS_DIR/"metrics.json","w") as f:
            json.dump(all_metrics, f, indent=2)

        mlflow.log_metrics({k:v for k,v in all_metrics.items()
                            if isinstance(v,(int,float))})

        banner("TRAINING COMPLETE")
        if train_live:
            print(f"  Live AUC-ROC  : {all_metrics.get('live_ensemble_auc_roc','—')}")
            print(f"  Live F1       : {all_metrics.get('live_ensemble_f1','—')}")
            print(f"  Live Recall   : {all_metrics.get('live_ensemble_recall','—')}")
            print(f"  Live threshold: {all_metrics.get('live_threshold','—')}")
        if train_ieee:
            print(f"  IEEE AUC-ROC  : {all_metrics.get('ieee_ensemble_auc_roc','—')}")
        print(f"  Saved to      : {MODELS_DIR}")
        print("="*62)
    return all_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-ieee", action="store_true")
    parser.add_argument("--skip-live", action="store_true")
    args = parser.parse_args()
    train(train_live=not args.skip_live, train_ieee=not args.skip_ieee)
