"""
streamlit_app/app.py  — FraudShield Explorer
Interactive EDA, SHAP explainability, model comparison, and transaction replay.

Run:
  streamlit run streamlit_app/app.py
"""

import sys, json, importlib.util, joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in [ROOT, ROOT/"features", ROOT/"models"]:
    s = str(p); s not in sys.path and sys.path.insert(0, s)

def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT/rel)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod; spec.loader.exec_module(mod); return mod

fe = _load("feature_engineering", "features/feature_engineering.py")

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FraudShield Explorer",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  .main { background: #0a0e1a; }
  .stMetric { background: #111827; border-radius: 10px; padding: 12px; }
  .fraud-badge { background: #450a0a; color: #fca5a5; padding: 3px 10px;
                 border-radius: 6px; font-size: 12px; font-weight: 600; }
  .safe-badge  { background: #052e16; color: #86efac; padding: 3px 10px;
                 border-radius: 6px; font-size: 12px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ── Load models ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    MODELS_DIR = ROOT / "models" / "saved"
    try:
        xgb  = joblib.load(MODELS_DIR / "xgb_model.pkl")
        lgbm = joblib.load(MODELS_DIR / "lgbm_model.pkl")
        cols = joblib.load(MODELS_DIR / "feature_cols.pkl")
        metrics = json.loads((MODELS_DIR / "metrics.json").read_text())
        return xgb, lgbm, cols, metrics, True
    except Exception as e:
        return None, None, None, {}, False

xgb_model, lgbm_model, feature_cols, metrics_data, models_ok = load_models()

@st.cache_data
def load_data():
    p = ROOT / "data" / "generated" / "synthetic_transactions.csv"
    if p.exists():
        df = pd.read_csv(p)
        return fe.engineer_features(df)
    return pd.DataFrame()

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.shields.io/badge/FraudShield-v2.0-6366f1?style=flat-square")
    st.markdown("### Navigation")
    page = st.radio("", ["📊 EDA", "🔍 Transaction Scorer", "🧠 SHAP Explainer",
                         "📈 Model Metrics", "🔄 Replay Simulation"])
    st.markdown("---")
    if models_ok:
        st.success("✓ Models loaded")
    else:
        st.error("Models not found\nRun training pipeline first")

st.title("🛡️ FraudShield Explorer")
st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
if "📊 EDA" in page:
    st.header("Exploratory Data Analysis")
    df = load_data()
    if df.empty:
        st.warning("No data found. Run `python pipeline/run_all.py --no-api --skip-download` first.")
    else:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Transactions", f"{len(df):,}")
        col2.metric("Fraud Cases", f"{df['is_fraud'].sum():,}")
        col3.metric("Fraud Rate", f"{100*df['is_fraud'].mean():.2f}%")
        col4.metric("Avg Amount", f"${df['amount'].mean():,.0f}")

        st.markdown("### Fraud by Transaction Type")
        if "type" in df.columns:
            type_stats = df.groupby("type")["is_fraud"].agg(["sum","count","mean"]).reset_index()
            type_stats.columns = ["Type","Fraud Count","Total","Fraud Rate"]
            type_stats["Fraud Rate"] = (type_stats["Fraud Rate"]*100).round(2).astype(str) + "%"
            st.dataframe(type_stats, use_container_width=True)

        st.markdown("### Amount Distribution by Label")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4), facecolor="#111827")
        for ax in [ax1, ax2]:
            ax.set_facecolor("#1e293b")
            for spine in ax.spines.values(): spine.set_color("#334155")
            ax.tick_params(colors="#94a3b8")
        legit = df[df["is_fraud"]==0]["amount"].clip(upper=5000)
        fraud = df[df["is_fraud"]==1]["amount"].clip(upper=5000)
        ax1.hist(legit, bins=50, color="#6366f1", alpha=0.7, label="Legit")
        ax1.hist(fraud, bins=50, color="#ef4444", alpha=0.7, label="Fraud")
        ax1.set_title("Amount distribution", color="#e2e8f0")
        ax1.legend()
        ax2.boxplot([legit, fraud], labels=["Legit","Fraud"],
                    patch_artist=True, boxprops=dict(facecolor="#334155",color="#6366f1"))
        ax2.set_title("Amount boxplot", color="#e2e8f0")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
elif "🔍 Transaction Scorer" in page:
    st.header("Score a Transaction")
    if not models_ok:
        st.error("Models not loaded. Run training pipeline first.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            amount       = st.number_input("Amount ($)", 1.0, 100000.0, 5000.0)
            txn_type     = st.selectbox("Type", ["TRANSFER","CASH_OUT","PAYMENT","DEBIT","CASH_IN"])
            old_bal      = st.number_input("Sender old balance", 0.0, 100000.0, 5000.0)
            new_bal      = st.number_input("Sender new balance", 0.0, 100000.0, 0.0)
            credit_limit = st.number_input("Credit limit", 1000.0, 100000.0, 10000.0)
        with col2:
            merchant_cat = st.selectbox("Merchant category",
                ["grocery","electronics","travel","atm","gambling","online_retail","restaurant"])
            device       = st.selectbox("Device", ["mobile","desktop","tablet","pos_terminal","atm"])
            ip_mismatch  = st.checkbox("IP country mismatch")
            ip_proxy     = st.checkbox("IP proxy detected")
            new_device   = st.checkbox("New device")
            vel          = st.slider("Transactions in last hour", 1, 25, 2)

        if st.button("🔍 Score Transaction", type="primary"):
            row = {"step":0,"type":txn_type,"amount":amount,"customer_id":"test",
                   "old_balance_orig":old_bal,"new_balance_orig":new_bal,
                   "old_balance_dest":0,"new_balance_dest":amount,
                   "merchant_category":merchant_cat,"device_type":device,
                   "ip_country_mismatch":ip_mismatch,"ip_proxy":ip_proxy,
                   "new_device":new_device,"txn_count_1h":vel,"credit_limit":credit_limit,
                   "is_fraud":0}
            df_row = fe.engineer_features(pd.DataFrame([row]))
            for col in feature_cols:
                if col not in df_row.columns: df_row[col] = 0
            X = df_row[feature_cols]

            xgb_p  = float(xgb_model.predict_proba(X)[0,1])
            lgbm_p = float(lgbm_model.predict_proba(X)[0,1])
            ens    = (xgb_p + lgbm_p) / 2

            risk = "CRITICAL" if ens>=0.8 else "HIGH" if ens>=0.5 else "MEDIUM" if ens>=0.2 else "LOW"
            color = {"LOW":"#22c55e","MEDIUM":"#f59e0b","HIGH":"#f97316","CRITICAL":"#ef4444"}[risk]

            st.markdown("---")
            c1,c2,c3,c4 = st.columns(4)
            c1.metric("Ensemble Score", f"{ens:.4f}")
            c2.metric("XGBoost",        f"{xgb_p:.4f}")
            c3.metric("LightGBM",       f"{lgbm_p:.4f}")
            c4.metric("Risk Level",     risk)

            st.markdown(f"""
            <div style='text-align:center;padding:20px;background:#111827;
                        border:2px solid {color};border-radius:12px;margin-top:16px'>
              <div style='font-size:36px;font-weight:700;color:{color}'>{ens:.1%}</div>
              <div style='color:{color};font-size:18px;margin-top:4px'>Fraud Probability — {risk}</div>
            </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
elif "🧠 SHAP Explainer" in page:
    st.header("SHAP Feature Importance")
    if not models_ok:
        st.error("Models not loaded.")
    else:
        try:
            import shap
            shap_path = ROOT / "models" / "saved" / "shap_summary.png"
            if shap_path.exists():
                st.image(str(shap_path), caption="SHAP summary plot — XGBoost model", use_container_width=True)
            else:
                st.info("SHAP plot not found. Re-run training to generate it.")

            st.markdown("### Top Feature Importances")
            imp = dict(zip(feature_cols, xgb_model.feature_importances_))
            top = sorted(imp.items(), key=lambda x: x[1], reverse=True)[:15]
            df_imp = pd.DataFrame(top, columns=["Feature","Importance"])
            st.bar_chart(df_imp.set_index("Feature"))

        except ImportError:
            st.warning("Install shap: `pip install shap`")

# ═══════════════════════════════════════════════════════════════════════════════
elif "📈 Model Metrics" in page:
    st.header("Model Performance Metrics")
    if not metrics_data:
        st.error("No metrics found. Run training pipeline.")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("Ensemble AUC-ROC", metrics_data.get("ensemble_auc_roc","—"))
        col2.metric("Ensemble AUC-PR",  metrics_data.get("ensemble_auc_pr","—"))
        col3.metric("Ensemble F1",      metrics_data.get("ensemble_f1","—"))
        st.markdown("### All Metrics")
        st.json(metrics_data)

        try:
            import mlflow
            st.markdown("---")
            st.info("📊 Full experiment tracking at [MLflow UI](http://localhost:5000)")
        except ImportError:
            pass

# ═══════════════════════════════════════════════════════════════════════════════
elif "🔄 Replay Simulation" in page:
    st.header("Transaction Replay Simulation")
    df = load_data()
    if df.empty:
        st.warning("No data. Run the pipeline first.")
    else:
        st.markdown("Sample fraud transactions from the dataset and score them live.")
        n    = st.slider("Number of transactions to replay", 10, 500, 100)
        seed = st.number_input("Random seed", 0, 9999, 42)

        if st.button("▶ Run Replay", type="primary"):
            sample = df.sample(n=min(n,len(df)), random_state=int(seed))
            results = []
            bar = st.progress(0, text="Scoring...")

            for i, (_, row) in enumerate(sample.iterrows()):
                for col in feature_cols:
                    if col not in row.index: row[col] = 0
                X = pd.DataFrame([row[feature_cols]])
                xp = float(xgb_model.predict_proba(X)[0,1])
                lp = float(lgbm_model.predict_proba(X)[0,1])
                ep = (xp+lp)/2
                results.append({
                    "amount": row.get("amount",0),
                    "type": row.get("type","—"),
                    "actual_fraud": int(row.get("is_fraud",0)),
                    "predicted_prob": round(ep,4),
                    "predicted_fraud": int(ep>=0.5),
                    "correct": int(row.get("is_fraud",0)) == int(ep>=0.5),
                })
                bar.progress((i+1)/len(sample), text=f"Scored {i+1}/{len(sample)}")

            df_res = pd.DataFrame(results)
            acc = df_res["correct"].mean()
            tp  = ((df_res["actual_fraud"]==1) & (df_res["predicted_fraud"]==1)).sum()
            fp  = ((df_res["actual_fraud"]==0) & (df_res["predicted_fraud"]==1)).sum()
            fn  = ((df_res["actual_fraud"]==1) & (df_res["predicted_fraud"]==0)).sum()

            c1,c2,c3,c4 = st.columns(4)
            c1.metric("Accuracy",        f"{acc:.1%}")
            c2.metric("True Positives",  tp)
            c3.metric("False Positives", fp)
            c4.metric("False Negatives", fn)
            st.dataframe(df_res.head(50), use_container_width=True)
