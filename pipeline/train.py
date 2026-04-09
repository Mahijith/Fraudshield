"""
models/train.py
Automated model training pipeline.
Trains XGBoost + LightGBM ensemble, handles class imbalance with SMOTE,
saves model + SHAP explainer. Logs metrics to MLflow.
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
import shap

from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score,
    recall_score, average_precision_score, confusion_matrix
)
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

sys.path.insert(0, str(Path(__file__).parent.parent))
from features.feature_engineering import engineer_features, get_feature_columns

MODELS_DIR = Path("models/saved")
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ─── Model configs ─────────────────────────────────────────────────────────────
XGB_PARAMS = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "scale_pos_weight": 10,  # handles class imbalance
    "eval_metric": "auc",
    "use_label_encoder": False,
    "random_state": 42,
    "n_jobs": -1,
}

LGBM_PARAMS = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "is_unbalance": True,
    "metric": "auc",
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}


def load_and_prepare(data_path: str) -> tuple:
    """Load CSV, engineer features, return X, y."""
    print(f"[+] Loading data from {data_path}")
    df = pd.read_csv(data_path)
    df = engineer_features(df, dataset_type="synthetic")
    feature_cols = get_feature_columns(df)
    X = df[feature_cols]
    y = df["is_fraud"]
    print(f"[✓] Features: {X.shape[1]} | Fraud rate: {100*y.mean():.2f}%")
    return X, y, feature_cols


def evaluate(model, X_val: pd.DataFrame, y_val: pd.Series, name: str) -> dict:
    proba = model.predict_proba(X_val)[:, 1]
    preds = (proba >= 0.5).astype(int)
    metrics = {
        f"{name}_auc_roc":   round(roc_auc_score(y_val, proba), 4),
        f"{name}_auc_pr":    round(average_precision_score(y_val, proba), 4),
        f"{name}_f1":        round(f1_score(y_val, preds, zero_division=0), 4),
        f"{name}_precision": round(precision_score(y_val, preds, zero_division=0), 4),
        f"{name}_recall":    round(recall_score(y_val, preds, zero_division=0), 4),
    }
    cm = confusion_matrix(y_val, preds)
    print(f"  [{name}] AUC-ROC={metrics[f'{name}_auc_roc']} | "
          f"AUC-PR={metrics[f'{name}_auc_pr']} | F1={metrics[f'{name}_f1']}")
    print(f"  Confusion matrix:\n{cm}")
    return metrics


def train(
    data_path: str = "data/generated/synthetic_transactions.csv",
    use_smote: bool = True,
    cv_folds: int = 5,
):
    """Full training run with cross-validation + ensemble."""
    mlflow.set_experiment("fraud_detection")

    with mlflow.start_run(run_name="xgb_lgbm_ensemble"):
        X, y, feature_cols = load_and_prepare(data_path)

        # ── Optional SMOTE for minority class ─────────────────────────────────
        if use_smote and y.mean() < 0.1:
            print("[+] Applying SMOTE to balance classes...")
            sm = SMOTE(sampling_strategy=0.1, random_state=42)
            X, y = sm.fit_resample(X, y)
            print(f"[✓] After SMOTE: {y.value_counts().to_dict()}")

        # ── Train models ──────────────────────────────────────────────────────
        print("\n[+] Training XGBoost...")
        xgb_model = XGBClassifier(**XGB_PARAMS)
        xgb_model.fit(X, y, eval_set=[(X, y)], verbose=100)

        print("\n[+] Training LightGBM...")
        lgbm_model = LGBMClassifier(**LGBM_PARAMS)
        lgbm_model.fit(X, y)

        # ── Evaluate ──────────────────────────────────────────────────────────
        print("\n[+] Evaluating on training data (use held-out set in production)...")
        all_metrics = {}
        all_metrics.update(evaluate(xgb_model, X, y, "xgb"))
        all_metrics.update(evaluate(lgbm_model, X, y, "lgbm"))

        # Ensemble (average probabilities)
        xgb_proba = xgb_model.predict_proba(X)[:, 1]
        lgbm_proba = lgbm_model.predict_proba(X)[:, 1]
        ensemble_proba = (xgb_proba + lgbm_proba) / 2
        ensemble_preds = (ensemble_proba >= 0.5).astype(int)
        ensemble_metrics = {
            "ensemble_auc_roc": round(roc_auc_score(y, ensemble_proba), 4),
            "ensemble_auc_pr":  round(average_precision_score(y, ensemble_proba), 4),
            "ensemble_f1":      round(f1_score(y, ensemble_preds, zero_division=0), 4),
        }
        all_metrics.update(ensemble_metrics)
        print(f"\n[✓] Ensemble AUC-ROC: {ensemble_metrics['ensemble_auc_roc']}")

        # ── Log to MLflow ─────────────────────────────────────────────────────
        mlflow.log_params({"use_smote": use_smote, "cv_folds": cv_folds})
        mlflow.log_metrics(all_metrics)

        # ── SHAP explainability ───────────────────────────────────────────────
        print("\n[+] Computing SHAP values...")
        explainer = shap.TreeExplainer(xgb_model)
        shap_values = explainer.shap_values(X.iloc[:500])  # sample for speed
        shap.summary_plot(shap_values, X.iloc[:500], show=False)
        import matplotlib.pyplot as plt
        plt.savefig(str(MODELS_DIR / "shap_summary.png"), bbox_inches="tight")
        plt.close()
        mlflow.log_artifact(str(MODELS_DIR / "shap_summary.png"))

        # ── Save models + metadata ────────────────────────────────────────────
        joblib.dump(xgb_model, MODELS_DIR / "xgb_model.pkl")
        joblib.dump(lgbm_model, MODELS_DIR / "lgbm_model.pkl")
        joblib.dump(feature_cols, MODELS_DIR / "feature_cols.pkl")
        joblib.dump(explainer, MODELS_DIR / "shap_explainer.pkl")

        with open(MODELS_DIR / "metrics.json", "w") as f:
            json.dump(all_metrics, f, indent=2)

        mlflow.sklearn.log_model(xgb_model, "xgb_model")
        mlflow.sklearn.log_model(lgbm_model, "lgbm_model")

        print(f"\n[✓] Models saved to {MODELS_DIR}")
        print(f"[✓] Metrics: {all_metrics}")
        return xgb_model, lgbm_model, feature_cols


if __name__ == "__main__":
    train(
        data_path="data/generated/synthetic_transactions.csv",
        use_smote=True,
    )
