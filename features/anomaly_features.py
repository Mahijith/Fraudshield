"""
features/anomaly_features.py  — FraudShield
Unsupervised anomaly detection layer.

Why this matters:
  Supervised models (XGBoost/LGBM) only catch fraud patterns they've SEEN before.
  New fraud patterns (zero-day fraud) bypass them completely.
  Isolation Forest + Autoencoder catch ANYTHING statistically anomalous —
  even brand new attack vectors the model was never trained on.

  Production systems at Mastercard and JPMorgan use this exact two-layer approach:
    Layer 1: Supervised model (known patterns)
    Layer 2: Anomaly detector (novel patterns)
    Final score: weighted combination of both

Features generated:
  - isolation_forest_score   (anomaly score from Isolation Forest)
  - isolation_forest_flag    (1 = anomaly, 0 = normal)
  - reconstruction_error     (autoencoder reconstruction loss)
  - anomaly_ensemble_score   (combined anomaly signal)
"""

import sys, importlib.util, joblib, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent

ANOMALY_DIR = ROOT / "models" / "saved"


def train_isolation_forest(X: pd.DataFrame,
                            contamination: float = 0.035) -> Pipeline:
    """
    Train Isolation Forest on clean (legit) transactions.
    contamination = expected fraud rate (3.5% for IEEE-CIS)
    """
    print(f"[+] Training Isolation Forest (contamination={contamination})...")
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("iso",    IsolationForest(
            n_estimators=200,
            contamination=contamination,
            max_samples="auto",
            random_state=42,
            n_jobs=-1,
        ))
    ])
    pipe.fit(X)
    print("[✓] Isolation Forest trained")
    return pipe


def train_autoencoder(X: pd.DataFrame, epochs: int = 30):
    """
    Train a simple autoencoder for reconstruction-based anomaly detection.
    High reconstruction error = anomalous = likely fraud.
    Falls back gracefully if PyTorch not available.
    """
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X.fillna(0))
        n_features = X_scaled.shape[1]

        class Autoencoder(nn.Module):
            def __init__(self, n_in):
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Linear(n_in, 128), nn.ReLU(), nn.Dropout(0.2),
                    nn.Linear(128, 64),  nn.ReLU(), nn.Dropout(0.2),
                    nn.Linear(64,  32),  nn.ReLU(),
                )
                self.decoder = nn.Sequential(
                    nn.Linear(32,  64),  nn.ReLU(),
                    nn.Linear(64,  128), nn.ReLU(),
                    nn.Linear(128, n_in),
                )
            def forward(self, x):
                return self.decoder(self.encoder(x))

        tensor = torch.FloatTensor(X_scaled)
        loader = DataLoader(TensorDataset(tensor, tensor),
                           batch_size=1024, shuffle=True)

        model     = Autoencoder(n_features)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()

        print(f"[+] Training Autoencoder ({epochs} epochs)...")
        model.train()
        for epoch in range(epochs):
            total_loss = 0
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                out  = model(batch_x)
                loss = criterion(out, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            if (epoch+1) % 10 == 0:
                print(f"    Epoch {epoch+1}/{epochs} loss={total_loss/len(loader):.4f}")

        print("[✓] Autoencoder trained")
        return model, scaler, True

    except ImportError:
        print("[!] PyTorch not available — autoencoder disabled")
        print("    Install with: pip install torch")
        return None, None, False


def get_isolation_scores(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Return anomaly scores. More negative = more anomalous."""
    scores = pipe.named_steps["iso"].score_samples(
        pipe.named_steps["scaler"].transform(X.fillna(0))
    )
    # Normalize to [0, 1] where 1 = most anomalous
    normalized = 1 - (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
    return normalized


def get_reconstruction_errors(model, scaler, X: pd.DataFrame) -> np.ndarray:
    """Return per-sample reconstruction error from autoencoder."""
    try:
        import torch
        X_scaled = scaler.transform(X.fillna(0))
        tensor   = torch.FloatTensor(X_scaled)
        model.eval()
        with torch.no_grad():
            recon = model(tensor).numpy()
        errors = np.mean((X_scaled - recon) ** 2, axis=1)
        # Normalize to [0, 1]
        normalized = (errors - errors.min()) / (errors.max() - errors.min() + 1e-8)
        return normalized
    except Exception:
        return np.zeros(len(X))


def add_anomaly_features(df: pd.DataFrame,
                          feature_cols: list,
                          iso_pipe: Pipeline = None,
                          ae_model=None,
                          ae_scaler=None) -> pd.DataFrame:
    """
    Add anomaly detection features to dataframe.
    Loads saved models from disk if not provided.
    """
    df = df.copy()

    # Try loading from disk if not provided
    if iso_pipe is None:
        iso_path = ANOMALY_DIR / "isolation_forest.pkl"
        if iso_path.exists():
            iso_pipe = joblib.load(iso_path)

    X = df[feature_cols].fillna(0)

    if iso_pipe is not None:
        scores = get_isolation_scores(iso_pipe, X)
        df["isolation_forest_score"] = scores
        df["isolation_forest_flag"]  = (scores > 0.6).astype(int)
    else:
        df["isolation_forest_score"] = 0.0
        df["isolation_forest_flag"]  = 0

    if ae_model is not None and ae_scaler is not None:
        errors = get_reconstruction_errors(ae_model, ae_scaler, X)
        df["reconstruction_error"] = errors
    else:
        df["reconstruction_error"] = 0.0

    # Combined anomaly signal
    df["anomaly_ensemble_score"] = (
        df["isolation_forest_score"] * 0.6 +
        df["reconstruction_error"]   * 0.4
    )
    df["is_anomaly"] = (df["anomaly_ensemble_score"] > 0.5).astype(int)

    return df


def train_and_save_anomaly_models(X_train: pd.DataFrame,
                                   contamination: float = 0.035,
                                   train_ae: bool = False):
    """
    Train and persist anomaly detection models.
    Call this after the main supervised training.
    """
    print("\n" + "="*50)
    print("  Training Anomaly Detection Layer")
    print("="*50)

    # Isolation Forest
    iso_pipe = train_isolation_forest(X_train, contamination=contamination)
    joblib.dump(iso_pipe, ANOMALY_DIR / "isolation_forest.pkl")
    print(f"[✓] Isolation Forest saved")

    # Autoencoder (optional — needs PyTorch)
    if train_ae:
        ae_model, ae_scaler, success = train_autoencoder(X_train, epochs=30)
        if success:
            import torch
            torch.save(ae_model.state_dict(), ANOMALY_DIR / "autoencoder.pt")
            joblib.dump(ae_scaler, ANOMALY_DIR / "ae_scaler.pkl")
            print(f"[✓] Autoencoder saved")

    return iso_pipe


if __name__ == "__main__":
    # Quick test with dummy data
    X = pd.DataFrame(np.random.randn(1000, 10),
                     columns=[f"f{i}" for i in range(10)])
    # Inject 35 anomalies
    X.iloc[:35] *= 10

    pipe = train_isolation_forest(X, contamination=0.035)
    scores = get_isolation_scores(pipe, X)
    print(f"Anomaly scores — mean={scores.mean():.3f} max={scores.max():.3f}")
    print(f"Flagged anomalies: {(scores>0.6).sum()} (expected ~35)")
