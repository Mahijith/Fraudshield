"""
pipeline/run_all.py
Single command to run the entire fraud detection pipeline:
  1. Generate synthetic data (Faker)
  2. (Optional) Download real datasets from Kaggle
  3. Train models
  4. Launch FastAPI server

Usage:
  python pipeline\run_all.py                  # Full pipeline
  python pipeline\run_all.py --skip-download  # Skip Kaggle download
  python pipeline\run_all.py --no-api         # Train only, don't start API
  python pipeline\run_all.py --n-transactions 50000  # Quick test run
"""

import os
import sys
import time
import argparse
import subprocess
import importlib.util
from pathlib import Path

# ── Resolve project root (works whether you run from pipeline/ or root) ────────
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)

# Put root AND every subfolder on sys.path so all imports resolve
for p in [ROOT, ROOT/"generators", ROOT/"features", ROOT/"models", ROOT/"api"]:
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)


def _load_module(name: str, rel_path: str):
    """Load a module directly from its file path — bypasses all package issues."""
    abs_path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, abs_path)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def banner(msg: str):
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}")


# ── Steps ──────────────────────────────────────────────────────────────────────

def step1_generate_synthetic_data(n_transactions: int = 500_000):
    banner("STEP 1: Generating synthetic transaction data")
    (ROOT / "data" / "generated").mkdir(parents=True, exist_ok=True)

    gen = _load_module("faker_generator", "generators/faker_generator.py")
    gen.generate_transactions(
        n_customers=5_000,
        n_transactions=n_transactions,
        fraud_multiplier=1.5,
        output_path=str(ROOT / "data" / "generated" / "synthetic_transactions.csv"),
    )


def step2_download_real_datasets():
    banner("STEP 2: Downloading real datasets from Kaggle")

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print("[!] ~/.kaggle/kaggle.json not found.")
        print("    1. Go to https://www.kaggle.com/settings/account")
        print("    2. Click 'Create New Token' -> downloads kaggle.json")
        print(f"    3. Place it at: {Path.home() / '.kaggle' / 'kaggle.json'}")
        print("[->] Skipping real dataset download. Using synthetic data only.\n")
        return

    dl = _load_module("download_datasets", "generators/download_datasets.py")
    dl.download_all(skip_if_exists=True)
    datasets = dl.load_normalized_datasets()
    out_dir = ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in datasets.items():
        out = out_dir / f"{name}_normalized.csv"
        df.to_csv(out, index=False)
        print(f"[✓] Saved {name} -> {out}")


def step3_train_models():
    banner("STEP 3: Training fraud detection models")

    # Pre-load feature_engineering so train.py can find it
    _load_module("feature_engineering", "features/feature_engineering.py")

    trainer = _load_module("train", "models/train.py")
    trainer.train(
        data_path=str(ROOT / "data" / "generated" / "synthetic_transactions.csv"),
        use_smote=True,
    )


def step4_launch_api():
    banner("STEP 4: Launching FastAPI fraud detection server")
    print("[->] API starting at  http://localhost:8000")
    print("[->] Swagger docs at  http://localhost:8000/docs")
    print("[->] Press Ctrl+C to stop\n")
    subprocess.run(
        [sys.executable, "-m", "uvicorn", "api.main:app",
         "--host", "0.0.0.0", "--port", "8000", "--reload"],
        cwd=str(ROOT),
    )


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Fraud Detection Pipeline Runner")
    parser.add_argument("--skip-download",  action="store_true", help="Skip Kaggle download")
    parser.add_argument("--skip-generate",  action="store_true", help="Skip synthetic data generation")
    parser.add_argument("--skip-train",     action="store_true", help="Skip model training")
    parser.add_argument("--no-api",         action="store_true", help="Don't start API server")
    parser.add_argument("--n-transactions", type=int, default=500_000,
                        help="Transactions to generate (default: 500000, use 50000 for a quick test)")
    args = parser.parse_args()

    start = time.time()

    if not args.skip_generate:
        step1_generate_synthetic_data(n_transactions=args.n_transactions)

    if not args.skip_download:
        step2_download_real_datasets()

    if not args.skip_train:
        step3_train_models()

    elapsed = round(time.time() - start, 1)
    banner(f"Pipeline complete in {elapsed}s")

    if not args.no_api:
        step4_launch_api()


if __name__ == "__main__":
    main()
