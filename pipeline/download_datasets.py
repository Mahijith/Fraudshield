"""
generators/download_datasets.py
Automated download and normalization of all public fraud datasets.
Requires: pip install kaggle  +  ~/.kaggle/kaggle.json with your API key
"""

import os
import zipfile
import subprocess
import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

# ─── Dataset registry ──────────────────────────────────────────────────────────
DATASETS = {
    "paysim": {
        "type": "kaggle_dataset",
        "slug": "ealaxi/paysim1",
        "file": "PS_20174392719_1491204439457_log.csv",
        "url_manual": "https://www.kaggle.com/datasets/ealaxi/paysim1",
    },
    "ulb_creditcard": {
        "type": "kaggle_dataset",
        "slug": "mlg-ulb/creditcardfraud",
        "file": "creditcard.csv",
        "url_manual": "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud",
    },
    "banksim": {
        "type": "kaggle_dataset",
        "slug": "ntnu-testimon/banksim1",
        "file": "bs140513_032310.csv",
        "url_manual": "https://www.kaggle.com/datasets/ntnu-testimon/banksim1",
    },
    "ieee_cis": {
        "type": "kaggle_competition",
        "slug": "ieee-fraud-detection",
        "files": ["train_transaction.csv", "train_identity.csv"],
        "url_manual": "https://www.kaggle.com/competitions/ieee-fraud-detection/data",
    },
}


def download_kaggle_dataset(slug: str, dest: Path):
    """Download a Kaggle dataset using the Kaggle CLI."""
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", slug, "-p", str(dest), "--unzip"],
        check=True,
    )


def download_kaggle_competition(slug: str, dest: Path):
    """Download a Kaggle competition dataset."""
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["kaggle", "competitions", "download", "-c", slug, "-p", str(dest)],
        check=True,
    )
    # Unzip all downloaded zips
    for zf in dest.glob("*.zip"):
        with zipfile.ZipFile(zf, "r") as z:
            z.extractall(dest)
        zf.unlink()


# ─── Schema normalizers ────────────────────────────────────────────────────────

def normalize_paysim(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.rename(columns={
        "step": "step", "type": "type", "amount": "amount",
        "nameOrig": "customer_id", "oldbalanceOrg": "old_balance_orig",
        "newbalanceOrig": "new_balance_orig", "nameDest": "merchant_id",
        "oldbalanceDest": "old_balance_dest", "newbalanceDest": "new_balance_dest",
        "isFraud": "is_fraud", "isFlaggedFraud": "is_flagged_fraud"
    })


def normalize_ulb(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # V1-V28 are PCA-anonymized — keep as-is for model training
    return df.rename(columns={"Class": "is_fraud", "Amount": "amount", "Time": "step"})


def normalize_banksim(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.rename(columns={
        "step": "step", "customer": "customer_id", "amount": "amount",
        "merchant": "merchant_id", "category": "merchant_category", "fraud": "is_fraud"
    })


def normalize_ieee(txn_path: Path, id_path: Path) -> pd.DataFrame:
    txn = pd.read_csv(txn_path)
    identity = pd.read_csv(id_path)
    df = txn.merge(identity, on="TransactionID", how="left")
    return df.rename(columns={
        "TransactionID": "transaction_id",
        "TransactionDT": "step",
        "TransactionAmt": "amount",
        "isFraud": "is_fraud",
        "ProductCD": "merchant_category",
        "card4": "card_type",
        "DeviceType": "device_type",
        "DeviceInfo": "device_info",
    })


def download_all(skip_if_exists: bool = True):
    """Download all datasets. Set skip_if_exists=False to re-download."""
    for name, meta in DATASETS.items():
        dest = RAW_DIR / name
        print(f"\n[→] Processing dataset: {name}")

        # Check if already downloaded
        if skip_if_exists and dest.exists() and any(dest.iterdir()):
            print(f"    [✓] Already downloaded, skipping. (delete {dest} to re-download)")
            continue

        try:
            if meta["type"] == "kaggle_dataset":
                download_kaggle_dataset(meta["slug"], dest)
            elif meta["type"] == "kaggle_competition":
                download_kaggle_competition(meta["slug"], dest)
            print(f"    [✓] Downloaded {name}")
        except Exception as e:
            print(f"    [!] Failed to auto-download {name}: {e}")
            print(f"    [→] Manual download URL: {meta['url_manual']}")
            print(f"    [→] Place files in: {dest}/")


def load_normalized_datasets() -> dict:
    """Load and normalize all available datasets into a unified dict."""
    datasets = {}

    # PaySim
    paysim_file = RAW_DIR / "paysim" / "PS_20174392719_1491204439457_log.csv"
    if paysim_file.exists():
        datasets["paysim"] = normalize_paysim(paysim_file)
        print(f"[✓] PaySim: {len(datasets['paysim']):,} rows")

    # ULB
    ulb_file = RAW_DIR / "ulb_creditcard" / "creditcard.csv"
    if ulb_file.exists():
        datasets["ulb"] = normalize_ulb(ulb_file)
        print(f"[✓] ULB Credit Card: {len(datasets['ulb']):,} rows")

    # BankSim
    banksim_file = RAW_DIR / "banksim" / "bs140513_032310.csv"
    if banksim_file.exists():
        datasets["banksim"] = normalize_banksim(banksim_file)
        print(f"[✓] BankSim: {len(datasets['banksim']):,} rows")

    # IEEE-CIS
    ieee_txn = RAW_DIR / "ieee_cis" / "train_transaction.csv"
    ieee_id = RAW_DIR / "ieee_cis" / "train_identity.csv"
    if ieee_txn.exists():
        datasets["ieee_cis"] = normalize_ieee(ieee_txn, ieee_id)
        print(f"[✓] IEEE-CIS: {len(datasets['ieee_cis']):,} rows")

    return datasets


if __name__ == "__main__":
    # Step 1: Download everything
    download_all(skip_if_exists=True)

    # Step 2: Load + normalize
    datasets = load_normalized_datasets()
    for name, df in datasets.items():
        fraud_pct = 100 * df["is_fraud"].mean()
        print(f"  {name}: {len(df):,} rows | fraud={fraud_pct:.2f}%")
