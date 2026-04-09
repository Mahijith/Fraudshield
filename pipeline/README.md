# 🔐 Industry-Level Transaction Fraud Detection Pipeline
> End-to-end automated pipeline: Data generation → Training → REST API serving

---

## 📦 Datasets (All Working Links)

| Dataset | Size | Fraud Rate | Best For | Download Link |
|---|---|---|---|---|
| **PaySim** | 6.3M rows | ~0.13% | Mobile money, TRANSFER/CASH_OUT fraud | https://www.kaggle.com/datasets/ealaxi/paysim1 |
| **IEEE-CIS (Vesta)** | 590K rows | 3.5% | E-commerce, device fingerprinting | https://www.kaggle.com/competitions/ieee-fraud-detection/data |
| **ULB Credit Card** | 284K rows | 0.17% | Benchmark / model validation | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud |
| **BankSim** | 594K rows | ~1.2% | Merchant categories, demographics | https://www.kaggle.com/datasets/ntnu-testimon/banksim1 |
| **Capital One Synthetic** | 786K rows | ~11% | E-commerce, geo-based fraud | https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml |
| **IBM AML Transactions** | 10M+ rows | configurable | Money laundering ring detection | https://github.com/IBM/AMLSim |

---

## 🔧 Data Generators (GitHub)

| Generator | Language | Output | Link |
|---|---|---|---|
| **Sparkov** | Python | CSV, credit card transactions, 4.5B rows possible | https://github.com/namebrandon/Sparkov_Data_Generation |
| **PaySim (Java)** | Java | Mobile money simulation | https://github.com/EdgarLopezPhD/PaySim |
| **AMLSim (IBM)** | Python + Java | AML transaction graphs | https://github.com/IBM/AMLSim |
| **GESS** | Python | Real-time ATM stream (UDP/JSON) | https://github.com/mapr-demos/gess |
| **Faker (Python)** | Python | Any schema, fully customizable | https://github.com/joke2k/faker |
| **SDV (Synthetic Data Vault)** | Python | Statistical clones of real data | https://github.com/sdv-dev/SDV |

---

## 🏗️ Project Architecture

```
fraud-detection-project/
├── data/
│   ├── raw/               # Downloaded datasets
│   ├── generated/         # F2/Sparkov/Faker outputs
│   └── processed/         # Feature-engineered data
├── generators/
│   ├── sparkov_runner.py  # Automated Sparkov execution
│   ├── faker_generator.py # Custom Faker transaction generator
│   └── combine_datasets.py
├── features/
│   ├── feature_engineering.py
│   └── feature_store.py
├── models/
│   ├── train.py           # XGBoost + LightGBM ensemble
│   ├── evaluate.py
│   └── saved/
├── api/
│   ├── main.py            # FastAPI fraud scoring endpoint
│   ├── schemas.py
│   └── Dockerfile
├── pipeline/
│   └── run_all.py         # Single command to run everything
├── requirements.txt
└── docker-compose.yml
```

---

## ⚡ Quick Start

```bash
# 1. Clone this project
git clone <your-repo>
cd fraud-detection-project

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download datasets via Kaggle API
kaggle datasets download -d ealaxi/paysim1
kaggle datasets download -d mlg-ulb/creditcardfraud
kaggle competitions download -c ieee-fraud-detection

# 4. Run full pipeline (generates data → trains → starts API)
python pipeline/run_all.py

# 5. API is live at http://localhost:8000
# Test it:
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"amount": 5000, "type": "TRANSFER", "oldbalanceOrg": 5000, "newbalanceOrig": 0}'
```
