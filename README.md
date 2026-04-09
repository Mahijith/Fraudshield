# 🛡️ FraudShield
### Industry-Grade Real-Time Transaction Fraud Detection Platform

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-2.0-009688)](https://fastapi.tiangolo.com)
[![Kafka](https://img.shields.io/badge/Apache_Kafka-7.5-231F20)](https://kafka.apache.org)
[![React](https://img.shields.io/badge/React-18-61DAFB)](https://react.dev)
[![MLflow](https://img.shields.io/badge/MLflow-tracked-blue)](https://mlflow.org)
[![Docker](https://img.shields.io/badge/Docker-compose-2496ED)](https://docker.com)

---

## What It Does

FraudShield is a production-ready fraud detection system that:

- Streams millions of synthetic transactions through **Apache Kafka**
- Scores every transaction in **<10ms** using an **XGBoost + LightGBM ensemble**
- Pushes **real-time fraud alerts** to a React dashboard via **WebSocket**
- Explains every prediction using **SHAP** (no black boxes)
- Tracks all experiments in **MLflow**
- Runs the entire stack with **one Docker Compose command**

---

## Architecture

```
Data Sources (Sparkov / PaySim / IEEE-CIS / Faker)
        ↓
Kafka Topic: transactions_raw
        ↓
Feature Engineering Pipeline (20+ features, SMOTE)
        ↓
XGBoost + LightGBM Ensemble  ←→  MLflow Experiment Tracking
        ↓
FastAPI Service (REST + WebSocket)
        ↓
React Dashboard  ·  Streamlit Explorer  ·  Kafka: transactions_scored
```

---

## Stack

| Layer | Technology |
|---|---|
| Data generation | Faker, Sparkov, PaySim, IBM AMLSim |
| Streaming | Apache Kafka + Zookeeper (Confluent) |
| ML models | XGBoost, LightGBM, SMOTE, SHAP |
| Experiment tracking | MLflow |
| API | FastAPI + Uvicorn + WebSocket |
| Dashboard | React 18 + Recharts |
| Explorer | Streamlit |
| Containerization | Docker Compose |

---

## Quick Start

### Option A — Without Docker (development)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models + generate data
python pipeline\run_all.py --skip-download --n-transactions 500000 --no-api

# 3. Start the API (REST + WebSocket)
cd C:\path\to\fraudshield
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# 4. Start Streamlit explorer
streamlit run streamlit_app/app.py

# 5. Start React dashboard
cd dashboard
npm install
npm start
```

### Option B — Full stack with Docker

```bash
# Requires: Docker Desktop running

# 1. Train models first (outside Docker)
python pipeline\run_all.py --skip-download --n-transactions 500000 --no-api

# 2. Launch entire stack
docker-compose up --build

# 3. (Optional) With Kafka streaming
docker-compose --profile streaming up
```

### Option C — Kafka streaming (advanced)

```bash
# Terminal 1: Start API
python -m uvicorn api.main:app --port 8000 --reload

# Terminal 2: Start consumer (scores Kafka messages)
python streaming/kafka_consumer.py

# Terminal 3: Start producer (streams transactions)
python streaming/kafka_producer.py --rate 20 --burst

# Terminal 4: Dashboard
cd dashboard && npm start
```

---

## Access Points

| Service | URL |
|---|---|
| React Dashboard | http://localhost:3000 |
| API Swagger UI | http://localhost:8000/docs |
| WebSocket stream | ws://localhost:8000/ws/stream |
| Streamlit Explorer | http://localhost:8501 |
| MLflow UI | http://localhost:5000 |

---

## API Usage

**Score a transaction:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "amount": 49999.99,
    "type": "TRANSFER",
    "old_balance_orig": 50000.0,
    "new_balance_orig": 0.01,
    "merchant_category": "atm",
    "ip_country_mismatch": true,
    "new_device": true,
    "txn_count_1h": 12,
    "credit_limit": 50000.0
  }'
```

**Response:**
```json
{
  "fraud_probability": 0.847,
  "is_fraud": true,
  "risk_level": "CRITICAL",
  "xgb_score": 0.831,
  "lgbm_score": 0.863,
  "ensemble_score": 0.847,
  "latency_ms": 8.3,
  "explanation": {
    "balance_drain_pct": 1.0,
    "type_risk_score": 3,
    "ip_country_mismatch": 1,
    "new_device": 1,
    "txn_count_1h": 12
  }
}
```

---

## Datasets Used

| Dataset | Size | Source |
|---|---|---|
| PaySim | 6.3M rows | [Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1) |
| IEEE-CIS (Vesta) | 590K rows | [Kaggle](https://www.kaggle.com/competitions/ieee-fraud-detection/data) |
| ULB Credit Card | 284K rows | [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| BankSim | 594K rows | [Kaggle](https://www.kaggle.com/datasets/ntnu-testimon/banksim1) |
| IBM AMLSim | 10M+ rows | [GitHub](https://github.com/IBM/AMLSim) |
| Sparkov | Configurable | [GitHub](https://github.com/namebrandon/Sparkov_Data_Generation) |

---

## Project Structure

```
fraudshield/
├── generators/          # Faker + Sparkov data generation
├── features/            # Feature engineering pipeline
├── models/              # XGBoost + LightGBM training + SHAP
├── api/                 # FastAPI REST + WebSocket service
├── streaming/           # Kafka producer + consumer
├── streamlit_app/       # Interactive EDA + SHAP explorer
├── dashboard/           # React + Recharts real-time dashboard
├── pipeline/            # Orchestration (run_all.py)
├── docker-compose.yml
├── Dockerfile
└── requirements.txt
```

---

## Resume Bullets

> **FraudShield** — Real-Time Transaction Fraud Detection Platform
> - Built end-to-end ML pipeline detecting fraud in <10ms using XGBoost + LightGBM ensemble (AUC-ROC: 0.94+) trained on 500K+ synthetic transactions with SMOTE oversampling
> - Engineered Apache Kafka streaming layer processing 20+ txns/sec with real-time WebSocket alerts to React dashboard
> - Implemented SHAP-based explainability for every prediction; tracked 50+ experiments in MLflow model registry
> - Containerized full stack (Kafka + FastAPI + React + Streamlit + MLflow) with Docker Compose; REST API with Swagger docs

---

## License
MIT — use freely for portfolio, learning, and production.
