"""
api/main.py  — FraudShield API v2.0
REST + WebSocket fraud detection service.

Endpoints:
  POST /predict            Score a single transaction
  POST /predict/batch      Score a batch (up to 1000)
  GET  /health             Health + model status
  GET  /model/metrics      Latest training metrics
  GET  /stats              Live scoring stats
  WS   /ws/alerts          WebSocket — streams fraud alerts in real time
  WS   /ws/stream          WebSocket — simulated live transaction feed (no Kafka needed)
"""

import os, sys, json, time, asyncio, importlib.util, joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, List
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ── Path setup ─────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
for p in [ROOT, ROOT/"features", ROOT/"models"]:
    s = str(p); s not in sys.path and sys.path.insert(0, s)

def _load_mod(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT/rel)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod; spec.loader.exec_module(mod); return mod

fe = _load_mod("feature_engineering", "features/feature_engineering.py")

# ── Load models ────────────────────────────────────────────────────────────────
MODELS_DIR = ROOT / "models" / "saved"
try:
    xgb_model    = joblib.load(MODELS_DIR / "xgb_model.pkl")
    lgbm_model   = joblib.load(MODELS_DIR / "lgbm_model.pkl")
    feature_cols = joblib.load(MODELS_DIR / "feature_cols.pkl")
    metrics_data = json.loads((MODELS_DIR / "metrics.json").read_text())
    thr_path     = MODELS_DIR / "threshold.json"
    THRESHOLD    = json.loads(thr_path.read_text())["threshold"] if thr_path.exists() else 0.5
    MODELS_LOADED = True
    print(f"[✓] Models loaded | threshold={THRESHOLD}")
except Exception as e:
    MODELS_LOADED = False
    THRESHOLD = 0.5
    print(f"[!] Models not loaded: {e}")

# ── Live stats ─────────────────────────────────────────────────────────────────
_stats = {"total": 0, "fraud": 0, "latency_sum": 0.0, "start": time.time()}

# ── WebSocket connection manager ───────────────────────────────────────────────
class ConnectionManager:
    def __init__(self):
        self.active: List[WebSocket] = []
        self._lock = asyncio.Lock()

    async def connect(self, ws: WebSocket):
        await ws.accept()
        async with self._lock:
            self.active.append(ws)
        print(f"[WS] connected  — clients={len(self.active)}")

    async def disconnect(self, ws: WebSocket):
        async with self._lock:
            self.active = [c for c in self.active if c is not ws]
        print(f"[WS] disconnected — clients={len(self.active)}")

    async def broadcast(self, message: dict):
        async with self._lock:
            dead = []
            for ws in self.active:
                try:
                    await ws.send_json(message)
                except Exception:
                    dead.append(ws)
            for d in dead:
                self.active.remove(d)

manager = ConnectionManager()

# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="FraudShield API",
    description="Real-time transaction fraud detection — XGBoost + LightGBM ensemble + WebSocket alerts",
    version="2.0.0",
)
app.add_middleware(CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"],
    allow_headers=["*"], allow_credentials=True)

# ── Request / Response schemas ─────────────────────────────────────────────────
class TransactionRequest(BaseModel):
    amount:              float         = Field(..., example=5000.0)
    type:                str           = Field("TRANSFER")
    old_balance_orig:    float         = Field(0.0)
    new_balance_orig:    float         = Field(0.0)
    old_balance_dest:    float         = Field(0.0)
    new_balance_dest:    float         = Field(0.0)
    merchant_category:   str           = Field("online_retail")
    device_type:         str           = Field("desktop")
    ip_country_mismatch: bool          = Field(False)
    ip_proxy:            bool          = Field(False)
    new_device:          bool          = Field(False)
    txn_count_1h:        int           = Field(1)
    credit_limit:        float         = Field(10000.0)
    step:                int           = Field(0)
    customer_id:         Optional[str] = Field(None)

    model_config = {"json_schema_extra": {"example": {
        "amount": 49999.99, "type": "TRANSFER",
        "old_balance_orig": 50000.0, "new_balance_orig": 0.01,
        "old_balance_dest": 100.0,   "new_balance_dest": 50099.99,
        "merchant_category": "atm",  "device_type": "desktop",
        "ip_country_mismatch": True, "ip_proxy": False,
        "new_device": True,          "txn_count_1h": 3,
        "credit_limit": 50000.0,     "step": 42,
    }}}

class FraudScore(BaseModel):
    fraud_probability: float
    is_fraud:          bool
    risk_level:        str
    xgb_score:         float
    lgbm_score:        float
    ensemble_score:    float
    latency_ms:        float
    explanation:       dict

class BatchRequest(BaseModel):
    transactions: List[TransactionRequest]

class BatchResponse(BaseModel):
    results:    List[FraudScore]
    total:      int
    flagged:    int
    latency_ms: float

# ── Internal helpers ───────────────────────────────────────────────────────────
def _risk(p: float) -> str:
    return "CRITICAL" if p>=0.8 else "HIGH" if p>=0.5 else "MEDIUM" if p>=0.2 else "LOW"

def _to_df(txn: TransactionRequest) -> pd.DataFrame:
    row = {
        "step": txn.step, "type": txn.type, "amount": txn.amount,
        "customer_id": txn.customer_id or "unknown",
        "old_balance_orig": txn.old_balance_orig, "new_balance_orig": txn.new_balance_orig,
        "old_balance_dest": txn.old_balance_dest, "new_balance_dest": txn.new_balance_dest,
        "merchant_category": txn.merchant_category, "device_type": txn.device_type,
        "ip_country_mismatch": txn.ip_country_mismatch, "ip_proxy": txn.ip_proxy,
        "new_device": txn.new_device, "txn_count_1h": txn.txn_count_1h,
        "credit_limit": txn.credit_limit, "is_fraud": 0,
    }
    df = fe.engineer_features(pd.DataFrame([row]))
    for col in feature_cols:
        if col not in df.columns: df[col] = 0
    return df[feature_cols]

def _top_features(X: pd.DataFrame, n=5) -> dict:
    imp = dict(zip(feature_cols, xgb_model.feature_importances_))
    top = sorted(imp.items(), key=lambda x: x[1], reverse=True)[:n]
    return {k: round(float(X[k].iloc[0]), 4) for k, _ in top}

def _score(txn: TransactionRequest) -> FraudScore:
    t0 = time.time()
    X  = _to_df(txn)
    xp = float(xgb_model.predict_proba(X)[0, 1])
    lp = float(lgbm_model.predict_proba(X)[0, 1])
    ep = (xp + lp) / 2.0
    ms = round((time.time() - t0) * 1000, 2)
    _stats["total"] += 1
    _stats["latency_sum"] += ms
    if ep >= THRESHOLD: _stats["fraud"] += 1
    return FraudScore(
        fraud_probability=round(ep,4), is_fraud=ep>=THRESHOLD, risk_level=_risk(ep),
        xgb_score=round(xp,4), lgbm_score=round(lp,4), ensemble_score=round(ep,4),
        latency_ms=ms, explanation=_top_features(X),
    )

# ── REST endpoints ─────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok" if MODELS_LOADED else "degraded",
            "models_loaded": MODELS_LOADED,
            "uptime_s": round(time.time() - _stats["start"], 1),
            "version": "2.0.0"}

@app.get("/model/metrics")
def get_metrics():
    if not MODELS_LOADED: raise HTTPException(503, "Models not loaded")
    return metrics_data

@app.get("/stats")
def get_stats():
    t = _stats["total"] or 1
    return {"total_scored": _stats["total"], "fraud_detected": _stats["fraud"],
            "fraud_rate_pct": round(100*_stats["fraud"]/t, 2),
            "avg_latency_ms": round(_stats["latency_sum"]/t, 2),
            "uptime_s": round(time.time()-_stats["start"], 1)}

@app.post("/predict", response_model=FraudScore)
def predict(txn: TransactionRequest):
    if not MODELS_LOADED: raise HTTPException(503, "Run training pipeline first")
    return _score(txn)

@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest):
    if not MODELS_LOADED: raise HTTPException(503, "Run training pipeline first")
    if len(batch.transactions) > 1000: raise HTTPException(400, "Batch limit: 1000")
    t0 = time.time()
    results = [_score(t) for t in batch.transactions]
    return BatchResponse(results=results, total=len(results),
                         flagged=sum(1 for r in results if r.is_fraud),
                         latency_ms=round((time.time()-t0)*1000, 2))

# ── WebSocket: fraud alerts only (pushed from Kafka consumer) ──────────────────
@app.websocket("/ws/alerts")
async def ws_alerts(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        await websocket.send_json({"type": "CONNECTED",
            "message": "FraudShield alert stream active",
            "timestamp": datetime.now(timezone.utc).isoformat()})
        while True:
            data = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
            if data == "ping":
                await websocket.send_json({"type": "pong"})
    except (WebSocketDisconnect, asyncio.TimeoutError, Exception):
        pass
    finally:
        await manager.disconnect(websocket)

# ── WebSocket: live simulated transaction stream (no Kafka needed for demo) ────
@app.websocket("/ws/stream")
async def ws_stream(websocket: WebSocket):
    """
    Simulates a real-time feed for the React dashboard.
    Emits ~5 scored transactions/sec. No Kafka required.
    """
    await manager.connect(websocket)
    import random, uuid

    TYPES = ["PAYMENT","TRANSFER","CASH_OUT","CASH_IN","DEBIT"]
    CATS  = ["grocery","electronics","travel","atm","gambling","online_retail",
             "restaurant","pharmacy","gas_station"]

    try:
        await websocket.send_json({"type":"CONNECTED","message":"Live stream started"})
        step = 0
        while True:
            await asyncio.sleep(0.2)  # 5 txns/sec
            txn_type = random.choice(TYPES)
            cl       = round(random.uniform(1000, 50000), 2)
            amt      = min(round(random.lognormvariate(4.5, 1.5), 2), cl)
            ob       = round(random.uniform(0, cl), 2)

            # Inject occasional fraud (5%)
            is_injected_fraud = random.random() < 0.05
            mismatch = is_injected_fraud or random.random() < 0.03
            proxy    = is_injected_fraud or random.random() < 0.02
            new_dev  = is_injected_fraud or random.random() < 0.04
            vel      = random.randint(10, 20) if is_injected_fraud else random.randint(1, 5)

            raw = TransactionRequest(
                amount=amt, type=txn_type,
                old_balance_orig=ob,
                new_balance_orig=round(max(0, ob-amt), 2),
                old_balance_dest=round(random.uniform(0, 100000), 2),
                new_balance_dest=0,
                merchant_category=random.choice(CATS),
                device_type=random.choice(["mobile","desktop","tablet","pos_terminal"]),
                ip_country_mismatch=mismatch,
                ip_proxy=proxy,
                new_device=new_dev,
                txn_count_1h=vel,
                credit_limit=cl,
                step=step,
            )
            if MODELS_LOADED:
                result = _score(raw)
                payload = {
                    "type":             "TRANSACTION",
                    "transaction_id":   str(uuid.uuid4()),
                    "timestamp":        datetime.now(timezone.utc).isoformat(),
                    "amount":           round(amt, 2),
                    "txn_type":         txn_type,
                    "merchant_category":raw.merchant_category,
                    "fraud_probability":result.fraud_probability,
                    "is_fraud":         result.is_fraud,
                    "risk_level":       result.risk_level,
                    "xgb_score":        result.xgb_score,
                    "lgbm_score":       result.lgbm_score,
                    "explanation":      result.explanation,
                    "step":             step,
                }
                await websocket.send_json(payload)
                if result.is_fraud:
                    await manager.broadcast({**payload, "type":"FRAUD_ALERT"})
            step += 1

    except (WebSocketDisconnect, Exception):
        pass
    finally:
        await manager.disconnect(websocket)

# ── Startup banner ─────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    print("\n" + "="*52)
    print("  FraudShield API v2.0  —  running")
    print("  REST docs : http://localhost:8000/docs")
    print("  WS stream : ws://localhost:8000/ws/stream")
    print("  WS alerts : ws://localhost:8000/ws/alerts")
    print("="*52 + "\n")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
