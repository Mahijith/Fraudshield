"""
api/main.py  — FraudShield v6.0
Complete fraud intelligence system.

Every transaction goes through this pipeline in order:
  1. Velocity enrichment   — rolling 1h/6h/24h customer stats
  2. Rule engine           — deterministic hard rules (velocity, drain, geo)
  3. Model router          — signal classification → optimal model selection
  4. Online SGD            — always contributes to ensemble
  5. Natural language      — explanation generated for every decision
  6. Feedback store        — every decision logged for retraining
  7. WebSocket broadcast   — fraud alerts streamed to dashboard

Final score = max(rule_score, ensemble_score)
This means a rule can elevate the score but never lower it.
"""

import os, sys, json, time, asyncio, importlib.util, joblib, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, List
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
for p in [ROOT, ROOT/"features", ROOT/"models", ROOT/"streaming"]:
    s = str(p); s not in sys.path and sys.path.insert(0, s)

def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT/rel)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod; spec.loader.exec_module(mod); return mod

# ── Load all modules ────────────────────────────────────────────────────────
fe     = _load("feature_engineering", "features/feature_engineering.py")
gf     = _load("graph_features",      "features/graph_features.py")
gf     = _load("graph_features",      "features/graph_features.py")
ol_mod = _load("online_learner",      "models/online_learner.py")
vs_mod = _load("velocity_store",      "models/velocity_store.py")
rt_mod = _load("model_router",        "models/model_router.py")
ex_mod = _load("explainer",           "models/explainer.py")
re_mod = _load("rule_engine",         "models/rule_engine.py")

MODELS_DIR = ROOT / "models" / "saved"

# ── Load models ────────────────────────────────────────────────────────────────
def _load_all_models():
    global router, MODELS_LOADED, metrics_data, THRESHOLD
    global xgb_live, lgbm_live, live_cols
    global xgb_ieee, lgbm_ieee, ieee_cols, online_model

    xgb_live = lgbm_live = live_cols = None
    xgb_ieee = lgbm_ieee = ieee_cols = None
    MODELS_LOADED = False; THRESHOLD = 0.5; metrics_data = {}

    # Live model
    try:
        xgb_live  = joblib.load(MODELS_DIR / "xgb_model.pkl")
        lgbm_live = joblib.load(MODELS_DIR / "lgbm_model.pkl")
        live_cols = joblib.load(MODELS_DIR / "feature_cols.pkl")
        thr_p     = MODELS_DIR / "threshold.json"
        THRESHOLD = json.loads(thr_p.read_text())["threshold"] if thr_p.exists() else 0.5
        MODELS_LOADED = True
        print(f"[✓] Live model    | {len(live_cols)} features | thr={THRESHOLD}")
    except Exception as e:
        print(f"[!] Live model: {e}")

    # IEEE model
    try:
        xgb_ieee  = joblib.load(MODELS_DIR / "ieee_xgb.pkl")
        lgbm_ieee = joblib.load(MODELS_DIR / "ieee_lgbm.pkl")
        ieee_cols = joblib.load(MODELS_DIR / "ieee_feature_cols.pkl")
        print(f"[✓] IEEE model    | {len(ieee_cols)} features")
    except Exception:
        print("[→] IEEE model not found (optional)")

    # Online learner
    try:
        online_model = ol_mod.load_or_create()
        if not ol_mod.get_stats(online_model)["fitted"]:
            online_model = ol_mod.warmup(online_model)
        print("[✓] Online learner ready")
    except Exception as e:
        online_model = None
        print(f"[!] Online learner: {e}")

    try:
        metrics_data = json.loads((MODELS_DIR/"metrics.json").read_text())
    except Exception:
        metrics_data = {}

    # Build router
    router = rt_mod.build_router(
        xgb_live=xgb_live, lgbm_live=lgbm_live, live_cols=live_cols,
        xgb_ieee=xgb_ieee, lgbm_ieee=lgbm_ieee, ieee_cols=ieee_cols,
        online_model=online_model, online_mod=ol_mod,
    )
    return MODELS_LOADED

router = xgb_live = lgbm_live = live_cols = None
xgb_ieee = lgbm_ieee = ieee_cols = None
online_model = None
MODELS_LOADED = False; THRESHOLD = 0.5; metrics_data = {}
_load_all_models()

# ── Subsystems ──────────────────────────────────────────────────────────────
vel_store   = vs_mod.get_store()
rule_engine = re_mod.get_engine()

try:
    fb = _load("feedback_store", "streaming/feedback_store.py")
    FEEDBACK_ENABLED = True
    print("[✓] Feedback store ready")
except Exception:
    FEEDBACK_ENABLED = False

try:
    cc_mod = _load("champion_challenger", "models/champion_challenger.py")
    cc     = cc_mod.get_cc()
    CC_ENABLED = True
    print("[✓] Champion/challenger ready")
except Exception:
    CC_ENABLED = False

# ── Stats ───────────────────────────────────────────────────────────────────
_stats = {"total":0,"fraud":0,"rule_blocks":0,"latency_sum":0.0,
          "start":time.time(),"online_updates":0}

# ── WebSocket manager ────────────────────────────────────────────────────────
class ConnectionManager:
    def __init__(self):
        self.active: List[WebSocket] = []
        self._lock = asyncio.Lock()

    async def connect(self, ws: WebSocket):
        await ws.accept()
        async with self._lock: self.active.append(ws)

    async def disconnect(self, ws: WebSocket):
        async with self._lock:
            self.active = [c for c in self.active if c is not ws]

    async def broadcast(self, msg: dict):
        async with self._lock:
            dead = []
            for ws in self.active:
                try:   await ws.send_json(msg)
                except: dead.append(ws)
            for d in dead: self.active.remove(d)

manager = ConnectionManager()

# ── FastAPI ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title="FraudShield API v6.0",
    description="Complete fraud intelligence: rules + router + ensemble + online learning + NL explanation",
    version="6.0.0",
)
app.add_middleware(CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"],
    allow_headers=["*"], allow_credentials=True)

# ── Schemas ──────────────────────────────────────────────────────────────────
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
    merchant_id:         Optional[str] = Field(None)
    is_injected_fraud:   Optional[int] = Field(None)
    # NOTE: fraud_type is intentionally NOT in this schema
    # The model never receives it

    model_config = {"json_schema_extra": {"example": {
        "amount": 49999.99, "type": "TRANSFER",
        "old_balance_orig": 50000.0, "new_balance_orig": 0.01,
        "merchant_category": "atm", "device_type": "desktop",
        "ip_country_mismatch": True, "new_device": True,
        "txn_count_1h": 12, "credit_limit": 50000.0,
    }}}

class FraudScore(BaseModel):
    fraud_probability:   float
    is_fraud:            bool
    risk_level:          str
    # Model intelligence
    signal_type:         str
    routing_path:        str
    rule_fired:          bool
    rule_name:           str
    rule_reason:         str
    ieee_score:          float
    live_score:          float
    online_score:        float
    confidence:          float
    disagreement:        bool
    dynamic_threshold:   float
    # Explanation
    explanation_summary: str
    explanation_factors: list
    recommendation:      str
    tags:                list
    # Meta
    latency_ms:          float
    velocity_flags:      dict
    top_features:        dict
    model_version:       str

class BatchRequest(BaseModel):
    transactions: List[TransactionRequest]

class BatchResponse(BaseModel):
    results:    List[FraudScore]
    total:      int
    flagged:    int
    latency_ms: float

# ── Feature builders ─────────────────────────────────────────────────────────
_BLIND = {"is_fraud","fraud_type","is_injected_fraud","confirmed_fraud","confirmed_at"}

def _build_row(txn: TransactionRequest, extra: dict = None) -> dict:
    row = {
        "step": txn.step, "type": txn.type, "amount": txn.amount,
        "customer_id": txn.customer_id or "unknown",
        "merchant_id": txn.merchant_id or "unknown",
        "old_balance_orig": txn.old_balance_orig,
        "new_balance_orig": txn.new_balance_orig,
        "old_balance_dest": txn.old_balance_dest,
        "new_balance_dest": txn.new_balance_dest,
        "merchant_category": txn.merchant_category,
        "device_type": txn.device_type,
        "ip_country_mismatch": txn.ip_country_mismatch,
        "ip_proxy": txn.ip_proxy,
        "new_device": txn.new_device,
        "txn_count_1h": txn.txn_count_1h,
        "credit_limit": txn.credit_limit,
        "is_fraud": 0,  # always 0 — model never sees true label
    }
    if extra:
        row.update({k:v for k,v in extra.items() if k not in _BLIND})
    return row

def _to_live_df(row: dict) -> Optional[pd.DataFrame]:
    if not MODELS_LOADED: return None
    try:
        df = fe.engineer_features(pd.DataFrame([row]))
        df = gf.add_graph_features_fast(df)
        for c in live_cols:
            if c not in df.columns: df[c] = 0
        # FIX: fillna(0) — NaN from graph features corrupts predictions
        return df[live_cols].fillna(0).fillna(0)
    except Exception:
        return None

def _to_ieee_df(row: dict) -> Optional[pd.DataFrame]:
    if xgb_ieee is None: return None
    try:
        df = fe.engineer_features(pd.DataFrame([row]))
        df = gf.add_graph_features_fast(df)
        pca_p = MODELS_DIR/"v_pca.pkl"
        if pca_p.exists():
            pca_data = joblib.load(pca_p)
            v_cols = [c for c in pca_data["v_cols"] if c in df.columns]
            if v_cols:
                X_v = pca_data["scaler"].transform(df[v_cols].fillna(0))
                out = pca_data["pca"].transform(X_v)
                for i in range(out.shape[1]):
                    df[f"v_pca_{i}"] = out[0,i]
        for c in ieee_cols:
            if c not in df.columns: df[c] = 0
        return df[ieee_cols].fillna(-999)
    except Exception:
        return None

def _top_features(X: pd.DataFrame, cols: list, model) -> dict:
    try:
        imp = dict(zip(cols, model.feature_importances_))
        top = sorted(imp.items(), key=lambda x: x[1], reverse=True)[:5]
        return {k: round(float(X[k].iloc[0]),4) for k,_ in top if k in X.columns}
    except Exception:
        return {}

# ── Core scoring pipeline ──────────────────────────────────────────────────
def _score_full(txn: TransactionRequest,
                monitor_fraud_type: str = None) -> FraudScore:
    """
    Full scoring pipeline.
    monitor_fraud_type: only used for your terminal display — NEVER
    passed to any model or used in any scoring decision.
    """
    t0 = time.time()

    # 1. Velocity features
    vel_feats = vel_flags = {}
    if txn.customer_id:
        vel_feats = vel_store.get_features(txn.customer_id)
        vel_flags = vel_store.get_risk_flags(txn.customer_id)

    # 2. Build clean feature row (no fraud labels)
    row      = _build_row(txn, vel_feats)
    txn_dict = row.copy()

    # 3. Rule engine (deterministic pre-filter)
    rule_result = rule_engine.evaluate(txn_dict, vel_feats)
    if rule_result.fired:
        _stats["rule_blocks"] += 1

    # 4. Build model feature matrices
    X_live = _to_live_df(row)
    X_ieee = _to_ieee_df(row)

    # 5. Model router
    route_result = router.route(
        txn_dict  = txn_dict,
        X_live    = X_live,
        X_ieee    = X_ieee,
        threshold = THRESHOLD,
    )

    # 6. Final score = model_score + rule_boost (capped at 1.0)
    # Rules add evidence to the model score — they never replace it
    # This means a low-scoring transaction can be elevated by a rule
    # but a rule alone cannot produce a false 95% score
    rule_boost = rule_result.rule_score if rule_result.fired else 0.0
    final_prob = min(route_result.final_score + rule_boost, 1.0)
    risk = ("CRITICAL" if final_prob>=0.8 else "HIGH" if final_prob>=0.5
            else "MEDIUM" if final_prob>=0.2 else "LOW")
    is_fraud = final_prob >= THRESHOLD

    # 7. Top features for explanation
    top_feats = {}
    if X_live is not None and live_cols and xgb_live:
        top_feats = _top_features(X_live, live_cols, xgb_live)

    # 8. Natural language explanation
    score_dict = {
        "fraud_probability":  final_prob,
        "risk_level":         risk,
        "signal_type":        route_result.signal_type,
        "routing_path":       route_result.routing_path,
        "dynamic_threshold":  THRESHOLD,
        "confidence":         route_result.confidence,
        "disagreement":       route_result.disagreement,
        "velocity_flags":     vel_flags,
        "explanation":        top_feats,
    }
    nl = ex_mod.explain(score_dict, txn_dict)

    # 9. Update velocity store
    if txn.customer_id:
        vel_store.record(
            customer_id=txn.customer_id, amount=txn.amount,
            merchant_id=txn.merchant_id or "",
            device_type=txn.device_type, is_fraud_predicted=is_fraud,
        )

    # 10. Online model update from confirmed labels
    if online_model and txn.is_injected_fraud is not None:
        ol_mod.update(online_model, txn_dict, int(txn.is_injected_fraud))
        _stats["online_updates"] = _stats.get("online_updates",0)+1

    # 11. Feedback store
    if FEEDBACK_ENABLED:
        try:
            fb.log_transaction(txn_dict, {
                "fraud_probability": final_prob,
                "is_fraud":          is_fraud,
                "risk_level":        risk,
                "xgb_score":         route_result.live_score,
                "lgbm_score":        route_result.ieee_score,
            })
        except Exception:
            pass

    ms = round((time.time()-t0)*1000, 2)
    _stats["total"] = _stats.get("total",0)+1
    _stats["latency_sum"] = _stats.get("latency_sum",0.0)+ms
    if is_fraud: _stats["fraud"] = _stats.get("fraud",0)+1

    return FraudScore(
        fraud_probability   = round(final_prob, 4),
        is_fraud            = is_fraud,
        risk_level          = risk,
        signal_type         = route_result.signal_type,
        routing_path        = route_result.routing_path,
        rule_fired          = rule_result.fired,
        rule_name           = rule_result.rule_name,
        rule_reason         = rule_result.reason if rule_result.fired else "",
        ieee_score          = route_result.ieee_score,
        live_score          = route_result.live_score,
        online_score        = route_result.online_score,
        confidence          = route_result.confidence,
        disagreement        = route_result.disagreement,
        dynamic_threshold   = THRESHOLD,
        explanation_summary = nl["summary"],
        explanation_factors = nl["factors"],
        recommendation      = nl["recommendation"],
        tags                = nl["tags"],
        latency_ms          = ms,
        velocity_flags      = vel_flags,
        top_features        = top_feats,
        model_version       = "6.0.0",
    )

# ── REST endpoints ────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status":        "ok" if MODELS_LOADED else "degraded",
        "live_model":    MODELS_LOADED,
        "ieee_model":    xgb_ieee is not None,
        "online_learner":online_model is not None,
        "rule_engine":   True,
        "velocity_store":True,
        "feedback_loop": FEEDBACK_ENABLED,
        "threshold":     THRESHOLD,
        "version":       "6.0.0",
    }

@app.get("/stats")
def get_stats():
    t = max(_stats.get("total",0), 1)
    return {
        "total_scored":    _stats.get("total",0),
        "fraud_detected":  _stats.get("fraud",0),
        "rule_blocks":     _stats.get("rule_blocks",0),
        "fraud_rate_pct":  round(100*_stats.get("fraud",0)/t, 2),
        "avg_latency_ms":  round(_stats.get("latency_sum",0)/t, 2),
        "online_updates":  _stats.get("online_updates",0),
        "threshold":       THRESHOLD,
        "uptime_s":        round(time.time()-_stats["start"],1),
        "routing":         router.get_routing_stats() if router else {},
        "rules":           rule_engine.get_stats(),
        "velocity":        vel_store.stats(),
        "feedback":        fb.get_store_stats() if FEEDBACK_ENABLED else {},
    }

@app.get("/model/metrics")
def get_metrics():
    if not MODELS_LOADED: raise HTTPException(503,"Models not loaded")
    return {**metrics_data, "threshold": THRESHOLD}

@app.get("/rules")
def get_rules():
    return {"rules": rule_engine.get_rules_summary(), "stats": rule_engine.get_stats()}

@app.post("/rules/{rule_name}/toggle")
def toggle_rule(rule_name: str, enabled: bool):
    ok = rule_engine.enable_rule(rule_name, enabled)
    if not ok: raise HTTPException(404, f"Rule {rule_name} not found")
    return {"rule": rule_name, "enabled": enabled}

@app.get("/routing/stats")
def routing_stats():
    return router.get_routing_stats() if router else {}

@app.post("/predict", response_model=FraudScore)
def predict(txn: TransactionRequest):
    if not MODELS_LOADED: raise HTTPException(503,"Run: python models/train.py --skip-ieee")
    return _score_full(txn)

@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest):
    if not MODELS_LOADED: raise HTTPException(503,"Models not loaded")
    if len(batch.transactions)>1000: raise HTTPException(400,"Limit:1000")
    t0 = time.time()
    results = [_score_full(t) for t in batch.transactions]
    return BatchResponse(results=results, total=len(results),
                         flagged=sum(1 for r in results if r.is_fraud),
                         latency_ms=round((time.time()-t0)*1000,2))

@app.get("/feedback/stats")
def feedback_stats():
    if not FEEDBACK_ENABLED: return {"enabled":False}
    return fb.get_store_stats()

@app.post("/feedback/confirm/{transaction_id}")
def confirm_transaction(transaction_id: str, is_fraud: bool):
    if not FEEDBACK_ENABLED: raise HTTPException(503,"Feedback not enabled")
    if not fb.confirm_fraud(transaction_id, is_fraud):
        raise HTTPException(404, f"Transaction {transaction_id} not found")
    return {"confirmed":True,"transaction_id":transaction_id,"is_fraud":is_fraud}

@app.post("/feedback/auto-confirm")
def auto_confirm():
    if not FEEDBACK_ENABLED: raise HTTPException(503,"Feedback not enabled")
    return {"auto_confirmed": fb.auto_confirm_injected(max_rows=10000)}

@app.get("/velocity/{customer_id}")
def get_velocity(customer_id: str):
    return {"features":vel_store.get_features(customer_id),
            "risk_flags":vel_store.get_risk_flags(customer_id)}

@app.get("/regimes")
def get_regimes():
    try:
        rd = _load("regime_detector","models/regime_detector.py")
        return rd.get_regime_summary()
    except Exception as e:
        return {"error": str(e)}

@app.post("/admin/reload")
def reload_models():
    ok = _load_all_models()
    return {"status":"reloaded" if ok else "degraded",
            "live":MODELS_LOADED,"ieee":xgb_ieee is not None,
            "threshold":THRESHOLD}

# ── WebSocket live stream ────────────────────────────────────────────────────
@app.websocket("/ws/stream")
async def ws_stream(websocket: WebSocket):
    await manager.connect(websocket)
    import importlib.util as _ilu
    try:
        _s = _ilu.spec_from_file_location("live_gen",ROOT/"streaming"/"live_generator.py")
        _m = _ilu.module_from_spec(_s); _s.loader.exec_module(_m)
        make_txn = _m.make_transaction
    except Exception:
        make_txn = None

    try:
        await websocket.send_json({"type":"CONNECTED","version":"6.0.0",
            "models":{"live":MODELS_LOADED,"ieee":xgb_ieee is not None,
                      "online":online_model is not None,
                      "rules":len(rule_engine._rules)}})
        step = 0
        while True:
            await asyncio.sleep(0.5)
            if make_txn and MODELS_LOADED:
                txn_raw, is_inj = make_txn(step, fraud_pct=0.15)  # 15% fraud, 85% legit

                # ── BLIND WALL ──────────────────────────────────────────────
                # fraud_type stays here for your monitoring only
                monitor_fraud_type = txn_raw.get("fraud_type","none")
                # The TransactionRequest never receives fraud_type
                raw = TransactionRequest(
                    amount=txn_raw["amount"], type=txn_raw["type"],
                    old_balance_orig=txn_raw["old_balance_orig"],
                    new_balance_orig=txn_raw["new_balance_orig"],
                    old_balance_dest=txn_raw["old_balance_dest"],
                    new_balance_dest=txn_raw["new_balance_dest"],
                    merchant_category=txn_raw["merchant_category"],
                    device_type=txn_raw["device_type"],
                    ip_country_mismatch=txn_raw["ip_country_mismatch"],
                    ip_proxy=txn_raw["ip_proxy"],
                    new_device=txn_raw["new_device"],
                    txn_count_1h=txn_raw["txn_count_1h"],
                    credit_limit=txn_raw["credit_limit"],
                    step=step,
                    customer_id=txn_raw["customer_id"],
                    merchant_id=txn_raw["merchant_id"],
                    is_injected_fraud=int(is_inj),
                    # fraud_type intentionally omitted
                )
                result = _score_full(raw, monitor_fraud_type)

                payload = {
                    "type":              "TRANSACTION",
                    "transaction_id":    txn_raw["transaction_id"],
                    "timestamp":         txn_raw["timestamp"],
                    "amount":            round(txn_raw["amount"],2),
                    "txn_type":          txn_raw["type"],
                    "merchant_category": txn_raw["merchant_category"],
                    # Monitoring-only fields (for your dashboard display)
                    "fraud_type_label":  monitor_fraud_type,
                    "is_injected_fraud": int(is_inj),
                    # Model outputs (what the model figured out on its own)
                    "fraud_probability": result.fraud_probability,
                    "is_fraud":          result.is_fraud,
                    "risk_level":        result.risk_level,
                    "signal_type":       result.signal_type,
                    "routing_path":      result.routing_path,
                    "rule_fired":        result.rule_fired,
                    "rule_name":         result.rule_name,
                    "rule_reason":       result.rule_reason,
                    "ieee_score":        result.ieee_score,
                    "live_score":        result.live_score,
                    "online_score":      result.online_score,
                    "confidence":        result.confidence,
                    "disagreement":      result.disagreement,
                    "explanation":       result.explanation_summary,
                    "factors":           result.explanation_factors,
                    "recommendation":    result.recommendation,
                    "tags":              result.tags,
                    "velocity_flags":    result.velocity_flags,
                    "top_features":      result.top_features,
                    "step":              step,
                }
                await websocket.send_json(payload)
                # Broadcast fraud alerts to OTHER connected clients (not sender)
                # This prevents the dashboard from receiving the same transaction twice
                if result.is_fraud:
                    async with manager._lock:
                        for other in manager.active:
                            if other is not websocket:
                                try: await other.send_json({**payload,"type":"FRAUD_ALERT"})
                                except: pass
            step += 1
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        await manager.disconnect(websocket)

@app.websocket("/ws/alerts")
async def ws_alerts(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        await websocket.send_json({"type":"CONNECTED",
            "timestamp":datetime.now(timezone.utc).isoformat()})
        while True:
            d = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
            if d=="ping": await websocket.send_json({"type":"pong"})
    except (WebSocketDisconnect, asyncio.TimeoutError, Exception):
        pass
    finally:
        await manager.disconnect(websocket)

@app.on_event("startup")
async def startup():
    print("\n"+"="*58)
    print("  FraudShield v6.0 — Complete Fraud Intelligence System")
    print(f"  Live model    : {'✓' if MODELS_LOADED else '✗ run train.py --skip-ieee'}")
    print(f"  IEEE model    : {'✓' if xgb_ieee else '✗ optional'}")
    print(f"  Online SGD    : {'✓' if online_model else '✗'}")
    print(f"  Rule engine   : ✓ ({len(rule_engine._rules)} rules)")
    print(f"  Explainer     : ✓ natural language")
    print(f"  Velocity store: ✓ 1h/6h/24h windows")
    print(f"  Feedback loop : {'✓' if FEEDBACK_ENABLED else '✗'}")
    print(f"  Threshold     : {THRESHOLD}")
    print(f"  Docs  : http://localhost:8000/docs")
    print(f"  WS    : ws://localhost:8000/ws/stream")
    print("="*58+"\n")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
