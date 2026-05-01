import React, { useState, useEffect, useRef, useCallback } from "react";
import { AreaChart, Area, BarChart, Bar, XAxis, YAxis,
         CartesianGrid, Tooltip, ResponsiveContainer, Cell, PieChart, Pie, Legend } from "recharts";

const WS_URL  = "ws://localhost:8000/ws/stream";
const API_URL = "http://localhost:8000";
const RISK_COLOR = {LOW:"#22c55e",MEDIUM:"#f59e0b",HIGH:"#f97316",CRITICAL:"#ef4444"};
const RISK_BG    = {LOW:"#052e16",MEDIUM:"#451a03",HIGH:"#431407",CRITICAL:"#450a0a"};
const TYPE_COLOR = {PAYMENT:"#6366f1",TRANSFER:"#8b5cf6",CASH_OUT:"#ec4899",CASH_IN:"#14b8a6",DEBIT:"#64748b"};
const SIG_COLOR  = {behavioral:"#f59e0b",ecommerce:"#6366f1",mixed:"#8b5cf6"};
const fmt  = n=>n>=1e6?`$${(n/1e6).toFixed(1)}M`:n>=1e3?`$${(n/1e3).toFixed(1)}K`:`$${n.toFixed(0)}`;
const pct  = n=>`${(n*100).toFixed(1)}%`;
const ts   = iso=>new Date(iso).toLocaleTimeString();

function KpiCard({label,value,sub,accent,warn}){
  return(
    <div style={{background:"#111827",border:`1px solid ${warn?"#ef444466":accent+"33"}`,
                 borderRadius:12,padding:"16px 18px",flex:1,minWidth:140}}>
      <div style={{fontSize:11,color:"#64748b",marginBottom:4,letterSpacing:"0.06em",textTransform:"uppercase"}}>{label}</div>
      <div style={{fontSize:24,fontWeight:700,color:warn?"#ef4444":accent,letterSpacing:"-0.02em"}}>{value}</div>
      {sub&&<div style={{fontSize:11,color:"#475569",marginTop:3}}>{sub}</div>}
    </div>
  );
}

function RiskBadge({level}){
  return(
    <span style={{background:RISK_BG[level]||"#1e293b",color:RISK_COLOR[level]||"#94a3b8",
                  border:`1px solid ${RISK_COLOR[level]||"#475569"}44`,
                  borderRadius:6,padding:"2px 8px",fontSize:11,fontWeight:600,
                  letterSpacing:"0.05em"}}>{level}</span>
  );
}

function SignalBadge({type}){
  const c = SIG_COLOR[type]||"#64748b";
  return(
    <span style={{background:c+"22",color:c,border:`1px solid ${c}44`,
                  borderRadius:6,padding:"1px 7px",fontSize:10,fontWeight:600,
                  letterSpacing:"0.04em"}}>{type}</span>
  );
}

function Tag({label}){
  return(
    <span style={{background:"#1e293b",color:"#94a3b8",border:"1px solid #334155",
                  borderRadius:5,padding:"1px 6px",fontSize:10,marginRight:4,marginBottom:4,
                  display:"inline-block"}}>{label}</span>
  );
}

function InvestigationPanel({txn,onClose}){
  if(!txn) return null;
  return(
    <div style={{position:"fixed",top:0,right:0,bottom:0,width:480,
                 background:"#0f172a",borderLeft:"1px solid #1e293b",
                 overflowY:"auto",zIndex:50,padding:24}}>
      <div style={{display:"flex",justifyContent:"space-between",alignItems:"center",marginBottom:20}}>
        <h2 style={{fontSize:16,fontWeight:600,color:"#f1f5f9"}}>Transaction Investigation</h2>
        <button onClick={onClose} style={{background:"none",border:"none",color:"#64748b",
                cursor:"pointer",fontSize:18}}>✕</button>
      </div>

      {/* Risk indicator */}
      <div style={{background:RISK_BG[txn.risk_level],border:`1px solid ${RISK_COLOR[txn.risk_level]}44`,
                   borderRadius:10,padding:"14px 16px",marginBottom:16}}>
        <div style={{display:"flex",justifyContent:"space-between",alignItems:"center"}}>
          <RiskBadge level={txn.risk_level}/>
          <span style={{fontSize:28,fontWeight:700,color:RISK_COLOR[txn.risk_level]}}>
            {pct(txn.fraud_probability)}
          </span>
        </div>
        <div style={{fontSize:12,color:"#94a3b8",marginTop:8}}>
          Threshold: {pct(txn.dynamic_threshold||0.5)} — 
          Confidence: {pct(txn.confidence||0)}
        </div>
      </div>

      {/* Natural language explanation */}
      {txn.explanation && (
        <div style={{background:"#111827",borderRadius:10,padding:14,marginBottom:16,
                     border:"1px solid #1e293b"}}>
          <div style={{fontSize:11,color:"#64748b",marginBottom:8,letterSpacing:"0.06em",
                       textTransform:"uppercase"}}>AI Explanation</div>
          <p style={{fontSize:13,color:"#cbd5e1",lineHeight:1.7,margin:0}}>
            {txn.explanation}
          </p>
        </div>
      )}

      {/* Key factors */}
      {txn.factors && txn.factors.length > 0 && (
        <div style={{background:"#111827",borderRadius:10,padding:14,marginBottom:16,
                     border:"1px solid #1e293b"}}>
          <div style={{fontSize:11,color:"#64748b",marginBottom:10,letterSpacing:"0.06em",
                       textTransform:"uppercase"}}>Risk Factors</div>
          {txn.factors.map((f,i)=>(
            <div key={i} style={{display:"flex",alignItems:"flex-start",gap:8,
                                  marginBottom:8}}>
              <div style={{width:6,height:6,borderRadius:"50%",background:"#ef4444",
                           marginTop:5,flexShrink:0}}/>
              <span style={{fontSize:12,color:"#e2e8f0",lineHeight:1.5}}>{f}</span>
            </div>
          ))}
        </div>
      )}

      {/* Recommendation */}
      {txn.recommendation && (
        <div style={{background:"#111827",borderRadius:10,padding:14,marginBottom:16,
                     border:"1px solid #334155"}}>
          <div style={{fontSize:11,color:"#64748b",marginBottom:8,letterSpacing:"0.06em",
                       textTransform:"uppercase"}}>Recommended Action</div>
          <p style={{fontSize:12,color:"#94a3b8",lineHeight:1.6,margin:0}}>
            {txn.recommendation}
          </p>
        </div>
      )}

      {/* Rule that fired */}
      {txn.rule_fired && (
        <div style={{background:"#450a0a",border:"1px solid #ef444444",borderRadius:10,
                     padding:14,marginBottom:16}}>
          <div style={{fontSize:11,color:"#fca5a5",marginBottom:6,letterSpacing:"0.06em",
                       textTransform:"uppercase"}}>Rule Triggered: {txn.rule_name}</div>
          <p style={{fontSize:12,color:"#fca5a5",margin:0,lineHeight:1.5}}>
            {txn.rule_reason}
          </p>
        </div>
      )}

      {/* Model scores breakdown */}
      <div style={{background:"#111827",borderRadius:10,padding:14,marginBottom:16,
                   border:"1px solid #1e293b"}}>
        <div style={{fontSize:11,color:"#64748b",marginBottom:12,letterSpacing:"0.06em",
                     textTransform:"uppercase"}}>Model Scores</div>
        {[
          ["Live model",   txn.live_score,   "#6366f1"],
          ["IEEE model",   txn.ieee_score,   "#8b5cf6"],
          ["Online SGD",   txn.online_score, "#14b8a6"],
        ].map(([name,score,color])=>(
          <div key={name} style={{marginBottom:10}}>
            <div style={{display:"flex",justifyContent:"space-between",marginBottom:4}}>
              <span style={{fontSize:12,color:"#94a3b8"}}>{name}</span>
              <span style={{fontSize:12,color,fontWeight:600}}>{pct(score||0)}</span>
            </div>
            <div style={{height:4,background:"#1e293b",borderRadius:2,overflow:"hidden"}}>
              <div style={{height:"100%",width:pct(score||0),background:color,
                           borderRadius:2,transition:"width 0.3s"}}/>
            </div>
          </div>
        ))}
        <div style={{marginTop:10,paddingTop:10,borderTop:"1px solid #1e293b",
                     fontSize:11,color:"#64748b"}}>
          Signal: <SignalBadge type={txn.signal_type}/>&nbsp;
          Route: <span style={{color:"#94a3b8"}}>{txn.routing_path}</span>
          {txn.disagreement&&<span style={{color:"#f59e0b",marginLeft:8}}>⚠ Models disagreed</span>}
        </div>
      </div>

      {/* Tags */}
      {txn.tags && txn.tags.length > 0 && (
        <div style={{marginBottom:16}}>
          <div style={{fontSize:11,color:"#64748b",marginBottom:8,letterSpacing:"0.06em",
                       textTransform:"uppercase"}}>Tags</div>
          <div>{txn.tags.map(t=><Tag key={t} label={t}/>)}</div>
        </div>
      )}

      {/* Transaction details */}
      <div style={{background:"#111827",borderRadius:10,padding:14,
                   border:"1px solid #1e293b"}}>
        <div style={{fontSize:11,color:"#64748b",marginBottom:10,letterSpacing:"0.06em",
                     textTransform:"uppercase"}}>Transaction Details</div>
        {[
          ["ID",        txn.transaction_id?.slice(0,20)+"…"],
          ["Amount",    fmt(txn.amount||0)],
          ["Type",      txn.txn_type],
          ["Category",  txn.merchant_category],
          ["Time",      txn.timestamp?ts(txn.timestamp):"—"],
          ["Injected label", txn.fraud_type_label||"—"],
        ].map(([k,v])=>(
          <div key={k} style={{display:"flex",justifyContent:"space-between",
                                marginBottom:6}}>
            <span style={{fontSize:12,color:"#475569"}}>{k}</span>
            <span style={{fontSize:12,color:"#94a3b8",maxWidth:220,
                          textAlign:"right",wordBreak:"break-all"}}>{v}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

const Tooltip2 = ({active,payload,label})=>{
  if(!active||!payload?.length) return null;
  return(
    <div style={{background:"#1e293b",border:"1px solid #334155",borderRadius:8,
                 padding:"8px 12px",fontSize:12}}>
      <div style={{color:"#94a3b8",marginBottom:4}}>{label}</div>
      {payload.map((p,i)=>(
        <div key={i} style={{color:p.color}}>
          {p.name}: {typeof p.value==="number"?p.value.toFixed(3):p.value}
        </div>
      ))}
    </div>
  );
};

export default function App(){
  const [transactions, setTransactions] = useState([]);
  const [chartData,    setChartData]    = useState([]);
  const [typeData,     setTypeData]     = useState([]);
  const [routeData,    setRouteData]    = useState([]);
  const [alerts,       setAlerts]       = useState([]);
  const [wsStatus,     setWsStatus]     = useState("connecting");
  const [selected,     setSelected]     = useState(null);
  const [paused,       setPaused]       = useState(false);
  const [maxTxns,      setMaxTxns]      = useState(100);
  const [reached,      setReached]      = useState(false);
  const [stats,        setStats]        = useState(null);
  const [activeTab,    setActiveTab]    = useState("feed");

  const wsRef      = useRef(null);
  const pausedRef  = useRef(false);
  const maxTxnsRef = useRef(100);   // always current cap — safe inside WS closure
  const txnCountRef= useRef(0);     // always current count — safe inside WS closure
  const chartBuf   = useRef([]);
  const typeRef    = useRef({});
  const routeRef   = useRef({});

  useEffect(()=>{pausedRef.current=paused;},[paused]);
  // Keep refs in sync with state so WS closures never read stale values
  useEffect(()=>{maxTxnsRef.current=maxTxns;},[maxTxns]);

  useEffect(()=>{
    const poll=async()=>{
      try{const r=await fetch(`${API_URL}/stats`);if(r.ok)setStats(await r.json());}catch{}
    };
    poll();const id=setInterval(poll,5000);return()=>clearInterval(id);
  },[]);

  const connect=useCallback(()=>{
    try{
      const ws=new WebSocket(WS_URL);
      wsRef.current=ws;
      ws.onopen=()=>setWsStatus("live");
      ws.onclose=()=>{setWsStatus("reconnecting");setTimeout(connect,3000);};
      ws.onerror=()=>{setWsStatus("error");ws.close();};
      ws.onmessage=(e)=>{
        const msg=JSON.parse(e.data);
        if(msg.type==="CONNECTED") return;
        if(pausedRef.current) return;
        // FRAUD_ALERT is only for alert banners — TRANSACTION handles the feed
        if(msg.type==="FRAUD_ALERT"){
          setAlerts(p=>[{...msg,id:msg.transaction_id},...p].slice(0,5));
          return;
        }
        if(msg.type!=="TRANSACTION") return;

        // Read cap from ref — never stale even after reconnects
        const cap = maxTxnsRef.current;
        setTransactions(prev=>{
          // Deduplicate by transaction_id — never show the same txn twice
          if(prev.some(t=>t.transaction_id===msg.transaction_id)) return prev;
          // Enforce cap using ref value — fixes stale closure bug
          if(prev.length>=cap) return prev;
          const next=[msg,...prev];
          // Sync count ref for external checks
          txnCountRef.current=next.length;

          // Chart
          chartBuf.current.push({
            t:ts(msg.timestamp),
            prob:msg.fraud_probability,
            fraud:msg.is_fraud?msg.fraud_probability:0,
          });
          const chartCap=Math.min(maxTxnsRef.current,80);
          if(chartBuf.current.length>chartCap) chartBuf.current.shift();
          setChartData([...chartBuf.current]);

          // Type counts
          typeRef.current[msg.txn_type]=(typeRef.current[msg.txn_type]||0)+1;
          setTypeData(Object.entries(typeRef.current).map(([n,v])=>({name:n,val:v})));

          // Signal type counts
          const sig=msg.signal_type||"mixed";
          routeRef.current[sig]=(routeRef.current[sig]||0)+1;
          setRouteData(Object.entries(routeRef.current).map(([n,v])=>({
            name:n,val:v,fill:SIG_COLOR[n]||"#64748b"
          })));

          // Fraud alerts are handled by FRAUD_ALERT messages above

          return next;
        });
      };
    }catch{setWsStatus("error");setTimeout(connect,3000);}
  // Only depends on stable refs now — no maxTxns in dependency array
  // eslint-disable-next-line react-hooks/exhaustive-deps
  },[]);

  // Sync reached state outside setState to avoid React 18 batching issues
  useEffect(()=>{
    setReached(transactions.length>=maxTxns);
  },[transactions.length, maxTxns]);

  useEffect(()=>{connect();return()=>wsRef.current?.close();},[connect]);

  const clearAll=()=>{
    setTransactions([]);setChartData([]);setTypeData([]);
    setRouteData([]);setAlerts([]);setReached(false);
    chartBuf.current=[];typeRef.current={};routeRef.current={};
  };

  const fraudCount=transactions.filter(t=>t.is_fraud).length;
  const fraudRate=transactions.length?fraudCount/transactions.length:0;
  const ruleBlocks=transactions.filter(t=>t.rule_fired).length;
  const committees=transactions.filter(t=>t.routing_path==="committee").length;

  const tabs=[
    {id:"feed",    label:"Live Feed"},
    {id:"routing", label:"Routing"},
    {id:"rules",   label:"Rules"},
  ];

  return(
    <div style={{minHeight:"100vh",background:"#0a0e1a",color:"#e2e8f0",
                 padding:"20px",fontFamily:"-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif",
                 paddingRight:selected?504:20}}>
      <style>{`
        @keyframes slideIn{from{transform:translateY(-6px);opacity:0}to{transform:translateY(0);opacity:1}}
        @keyframes pulse{0%,100%{opacity:1}50%{opacity:0.4}}
        ::-webkit-scrollbar{width:5px}::-webkit-scrollbar-track{background:#0a0e1a}
        ::-webkit-scrollbar-thumb{background:#334155;border-radius:3px}
      `}</style>

      {/* Header */}
      <div style={{display:"flex",alignItems:"center",justifyContent:"space-between",marginBottom:18}}>
        <div style={{display:"flex",alignItems:"center",gap:12}}>
          <div style={{width:34,height:34,background:"linear-gradient(135deg,#6366f1,#8b5cf6)",
                       borderRadius:10,display:"flex",alignItems:"center",
                       justifyContent:"center",fontSize:17}}>🛡</div>
          <div>
            <h1 style={{fontSize:20,fontWeight:700,color:"#f1f5f9",
                        letterSpacing:"-0.03em"}}>FraudShield</h1>
            <div style={{fontSize:11,color:"#475569"}}>v6.0 — Complete fraud intelligence</div>
          </div>
        </div>
        <div style={{display:"flex",alignItems:"center",gap:8}}>
          <div style={{display:"flex",alignItems:"center",gap:4}}>
            <span style={{fontSize:11,color:"#94a3b8",background:"#111827",
                          border:"1px solid #1e293b",borderRadius:6,padding:"4px 10px",
                          minWidth:70,textAlign:"center"}}>
              {transactions.length}/{maxTxns}
              {reached&&<span style={{color:"#ef4444",marginLeft:4}}>●</span>}
            </span>
            {[50,100,200,500].map(n=>(
              <button key={n} onClick={()=>{if(n!==maxTxns){setMaxTxns(n);clearAll();}}} style={{
                background:maxTxns===n?"#6366f1":"#111827",
                border:`1px solid ${maxTxns===n?"#6366f1":"#334155"}`,
                color:maxTxns===n?"white":"#475569",
                borderRadius:6,padding:"3px 8px",cursor:"pointer",fontSize:11}}>
                {n}
              </button>
            ))}
          </div>
          <button onClick={()=>setPaused(p=>!p)} style={{
            background:paused?"#052e16":"#111827",
            border:`1px solid ${paused?"#22c55e":"#334155"}`,
            color:paused?"#22c55e":"#94a3b8",
            borderRadius:7,padding:"5px 12px",cursor:"pointer",fontSize:12,fontWeight:600}}>
            {paused?"▶ Resume":"⏸ Pause"}
          </button>
          <button onClick={clearAll} style={{background:"#111827",border:"1px solid #334155",
            color:"#94a3b8",borderRadius:7,padding:"5px 10px",cursor:"pointer",fontSize:12}}>
            Clear
          </button>
          <div style={{display:"flex",alignItems:"center",gap:6}}>
            <div style={{width:7,height:7,borderRadius:"50%",
              background:wsStatus==="live"?"#22c55e":wsStatus==="reconnecting"?"#f59e0b":"#ef4444",
              animation:wsStatus==="live"?"pulse 2s infinite":"none"}}/>
            <span style={{fontSize:11,color:"#64748b",textTransform:"capitalize"}}>{wsStatus}</span>
          </div>
        </div>
      </div>

      {/* Alert banners */}
      {alerts.slice(0,2).map((a,i)=>(
        <div key={a.id||i} style={{background:"#450a0a",border:"1px solid #ef444466",
             borderRadius:9,padding:"10px 14px",marginBottom:8,
             display:"flex",alignItems:"center",gap:10,animation:"slideIn 0.3s ease"}}>
          <span style={{fontSize:16}}>🚨</span>
          <div style={{flex:1}}>
            <div style={{color:"#fca5a5",fontWeight:600,fontSize:12}}>
              {a.risk_level} | {pct(a.fraud_probability)}
              {a.rule_fired&&<span style={{marginLeft:8,color:"#fbbf24"}}>
                [Rule: {a.rule_name}]
              </span>}
            </div>
            <div style={{color:"#94a3b8",fontSize:11,marginTop:2}}>
              {fmt(a.amount)} · {a.txn_type} · {a.merchant_category}
              {a.signal_type&&<>&nbsp;·&nbsp;<SignalBadge type={a.signal_type}/></>}
            </div>
            {a.explanation&&(
              <div style={{color:"#64748b",fontSize:11,marginTop:4,fontStyle:"italic"}}>
                {a.explanation.slice(0,120)}…
              </div>
            )}
          </div>
          <button onClick={()=>setAlerts(p=>p.filter(x=>x.id!==a.id))}
            style={{background:"none",border:"none",color:"#64748b",cursor:"pointer",fontSize:14}}>✕</button>
        </div>
      ))}

      {/* KPIs */}
      <div style={{display:"flex",gap:10,marginBottom:16,flexWrap:"wrap"}}>
        <KpiCard label="Transactions" value={transactions.length.toLocaleString()} sub={`cap ${maxTxns}`} accent="#6366f1"/>
        <KpiCard label="Fraud Detected" value={fraudCount} sub={pct(fraudRate)+" rate"} accent="#ef4444" warn={fraudRate>0.2}/>
        <KpiCard label="Rule Blocks" value={ruleBlocks} sub="hard rule fired" accent="#f59e0b"/>
        <KpiCard label="Committee Votes" value={committees} sub="models disagreed" accent="#8b5cf6"/>
        <KpiCard label="Total Volume" value={fmt(transactions.reduce((s,t)=>s+(t.amount||0),0))} sub="this session" accent="#22c55e"/>
      </div>

      {/* Charts */}
      <div style={{display:"grid",gridTemplateColumns:"2fr 1fr 1fr",gap:12,marginBottom:14}}>
        <div style={{background:"#111827",borderRadius:11,padding:"16px 12px",border:"1px solid #1e293b"}}>
          <div style={{fontSize:11,color:"#64748b",marginBottom:12,letterSpacing:"0.05em"}}>FRAUD PROBABILITY — LIVE</div>
          <ResponsiveContainer width="100%" height={160}>
            <AreaChart data={chartData} margin={{top:4,right:4,bottom:4,left:-24}}>
              <defs>
                <linearGradient id="pg" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#6366f1" stopOpacity={0.3}/>
                  <stop offset="95%" stopColor="#6366f1" stopOpacity={0}/>
                </linearGradient>
                <linearGradient id="fg" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#ef4444" stopOpacity={0.5}/>
                  <stop offset="95%" stopColor="#ef4444" stopOpacity={0}/>
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b"/>
              <XAxis dataKey="t" tick={{fontSize:9,fill:"#475569"}} interval="preserveStartEnd"/>
              <YAxis domain={[0,1]} tick={{fontSize:9,fill:"#475569"}}/>
              <Tooltip content={<Tooltip2/>}/>
              <Area type="monotone" dataKey="prob" stroke="#6366f1" fill="url(#pg)" name="All" strokeWidth={1.5} dot={false}/>
              <Area type="monotone" dataKey="fraud" stroke="#ef4444" fill="url(#fg)" name="Fraud" strokeWidth={2} dot={false}/>
            </AreaChart>
          </ResponsiveContainer>
        </div>
        <div style={{background:"#111827",borderRadius:11,padding:"16px 12px",border:"1px solid #1e293b"}}>
          <div style={{fontSize:11,color:"#64748b",marginBottom:12,letterSpacing:"0.05em"}}>TX TYPES</div>
          <ResponsiveContainer width="100%" height={160}>
            <BarChart data={typeData} margin={{top:4,right:4,bottom:4,left:-24}}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b"/>
              <XAxis dataKey="name" tick={{fontSize:9,fill:"#475569"}}/>
              <YAxis tick={{fontSize:9,fill:"#475569"}}/>
              <Tooltip content={<Tooltip2/>}/>
              <Bar dataKey="val" name="count" radius={[4,4,0,0]}>
                {typeData.map((e,i)=><Cell key={i} fill={TYPE_COLOR[e.name]||"#6366f1"}/>)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
        <div style={{background:"#111827",borderRadius:11,padding:"16px 12px",border:"1px solid #1e293b"}}>
          <div style={{fontSize:11,color:"#64748b",marginBottom:12,letterSpacing:"0.05em"}}>SIGNAL ROUTING</div>
          <ResponsiveContainer width="100%" height={160}>
            <PieChart>
              <Pie data={routeData} cx="50%" cy="50%" innerRadius={40} outerRadius={60} dataKey="val" nameKey="name">
                {routeData.map((e,i)=><Cell key={i} fill={e.fill}/>)}
              </Pie>
              <Tooltip content={<Tooltip2/>}/>
              <Legend iconSize={8} formatter={v=><span style={{color:"#94a3b8",fontSize:10}}>{v}</span>}/>
            </PieChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Tabs */}
      <div style={{display:"flex",gap:2,marginBottom:12,background:"#0f172a",
                   borderRadius:9,padding:4,width:"fit-content"}}>
        {tabs.map(t=>(
          <button key={t.id} onClick={()=>setActiveTab(t.id)} style={{
            background:activeTab===t.id?"#1e293b":"none",
            border:"none",color:activeTab===t.id?"#e2e8f0":"#475569",
            borderRadius:7,padding:"5px 14px",cursor:"pointer",fontSize:12,fontWeight:600}}>
            {t.label}
          </button>
        ))}
      </div>

      {/* Transaction feed */}
      {activeTab==="feed"&&(
        <div style={{background:"#111827",borderRadius:11,border:"1px solid #1e293b",overflow:"hidden"}}>
          <div style={{display:"grid",gridTemplateColumns:"110px 75px 70px 65px 90px 85px 1fr",
                       gap:6,padding:"8px 12px",background:"#0f172a",
                       borderBottom:"1px solid #1e293b",fontSize:10,fontWeight:600,
                       color:"#475569",letterSpacing:"0.06em",textTransform:"uppercase"}}>
            <div>ID</div><div>Type</div><div style={{textAlign:"right"}}>Amount</div>
            <div style={{textAlign:"right"}}>Prob</div><div style={{textAlign:"center"}}>Risk</div>
            <div>Signal</div><div>Time</div>
          </div>
          <div style={{maxHeight:380,overflowY:"auto"}}>
            {transactions.length===0?(
              <div style={{padding:"32px",textAlign:"center",color:"#475569",fontSize:13}}>
                Waiting for transactions…
                <br/><span style={{fontSize:11,color:"#334155",marginTop:8,display:"block"}}>
                  python -m uvicorn api.main:app --port 8000 --reload
                </span>
              </div>
            ):transactions.map((txn,i)=>(
              <div key={txn.transaction_id||i}
                onClick={()=>setSelected(txn)}
                style={{display:"grid",gridTemplateColumns:"110px 75px 70px 65px 90px 85px 1fr",
                        gap:6,padding:"8px 12px",cursor:"pointer",
                        background:selected?.transaction_id===txn.transaction_id?"#1e293b":"transparent",
                        borderBottom:"1px solid #0f172a",fontSize:12,
                        borderLeft:`3px solid ${txn.is_fraud?RISK_COLOR[txn.risk_level]:"transparent"}`,
                        transition:"background 0.15s"}}>
                <div style={{color:"#475569",fontFamily:"monospace",overflow:"hidden",
                             textOverflow:"ellipsis",whiteSpace:"nowrap"}}>
                  {txn.transaction_id?.slice(0,12)}…
                </div>
                <div style={{color:TYPE_COLOR[txn.txn_type]||"#94a3b8",fontWeight:600}}>
                  {txn.txn_type}
                </div>
                <div style={{color:"#e2e8f0",textAlign:"right"}}>{fmt(txn.amount||0)}</div>
                <div style={{color:txn.fraud_probability>0.5?"#ef4444":
                                   txn.fraud_probability>0.2?"#f59e0b":"#22c55e",
                             textAlign:"right",fontWeight:600}}>
                  {pct(txn.fraud_probability||0)}
                </div>
                <div style={{display:"flex",justifyContent:"center"}}>
                  <RiskBadge level={txn.risk_level}/>
                </div>
                <div><SignalBadge type={txn.signal_type||"mixed"}/></div>
                <div style={{color:"#475569",fontSize:11}}>
                  {txn.timestamp?ts(txn.timestamp):"—"}
                  {txn.rule_fired&&<span style={{color:"#f59e0b",marginLeft:6}}>⚡</span>}
                  {txn.disagreement&&<span style={{color:"#8b5cf6",marginLeft:4}}>⚖</span>}
                </div>
              </div>
            ))}
          </div>
          <div style={{padding:"7px 12px",background:"#0f172a",borderTop:"1px solid #1e293b",
                       display:"flex",justifyContent:"space-between",fontSize:11,color:"#475569"}}>
            <span>{transactions.length} txns · <span style={{color:"#ef4444"}}>{fraudCount} fraud</span> · {pct(fraudRate)} rate · ⚡{ruleBlocks} rules · ⚖{committees} committees</span>
            <span>{reached?`Cap ${maxTxns} reached — click Clear`:`${maxTxns-transactions.length} remaining`}</span>
          </div>
        </div>
      )}

      {/* Routing stats */}
      {activeTab==="routing"&&(
        <div style={{background:"#111827",borderRadius:11,border:"1px solid #1e293b",padding:20}}>
          <div style={{fontSize:13,color:"#94a3b8",marginBottom:16}}>
            The router classifies every transaction into a signal type and sends it
            to the optimal model or committee. No fraud labels — purely from transaction mechanics.
          </div>
          <div style={{display:"grid",gridTemplateColumns:"repeat(3,1fr)",gap:12}}>
            {[["behavioral","#f59e0b","Behavioral signals dominate — proxy, device, velocity, balance drain"],
              ["ecommerce","#6366f1","E-commerce patterns — PAYMENT type, normal amounts, card-not-present"],
              ["mixed","#8b5cf6","Mixed signals — committee of all models used"]].map(([type,color,desc])=>{
              const count=routeRef.current[type]||0;
              const total=Object.values(routeRef.current).reduce((a,b)=>a+b,0)||1;
              return(
                <div key={type} style={{background:"#0f172a",borderRadius:9,padding:14,
                                        border:`1px solid ${color}33`}}>
                  <div style={{fontSize:12,color,fontWeight:600,marginBottom:6,
                               textTransform:"uppercase"}}>{type}</div>
                  <div style={{fontSize:28,fontWeight:700,color,marginBottom:6}}>
                    {Math.round(100*count/total)}%
                  </div>
                  <div style={{fontSize:11,color:"#475569",lineHeight:1.5}}>{desc}</div>
                </div>
              );
            })}
          </div>
          {/* Model weight table */}
          <div style={{marginTop:16,background:"#0f172a",borderRadius:9,
                       border:"1px solid #1e293b",overflow:"hidden"}}>
            <div style={{padding:"10px 14px",borderBottom:"1px solid #1e293b",
                         fontSize:11,color:"#64748b",letterSpacing:"0.05em",
                         textTransform:"uppercase"}}>
              Model weights by signal type
            </div>
            <table style={{width:"100%",borderCollapse:"collapse",fontSize:12}}>
              <thead>
                <tr style={{background:"#111827"}}>
                  {["Signal","IEEE-CIS","Live model","Online SGD","What fires"].map(h=>(
                    <td key={h} style={{padding:"8px 12px",color:"#475569",
                                        fontWeight:600,fontSize:11}}>{h}</td>
                  ))}
                </tr>
              </thead>
              <tbody>
                {[
                  ["behavioral","15%","75%","10%","Live model — behavioral flags","#f59e0b"],
                  ["ecommerce","75%","20%","5%","IEEE model — real card patterns","#6366f1"],
                  ["mixed","40%","50%","10%","Balanced ensemble","#8b5cf6"],
                  ["committee","~33%","~33%","~33%","Equal vote — models disagreed","#ef4444"],
                ].map(([sig,ieee,live,online,desc,color])=>(
                  <tr key={sig} style={{borderTop:"1px solid #0f172a"}}>
                    <td style={{padding:"10px 12px"}}><SignalBadge type={sig}/></td>
                    <td style={{padding:"10px 12px",color:"#8b5cf6",fontWeight:600}}>{ieee}</td>
                    <td style={{padding:"10px 12px",color:"#6366f1",fontWeight:600}}>{live}</td>
                    <td style={{padding:"10px 12px",color:"#14b8a6",fontWeight:600}}>{online}</td>
                    <td style={{padding:"10px 12px",color:"#64748b",fontSize:11}}>{desc}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {stats?.routing&&(
            <div style={{marginTop:12,padding:14,background:"#0f172a",borderRadius:9,
                         border:"1px solid #1e293b",display:"grid",
                         gridTemplateColumns:"repeat(4,1fr)",gap:12}}>
              {Object.entries(stats.routing).filter(([k])=>
                ["behavioral_pct","ecommerce_pct","mixed_pct","committee_pct"].includes(k)
              ).map(([k,v])=>(
                <div key={k} style={{textAlign:"center"}}>
                  <div style={{fontSize:22,fontWeight:700,
                    color:k.includes("behavioral")?"#f59e0b":
                          k.includes("ecommerce")?"#6366f1":
                          k.includes("mixed")?"#8b5cf6":"#ef4444"}}>
                    {v}%
                  </div>
                  <div style={{fontSize:11,color:"#475569",marginTop:4}}>
                    {k.replace("_pct","")}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Rules */}
      {activeTab==="rules"&&(
        <div style={{background:"#111827",borderRadius:11,border:"1px solid #1e293b",padding:20}}>
          <div style={{fontSize:13,color:"#94a3b8",marginBottom:16}}>
            Hard deterministic rules fire before the ML model.
            They catch obvious fraud instantly and provide an auditable decision trail.
            ⚡ = rule fired on a transaction in the feed.
          </div>
          {stats?.rules?.by_rule&&Object.entries(stats.rules.by_rule).map(([name,count])=>(
            <div key={name} style={{display:"flex",alignItems:"center",justifyContent:"space-between",
                                    padding:"10px 0",borderBottom:"1px solid #1e293b"}}>
              <div>
                <div style={{fontSize:13,color:"#e2e8f0",fontWeight:600}}>{name}</div>
              </div>
              <div style={{fontSize:14,color:"#f59e0b",fontWeight:700}}>{count}× fired</div>
            </div>
          ))}
          {(!stats?.rules?.by_rule||Object.keys(stats.rules.by_rule).length===0)&&(
            <div style={{color:"#475569",fontSize:13}}>No rules fired yet — waiting for transactions…</div>
          )}
        </div>
      )}

      {/* Investigation panel */}
      <InvestigationPanel txn={selected} onClose={()=>setSelected(null)}/>

      <div style={{marginTop:14,textAlign:"center",fontSize:11,color:"#1e293b"}}>
        FraudShield v6.0 · Rules + Router + IEEE + Live + Online SGD · Fully blind detection
      </div>
    </div>
  );
}
