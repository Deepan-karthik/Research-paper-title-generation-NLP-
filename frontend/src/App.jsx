import { useState, useRef, useCallback, useEffect } from "react";

const PIPELINE_STEPS = [
  "Tokenizing abstract with SciBERT…",
  "Encoding contextual embeddings…",
  "Running transformer decoder…",
  "Applying copy mechanism…",
  "Beam search decoding…",
];

const SAMPLES = [
  {
    label: "NLP",
    text: "We introduce a novel self-supervised pre-training objective for natural language understanding. Our model, trained on a large corpus of scientific literature, achieves state-of-the-art results on multiple NLP benchmarks including named entity recognition, question answering, and relation extraction. The architecture employs bidirectional attention mechanisms and domain-adaptive tokenization specifically designed for scientific vocabulary.",
  },
  {
    label: "ML",
    text: "There is a growing interest in using Kalman-filter models in brain modelling. In turn, it is of considerable importance to make Kalman-filters amenable for reinforcement learning. In the usual formulation of optimal control it is computed off-line by solving a backward recursion. In this technical note we show that slight modification of the linear-quadratic Gaussian Kalman-filter model allows the on-line estimation of optimal control and makes the bridge to reinforcement learning. Moreover, the learning rule for value estimation assumes a Hebbian form weighted by the error of the value estimation.",
  }
];

/* ── Icons ── */
function IconGenerate({ size=18, color="currentColor" }) {
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke={color} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>;
}
function IconAbout({ size=18, color="currentColor" }) {
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke={color} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/></svg>;
}
function IconArch({ size=18, color="currentColor" }) {
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke={color} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><rect x="2" y="3" width="6" height="6" rx="1"/><rect x="16" y="3" width="6" height="6" rx="1"/><rect x="9" y="15" width="6" height="6" rx="1"/><path d="M5 9v3h14V9"/><path d="M12 12v3"/></svg>;
}
function IconMetrics({ size=18, color="currentColor" }) {
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke={color} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>;
}
function IconDataset({ size=18, color="currentColor" }) {
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke={color} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>;
}
function IconMenu({ size=20 }) {
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round"><line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="12" x2="21" y2="12"/><line x1="3" y1="18" x2="21" y2="18"/></svg>;
}
function IconClose({ size=20 }) {
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>;
}

const NAV_ITEMS = [
  { id:"about",        icon:IconAbout,    label:"About the Model" },
  { id:"generate",     icon:IconGenerate, label:"Generate Title"  },
  { id:"architecture", icon:IconArch,     label:"Architecture"    },
  { id:"metrics",      icon:IconMetrics,  label:"Performance"     },
  { id:"dataset",      icon:IconDataset,  label:"Dataset"         },
];

/* ── Reusable primitives ── */
function Tag({ children, color="#2563eb" }) {
  return (
    <span style={{
      display:"inline-block", padding:"2px 10px", borderRadius:4,
      background:color+"14", border:`1px solid ${color}33`,
      color, fontSize:11, fontWeight:600, letterSpacing:0.5,
      fontFamily:"'DM Mono',monospace",
    }}>{children}</span>
  );
}

function SectionHeading({ label, title, subtitle }) {
  return (
    <div style={{ marginBottom:36 }}>
      <div style={{ fontSize:11, fontWeight:700, letterSpacing:2, color:"#2563eb", textTransform:"uppercase", marginBottom:10, fontFamily:"'DM Mono',monospace" }}>{label}</div>
      <h2 style={{ fontSize:"clamp(22px,3vw,32px)", fontWeight:700, color:"#0f172a", fontFamily:"'Fraunces',Georgia,serif", lineHeight:1.25, margin:"0 0 12px" }}>{title}</h2>
      {subtitle && <p style={{ color:"#64748b", fontSize:15, lineHeight:1.7, maxWidth:560, margin:0 }}>{subtitle}</p>}
    </div>
  );
}

function Card({ children, style={} }) {
  return (
    <div style={{
      background:"#fff", border:"1px solid #e2e8f0", borderRadius:12,
      padding:"24px 28px", boxShadow:"0 1px 4px rgba(0,0,0,0.05)", ...style,
    }}>{children}</div>
  );
}

function StatCard({ value, label, sub, accent="#2563eb" }) {
  return (
    <div style={{ background:"#fff", border:"1px solid #e2e8f0", borderRadius:12, padding:"24px 20px", textAlign:"center", boxShadow:"0 1px 4px rgba(0,0,0,0.05)" }}>
      <div style={{ fontSize:34, fontWeight:800, color:accent, fontFamily:"'Fraunces',Georgia,serif", lineHeight:1 }}>{value}</div>
      <div style={{ fontSize:13, fontWeight:600, color:"#0f172a", marginTop:8 }}>{label}</div>
      {sub && <div style={{ fontSize:11, color:"#94a3b8", marginTop:4 }}>{sub}</div>}
    </div>
  );
}

function ProgressBar({ value, max, color="#2563eb" }) {
  return (
    <div style={{ background:"#f1f5f9", borderRadius:99, height:8, overflow:"hidden" }}>
      <div style={{ width:`${(value/max)*100}%`, height:"100%", background:color, borderRadius:99, transition:"width 1s ease" }}/>
    </div>
  );
}

function Spinner({ size=18, color="#2563eb" }) {
  return <div style={{ width:size, height:size, borderRadius:"50%", border:`2px solid ${color}30`, borderTopColor:color, animation:"spin 0.8s linear infinite", flexShrink:0 }}/>;
}

function Cursor() {
  return <span style={{ display:"inline-block", width:2, height:"1em", background:"#2563eb", marginLeft:2, verticalAlign:"middle", animation:"blink 1s step-end infinite" }}/>;
}

/* ══════════════════════════════════════════
   PAGE: Generate
══════════════════════════════════════════ */
function PageGenerate() {
  const [tab,         setTab]        = useState("text");
  const [abstract,    setAbstract]   = useState("");
  const [pdfName,     setPdfName]    = useState("");
  const [pdfAbstract, setPdfAbstract]= useState("");
  const [stage,       setStage]      = useState("idle");
  const [loadMsg,     setLoadMsg]    = useState("");
  const [result,      setResult]     = useState(null);
  const [errorMsg,    setErrorMsg]   = useState("");
  const [typedTitle,  setTypedTitle] = useState("");
  const [beamWidth,   setBeamWidth]  = useState(5);
  const [maxLen,      setMaxLen]     = useState(20);
  const [copied,      setCopied]     = useState(false);
  const fileRef   = useRef();
  const typingRef = useRef();

  const activeAbstract = tab==="text" ? abstract : pdfAbstract;
  const wordCount      = activeAbstract.trim() ? activeAbstract.trim().split(/\s+/).length : 0;
  const canGenerate    = activeAbstract.trim().length>0 && !["loading","extracting"].includes(stage);

  const typeTitle = (title) => {
    setTypedTitle(""); let i=0; clearInterval(typingRef.current);
    typingRef.current = setInterval(()=>{ if(i<=title.length){setTypedTitle(title.slice(0,i));i++;}else clearInterval(typingRef.current); },32);
  };

  const handleFile = async (file) => {
    if(!file?.name?.toLowerCase().endsWith(".pdf")) return;
    setPdfName(file.name); setStage("extracting"); setPdfAbstract("");
    const fd=new FormData(); fd.append("pdf",file);
    try {
      const res=await fetch("/extract-abstract",{method:"POST",body:fd});
      const data=await res.json();
      if(!res.ok) throw new Error(data.error||"Extraction failed");
      setPdfAbstract(data.abstract); setStage("idle");
    } catch(err){ setErrorMsg(err.message); setStage("error"); }
  };

  const handleDrop = useCallback((e)=>{ e.preventDefault(); handleFile(e.dataTransfer.files[0]); },[]);

  const handleGenerate = async () => {
    if(!activeAbstract.trim()) return;
    setStage("loading"); setResult(null); setTypedTitle(""); setErrorMsg("");
    let si=0;
    const iv=setInterval(()=>{ if(si<PIPELINE_STEPS.length) setLoadMsg(PIPELINE_STEPS[si++]); },650);
    try {
      const res=await fetch("/generate",{
        method:"POST", headers:{"Content-Type":"application/json"},
        body:JSON.stringify({abstract:activeAbstract,beam_width:beamWidth,max_len:maxLen}),
      });
      const data=await res.json(); clearInterval(iv);
      if(!res.ok) throw new Error(data.error||"Generation failed");
      setResult({title:data.title,domain:data.domain,wordCount}); setStage("done"); typeTitle(data.title);
    } catch(err){ clearInterval(iv); setErrorMsg(err.message); setStage("error"); }
  };

  const handleReset = () => {
    setStage("idle"); setResult(null); setTypedTitle("");
    setAbstract(""); setPdfAbstract(""); setPdfName(""); setErrorMsg("");
    clearInterval(typingRef.current);
  };

  return (
    <div style={{ animation:"fadeIn 0.3s ease" }}>
      <div style={{ marginBottom:32 }}>
        <div style={{ fontSize:11, fontWeight:700, letterSpacing:2, color:"#2563eb", textTransform:"uppercase", marginBottom:8, fontFamily:"'DM Mono',monospace" }}>Title Generation</div>
        <h1 style={{ fontSize:"clamp(24px,3vw,34px)", fontWeight:700, color:"#0f172a", fontFamily:"'Fraunces',Georgia,serif", margin:"0 0 10px" }}>Generate Paper Title</h1>
        <p style={{ color:"#64748b", fontSize:15, margin:0, lineHeight:1.7, maxWidth:520 }}>Paste an abstract or upload a PDF. The model generates a concise, accurate title using SciBERT and a copy-mechanism decoder.</p>
      </div>

      <div style={{ display:"grid", gridTemplateColumns:"1fr 360px", gap:24, alignItems:"start" }} className="gen-grid">

        {/* Left */}
        <div style={{ display:"flex", flexDirection:"column", gap:20 }}>
          <Card>
            {/* Tabs */}
            <div style={{ display:"flex", borderBottom:"1px solid #f1f5f9", marginBottom:20 }}>
              {[{id:"text",label:"Paste Abstract"},{id:"pdf",label:"Upload PDF"}].map((t)=>(
                <button key={t.id} onClick={()=>setTab(t.id)} style={{
                  padding:"8px 20px", border:"none", borderBottom:tab===t.id?"2px solid #2563eb":"2px solid transparent",
                  background:"none", color:tab===t.id?"#2563eb":"#94a3b8", fontSize:13, fontWeight:600,
                  cursor:"pointer", transition:"all 0.15s", marginBottom:-1, fontFamily:"inherit",
                }}>{t.label}</button>
              ))}
            </div>

            {tab==="text" && (
              <div>
                <div style={{ position:"relative" }}>
                  <textarea value={abstract} onChange={(e)=>setAbstract(e.target.value)}
                    placeholder="Paste the full abstract of the research paper here. The model works best with abstracts of 80–300 words..."
                    rows={7} style={{
                      width:"100%", border:"1px solid #e2e8f0", borderRadius:8,
                      padding:"14px 14px 36px", fontSize:14, color:"#1e293b",
                      lineHeight:1.75, fontFamily:"inherit", boxSizing:"border-box",
                      background:"#fafafa",
                    }}/>
                  <div style={{ position:"absolute", bottom:10, left:14, right:14, display:"flex", justifyContent:"space-between" }}>
                    <span style={{ fontSize:11, color:wordCount>400?"#ef4444":"#94a3b8" }}>{wordCount} words</span>
                    {abstract && <button onClick={()=>setAbstract("")} style={{ background:"none", border:"none", color:"#94a3b8", fontSize:11, cursor:"pointer" }}>Clear</button>}
                  </div>
                </div>
                <div style={{ display:"flex", gap:8, marginTop:14, flexWrap:"wrap", alignItems:"center" }}>
                  <span style={{ fontSize:12, color:"#94a3b8" }}>Load sample:</span>
                  {SAMPLES.map((s)=>(
                    <button key={s.label} onClick={()=>setAbstract(s.text)} style={{
                      padding:"4px 12px", borderRadius:6, border:"1px solid #e2e8f0",
                      background:"#fff", fontSize:12, color:"#475569", cursor:"pointer", fontFamily:"inherit",
                    }}
                    onMouseEnter={e=>{e.currentTarget.style.borderColor="#2563eb";e.currentTarget.style.color="#2563eb";}}
                    onMouseLeave={e=>{e.currentTarget.style.borderColor="#e2e8f0";e.currentTarget.style.color="#475569";}}
                    >{s.label}</button>
                  ))}
                </div>
              </div>
            )}

            {tab==="pdf" && (
              <div>
                <div className="drop-zone" onDrop={handleDrop} onDragOver={(e)=>e.preventDefault()} onClick={()=>fileRef.current.click()}
                  style={{ border:"1.5px dashed #cbd5e1", borderRadius:10, padding:"36px 20px", textAlign:"center", cursor:"pointer", background:"#fafafa", transition:"all 0.2s" }}>
                  <input ref={fileRef} type="file" accept=".pdf" style={{ display:"none" }} onChange={(e)=>handleFile(e.target.files[0])}/>
                  {stage==="extracting" ? (
                    <div style={{ display:"flex", flexDirection:"column", alignItems:"center", gap:10, color:"#2563eb" }}>
                      <Spinner size={28} color="#2563eb"/><span style={{ fontSize:13 }}>Extracting abstract…</span>
                    </div>
                  ) : pdfName ? (
                    <div>
                      <div style={{ fontSize:28, marginBottom:8 }}>📄</div>
                      <div style={{ fontSize:14, fontWeight:600, color:"#1e293b" }}>{pdfName}</div>
                      <div style={{ fontSize:12, color:"#22c55e", marginTop:6 }}>✓ Abstract extracted successfully</div>
                      <div style={{ fontSize:11, color:"#94a3b8", marginTop:4 }}>Click to replace</div>
                    </div>
                  ) : (
                    <div>
                      <div style={{ fontSize:32, marginBottom:10, color:"#cbd5e1" }}>⬆</div>
                      <div style={{ fontSize:14, fontWeight:600, color:"#475569" }}>Drop PDF here or click to browse</div>
                      <div style={{ fontSize:12, color:"#94a3b8", marginTop:6 }}>Text-based PDFs only · abstract auto-extracted</div>
                    </div>
                  )}
                </div>
                {pdfAbstract && (
                  <div style={{ marginTop:14, padding:"12px 14px", background:"#f0fdf4", border:"1px solid #bbf7d0", borderRadius:8 }}>
                    <div style={{ fontSize:11, fontWeight:700, color:"#15803d", marginBottom:6, textTransform:"uppercase", letterSpacing:0.5 }}>Extracted Abstract</div>
                    <p style={{ margin:0, fontSize:13, color:"#374151", lineHeight:1.65 }}>{pdfAbstract.slice(0,220)}{pdfAbstract.length>220?"…":""}</p>
                  </div>
                )}
              </div>
            )}
          </Card>

          {stage==="error" && (
            <div style={{ padding:"16px 20px", background:"#fef2f2", border:"1px solid #fecaca", borderRadius:10, display:"flex", gap:12 }}>
              <span style={{ fontSize:16 }}>⚠</span>
              <div>
                <div style={{ fontSize:13, fontWeight:600, color:"#dc2626", marginBottom:4 }}>Error</div>
                <div style={{ fontSize:13, color:"#ef4444" }}>{errorMsg}</div>
                <button onClick={handleReset} style={{ marginTop:10, padding:"5px 14px", background:"none", border:"1px solid #fca5a5", borderRadius:6, color:"#dc2626", fontSize:12, cursor:"pointer", fontFamily:"inherit" }}>Try again</button>
              </div>
            </div>
          )}

          {stage==="loading" && (
            <Card style={{ animation:"fadeIn 0.3s ease" }}>
              <div style={{ fontSize:12, fontWeight:700, color:"#0f172a", marginBottom:16, textTransform:"uppercase", letterSpacing:0.5 }}>Processing Pipeline</div>
              <div style={{ display:"flex", flexDirection:"column", gap:12 }}>
                {PIPELINE_STEPS.map((step,i)=>{
                  const active=step===loadMsg;
                  const done=PIPELINE_STEPS.indexOf(loadMsg)>i;
                  return (
                    <div key={step} style={{ display:"flex", alignItems:"center", gap:12 }}>
                      <div style={{
                        width:22, height:22, borderRadius:"50%", flexShrink:0,
                        background:done?"#2563eb":active?"#eff6ff":"#f8fafc",
                        border:`1.5px solid ${done?"#2563eb":active?"#93c5fd":"#e2e8f0"}`,
                        display:"flex", alignItems:"center", justifyContent:"center",
                        fontSize:10, color:done?"#fff":"#94a3b8",
                      }}>
                        {done?"✓":active?<Spinner size={10} color="#2563eb"/>:i+1}
                      </div>
                      <span style={{ fontSize:13, color:active?"#2563eb":done?"#64748b":"#94a3b8", fontWeight:active?500:400 }}>{step}</span>
                    </div>
                  );
                })}
              </div>
            </Card>
          )}

          {stage==="done" && result && (
            <Card style={{ borderLeft:"3px solid #2563eb", animation:"fadeIn 0.4s ease" }}>
              <div style={{ display:"flex", justifyContent:"space-between", alignItems:"flex-start", marginBottom:16 }}>
                <div>
                  <div style={{ fontSize:11, fontWeight:700, color:"#94a3b8", textTransform:"uppercase", letterSpacing:1, marginBottom:8 }}>Generated Title</div>
                  <Tag color="#2563eb">{result.domain}</Tag>
                </div>
                <div style={{ display:"flex", gap:8 }}>
                  <button onClick={()=>{navigator.clipboard.writeText(result.title);setCopied(true);setTimeout(()=>setCopied(false),2000);}}
                    style={{ padding:"6px 14px", borderRadius:7, border:"1px solid #e2e8f0", background:"#fff", fontSize:12, color:copied?"#16a34a":"#475569", cursor:"pointer", fontFamily:"inherit" }}>
                    {copied?"✓ Copied":"Copy"}
                  </button>
                  <button onClick={handleReset} style={{ padding:"6px 14px", borderRadius:7, border:"1px solid #e2e8f0", background:"#fff", fontSize:12, color:"#475569", cursor:"pointer", fontFamily:"inherit" }}>Reset</button>
                </div>
              </div>
              <p style={{ fontSize:"clamp(16px,2vw,20px)", fontWeight:700, color:"#0f172a", fontFamily:"'Fraunces',Georgia,serif", lineHeight:1.5, margin:0 }}>
                {typedTitle}{typedTitle.length<result.title.length && <Cursor/>}
              </p>
            </Card>
          )}
        </div>

        {/* Right config */}
        <div style={{ display:"flex", flexDirection:"column", gap:16, position:"sticky", top:24 }}>
          <Card>
            <div style={{ fontSize:12, fontWeight:700, color:"#0f172a", marginBottom:18, textTransform:"uppercase", letterSpacing:0.5 }}>Configuration</div>
            <div style={{ display:"flex", flexDirection:"column", gap:20 }}>
              {[
                {label:"Beam Width", val:beamWidth, set:setBeamWidth, min:1, max:10, lo:"1 — Faster", hi:"10 — Precise", unit:""},
                {label:"Max Length", val:maxLen,    set:setMaxLen,    min:5, max:30, lo:"5",          hi:"30",          unit:" tok"},
              ].map((s)=>(
                <div key={s.label}>
                  <div style={{ display:"flex", justifyContent:"space-between", marginBottom:10 }}>
                    <label style={{ fontSize:13, color:"#475569", fontWeight:500 }}>{s.label}</label>
                    <span style={{ fontSize:13, fontWeight:700, color:"#2563eb", fontFamily:"'DM Mono',monospace" }}>{s.val}{s.unit}</span>
                  </div>
                  <input type="range" min={s.min} max={s.max} step={1} value={s.val} onChange={(e)=>s.set(+e.target.value)} style={{ width:"100%" }}/>
                  <div style={{ display:"flex", justifyContent:"space-between", marginTop:5 }}>
                    <span style={{ fontSize:10, color:"#cbd5e1" }}>{s.lo}</span>
                    <span style={{ fontSize:10, color:"#cbd5e1" }}>{s.hi}</span>
                  </div>
                </div>
              ))}
            </div>
            <button onClick={handleGenerate} disabled={!canGenerate}
              style={{
                width:"100%", marginTop:24, padding:"13px", borderRadius:9, border:"none",
                background:canGenerate?"#2563eb":"#e2e8f0", color:canGenerate?"#fff":"#94a3b8",
                fontSize:14, fontWeight:600, cursor:canGenerate?"pointer":"not-allowed",
                transition:"background 0.2s", fontFamily:"inherit",
                display:"flex", alignItems:"center", justifyContent:"center", gap:8,
              }}
              onMouseEnter={e=>canGenerate&&(e.currentTarget.style.background="#1d4ed8")}
              onMouseLeave={e=>canGenerate&&(e.currentTarget.style.background="#2563eb")}>
              {stage==="loading"?<><Spinner size={16} color="#fff"/>Processing…</>:"Generate Title"}
            </button>
          </Card>

          <Card style={{ background:"#eff6ff", border:"1px solid #bfdbfe" }}>
            <div style={{ fontSize:12, fontWeight:700, color:"#1d4ed8", marginBottom:10, textTransform:"uppercase", letterSpacing:0.5 }}>Tips</div>
            <ul style={{ margin:0, paddingLeft:16, color:"#475569", fontSize:12, lineHeight:2.1 }}>
              <li>Aim for 80–300 word abstracts</li>
              <li>Higher beam width = better quality</li>
              <li>Domain is auto-detected from text</li>
              <li>PDF must be text-based, not scanned</li>
            </ul>
          </Card>

          {result && (
            <Card style={{ animation:"fadeIn 0.4s ease" }}>
              <div style={{ fontSize:12, fontWeight:700, color:"#0f172a", marginBottom:14, textTransform:"uppercase", letterSpacing:0.5 }}>Result Info</div>
              {[{k:"Domain",v:result.domain},{k:"Beam Width",v:beamWidth},{k:"Input Words",v:result.wordCount}].map(({k,v})=>(
                <div key={k} style={{ display:"flex", justifyContent:"space-between", padding:"8px 0", borderBottom:"1px solid #f1f5f9", fontSize:13 }}>
                  <span style={{ color:"#64748b" }}>{k}</span>
                  <span style={{ fontWeight:600, color:"#0f172a", fontFamily:"'DM Mono',monospace" }}>{v}</span>
                </div>
              ))}
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}

/* ══════════════════════════════════════════
   PAGE: About
══════════════════════════════════════════ */
function PageAbout() {
  return (
    <div style={{ animation:"fadeIn 0.3s ease" }}>
      <SectionHeading label="Overview" title="About the Model" subtitle="A scientific paper title generator built on domain-specific language models and sequence-to-sequence learning." />
      <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:20, marginBottom:24 }} className="two-col">
        <Card style={{ gridColumn:"1 / -1" }}>
          <h3 style={{ fontSize:16, fontWeight:700, color:"#0f172a", marginBottom:12, fontFamily:"'Fraunces',Georgia,serif" }}>What does it do?</h3>
          <p style={{ color:"#475569", fontSize:14, lineHeight:1.85, margin:"0 0 14px" }}>This system takes the abstract of a scientific paper as input and automatically generates a concise, informative title. It is designed to assist researchers in drafting, reviewing, or organizing academic publications.</p>
          <p style={{ color:"#475569", fontSize:14, lineHeight:1.85, margin:0 }}>The model identifies the research domain, extracts key concepts, and produces a title using beam search decoding — allowing control over the quality–speed tradeoff.</p>
        </Card>
        <Card>
          <h3 style={{ fontSize:15, fontWeight:700, color:"#0f172a", marginBottom:14, fontFamily:"'Fraunces',Georgia,serif" }}>Encoder</h3>
          <div style={{ display:"flex", gap:8, flexWrap:"wrap", marginBottom:14 }}>
            <Tag color="#2563eb">SciBERT</Tag><Tag color="#7c3aed">Bidirectional</Tag><Tag color="#0369a1">768-dim</Tag>
          </div>
          <p style={{ color:"#64748b", fontSize:13, lineHeight:1.8, margin:0 }}>SciBERT (allenai/scibert-scivocab-uncased) is pre-trained on 1.14M scientific papers from Semantic Scholar, making it highly effective at encoding domain-specific vocabulary and concepts.</p>
        </Card>
        <Card>
          <h3 style={{ fontSize:15, fontWeight:700, color:"#0f172a", marginBottom:14, fontFamily:"'Fraunces',Georgia,serif" }}>Decoder</h3>
          <div style={{ display:"flex", gap:8, flexWrap:"wrap", marginBottom:14 }}>
            <Tag color="#059669">Custom Transformer</Tag><Tag color="#0369a1">4 Layers</Tag><Tag color="#7c3aed">Copy Gate</Tag>
          </div>
          <p style={{ color:"#64748b", fontSize:13, lineHeight:1.8, margin:0 }}>A 4-layer autoregressive transformer decoder with multi-head cross-attention over encoder outputs. The copy mechanism allows the model to directly copy important tokens from the abstract into the title.</p>
        </Card>
      </div>
      <Card>
        <h3 style={{ fontSize:15, fontWeight:700, color:"#0f172a", marginBottom:16, fontFamily:"'Fraunces',Georgia,serif" }}>Supported Domains</h3>
        <div style={{ display:"flex", gap:10, flexWrap:"wrap" }}>
          {[{label:"NLP",color:"#2563eb"},{label:"Machine Learning",color:"#7c3aed"}].map((d)=>(
            <div key={d.label} style={{ padding:"8px 16px", borderRadius:8, background:d.color+"0d", border:`1px solid ${d.color}30`, fontSize:13, fontWeight:500, color:d.color }}>{d.label}</div>
          ))}
        </div>
      </Card>
    </div>
  );
}

/* ══════════════════════════════════════════
   PAGE: Architecture
══════════════════════════════════════════ */
function PageArchitecture() {
  const nodes=[
    {label:"Abstract Input",     sub:"Raw text string",           color:"#64748b"},
    {label:"SciBERT Encoder",    sub:"768-dim contextual vectors", color:"#2563eb"},
    {label:"Linear Projection",  sub:"768 → 256 dimensions",      color:"#7c3aed"},
    {label:"Transformer Decoder",sub:"4 layers · 8 heads",        color:"#059669"},
    {label:"Copy Gate (p_gen)",  sub:"Pointer + vocab blend",     color:"#0891b2"},
    {label:"Beam Search",        sub:"Width configurable",        color:"#d97706"},
    {label:"Generated Title",    sub:"Domain-prefixed output",    color:"#16a34a"},
  ];
  const blocks=[
    {title:"SciBERT Encoder",       color:"#2563eb", tags:["allenai/scibert-scivocab-uncased","110M params","Bidirectional"],    body:"SciBERT is fine-tuned from BERT on scientific text. It uses a domain-specific vocabulary of 30,000 tokens curated from scientific papers. Hidden size: 768. Attention heads: 12. Layers: 12."},
    {title:"Transformer Decoder",   color:"#059669", tags:["4 decoder layers","8 attention heads","256-dim hidden","Dropout 0.1"],body:"Each decoder layer consists of masked self-attention (causal), cross-attention over encoder states, and a position-wise feed-forward network. Pre-norm architecture with sinusoidal positional encodings."},
    {title:"Copy Mechanism",        color:"#0891b2", tags:["Pointer Network","p_gen gate","Mixed generation"],                   body:"A learned gate p_gen ∈ [0,1] is computed at each step. Final distribution: P(w) = p_gen × P_vocab(w) + (1 − p_gen) × Σ attention weights. This lets the model copy rare technical terms directly from input."},
    {title:"Beam Search Decoding",  color:"#d97706", tags:["Width 1–10","Length penalty","EOS stopping"],                       body:"Maintains top-k partial hypotheses at each step. Width=1 is greedy; width=5 is the default; width=10 gives maximum quality. Titles are post-processed to proper case before display."},
  ];
  return (
    <div style={{ animation:"fadeIn 0.3s ease" }}>
      <SectionHeading label="Architecture" title="Model Architecture" subtitle="End-to-end pipeline from raw abstract text to generated title using SciBERT encoder and a copy-mechanism transformer decoder." />
      <div style={{ display:"grid", gridTemplateColumns:"240px 1fr", gap:24 }} className="arch-grid">
        <Card style={{ padding:"24px 20px" }}>
          <div style={{ fontSize:11, fontWeight:700, color:"#94a3b8", letterSpacing:1, textTransform:"uppercase", marginBottom:16 }}>Pipeline</div>
          {nodes.map((n,i)=>(
            <div key={n.label}>
              <div style={{ display:"flex", alignItems:"center", gap:12 }}>
                <div style={{ width:36, height:36, borderRadius:8, flexShrink:0, background:n.color+"12", border:`1.5px solid ${n.color}40`, display:"flex", alignItems:"center", justifyContent:"center", fontSize:14, color:n.color }}>⬡</div>
                <div>
                  <div style={{ fontSize:13, fontWeight:600, color:"#0f172a" }}>{n.label}</div>
                  <div style={{ fontSize:11, color:"#94a3b8", marginTop:1 }}>{n.sub}</div>
                </div>
              </div>
              {i<nodes.length-1 && <div style={{ width:1, height:14, background:"#e2e8f0", margin:"4px 0 4px 17px" }}/>}
            </div>
          ))}
        </Card>
        <div style={{ display:"flex", flexDirection:"column", gap:16 }}>
          {blocks.map((b)=>(
            <Card key={b.title}>
              <div style={{ display:"flex", alignItems:"flex-start", gap:12, marginBottom:12 }}>
                <div style={{ width:3, height:40, background:b.color, borderRadius:2, flexShrink:0, marginTop:2 }}/>
                <div>
                  <h3 style={{ margin:"0 0 8px", fontSize:15, fontWeight:700, color:"#0f172a", fontFamily:"'Fraunces',Georgia,serif" }}>{b.title}</h3>
                  <div style={{ display:"flex", gap:6, flexWrap:"wrap" }}>{b.tags.map((t)=><Tag key={t} color={b.color}>{t}</Tag>)}</div>
                </div>
              </div>
              <p style={{ margin:0, fontSize:13, color:"#64748b", lineHeight:1.8 }}>{b.body}</p>
            </Card>
          ))}
        </div>
      </div>
    </div>
  );
}

/* ══════════════════════════════════════════
   PAGE: Metrics
══════════════════════════════════════════ */
function PageMetrics() {
  const [animated,setAnimated]=useState(false);
  useEffect(()=>{ setTimeout(()=>setAnimated(true),150); },[]);
  const rouge=[{label:"ROUGE-1",value:42.3,max:60,color:"#2563eb"},{label:"ROUGE-2",value:18.6,max:40,color:"#7c3aed"},{label:"ROUGE-L",value:38.1,max:60,color:"#059669"}];
  const bleu =[{label:"BLEU-1", value:52.4,max:70,color:"#2563eb"},{label:"BLEU-2", value:31.7,max:55,color:"#0891b2"},{label:"BLEU-4", value:18.7,max:35,color:"#d97706"}];
  const bars =[{width:1,score:38.2},{width:2,score:40.1},{width:3,score:41.3},{width:4,score:41.9},{width:5,score:42.3},{width:6,score:42.5},{width:8,score:42.7},{width:10,score:42.8}];
  return (
    <div style={{ animation:"fadeIn 0.3s ease" }}>
      <SectionHeading label="Evaluation" title="Performance Metrics" subtitle="Evaluated on the ArXiv test split of 13,624 paper-abstract pairs using standard automatic metrics." />
      <div style={{ display:"grid", gridTemplateColumns:"repeat(4,1fr)", gap:16, marginBottom:24 }} className="stat-grid">
        <StatCard value="42.3"  label="ROUGE-1 F1"  sub="Primary metric"  accent="#2563eb"/>
        <StatCard value="18.7"  label="BLEU-4"       sub="Precision score" accent="#7c3aed"/>
        <StatCard value="38.1"  label="ROUGE-L"      sub="Longest match"   accent="#059669"/>
        <StatCard value="94.1%" label="Domain Acc."  sub="NLP vs. ML"      accent="#d97706"/>
      </div>
      <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:20, marginBottom:20 }} className="two-col">
        <Card>
          <div style={{ fontSize:13, fontWeight:700, color:"#0f172a", marginBottom:18, textTransform:"uppercase", letterSpacing:0.5 }}>ROUGE Scores</div>
          {rouge.map((r)=>(
            <div key={r.label} style={{ marginBottom:16 }}>
              <div style={{ display:"flex", justifyContent:"space-between", marginBottom:7 }}>
                <span style={{ fontSize:13, color:"#475569", fontWeight:500 }}>{r.label}</span>
                <span style={{ fontSize:13, fontWeight:700, color:r.color, fontFamily:"'DM Mono',monospace" }}>{r.value}</span>
              </div>
              <ProgressBar value={animated?r.value:0} max={r.max} color={r.color}/>
            </div>
          ))}
        </Card>
        <Card>
          <div style={{ fontSize:13, fontWeight:700, color:"#0f172a", marginBottom:18, textTransform:"uppercase", letterSpacing:0.5 }}>BLEU Scores</div>
          {bleu.map((b)=>(
            <div key={b.label} style={{ marginBottom:16 }}>
              <div style={{ display:"flex", justifyContent:"space-between", marginBottom:7 }}>
                <span style={{ fontSize:13, color:"#475569", fontWeight:500 }}>{b.label}</span>
                <span style={{ fontSize:13, fontWeight:700, color:b.color, fontFamily:"'DM Mono',monospace" }}>{b.value}</span>
              </div>
              <ProgressBar value={animated?b.value:0} max={b.max} color={b.color}/>
            </div>
          ))}
        </Card>
      </div>
      <Card>
        <div style={{ fontSize:13, fontWeight:700, color:"#0f172a", marginBottom:16, textTransform:"uppercase", letterSpacing:0.5 }}>Beam Width vs. ROUGE-1</div>
        <div style={{ display:"flex", gap:10, alignItems:"flex-end", height:120 }}>
          {bars.map((d)=>(
            <div key={d.width} style={{ flex:1, display:"flex", flexDirection:"column", alignItems:"center", gap:6, height:"100%" }}>
              <span style={{ fontSize:10, fontWeight:700, color:"#2563eb", fontFamily:"'DM Mono',monospace" }}>{d.score}</span>
              <div style={{ flex:1, width:"100%", display:"flex", alignItems:"flex-end", justifyContent:"center" }}>
                <div style={{ width:"70%", borderRadius:"3px 3px 0 0", background:d.width===5?"#2563eb":"#bfdbfe", height:animated?`${((d.score-37)/6)*100}%`:"0%", transition:"height 0.9s ease", minHeight:4 }}/>
              </div>
              <span style={{ fontSize:11, color:"#94a3b8" }}>{d.width}</span>
            </div>
          ))}
        </div>
        <div style={{ textAlign:"center", fontSize:11, color:"#94a3b8", marginTop:8 }}>Beam Width (blue = default = 5)</div>
      </Card>
    </div>
  );
}

/* ══════════════════════════════════════════
   PAGE: Dataset
══════════════════════════════════════════ */
function PageDataset() {
  return (
    <div style={{ animation:"fadeIn 0.3s ease" }}>
      <SectionHeading label="Dataset" title="Training Data" subtitle="The model is trained on a curated subset of ArXiv papers in computer science and machine learning domains." />
      <div style={{ display:"grid", gridTemplateColumns:"repeat(3,1fr)", gap:16, marginBottom:24 }} className="stat-grid">
        <StatCard value="136K"  label="Training pairs"  sub="Abstract → Title"   accent="#2563eb"/>
        <StatCard value="13.6K" label="Test pairs"       sub="Held-out eval"      accent="#059669"/>
        <StatCard value="2018–" label="Time range"       sub="ArXiv cs.* papers"  accent="#d97706"/>
      </div>
      <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:20, marginBottom:20 }} className="two-col">
        <Card>
          <h3 style={{ fontSize:15, fontWeight:700, color:"#0f172a", marginBottom:16, fontFamily:"'Fraunces',Georgia,serif" }}>Domain Distribution</h3>
          {[{label:"cs.LG — Machine Learning",pct:34,color:"#7c3aed"},{label:"cs.CL — Computation & Language",pct:28,color:"#2563eb"},{label:"cs.CV — Computer Vision",pct:22,color:"#059669"},{label:"cs.AI — Artificial Intelligence",pct:10,color:"#d97706"},{label:"Other cs.*",pct:6,color:"#94a3b8"}].map((d)=>(
            <div key={d.label} style={{ marginBottom:14 }}>
              <div style={{ display:"flex", justifyContent:"space-between", marginBottom:6 }}>
                <span style={{ fontSize:12, color:"#475569" }}>{d.label}</span>
                <span style={{ fontSize:12, fontWeight:700, color:d.color, fontFamily:"'DM Mono',monospace" }}>{d.pct}%</span>
              </div>
              <ProgressBar value={d.pct} max={40} color={d.color}/>
            </div>
          ))}
        </Card>
        <Card>
          <h3 style={{ fontSize:15, fontWeight:700, color:"#0f172a", marginBottom:16, fontFamily:"'Fraunces',Georgia,serif" }}>Data Statistics</h3>
          {[{k:"Source",v:"ArXiv.org"},{k:"Avg abstract length",v:"148 words"},{k:"Avg title length",v:"11.2 words"},{k:"Vocabulary size",v:"30,000 tokens"},{k:"Train / Val / Test",v:"90 / 5 / 5 %"},{k:"Language",v:"English only"}].map(({k,v})=>(
            <div key={k} style={{ display:"flex", justifyContent:"space-between", padding:"10px 0", borderBottom:"1px solid #f8fafc", fontSize:13 }}>
              <span style={{ color:"#64748b" }}>{k}</span>
              <span style={{ fontWeight:600, color:"#0f172a", fontFamily:"'DM Mono',monospace" }}>{v}</span>
            </div>
          ))}
        </Card>
      </div>
      <Card>
        <h3 style={{ fontSize:15, fontWeight:700, color:"#0f172a", marginBottom:16, fontFamily:"'Fraunces',Georgia,serif" }}>Sample Data Point</h3>
        <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:16 }} className="two-col">
          <div>
            <div style={{ fontSize:11, fontWeight:700, color:"#94a3b8", textTransform:"uppercase", letterSpacing:1, marginBottom:8 }}>Input Abstract</div>
            <div style={{ fontSize:13, color:"#475569", lineHeight:1.75, background:"#f8fafc", padding:"12px 14px", borderRadius:8, border:"1px solid #f1f5f9" }}>We propose a new attention mechanism that selectively focuses on domain-specific tokens during scientific text summarization. Our approach outperforms existing baselines on the ArXiv benchmark with significant improvements in ROUGE scores across all variants.</div>
          </div>
          <div>
            <div style={{ fontSize:11, fontWeight:700, color:"#2563eb", textTransform:"uppercase", letterSpacing:1, marginBottom:8 }}>Target Title</div>
            <div style={{ fontSize:14, fontWeight:600, color:"#0f172a", lineHeight:1.65, background:"#eff6ff", padding:"12px 14px", borderRadius:8, border:"1px solid #bfdbfe", fontFamily:"'Fraunces',Georgia,serif" }}>Domain-Selective Attention for Scientific Text Summarization</div>
          </div>
        </div>
      </Card>
    </div>
  );
}

/* ══════════════════════════════════════════
   ROOT APP SHELL
══════════════════════════════════════════ */
const PAGES = { about:PageAbout, generate:PageGenerate, architecture:PageArchitecture, metrics:PageMetrics, dataset:PageDataset };

export default function App() {
  const [page,setPage]               = useState("about");
  const [sidebarOpen,setSidebarOpen] = useState(false);
  const PageComponent                = PAGES[page];
  const currentNav                   = NAV_ITEMS.find((n)=>n.id===page);
  const navigate                     = (id)=>{ setPage(id); setSidebarOpen(false); };

  return (
    <div style={{ display:"flex", minHeight:"100vh", background:"#f8fafc", fontFamily:"'DM Sans','Segoe UI',sans-serif" }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,300;9..144,400;9..144,600;9..144,700;9..144,800&family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500;700&display=swap');
        *,*::before,*::after{box-sizing:border-box;margin:0;padding:0;}
        @keyframes fadeIn{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:translateY(0)}}
        @keyframes blink{0%,100%{opacity:1}50%{opacity:0}}
        @keyframes spin{to{transform:rotate(360deg)}}
        textarea:focus{outline:2px solid #2563eb;outline-offset:2px;}
        input[type=range]{accent-color:#2563eb;cursor:pointer;}
        textarea{resize:none;font-family:'DM Sans',sans-serif;}
        ::-webkit-scrollbar{width:5px;}::-webkit-scrollbar-track{background:#f1f5f9;}::-webkit-scrollbar-thumb{background:#cbd5e1;border-radius:3px;}
        .drop-zone:hover{border-color:#93c5fd!important;background:#eff6ff!important;}
        .nav-item:hover{background:#f1f5f9!important;}
        .sidebar-desktop{display:flex;}
        .mobile-menu-btn{display:none;}
        @media(max-width:900px){
          .sidebar-desktop{display:none!important;}
          .mobile-menu-btn{display:flex!important;}
          .gen-grid{grid-template-columns:1fr!important;}
          .arch-grid{grid-template-columns:1fr!important;}
          .stat-grid{grid-template-columns:1fr 1fr!important;}
          .two-col{grid-template-columns:1fr!important;}
          main{padding:20px!important;}
        }
        @media(max-width:500px){
          .stat-grid{grid-template-columns:1fr!important;}
        }
      `}</style>

      {/* Desktop sidebar */}
      <aside className="sidebar-desktop" style={{
        width:240, background:"#fff", borderRight:"1px solid #e2e8f0",
        flexDirection:"column", position:"sticky", top:0, height:"100vh", flexShrink:0,
      }}>
        <div style={{ padding:"28px 24px 22px", borderBottom:"1px solid #f1f5f9" }}>
          <div style={{ fontSize:10, fontWeight:700, letterSpacing:2.5, color:"#2563eb", textTransform:"uppercase", fontFamily:"'DM Mono',monospace", marginBottom:4 }}>SciBERT</div>
          <div style={{ fontSize:15, fontWeight:700, color:"#0f172a", fontFamily:"'Fraunces',Georgia,serif", lineHeight:1.3 }}>Title Generator</div>
          <div style={{ fontSize:11, color:"#94a3b8", marginTop:5 }}>Final Year Project</div>
        </div>
        <nav style={{ flex:1, padding:"16px 12px" }}>
          <div style={{ fontSize:10, fontWeight:700, color:"#cbd5e1", textTransform:"uppercase", letterSpacing:1.5, padding:"0 12px", marginBottom:8 }}>Navigation</div>
          {NAV_ITEMS.map((item)=>{
            const active=page===item.id; const Icon=item.icon;
            return (
              <button key={item.id} className="nav-item" onClick={()=>navigate(item.id)} style={{
                width:"100%", display:"flex", alignItems:"center", gap:10, padding:"10px 12px",
                borderRadius:8, border:"none", cursor:"pointer", marginBottom:2, textAlign:"left",
                background:active?"#eff6ff":"transparent", color:active?"#2563eb":"#475569",
                fontSize:13, fontWeight:active?600:400, transition:"background 0.15s",
              }}>
                <Icon size={16} color={active?"#2563eb":"#94a3b8"}/>
                {item.label}
                {active && <div style={{ marginLeft:"auto", width:5, height:5, borderRadius:"50%", background:"#2563eb" }}/>}
              </button>
            );
          })}
        </nav>
        <div style={{ padding:"16px 24px", borderTop:"1px solid #f1f5f9" }}>
          <div style={{ fontSize:11, color:"#94a3b8", lineHeight:1.8 }}>SciBERT + Copy Mechanism<br/>Transformer Decoder · ArXiv</div>
        </div>
      </aside>

      {/* Mobile sidebar */}
      {sidebarOpen && (
        <div style={{ position:"fixed", inset:0, zIndex:50, display:"flex" }}>
          <div style={{ position:"absolute", inset:0, background:"rgba(0,0,0,0.35)" }} onClick={()=>setSidebarOpen(false)}/>
          <aside style={{ position:"relative", width:260, background:"#fff", display:"flex", flexDirection:"column", zIndex:51, boxShadow:"4px 0 24px rgba(0,0,0,0.12)" }}>
            <div style={{ padding:"20px 20px 16px", borderBottom:"1px solid #f1f5f9", display:"flex", justifyContent:"space-between", alignItems:"center" }}>
              <div>
                <div style={{ fontSize:10, fontWeight:700, color:"#2563eb", letterSpacing:2.5, textTransform:"uppercase", fontFamily:"'DM Mono',monospace" }}>SciBERT</div>
                <div style={{ fontSize:15, fontWeight:700, color:"#0f172a", fontFamily:"'Fraunces',Georgia,serif" }}>Title Generator</div>
              </div>
              <button onClick={()=>setSidebarOpen(false)} style={{ background:"none", border:"none", cursor:"pointer", color:"#94a3b8", display:"flex" }}><IconClose size={20}/></button>
            </div>
            <nav style={{ flex:1, padding:"12px 8px" }}>
              {NAV_ITEMS.map((item)=>{
                const active=page===item.id; const Icon=item.icon;
                return (
                  <button key={item.id} onClick={()=>navigate(item.id)} style={{
                    width:"100%", display:"flex", alignItems:"center", gap:10, padding:"10px 12px",
                    borderRadius:8, border:"none", cursor:"pointer", marginBottom:2, textAlign:"left",
                    background:active?"#eff6ff":"transparent", color:active?"#2563eb":"#475569",
                    fontSize:13, fontWeight:active?600:400,
                  }}>
                    <Icon size={16} color={active?"#2563eb":"#94a3b8"}/>{item.label}
                  </button>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      {/* Main */}
      <div style={{ flex:1, display:"flex", flexDirection:"column", minWidth:0 }}>
        <header style={{ height:60, background:"#fff", borderBottom:"1px solid #e2e8f0", display:"flex", alignItems:"center", padding:"0 28px", gap:16, flexShrink:0, position:"sticky", top:0, zIndex:10 }}>
          <button className="mobile-menu-btn" onClick={()=>setSidebarOpen(true)} style={{ background:"none", border:"none", cursor:"pointer", color:"#64748b", alignItems:"center" }}>
            <IconMenu size={20}/>
          </button>
          <div style={{ display:"flex", alignItems:"center", gap:8, fontSize:13 }}>
            <span style={{ color:"#94a3b8" }}>SciBERT Title Generator</span>
            <span style={{ color:"#e2e8f0" }}>/</span>
            <span style={{ color:"#0f172a", fontWeight:600 }}>{currentNav?.label}</span>
          </div>
          <div style={{ marginLeft:"auto" }}>
            <div style={{ padding:"4px 12px", borderRadius:6, background:"#f0fdf4", border:"1px solid #bbf7d0", fontSize:12, fontWeight:600, color:"#15803d", display:"flex", alignItems:"center", gap:6 }}>
              <div style={{ width:6, height:6, borderRadius:"50%", background:"#22c55e" }}/>
              Model ready
            </div>
          </div>
        </header>
        <main style={{ flex:1, padding:"32px 32px", maxWidth:1100, width:"100%", alignSelf:"center", boxSizing:"border-box" }}>
          <PageComponent/>
        </main>
      </div>
    </div>
  );
}
