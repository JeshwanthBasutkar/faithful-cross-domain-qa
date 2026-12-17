"""FastAPI web application and CLI entry point for Faithful Cross-Domain QA."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.evaluate import run_evaluation
from src.explainer import AnswerExplainer
from src.faithfulness import FaithfulnessVerifier
from src.generator import GroundedGenerator
from src.ingest import ingest_documents, load_config
from src.retriever import CrossDomainRetriever

CONFIG = load_config()
retriever = CrossDomainRetriever(CONFIG, auto_ingest=True)
generator = GroundedGenerator(CONFIG)
explainer = AnswerExplainer(CONFIG)
verifier = FaithfulnessVerifier(CONFIG)

app = FastAPI(
    title=CONFIG.get("project", {}).get("name", "Faithful Cross-Domain QA"),
    version=CONFIG.get("project", {}).get("version", "1.0.0"),
    description="Explainable and Faithfulness-Verified Cross-Domain Question Answering API",
)


class QARequest(BaseModel):
    """Request payload for /api/qa."""

    question: str = Field(..., min_length=2, description="Cross-domain question to answer.")
    domains: list[str] | None = Field(default=None, description="Optional domain filter list.")
    top_k: int = Field(default=6, ge=1, le=20)
    retrieval_backend: str | None = Field(default=None, description="hybrid | bm25 | tfidf | dense")
    generator_backend: str | None = Field(default=None, description="extractive_grounded | gemini | groq")
    api_key: str | None = Field(default=None, description="Optional user-supplied Gemini or Groq free-tier API key.")
    allow_general_fallback: bool = Field(
        default=False,
        description="If true, falls back to unverified general LLM knowledge when corpus evidence is insufficient.",
    )
    cross_domain_diversity: bool = Field(default=True)


class EvalRunRequest(BaseModel):
    """Optional request payload for /api/eval/run."""

    top_k: int = Field(default=6, ge=1, le=20)
    generator_backend: str | None = Field(default=None)
    api_key: str | None = Field(default=None)


def run_qa_pipeline(
    question: str,
    domains: list[str] | None = None,
    top_k: int = 6,
    retrieval_backend: str | None = None,
    generator_backend: str | None = None,
    api_key: str | None = None,
    allow_general_fallback: bool = False,
    cross_domain_diversity: bool = True,
) -> dict[str, Any]:
    """Execute Retrieve -> Generate -> Explain -> Verify pipeline and return structured output."""
    t0 = time.perf_counter()
    passages = retriever.retrieve(
        query=question,
        domains=domains,
        top_k=top_k,
        backend=retrieval_backend,
        cross_domain_diversity=cross_domain_diversity,
    )
    gen_result = generator.generate(
        question,
        passages,
        backend=generator_backend,
        api_key=api_key,
        allow_general_fallback=allow_general_fallback,
    )
    explanation = explainer.explain(question, gen_result, passages)
    faithfulness = verifier.verify(gen_result, passages)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    return {
        "question": question,
        "answer": gen_result.answer,
        "abstained": gen_result.abstained,
        "unverified_fallback": gen_result.unverified_fallback,
        "abstention_details": gen_result.abstention_details,
        "backend_used": gen_result.backend_used,
        "fallback_reason": gen_result.fallback_reason,
        "latency_ms": latency_ms,
        "passages": [p.to_dict() for p in passages],
        "explanation": explanation.to_dict(),
        "faithfulness": faithfulness.to_dict(),
    }


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Return service status and corpus index summary."""
    return {
        "status": "ok",
        "project": CONFIG.get("project", {}),
        "available_domains": retriever.get_available_domains(),
        "total_documents": retriever.manifest.get("total_documents", 0),
        "total_chunks": len(retriever.chunks),
        "retrieval_backend": CONFIG.get("retrieval", {}).get("backend", "hybrid"),
        "generator_backend": CONFIG.get("generator", {}).get("backend", "extractive_grounded"),
        "abstention_threshold": CONFIG.get("generator", {}).get("abstention_threshold", 0.14),
    }


@app.get("/api/documents")
def list_documents() -> dict[str, Any]:
    """List indexed domains, files, and chunk statistics."""
    return {
        "manifest": retriever.manifest,
        "available_domains": retriever.get_available_domains(),
    }


@app.post("/api/ingest")
def trigger_ingest() -> dict[str, Any]:
    """Re-chunk and re-index all files under data/domain_docs."""
    manifest = ingest_documents(CONFIG)
    retriever.load_index(auto_ingest=False)
    return {"status": "indexed", "manifest": manifest}


@app.post("/api/upload")
async def upload_document(
    domain: str = Form(...),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    """Upload a document into a domain directory and refresh the search index."""
    clean_domain = re.sub(r"[^a-z0-9_-]", "", domain.strip().lower())
    if not clean_domain:
        raise HTTPException(status_code=400, detail="Domain name must contain alphanumeric characters.")

    filename = Path(file.filename or "").name
    ext = Path(filename).suffix.lower()
    allowed_exts = set(CONFIG.get("ingestion", {}).get("supported_extensions", [".txt", ".md", ".json", ".jsonl", ".pdf"]))
    if ext not in allowed_exts:
        raise HTTPException(status_code=400, detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(allowed_exts)}")

    target_dir = Path(CONFIG["paths"]["domain_docs_dir"]) / clean_domain
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / filename
    contents = await file.read()
    target_path.write_bytes(contents)

    manifest = ingest_documents(CONFIG)
    retriever.load_index(auto_ingest=False)
    return {
        "status": "uploaded_and_indexed",
        "domain": clean_domain,
        "filename": filename,
        "manifest": manifest,
    }


@app.post("/api/qa")
def ask_question(payload: QARequest) -> dict[str, Any]:
    """Run the end-to-end Faithful Cross-Domain QA pipeline."""
    return run_qa_pipeline(
        question=payload.question,
        domains=payload.domains,
        top_k=payload.top_k,
        retrieval_backend=payload.retrieval_backend,
        generator_backend=payload.generator_backend,
        api_key=payload.api_key,
        allow_general_fallback=payload.allow_general_fallback,
        cross_domain_diversity=payload.cross_domain_diversity,
    )


@app.get("/api/eval")
def get_eval_results() -> dict[str, Any]:
    """Fetch the most recent saved benchmark evaluation results."""
    results_path = Path(CONFIG["paths"]["eval_results_path"])
    if not results_path.exists():
        return {"available": False, "report": None}
    return {"available": True, "report": json.loads(results_path.read_text(encoding="utf-8"))}


@app.post("/api/eval/run")
def execute_eval(
    top_k: int = 6,
    payload: EvalRunRequest | None = Body(default=None),
) -> dict[str, Any]:
    """Run benchmark evaluation over data/eval_dataset.json and return metrics."""
    eff_top_k = payload.top_k if payload else top_k
    backend = payload.generator_backend if payload else None
    api_key = payload.api_key if payload else None
    report = run_evaluation(CONFIG, reingest=False, top_k=eff_top_k, backend=backend, api_key=api_key)
    return {"available": True, "report": report}


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Faithful Cross-Domain QA</title>
  <style>
    :root {
      --bg: #0b1020;
      --surface: #121933;
      --surface-2: #182244;
      --border: #27345e;
      --text: #eef2ff;
      --muted: #9aa8cc;
      --accent: #60a5fa;
      --accent-2: #34d399;
      --warn: #fbbf24;
      --danger: #f87171;
      --medical: #38bdf8;
      --legal: #a78bfa;
      --finance: #34d399;
      --technology: #fb923c;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: radial-gradient(circle at top right, #162247, var(--bg) 55%);
      color: var(--text);
      min-height: 100vh;
    }
    header {
      border-bottom: 1px solid var(--border);
      background: rgba(11, 16, 32, 0.85);
      backdrop-filter: blur(8px);
      position: sticky;
      top: 0;
      z-index: 20;
    }
    .nav-wrap {
      max-width: 1240px;
      margin: 0 auto;
      padding: 14px 20px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      flex-wrap: wrap;
    }
    .brand { display: flex; align-items: center; gap: 12px; }
    .logo {
      width: 36px; height: 36px; border-radius: 10px;
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      display: grid; place-items: center; font-weight: 800; color: #081022;
    }
    .brand h1 { font-size: 1.05rem; margin: 0; }
    .brand p { font-size: 0.78rem; margin: 2px 0 0; color: var(--muted); }
    .tabs { display: flex; gap: 8px; }
    .tab-btn {
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--muted);
      padding: 8px 14px;
      border-radius: 8px;
      cursor: pointer;
      font-weight: 600;
      font-size: 0.85rem;
    }
    .tab-btn.active {
      background: var(--accent);
      color: #071022;
      border-color: var(--accent);
    }
    main { max-width: 1240px; margin: 0 auto; padding: 22px 20px 48px; }
    .panel { display: none; }
    .panel.active { display: block; }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 18px;
      margin-bottom: 18px;
    }
    .card h2, .card h3 { margin-top: 0; }
    textarea {
      width: 100%;
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      color: var(--text);
      padding: 12px 14px;
      font-size: 0.96rem;
      resize: vertical;
      min-height: 76px;
      font-family: inherit;
    }
    .controls {
      display: flex; flex-wrap: wrap; gap: 12px; align-items: center;
      margin-top: 12px; justify-content: space-between;
    }
    .domain-pills { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
    .pill {
      padding: 6px 12px; border-radius: 999px; font-size: 0.8rem; font-weight: 600;
      border: 1px solid var(--border); background: var(--surface-2); color: var(--muted);
      cursor: pointer; user-select: none;
    }
    .pill.selected { background: rgba(96, 165, 250, 0.2); border-color: var(--accent); color: var(--text); }
    .btn {
      background: linear-gradient(135deg, var(--accent), #3b82f6);
      color: #061024; font-weight: 700; border: none; border-radius: 9px;
      padding: 10px 18px; cursor: pointer; font-size: 0.9rem;
    }
    .btn.secondary {
      background: var(--surface-2); color: var(--text); border: 1px solid var(--border);
      padding: 7px 11px; font-size: 0.8rem;
    }
    .btn:disabled { opacity: 0.55; cursor: wait; }
    .llm-bar {
      display: flex; flex-wrap: wrap; gap: 12px; align-items: center;
      margin-top: 12px; padding-top: 12px; border-top: 1px solid var(--border);
      justify-content: space-between;
    }
    .api-key-wrap {
      display: none; align-items: center; gap: 6px;
    }
    .api-key-wrap.visible { display: inline-flex; }
    .toggle-label {
      display: inline-flex; align-items: center; gap: 8px;
      font-size: 0.84rem; color: var(--text); cursor: pointer;
      background: var(--surface-2); border: 1px solid var(--border);
      padding: 7px 12px; border-radius: 9px;
    }
    .toggle-label input { accent-color: var(--warn); width: 15px; height: 15px; cursor: pointer; }
    .samples { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }
    .sample-chip {
      font-size: 0.78rem; padding: 6px 10px; border-radius: 8px;
      background: rgba(255,255,255,0.04); border: 1px solid var(--border);
      color: var(--muted); cursor: pointer;
    }
    .sample-chip:hover { color: var(--text); border-color: var(--accent); }
    .grid-2 { display: grid; grid-template-columns: 1.25fr 0.95fr; gap: 18px; }
    @media (max-width: 900px) { .grid-2 { grid-template-columns: 1fr; } }
    .badge {
      display: inline-flex; align-items: center; gap: 6px;
      padding: 4px 10px; border-radius: 999px; font-size: 0.76rem; font-weight: 700;
    }
    .verdict-FAITHFUL { background: rgba(52, 211, 153, 0.16); color: var(--accent-2); border: 1px solid rgba(52, 211, 153, 0.4); }
    .verdict-PARTIALLY_FAITHFUL { background: rgba(251, 191, 36, 0.16); color: var(--warn); border: 1px solid rgba(251, 191, 36, 0.4); }
    .verdict-UNFAITHFUL { background: rgba(248, 113, 113, 0.16); color: var(--danger); border: 1px solid rgba(248, 113, 113, 0.4); }
    .verdict-ABSTAINED { background: rgba(148, 163, 184, 0.18); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.4); }
    .verdict-UNVERIFIED_GENERAL_KNOWLEDGE { background: rgba(251, 191, 36, 0.18); color: var(--warn); border: 1px solid rgba(251, 191, 36, 0.55); }
    .alert-banner {
      padding: 10px 13px; border-radius: 9px; font-size: 0.85rem; margin-bottom: 12px;
      line-height: 1.45;
    }
    .alert-warn {
      background: rgba(251, 191, 36, 0.12); border: 1px solid rgba(251, 191, 36, 0.45); color: #fde68a;
    }
    .alert-info {
      background: rgba(148, 163, 184, 0.12); border: 1px solid rgba(148, 163, 184, 0.35); color: #e2e8f0;
    }
    .domain-tag {
      display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 0.72rem;
      font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
      background: rgba(96, 165, 250, 0.15); color: var(--accent);
    }
    .domain-medical { background: rgba(56, 189, 248, 0.15); color: var(--medical); }
    .domain-legal { background: rgba(167, 139, 250, 0.16); color: var(--legal); }
    .domain-finance { background: rgba(52, 211, 153, 0.16); color: var(--finance); }
    .domain-technology { background: rgba(251, 146, 60, 0.16); color: var(--technology); }
    .answer-box {
      font-size: 1rem; line-height: 1.65; background: var(--surface-2);
      padding: 15px; border-radius: 10px; border-left: 4px solid var(--accent);
    }
    .metric-strip {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
      gap: 10px; margin-top: 12px;
    }
    .metric-box {
      background: var(--surface-2); border: 1px solid var(--border);
      border-radius: 10px; padding: 10px 12px;
    }
    .metric-box .label { font-size: 0.74rem; color: var(--muted); }
    .metric-box .val { font-size: 1.2rem; font-weight: 700; margin-top: 3px; }
    .bar-track {
      height: 8px; border-radius: 999px; background: rgba(255,255,255,0.08);
      overflow: hidden; margin-top: 5px;
    }
    .bar-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent-2)); }
    .passage-item, .claim-item {
      background: var(--surface-2); border: 1px solid var(--border);
      border-radius: 10px; padding: 12px; margin-bottom: 10px;
    }
    .muted { color: var(--muted); font-size: 0.85rem; }
    table { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
    th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
    th { color: var(--muted); font-weight: 600; }
    select, input[type="text"], input[type="password"], input[type="number"], input[type="file"] {
      background: var(--surface-2); border: 1px solid var(--border);
      color: var(--text); border-radius: 8px; padding: 7px 10px; font-size: 0.86rem;
    }
  </style>
</head>
<body>
  <header>
    <div class="nav-wrap">
      <div class="brand">
        <div class="logo">FQ</div>
        <div>
          <h1>Faithful Cross-Domain QA</h1>
          <p id="status-line">Loading corpus index...</p>
        </div>
      </div>
      <div class="tabs">
        <button class="tab-btn active" onclick="switchTab('qa', this)">Ask & Verify</button>
        <button class="tab-btn" onclick="switchTab('kb', this)">Knowledge Base</button>
        <button class="tab-btn" onclick="switchTab('eval', this)">Benchmark Evaluation</button>
      </div>
    </div>
  </header>

  <main>
    <!-- QA TAB -->
    <section id="tab-qa" class="panel active">
      <div class="card">
        <h2>Ask a Cross-Domain Question</h2>
        <textarea id="question-input" placeholder="Ask a question spanning medical, legal, finance, or technology documents..."></textarea>

        <div class="controls">
          <div class="domain-pills" id="domain-pills">
            <span class="muted">Domains:</span>
            <span class="pill selected" data-domain="all" onclick="toggleDomain(this)">All Domains</span>
          </div>
          <label class="muted">Top-K:
            <input type="number" id="top-k" value="6" min="1" max="15" style="width:64px;" />
          </label>
        </div>

        <div class="llm-bar">
          <div style="display:flex; gap:10px; align-items:center; flex-wrap:wrap;">
            <label class="muted">Generator:
              <select id="gen-backend" onchange="onBackendChange()">
                <option value="extractive_grounded">Extractive Grounded (Offline)</option>
                <option value="gemini">Gemini (Free Tier API)</option>
                <option value="groq">Groq (Free Tier API)</option>
              </select>
            </label>
            <div id="api-key-wrap" class="api-key-wrap">
              <input type="password" id="api-key-input" placeholder="Enter free-tier API key..." style="width:240px;" />
              <button type="button" class="btn secondary" onclick="toggleKeyVisibility()" id="eye-btn">Show</button>
              <span class="muted" id="api-key-hint" style="font-size:0.76rem;">Optional if set in .env</span>
            </div>
          </div>

          <div style="display:flex; gap:12px; align-items:center; flex-wrap:wrap;">
            <label class="toggle-label" title="When ON, questions outside the indexed corpus fall back to unverified general LLM knowledge with a warning badge.">
              <input type="checkbox" id="general-fallback-toggle" />
              <span>Allow General LLM Knowledge (Unverified)</span>
            </label>
            <button class="btn" id="ask-btn" onclick="askQuestion()">Run Faithful QA</button>
          </div>
        </div>

        <div class="samples">
          <span class="muted" style="align-self:center;">Try sample:</span>
          <button class="sample-chip" onclick="useSample(this)">What is fever, how is it clinically defined, and how is mild adult outpatient fever managed differently from neonatal fever?</button>
          <button class="sample-chip" onclick="useSample(this)">Why are medical triage AI tools classified under the EU AI Act, and what human oversight rules do hospitals impose on positive AI flags?</button>
          <button class="sample-chip" onclick="useSample(this)">What FY2025 consolidated revenue and operating margin did MedTech Corp report, and what legal liability applies under SEC Rule 10b-5 for unsubstantiated AI revenue claims?</button>
          <button class="sample-chip" onclick="useSample(this)">What is the exact 2026 quantum-encryption licensing fee set by the International Maritime Organization for autonomous cargo ships?</button>
        </div>
      </div>

      <div id="qa-results" style="display:none;">
        <div class="grid-2">
          <div>
            <div class="card">
              <div style="display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; margin-bottom:10px;">
                <h3 style="margin:0;">Grounded Answer <span id="backend-badge" class="muted" style="font-weight:400; font-size:0.78rem;"></span></h3>
                <span id="verdict-badge" class="badge"></span>
              </div>
              <div id="status-banner" style="display:none;"></div>
              <div id="answer-text" class="answer-box"></div>
              <p id="rationale-text" class="muted" style="margin-top:10px;"></p>
              <div class="metric-strip" id="qa-metrics"></div>
            </div>

            <div class="card">
              <h3>Claim-by-Claim Faithfulness Verification</h3>
              <div id="claims-list"></div>
            </div>
          </div>

          <div>
            <div class="card">
              <h3>Cross-Domain Attribution</h3>
              <div id="domain-bars"></div>
            </div>
            <div class="card">
              <h3>Retrieved Evidence Passages</h3>
              <div id="passages-list"></div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- KNOWLEDGE BASE TAB -->
    <section id="tab-kb" class="panel">
      <div class="grid-2">
        <div class="card">
          <h3>Upload New Domain Document</h3>
          <p class="muted">Add `.txt`, `.md`, `.json`, `.jsonl`, or `.pdf` files to a domain and automatically update the hybrid index.</p>
          <form id="upload-form" onsubmit="uploadDoc(event)" style="display:grid; gap:12px;">
            <label>Domain Name:
              <input type="text" id="upload-domain" value="medical" placeholder="e.g., medical, legal, finance, technology" required style="width:100%; margin-top:4px;" />
            </label>
            <label>Select File:
              <input type="file" id="upload-file" required style="width:100%; margin-top:4px;" />
            </label>
            <div style="display:flex; gap:10px;">
              <button class="btn" type="submit">Upload & Re-Index</button>
              <button class="btn secondary" type="button" onclick="reingestAll()">Re-Index Existing Corpus</button>
            </div>
          </form>
          <p id="upload-status" class="muted" style="margin-top:10px;"></p>
        </div>
        <div class="card">
          <h3>Indexed Corpus Summary</h3>
          <div id="kb-summary" class="metric-strip"></div>
          <h4 style="margin-bottom:8px;">Indexed Files</h4>
          <div style="max-height:360px; overflow:auto;">
            <table>
              <thead><tr><th>Domain</th><th>File</th><th>Chunks</th></tr></thead>
              <tbody id="kb-files"></tbody>
            </table>
          </div>
        </div>
      </div>
    </section>

    <!-- EVALUATION TAB -->
    <section id="tab-eval" class="panel">
      <div class="card">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
          <div>
            <h2 style="margin-bottom:4px;">Benchmark Evaluation Suite</h2>
            <p class="muted" style="margin:0;">Evaluates Retrieval (Recall@K, MRR, Domain Coverage), Correctness (Token F1, ROUGE-L, Semantic Sim), and Faithfulness (Score, Claim Support, Citation Precision, Abstention Accuracy) using your currently selected Generator & API key.</p>
          </div>
          <button class="btn" id="run-eval-btn" onclick="runBenchmark()">Run Benchmark Evaluation</button>
        </div>
        <div id="eval-metrics" class="metric-strip" style="margin-top:16px;"></div>
      </div>
      <div class="card">
        <h3>Per-Question Benchmark Breakdown</h3>
        <div style="overflow:auto;">
          <table>
            <thead>
              <tr>
                <th>ID</th>
                <th>Question</th>
                <th>Domains (Exp / Ret)</th>
                <th>Recall@K</th>
                <th>Token F1</th>
                <th>ROUGE-L</th>
                <th>Faithfulness</th>
                <th>Verdict</th>
              </tr>
            </thead>
            <tbody id="eval-table"></tbody>
          </table>
        </div>
      </div>
    </section>
  </main>

  <script>
    let selectedDomains = new Set(["all"]);

    function onBackendChange() {
      const backend = document.getElementById("gen-backend").value;
      const wrap = document.getElementById("api-key-wrap");
      const input = document.getElementById("api-key-input");
      if (backend === "gemini" || backend === "groq") {
        wrap.classList.add("visible");
        input.placeholder = backend === "gemini"
          ? "Enter Gemini free-tier API key..."
          : "Enter Groq free-tier API key...";
      } else {
        wrap.classList.remove("visible");
      }
    }

    function toggleKeyVisibility() {
      const input = document.getElementById("api-key-input");
      const btn = document.getElementById("eye-btn");
      if (input.type === "password") {
        input.type = "text";
        btn.textContent = "Hide";
      } else {
        input.type = "password";
        btn.textContent = "Show";
      }
    }

    function switchTab(name, btn) {
      document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      document.getElementById("tab-" + name).classList.add("active");
      btn.classList.add("active");
      if (name === "kb") loadDocs();
      if (name === "eval") loadSavedEval();
    }

    function escapeHtml(str) {
      return String(str ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;");
    }

    function useSample(btn) {
      document.getElementById("question-input").value = btn.textContent.trim();
      askQuestion();
    }

    function toggleDomain(el) {
      const dom = el.dataset.domain;
      if (dom === "all") {
        selectedDomains = new Set(["all"]);
      } else {
        selectedDomains.delete("all");
        if (selectedDomains.has(dom)) selectedDomains.delete(dom);
        else selectedDomains.add(dom);
        if (selectedDomains.size === 0) selectedDomains.add("all");
      }
      document.querySelectorAll("#domain-pills .pill").forEach(p => {
        p.classList.toggle("selected", selectedDomains.has(p.dataset.domain));
      });
    }

    async function loadHealth() {
      const res = await fetch("/api/health");
      const data = await res.json();
      document.getElementById("status-line").textContent =
        `${data.total_documents} docs · ${data.total_chunks} chunks · ${data.available_domains.length} domains (${data.available_domains.join(", ")}) · abstention threshold: ${data.abstention_threshold}`;
      const pills = document.getElementById("domain-pills");
      pills.innerHTML = '<span class="muted">Domains:</span><span class="pill selected" data-domain="all" onclick="toggleDomain(this)">All Domains</span>';
      data.available_domains.forEach(d => {
        const span = document.createElement("span");
        span.className = "pill";
        span.dataset.domain = d;
        span.textContent = d.charAt(0).toUpperCase() + d.slice(1);
        span.onclick = () => toggleDomain(span);
        pills.appendChild(span);
      });
      selectedDomains = new Set(["all"]);
    }

    async function askQuestion() {
      const q = document.getElementById("question-input").value.trim();
      if (!q) return;
      const btn = document.getElementById("ask-btn");
      btn.disabled = true;
      btn.textContent = "Running...";
      try {
        const domains = selectedDomains.has("all") ? null : Array.from(selectedDomains);
        const backend = document.getElementById("gen-backend").value;
        const apiKey = document.getElementById("api-key-input").value.trim();
        const allowFallback = document.getElementById("general-fallback-toggle").checked;
        const res = await fetch("/api/qa", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            question: q,
            domains: domains,
            top_k: parseInt(document.getElementById("top-k").value || "6", 10),
            generator_backend: backend,
            api_key: apiKey || null,
            allow_general_fallback: allowFallback,
            cross_domain_diversity: true
          })
        });
        const data = await res.json();
        renderQA(data);
      } finally {
        btn.disabled = false;
        btn.textContent = "Run Faithful QA";
      }
    }

    function renderQA(data) {
      document.getElementById("qa-results").style.display = "block";
      const f = data.faithfulness;
      const e = data.explanation;
      const absDetails = data.abstention_details || {};

      document.getElementById("backend-badge").textContent = `(${data.backend_used})`;

      const badge = document.getElementById("verdict-badge");
      badge.className = "badge verdict-" + f.verdict;
      badge.textContent = f.verdict === "UNVERIFIED_GENERAL_KNOWLEDGE"
        ? "NOT FROM INDEXED DOCS · UNVERIFIED"
        : `${f.verdict} · ${(f.faithfulness_score * 100).toFixed(0)}%`;

      const banner = document.getElementById("status-banner");
      if (data.unverified_fallback && !data.abstained) {
        banner.style.display = "block";
        banner.className = "alert-banner alert-warn";
        banner.textContent = `⚠️ Not from indexed documents: ${data.fallback_reason || "Answered via unverified general LLM knowledge."}`;
      } else if (data.abstained) {
        banner.style.display = "block";
        banner.className = "alert-banner alert-info";
        const reasonLine = absDetails.reason || "Best match score is below the abstention threshold.";
        banner.textContent = `🛡️ Safe Abstention Triggered — ${reasonLine}`;
      } else if (data.fallback_reason) {
        banner.style.display = "block";
        banner.className = "alert-banner alert-warn";
        banner.textContent = `ℹ️ ${data.fallback_reason}`;
      } else {
        banner.style.display = "none";
      }

      document.getElementById("answer-text").textContent = data.answer;
      document.getElementById("rationale-text").textContent = e.rationale;

      document.getElementById("qa-metrics").innerHTML = `
        <div class="metric-box"><div class="label">Faithfulness</div><div class="val">${(f.faithfulness_score * 100).toFixed(1)}%</div></div>
        <div class="metric-box"><div class="label">Supported Claims</div><div class="val">${f.supported_claims}/${f.total_claims}</div></div>
        <div class="metric-box"><div class="label">Citation Precision</div><div class="val">${(f.citation_precision * 100).toFixed(0)}%</div></div>
        <div class="metric-box"><div class="label">Latency</div><div class="val">${data.latency_ms} ms</div></div>
      `;

      const barsDiv = document.getElementById("domain-bars");
      const domEntries = Object.entries(e.domain_attributions || {});
      if (domEntries.length === 0) {
        barsDiv.innerHTML = '<p class="muted">No domain attributions (abstained or general LLM fallback).</p>';
      } else {
        barsDiv.innerHTML = domEntries.map(([dom, pct]) => `
          <div style="margin-bottom:10px;">
            <div style="display:flex; justify-content:space-between; font-size:0.84rem;">
              <span class="domain-tag domain-${escapeHtml(dom)}">${escapeHtml(dom)}</span>
              <span>${(pct * 100).toFixed(1)}%</span>
            </div>
            <div class="bar-track"><div class="bar-fill" style="width:${(pct * 100).toFixed(1)}%"></div></div>
          </div>
        `).join("");
      }

      const claimsDiv = document.getElementById("claims-list");
      if (!f.claim_verifications.length) {
        claimsDiv.innerHTML = data.unverified_fallback
          ? '<p class="muted">Claim verification skipped because answer came from unverified General LLM Knowledge fallback.</p>'
          : '<p class="muted">No factual claims emitted (system abstained safely).</p>';
      } else {
        claimsDiv.innerHTML = f.claim_verifications.map(c => `
          <div class="claim-item">
            <div style="display:flex; justify-content:space-between; gap:8px; margin-bottom:6px;">
              <strong>Claim ${c.claim_index}</strong>
              <span class="badge verdict-${c.status === 'SUPPORTED' ? 'FAITHFUL' : c.status === 'PARTIALLY_SUPPORTED' ? 'PARTIALLY_FAITHFUL' : 'UNFAITHFUL'}">
                ${c.status} (${(c.support_score * 100).toFixed(0)}%)
              </span>
            </div>
            <div style="font-size:0.9rem; margin-bottom:6px;">${escapeHtml(c.claim_text)}</div>
            <div class="muted">Best evidence: [${c.best_passage_rank ?? '-'}] <span class="domain-tag domain-${escapeHtml(c.best_domain)}">${escapeHtml(c.best_domain)}</span> ${escapeHtml(c.evidence_snippet)}</div>
          </div>
        `).join("");
      }

      const passDiv = document.getElementById("passages-list");
      passDiv.innerHTML = data.passages.map(p => `
        <div class="passage-item">
          <div style="display:flex; justify-content:space-between; gap:8px; margin-bottom:6px;">
            <div>
              <strong>[${p.rank}]</strong>
              <span class="domain-tag domain-${escapeHtml(p.domain)}">${escapeHtml(p.domain)}</span>
              <span class="muted">${escapeHtml(p.source_file)} · ${escapeHtml(p.section)}</span>
            </div>
            <span class="muted">Score: ${p.score.toFixed(3)}</span>
          </div>
          <div style="font-size:0.86rem; line-height:1.5;">${escapeHtml(p.text)}</div>
        </div>
      `).join("");
    }

    async function loadDocs() {
      const res = await fetch("/api/documents");
      const data = await res.json();
      const m = data.manifest || {};
      document.getElementById("kb-summary").innerHTML = `
        <div class="metric-box"><div class="label">Total Documents</div><div class="val">${m.total_documents ?? 0}</div></div>
        <div class="metric-box"><div class="label">Total Chunks</div><div class="val">${m.total_chunks ?? 0}</div></div>
        <div class="metric-box"><div class="label">Domains</div><div class="val">${(m.domains || []).length}</div></div>
      `;
      document.getElementById("kb-files").innerHTML = (m.files || []).map(f => `
        <tr>
          <td><span class="domain-tag domain-${escapeHtml(f.domain)}">${escapeHtml(f.domain)}</span></td>
          <td>${escapeHtml(f.source_file)}</td>
          <td>${f.chunks}</td>
        </tr>
      `).join("");
    }

    async function uploadDoc(ev) {
      ev.preventDefault();
      const form = new FormData();
      form.append("domain", document.getElementById("upload-domain").value);
      form.append("file", document.getElementById("upload-file").files[0]);
      const status = document.getElementById("upload-status");
      status.textContent = "Uploading and indexing...";
      const res = await fetch("/api/upload", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) {
        status.textContent = "Error: " + (data.detail || "Upload failed");
        return;
      }
      status.textContent = `Indexed '${data.filename}' under domain '${data.domain}'. Total chunks: ${data.manifest.total_chunks}.`;
      await loadHealth();
      await loadDocs();
    }

    async function reingestAll() {
      const status = document.getElementById("upload-status");
      status.textContent = "Re-indexing corpus...";
      const res = await fetch("/api/ingest", { method: "POST" });
      const data = await res.json();
      status.textContent = `Re-indexed ${data.manifest.total_documents} docs (${data.manifest.total_chunks} chunks).`;
      await loadHealth();
      await loadDocs();
    }

    async function loadSavedEval() {
      const res = await fetch("/api/eval");
      const data = await res.json();
      if (data.available && data.report) renderEval(data.report);
    }

    async function runBenchmark() {
      const btn = document.getElementById("run-eval-btn");
      btn.disabled = true;
      btn.textContent = "Evaluating...";
      try {
        const backend = document.getElementById("gen-backend").value;
        const apiKey = document.getElementById("api-key-input").value.trim();
        const res = await fetch("/api/eval/run", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            top_k: parseInt(document.getElementById("top-k").value || "6", 10),
            generator_backend: backend,
            api_key: apiKey || null
          })
        });
        const data = await res.json();
        renderEval(data.report);
      } finally {
        btn.disabled = false;
        btn.textContent = "Run Benchmark Evaluation";
      }
    }

    function renderEval(report) {
      const agg = report.aggregate_metrics || {};
      const items = [
        ["Evidence Recall@K", agg.evidence_recall_at_k],
        ["MRR", agg.mrr],
        ["Domain Coverage", agg.domain_coverage],
        ["Token F1", agg.token_f1],
        ["ROUGE-L F1", agg.rouge_l_f1],
        ["Faithfulness Score", agg.mean_faithfulness_score],
        ["Citation Precision", agg.mean_citation_precision],
        ["Abstention Accuracy", agg.abstention_accuracy],
        ["Hallucination Rate", agg.hallucination_rate],
      ];
      document.getElementById("eval-metrics").innerHTML = items.map(([k, v]) => `
        <div class="metric-box"><div class="label">${k}</div><div class="val">${((v ?? 0) * 100).toFixed(1)}%</div></div>
      `).join("");

      document.getElementById("eval-table").innerHTML = (report.results || []).map(r => `
        <tr>
          <td><strong>${escapeHtml(r.id)}</strong></td>
          <td>${escapeHtml(r.question)}</td>
          <td class="muted">${escapeHtml((r.expected_domains || []).join(", "))}<br/>→ ${escapeHtml((r.retrieved_domains || []).join(", "))}</td>
          <td>${r.metrics.evidence_recall_at_k !== null ? (r.metrics.evidence_recall_at_k * 100).toFixed(0) + "%" : "N/A"}</td>
          <td>${(r.metrics.token_f1 * 100).toFixed(1)}%</td>
          <td>${(r.metrics.rouge_l_f1 * 100).toFixed(1)}%</td>
          <td>${(r.metrics.faithfulness_score * 100).toFixed(1)}%</td>
          <td><span class="badge verdict-${r.metrics.verdict}">${r.metrics.verdict}</span></td>
        </tr>
      `).join("");
    }

    loadHealth();
    onBackendChange();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index_page() -> str:
    """Serve the interactive Faithful Cross-Domain QA web UI."""
    return DASHBOARD_HTML


def main() -> None:
    parser = argparse.ArgumentParser(description="Faithful Cross-Domain QA CLI & Web Server")
    sub = parser.add_subparsers(dest="command")

    env_port = os.getenv("PORT")
    default_host = "0.0.0.0" if env_port else CONFIG.get("server", {}).get("host", "127.0.0.1")
    default_port = int(env_port) if env_port else int(CONFIG.get("server", {}).get("port", 8000))

    serve_p = sub.add_parser("serve", help="Start FastAPI web application")
    serve_p.add_argument("--host", default=default_host)
    serve_p.add_argument("--port", type=int, default=default_port)

    sub.add_parser("ingest", help="Load, chunk, and index domain documents")

    ask_p = sub.add_parser("ask", help="Run a single cross-domain question from CLI")
    ask_p.add_argument("question", type=str)
    ask_p.add_argument("--domains", nargs="*", default=None)
    ask_p.add_argument("--top-k", type=int, default=6)
    ask_p.add_argument("--backend", default=None)
    ask_p.add_argument("--api-key", default=None)
    ask_p.add_argument("--allow-general-fallback", action="store_true")

    eval_p = sub.add_parser("eval", help="Run benchmark evaluation suite")
    eval_p.add_argument("--top-k", type=int, default=6)
    eval_p.add_argument("--backend", default=None)
    eval_p.add_argument("--api-key", default=None)

    args = parser.parse_args()

    if args.command == "ingest":
        manifest = ingest_documents(CONFIG)
        print(json.dumps(manifest, indent=2))
    elif args.command == "ask":
        result = run_qa_pipeline(
            question=args.question,
            domains=args.domains,
            top_k=args.top_k,
            generator_backend=args.backend,
            api_key=args.api_key,
            allow_general_fallback=args.allow_general_fallback,
        )
        print(json.dumps(result, indent=2))
    elif args.command == "eval":
        report = run_evaluation(
            CONFIG,
            reingest=True,
            top_k=args.top_k,
            backend=args.backend,
            api_key=args.api_key,
        )
        print(json.dumps(report["aggregate_metrics"], indent=2))
    else:
        host = getattr(args, "host", default_host)
        port = getattr(args, "port", default_port)
        uvicorn.run("app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
