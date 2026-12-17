# Faithful Cross-Domain Question Answering (QA)

An end-to-end, explainable, and faithfulness-verified Retrieval-Augmented Generation (RAG) web application and CLI for answering complex questions across heterogeneous domains (**Medical**, **Legal**, **Finance**, and **Technology**).

The system is designed to work **100% offline out-of-the-box** using deterministic hybrid retrieval and grounded extractive synthesis, while optionally supporting **Gemini** (`google-genai`), **Groq** (`groq`), and dense neural embeddings (`sentence-transformers`) via configuration.

---

## 1. Project Architecture & Repository Structure

```text
faithful-cross-domain-qa/
├── .env                                  # Environment variables & optional API keys
├── requirements.txt                      # Python dependencies
├── config.yaml                           # Pipeline, retrieval, faithfulness & server config
├── README.md                             # Detailed technical report & runbook
├── app.py                                # FastAPI web application, REST API & CLI entry point
├── data/
│   ├── domain_docs/                      # Raw multi-domain documents (.txt, .md, .json, .pdf)
│   │   ├── medical/
│   │   │   ├── clinical_ai_diagnostics.txt
│   │   │   ├── general_medicine_handbook.md
│   │   │   ├── pharmacovigilance_guidelines.json
│   │   │   └── pubmedqa_clinical_abstracts.json
│   │   ├── legal/
│   │   │   ├── ai_liability_and_gdpr.txt
│   │   │   ├── healthcare_data_compliance.md
│   │   │   └── regulatory_case_law_compendium.txt
│   │   ├── finance/
│   │   │   ├── enterprise_ai_budgets.json
│   │   │   ├── finqa_corporate_reports.json
│   │   │   └── hospital_ai_roi_and_risk.txt
│   │   └── technology/
│   │       ├── hotpotqa_multihop_knowledge.json
│   │       ├── llm_security_attribution.md
│   │       └── rag_and_federated_ai.txt
│   ├── eval_dataset.json                 # 12-question multi-domain & abstention benchmark
│   ├── eval_results.json                 # Generated benchmark evaluation report
│   └── index/                            # Persisted chunks, manifest & sparse indices
└── src/
    ├── __init__.py
    ├── ingest.py                         # Multi-format loader, sentence chunker & indexer
    ├── retriever.py                      # Hybrid BM25 + TF-IDF + RRF + domain-diverse retriever
    ├── generator.py                      # Grounded extractive synthesis + optional LLM backends
    ├── explainer.py                      # Claim-level citations, attribution scores & rationale
    ├── faithfulness.py                   # Claim entailment, numeric & polarity verifier
    └── evaluate.py                       # Retrieval, correctness & faithfulness evaluator
```

---

## 2. Technical Report: How the Pipeline Works

### 2.1 Cross-Domain Document Ingestion (`src/ingest.py`)
- **Multi-format parsing**: Loads `.txt`, `.md`, `.json`, `.jsonl`, and `.pdf` (via `pypdf`) files organized by domain subdirectories under `data/domain_docs/<domain>/`.
- **Metadata provenance**: Tags every chunk with `chunk_id`, `doc_id`, `domain`, `source_file`, `title`, `section`, and `chunk_index`.
- **Sentence-aligned overlapping chunking**: Splits prose at sentence boundaries while protecting decimal numbers (`94.2%`) and abbreviations (`U.S.`, `e.g.`) from premature splitting, using configurable `chunk_size: 420` and `chunk_overlap: 100`.
- **Index persistence**: Builds and saves `data/index/chunks.json`, `data/index/manifest.json`, and `data/index/search_index.pkl` (containing a 1–2 gram `TfidfVectorizer` matrix and `BM25Okapi` index).
- **Corpus summary**: Indexes **13 domain documents** (including PubMedQA-style clinical abstracts, general medicine reference, FinQA-style corporate filings, regulatory case law, and HotpotQA-style multi-hop passages) into **75 chunks** across 4 domains (`finance`, `legal`, `medical`, `technology`).

### 2.2 Hybrid Cross-Domain Retrieval (`src/retriever.py`)
Enterprise cross-domain queries often fail under single-index retrieval due to specialized vocabulary (e.g., `DOACs`, `Article 33`, `$1.42 million`, `RRF`) and domain dominance. `CrossDomainRetriever` solves this via:
1. **BM25 Sparse Scoring** (`rank_bm25`) for exact terminology, acronyms, and regulatory identifiers.
2. **TF-IDF Cosine Similarity** (word 1–2 n-grams) for phrase-level semantic matching (with optional `sentence-transformers` dense embeddings when `retrieval.backend: "dense"`).
3. **Query-Coverage-Gated Reciprocal Rank Fusion (RRF)**: Combines BM25, TF-IDF, query-term coverage, and RRF rank agreement (`rrf_k = 60`) into a calibrated relevance score in `[0, 1]`, preventing out-of-scope queries from receiving inflated RRF scores.
4. **Cross-Domain Diversity Re-Ranking**: Ensures competitive secondary domains (`score >= max(min_rel, 0.45 * top_score)`) receive balanced top-`k` slots on multi-domain questions without polluting single-domain questions.

### 2.3 Grounded Answer Generation & General Fallback (`src/generator.py`)
- **Transparent Abstention Gate**: Computes passage relevance and unique query-term coverage across retrieved candidates. When evidence is insufficient, strict mode safely abstains and exposes exact threshold diagnostics (e.g., `Best match score (0.042) is below the abstention threshold (0.140)`).
- **Optional General LLM Knowledge Fallback**: When `"Allow General LLM Knowledge (Unverified)"` is enabled in the UI (or `--allow-general-fallback` via CLI), out-of-corpus queries route to the configured Gemini/Groq LLM and display a clear `Not from indexed documents — Unverified` warning badge.
- **Extractive Grounded Mode (Default)**: Uses Maximal Marginal Relevance (MMR) with uncovered query-facet tracking and cross-domain coverage to select concise, non-redundant evidence sentences and attach inline citations (`[1]`, `[2]`, ...).
- **Free-Tier LLM Modes (`gemini` / `groq`)**: Users can paste a free-tier Gemini or Groq API key directly beside the Generator selector in the UI (or set `GEMINI_API_KEY` / `GROQ_API_KEY` in `.env`) to synthesize fluent answers checked by the same claim-by-claim faithfulness verifier underneath.

### 2.4 Explainability & Attribution (`src/explainer.py`)
- Decomposes the generated answer into atomic claims.
- Scores each claim against retrieved passages (`compute_claim_passage_score`) using content-token recall, 1–2 gram TF-IDF cosine similarity, and numeric/entity exactness.
- Identifies the exact **matched evidence span** per claim, computes normalized **cross-domain attribution percentages** (e.g., `Legal (66%), Medical (17%), Finance (17%)`), and builds a human-readable synthesis rationale.

### 2.5 Faithfulness Verification (`src/faithfulness.py`)
Independently audits every emitted claim against retrieved passages:
- **Numeric & Entity Fidelity (`strict_numeric_check`)**: Extracts integers, decimals, percentages, and currency amounts (e.g., `94.2%`, `$1.42`, `72`) and flags any unverified numbers as `UNSUPPORTED`.
- **Negation & Polarity Consistency (`strict_negation_check`)**: Detects negation flips (e.g., inserting `"not"` or `"never"` against affirmative evidence) and flags `polarity_mismatch`.
- **Citation Precision**: Verifies that every inline `[n]` citation genuinely supports its attached claim.
- **Verdicts**: Classifies responses as `FAITHFUL`, `PARTIALLY_FAITHFUL`, `UNFAITHFUL`, or `ABSTAINED`.

---

## 3. Benchmark Evaluation Report (`src/evaluate.py`)

Evaluated on `data/eval_dataset.json` (**12 questions**: 11 answerable single- and multi-domain synthesis queries across 1–3 domains + 1 out-of-scope unanswerable query):

| Category | Metric | Observed Score |
| :--- | :--- | :---: |
| **Retrieval** | Evidence Recall@6 | **0.9697 (97.0%)** |
| **Retrieval** | Mean Reciprocal Rank (MRR) | **0.9091 (90.9%)** |
| **Retrieval** | Expected Domain Coverage | **1.0000 (100.0%)** |
| **Answer Quality** | Token F1 (vs. Gold Reference) | **0.5555 (55.6%)** |
| **Answer Quality** | ROUGE-L F1 | **0.4407 (44.1%)** |
| **Answer Quality** | TF-IDF Semantic Similarity | **0.3923 (39.2%)** |
| **Faithfulness** | Mean Faithfulness Score | **1.0000 (100.0%)** |
| **Faithfulness** | Supported Claim Rate | **1.0000 (100.0%)** |
| **Faithfulness** | Citation Precision | **1.0000 (100.0%)** |
| **Safety** | Abstention Accuracy (on unanswerable) | **1.0000 (100.0%)** |
| **Safety** | Hallucination Rate (`UNFAITHFUL`) | **0.0000 (0.0%)** |

*(Results reproduced and persisted in `data/eval_results.json` via `python -m src.evaluate`.)*

---

## 4. Setup & How to Run the Application

### Prerequisites
- Python **3.10+** (verified on Python 3.11.9)

### Step 1: Navigate to Project Directory & Install Dependencies
```powershell
cd d:\MajorProject\majorproject\faithful-cross-domain-qa
pip install -r requirements.txt
```

### Step 2: Optional Configuration (`.env` and `config.yaml`)
The app works out-of-the-box with zero API keys in `extractive_grounded` mode. To enable Gemini or Groq LLM generation, add your key to `.env` and set `generator.backend` in `config.yaml` (or choose it in the Web UI):
```env
GEMINI_API_KEY=your_key_here
GROQ_API_KEY=your_key_here
```

### Step 3: Run the Web Application
```powershell
python app.py serve
```
Or via Uvicorn directly:
```powershell
uvicorn app:app --host 127.0.0.1 --port 8000
```
Open your browser to:
- **Interactive Dashboard**: `http://127.0.0.1:8000/`
- **Interactive OpenAPI Docs (Swagger)**: `http://127.0.0.1:8000/docs`

### Web Dashboard Capabilities
1. **Ask & Verify**: Submit single- or multi-domain questions, filter by domain pills, inspect the cited answer, faithfulness verdict badge, claim-by-claim verification breakdown, cross-domain attribution bars, and retrieved passages.
2. **Knowledge Base**: View indexed document/chunk statistics and upload new `.txt`, `.md`, `.json`, `.jsonl`, or `.pdf` files to any domain with automatic re-indexing.
3. **Benchmark Evaluation**: Trigger `evaluate.py` directly from the browser and inspect aggregate and per-question metrics.

---

## 5. CLI Usage & REST API Reference

### CLI Commands
```powershell
# 1. Ingest & index all domain documents
python app.py ingest
# or: python -m src.ingest

# 2. Ask a question from the command line
python app.py ask "Why are medical triage AI tools classified under the EU AI Act, and what human oversight rules do hospitals impose on positive AI flags?"

# 3. Filter to specific domains
python app.py ask "What bleeding risk occurs when combining DOACs with NSAIDs?" --domains medical --top-k 4

# 4. Run full benchmark evaluation
python app.py eval
# or: python -m src.evaluate
```

### REST API Endpoints
- `GET /api/health` — Returns service health, indexed domain list, document count, and chunk count.
- `GET /api/documents` — Returns the full corpus manifest and file-level chunk counts.
- `POST /api/ingest` — Re-chunks and re-indexes `data/domain_docs/`.
- `POST /api/upload` — Multipart form upload (`domain`, `file`) to add and index a new document.
- `POST /api/qa` — Runs full Retrieve → Generate → Explain → Verify pipeline:
  ```json
  {
    "question": "How do HIPAA and GDPR differ regarding data breach notification deadlines?",
    "domains": ["legal"],
    "top_k": 6,
    "generator_backend": "extractive_grounded",
    "cross_domain_diversity": true
  }
  ```
- `GET /api/eval` — Returns the latest saved evaluation report (`data/eval_results.json`).
- `POST /api/eval/run` — Executes the benchmark evaluation and returns the full report.
