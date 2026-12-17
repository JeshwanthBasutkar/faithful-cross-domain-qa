"""Document ingestion, chunking, and cross-domain index construction."""

from __future__ import annotations

import json
import os
import pickle
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "what", "which", "who", "whom", "when", "where", "why", "how",
    "do", "does", "did", "can", "could", "should", "would", "may", "might", "must",
    "this", "these", "those", "their", "them", "they", "such", "than", "then",
    "into", "about", "under", "over", "between", "through", "during", "per",
}


@dataclass
class DocumentChunk:
    """Represents a single indexed passage chunk with domain provenance."""

    chunk_id: str
    doc_id: str
    domain: str
    source_file: str
    title: str
    section: str
    chunk_index: int
    text: str
    char_count: int
    token_count: int


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration and environment variables."""
    load_dotenv(PROJECT_ROOT / ".env")
    cfg_file = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    with cfg_file.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    paths = cfg.setdefault("paths", {})
    for key, default_rel in (
        ("domain_docs_dir", "data/domain_docs"),
        ("index_dir", "data/index"),
        ("eval_dataset_path", "data/eval_dataset.json"),
        ("eval_results_path", "data/eval_results.json"),
    ):
        raw = Path(paths.get(key, default_rel))
        paths[key] = str(raw if raw.is_absolute() else (PROJECT_ROOT / raw).resolve())
    return cfg


def tokenize_text(text: str, remove_stopwords: bool = False) -> list[str]:
    """Normalize and tokenize text while preserving numbers, decimals, and acronyms."""
    tokens = re.findall(r"[a-z0-9]+(?:[.\-/%][a-z0-9]+)*", text.lower())
    if remove_stopwords:
        return [tok for tok in tokens if tok not in STOPWORDS and len(tok) > 1]
    return tokens


def split_sentences(text: str) -> list[str]:
    """Split prose into clean sentences while avoiding splits inside common decimals/abbreviations."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    # Protect decimal numbers and common abbreviations from naive period splitting
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", cleaned)
    protected = re.sub(r"\b(U\.S|e\.g|i\.e|vs|Dr|Mr|Ms|Art|Reg|No)\.", r"\1<DOT>", protected)
    raw_parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", protected)
    sentences = []
    for part in raw_parts:
        restored = part.replace("<DOT>", ".").strip()
        if restored:
            sentences.append(restored)
    return sentences


def _flatten_json_records(data: Any, default_title: str) -> list[tuple[str, str, str]]:
    """Extract (title, section, content) tuples from structured or arbitrary JSON."""
    records: list[tuple[str, str, str]] = []
    if isinstance(data, dict):
        title = str(data.get("document_title") or data.get("title") or default_title)
        sections = data.get("sections")
        if isinstance(sections, list):
            for idx, sec in enumerate(sections):
                if isinstance(sec, dict):
                    heading = str(sec.get("heading") or sec.get("title") or f"Section {idx + 1}")
                    body = str(sec.get("content") or sec.get("text") or "").strip()
                    if body:
                        records.append((title, heading, body))
                elif isinstance(sec, str) and sec.strip():
                    records.append((title, f"Section {idx + 1}", sec.strip()))
        else:
            lines = [f"{k}: {v}" for k, v in data.items() if k not in {"domain", "published_year"}]
            text = "\n".join(lines).strip()
            if text:
                records.append((title, "Overview", text))
    elif isinstance(data, list):
        for idx, item in enumerate(data):
            records.extend(_flatten_json_records(item, f"{default_title} #{idx + 1}"))
    elif data is not None:
        text = str(data).strip()
        if text:
            records.append((default_title, "Overview", text))
    return records


def _parse_text_or_markdown(raw_text: str, default_title: str) -> list[tuple[str, str, str]]:
    """Parse plain text or Markdown into titled sections."""
    lines = raw_text.splitlines()
    title = default_title
    current_section = "Overview"
    buffer: list[str] = []
    sections: list[tuple[str, str, str]] = []

    for line in lines:
        stripped = line.strip()
        if stripped.lower().startswith("title:") and title == default_title:
            title = stripped.split(":", 1)[1].strip() or default_title
            continue
        if stripped.startswith("# ") and title == default_title:
            title = stripped[2:].strip() or default_title
            continue

        is_md_heading = stripped.startswith("## ") or stripped.startswith("### ")
        is_numbered_heading = bool(re.match(r"^\d+\.\s+[A-Z].{3,90}$", stripped)) and not stripped.endswith(".")
        if is_md_heading or is_numbered_heading:
            if buffer:
                body = "\n".join(buffer).strip()
                if body:
                    sections.append((title, current_section, body))
                buffer = []
            current_section = re.sub(r"^#+\s*", "", stripped)
        else:
            buffer.append(line)

    if buffer:
        body = "\n".join(buffer).strip()
        if body:
            sections.append((title, current_section, body))

    if not sections and raw_text.strip():
        sections.append((title, "Overview", raw_text.strip()))
    return sections


def load_document_sections(file_path: Path) -> list[tuple[str, str, str]]:
    """Load a raw file (.txt, .md, .json, .jsonl, .pdf) into (title, section, text) entries."""
    ext = file_path.suffix.lower()
    default_title = file_path.stem.replace("_", " ").replace("-", " ").title()

    if ext in {".txt", ".md"}:
        content = file_path.read_text(encoding="utf-8", errors="ignore")
        return _parse_text_or_markdown(content, default_title)

    if ext == ".json":
        data = json.loads(file_path.read_text(encoding="utf-8"))
        return _flatten_json_records(data, default_title)

    if ext == ".jsonl":
        records: list[tuple[str, str, str]] = []
        for idx, line in enumerate(file_path.read_text(encoding="utf-8").splitlines()):
            if line.strip():
                records.extend(_flatten_json_records(json.loads(line), f"{default_title} #{idx + 1}"))
        return records

    if ext == ".pdf":
        reader = PdfReader(str(file_path))
        pages: list[tuple[str, str, str]] = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((default_title, f"Page {page_num}", text))
        return pages

    return []


def chunk_text(
    text: str,
    chunk_size: int = 450,
    chunk_overlap: int = 80,
    min_chunk_chars: int = 60,
) -> list[str]:
    """Split text into overlapping sentence-aligned chunks."""
    sentences = split_sentences(text)
    if not sentences:
        cleaned = re.sub(r"\s+", " ", text).strip()
        return [cleaned] if len(cleaned) >= min_chunk_chars else []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sent in sentences:
        sent_len = len(sent)
        if current and current_len + 1 + sent_len > chunk_size:
            chunk_str = " ".join(current).strip()
            if len(chunk_str) >= min_chunk_chars:
                chunks.append(chunk_str)

            # Build overlap tail from trailing sentences
            overlap_sents: list[str] = []
            overlap_len = 0
            for prev_sent in reversed(current):
                if overlap_len + len(prev_sent) <= chunk_overlap or not overlap_sents:
                    overlap_sents.insert(0, prev_sent)
                    overlap_len += len(prev_sent) + 1
                else:
                    break
            current = overlap_sents
            current_len = sum(len(s) for s in current) + max(0, len(current) - 1)

        current.append(sent)
        current_len += sent_len + (1 if len(current) > 1 else 0)

    if current:
        tail = " ".join(current).strip()
        if len(tail) >= min_chunk_chars or not chunks:
            if chunks and len(tail) < min_chunk_chars:
                chunks[-1] = f"{chunks[-1]} {tail}".strip()
            elif tail:
                chunks.append(tail)

    return chunks


def ingest_documents(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load, chunk, and index all domain documents, persisting artifacts to disk."""
    cfg = config or load_config()
    docs_dir = Path(cfg["paths"]["domain_docs_dir"])
    index_dir = Path(cfg["paths"]["index_dir"])
    index_dir.mkdir(parents=True, exist_ok=True)

    ing_cfg = cfg.get("ingestion", {})
    chunk_size = int(ing_cfg.get("chunk_size", 450))
    chunk_overlap = int(ing_cfg.get("chunk_overlap", 80))
    min_chunk_chars = int(ing_cfg.get("min_chunk_chars", 60))
    supported = {ext.lower() for ext in ing_cfg.get("supported_extensions", [".txt", ".md", ".json", ".jsonl", ".pdf"])}

    chunks: list[DocumentChunk] = []
    domain_doc_counts: dict[str, int] = {}
    domain_chunk_counts: dict[str, int] = {}
    indexed_files: list[dict[str, Any]] = []

    if not docs_dir.exists():
        docs_dir.mkdir(parents=True, exist_ok=True)

    for file_path in sorted(docs_dir.rglob("*")):
        if not file_path.is_file() or file_path.suffix.lower() not in supported:
            continue

        rel_parts = file_path.relative_to(docs_dir).parts
        domain = rel_parts[0].lower() if len(rel_parts) > 1 else "general"
        doc_id = f"{domain}::{file_path.stem}"

        sections = load_document_sections(file_path)
        if not sections:
            continue

        domain_doc_counts[domain] = domain_doc_counts.get(domain, 0) + 1
        doc_chunk_idx = 0
        for title, section, body in sections:
            for chunk_str in chunk_text(body, chunk_size, chunk_overlap, min_chunk_chars):
                chunk_id = f"{doc_id}#c{doc_chunk_idx:03d}"
                tokens = tokenize_text(chunk_str)
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        domain=domain,
                        source_file=file_path.name,
                        title=title,
                        section=section,
                        chunk_index=doc_chunk_idx,
                        text=chunk_str,
                        char_count=len(chunk_str),
                        token_count=len(tokens),
                    )
                )
                doc_chunk_idx += 1
                domain_chunk_counts[domain] = domain_chunk_counts.get(domain, 0) + 1

        indexed_files.append(
            {
                "domain": domain,
                "source_file": file_path.name,
                "relative_path": str(file_path.relative_to(docs_dir)).replace(os.sep, "/"),
                "chunks": doc_chunk_idx,
            }
        )

    chunk_dicts = [asdict(c) for c in chunks]
    (index_dir / "chunks.json").write_text(json.dumps(chunk_dicts, indent=2), encoding="utf-8")

    # Build sparse BM25 + TF-IDF search indices
    corpus_texts = [f"{c.title}. {c.section}. {c.text}" for c in chunks]
    tokenized_corpus = [tokenize_text(text, remove_stopwords=True) for text in corpus_texts]

    if corpus_texts:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        tfidf_matrix = vectorizer.fit_transform(corpus_texts)
        bm25 = BM25Okapi(tokenized_corpus)
    else:
        vectorizer = None
        tfidf_matrix = None
        bm25 = None

    with (index_dir / "search_index.pkl").open("wb") as fh:
        pickle.dump(
            {
                "vectorizer": vectorizer,
                "tfidf_matrix": tfidf_matrix,
                "bm25": bm25,
                "tokenized_corpus": tokenized_corpus,
            },
            fh,
        )

    manifest = {
        "indexed_at": datetime.now(timezone.utc).isoformat(),
        "total_documents": sum(domain_doc_counts.values()),
        "total_chunks": len(chunks),
        "domains": sorted(domain_doc_counts.keys()),
        "domain_doc_counts": domain_doc_counts,
        "domain_chunk_counts": domain_chunk_counts,
        "files": indexed_files,
    }
    (index_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    summary = ingest_documents()
    print(
        f"Ingested {summary['total_documents']} documents into {summary['total_chunks']} chunks "
        f"across domains: {', '.join(summary['domains'])}"
    )
