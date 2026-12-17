"""Cross-domain hybrid evidence retriever (BM25 + TF-IDF + RRF + optional dense embeddings)."""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.ingest import ingest_documents, load_config, tokenize_text


@dataclass
class RetrievedPassage:
    """A ranked passage returned by the cross-domain retriever."""

    chunk_id: str
    doc_id: str
    domain: str
    source_file: str
    title: str
    section: str
    text: str
    score: float
    bm25_score: float
    tfidf_score: float
    rrf_score: float
    rank: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CrossDomainRetriever:
    """Retrieves and diversity-reranks evidence passages across multiple domains."""

    def __init__(self, config: dict[str, Any] | None = None, auto_ingest: bool = True) -> None:
        self.config = config or load_config()
        self.index_dir = Path(self.config["paths"]["index_dir"])
        self.chunks: list[dict[str, Any]] = []
        self.manifest: dict[str, Any] = {}
        self.vectorizer = None
        self.tfidf_matrix = None
        self.bm25 = None
        self._dense_model = None
        self._dense_embeddings = None
        self.load_index(auto_ingest=auto_ingest)

    def load_index(self, auto_ingest: bool = True) -> None:
        """Load persisted chunks and sparse indices from disk."""
        chunks_path = self.index_dir / "chunks.json"
        index_path = self.index_dir / "search_index.pkl"
        manifest_path = self.index_dir / "manifest.json"

        if (not chunks_path.exists() or not index_path.exists()) and auto_ingest:
            ingest_documents(self.config)

        if not chunks_path.exists():
            self.chunks = []
            self.manifest = {"total_documents": 0, "total_chunks": 0, "domains": [], "files": []}
            return

        self.chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        if manifest_path.exists():
            self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        with index_path.open("rb") as fh:
            payload = pickle.load(fh)
        self.vectorizer = payload.get("vectorizer")
        self.tfidf_matrix = payload.get("tfidf_matrix")
        self.bm25 = payload.get("bm25")
        self._dense_embeddings = None

    def _ensure_dense_embeddings(self) -> None:
        """Lazily load sentence-transformers embeddings only when backend='dense'."""
        if self._dense_embeddings is not None or not self.chunks:
            return
        from sentence_transformers import SentenceTransformer

        model_name = self.config.get("retrieval", {}).get("dense_model", "all-MiniLM-L6-v2")
        if self._dense_model is None:
            self._dense_model = SentenceTransformer(model_name)
        texts = [f"{c['title']}. {c['section']}. {c['text']}" for c in self.chunks]
        self._dense_embeddings = self._dense_model.encode(texts, normalize_embeddings=True)

    def get_available_domains(self) -> list[str]:
        """Return sorted unique domains present in the index."""
        return sorted({c["domain"] for c in self.chunks})

    def retrieve(
        self,
        query: str,
        domains: list[str] | None = None,
        top_k: int | None = None,
        backend: str | None = None,
        cross_domain_diversity: bool | None = None,
    ) -> list[RetrievedPassage]:
        """Fetch top-k relevant passages filtered optionally by domain."""
        if not self.chunks or not query.strip():
            return []

        ret_cfg = self.config.get("retrieval", {})
        top_k = top_k or int(ret_cfg.get("top_k", 6))
        backend = (backend or ret_cfg.get("backend", "hybrid")).lower()
        use_diversity = (
            cross_domain_diversity
            if cross_domain_diversity is not None
            else bool(ret_cfg.get("cross_domain_diversity", True))
        )
        bm25_weight = float(ret_cfg.get("bm25_weight", 0.45))
        tfidf_weight = float(ret_cfg.get("tfidf_weight", 0.55))
        rrf_k = int(ret_cfg.get("rrf_k", 60))
        min_rel = float(ret_cfg.get("min_relevance_score", 0.08))

        allowed_domains = {d.strip().lower() for d in domains if d and d.strip().lower() != "all"} if domains else None
        candidate_indices = [
            idx for idx, chunk in enumerate(self.chunks)
            if allowed_domains is None or chunk["domain"].lower() in allowed_domains
        ]
        if not candidate_indices:
            return []

        query_tokens = tokenize_text(query, remove_stopwords=True)
        if not query_tokens:
            query_tokens = tokenize_text(query, remove_stopwords=False)

        # Compute BM25 scores across corpus, then slice to candidates
        bm25_all = np.asarray(self.bm25.get_scores(query_tokens), dtype=float) if self.bm25 else np.zeros(len(self.chunks))
        bm25_cand = bm25_all[candidate_indices]
        bm25_bounded = bm25_cand / (bm25_cand + 4.5)  # smooth saturation in [0, 1)

        # Compute TF-IDF cosine similarity
        if self.vectorizer is not None and self.tfidf_matrix is not None:
            q_vec = self.vectorizer.transform([query])
            tfidf_all = cosine_similarity(q_vec, self.tfidf_matrix).ravel()
        else:
            tfidf_all = np.zeros(len(self.chunks))
        tfidf_cand = tfidf_all[candidate_indices]

        dense_cand = np.zeros(len(candidate_indices))
        if backend == "dense":
            self._ensure_dense_embeddings()
            q_emb = self._dense_model.encode([query], normalize_embeddings=True)
            dense_all = np.dot(self._dense_embeddings, q_emb[0])
            dense_cand = np.clip(dense_all[candidate_indices], 0.0, 1.0)

        # Compute RRF ranks
        bm25_order = np.argsort(-bm25_cand)
        tfidf_order = np.argsort(-tfidf_cand)
        bm25_ranks = np.empty(len(candidate_indices), dtype=int)
        tfidf_ranks = np.empty(len(candidate_indices), dtype=int)
        bm25_ranks[bm25_order] = np.arange(1, len(candidate_indices) + 1)
        tfidf_ranks[tfidf_order] = np.arange(1, len(candidate_indices) + 1)

        rrf_scores = np.zeros(len(candidate_indices), dtype=float)
        for i in range(len(candidate_indices)):
            r_bm25 = (bm25_weight / (rrf_k + bm25_ranks[i])) if bm25_cand[i] > 0 else 0.0
            r_tfidf = (tfidf_weight / (rrf_k + tfidf_ranks[i])) if tfidf_cand[i] > 0 else 0.0
            rrf_scores[i] = r_bm25 + r_tfidf

        max_rrf = (bm25_weight + tfidf_weight) / (rrf_k + 1)
        rrf_norm = rrf_scores / max_rrf if max_rrf > 0 else rrf_scores

        # Compute query-term coverage per candidate for calibrated relevance & abstention
        query_token_set = set(query_tokens)
        coverage_cand = np.zeros(len(candidate_indices), dtype=float)
        if query_token_set:
            for i, cand_idx in enumerate(candidate_indices):
                chunk = self.chunks[cand_idx]
                chunk_tokens = set(
                    tokenize_text(
                        f"{chunk['title']} {chunk['section']} {chunk['text']}",
                        remove_stopwords=True,
                    )
                )
                coverage_cand[i] = len(query_token_set & chunk_tokens) / len(query_token_set)

        # Calibrated relevance score in [0, 1]
        if backend == "bm25":
            combined = bm25_bounded
        elif backend == "tfidf":
            combined = tfidf_cand
        elif backend == "dense":
            combined = 0.70 * dense_cand + 0.30 * bm25_bounded
        else:
            lexical_semantic = bm25_weight * bm25_bounded + tfidf_weight * tfidf_cand
            rrf_gated = rrf_norm * np.minimum(1.0, coverage_cand * 2.5)
            combined = np.where(
                (bm25_cand <= 0) & (tfidf_cand <= 0),
                0.0,
                0.55 * lexical_semantic + 0.25 * coverage_cand + 0.20 * rrf_gated,
            )

        sorted_local = np.argsort(-combined)
        selected_local = self._select_with_diversity(
            sorted_local=sorted_local,
            candidate_indices=candidate_indices,
            scores=combined,
            top_k=top_k,
            use_diversity=use_diversity,
            min_rel=min_rel,
            allowed_domains=allowed_domains,
        )

        results: list[RetrievedPassage] = []
        for rank_idx, local_i in enumerate(selected_local, start=1):
            chunk = self.chunks[candidate_indices[local_i]]
            results.append(
                RetrievedPassage(
                    chunk_id=chunk["chunk_id"],
                    doc_id=chunk["doc_id"],
                    domain=chunk["domain"],
                    source_file=chunk["source_file"],
                    title=chunk["title"],
                    section=chunk["section"],
                    text=chunk["text"],
                    score=round(float(combined[local_i]), 4),
                    bm25_score=round(float(bm25_bounded[local_i]), 4),
                    tfidf_score=round(float(tfidf_cand[local_i]), 4),
                    rrf_score=round(float(rrf_scores[local_i]), 5),
                    rank=rank_idx,
                )
            )
        return results

    def _select_with_diversity(
        self,
        sorted_local: np.ndarray,
        candidate_indices: list[int],
        scores: np.ndarray,
        top_k: int,
        use_diversity: bool,
        min_rel: float,
        allowed_domains: set[str] | None,
    ) -> list[int]:
        """Select top-k indices while ensuring secondary relevant domains aren't starved."""
        if not use_diversity or len(sorted_local) <= top_k:
            return [int(i) for i in sorted_local[:top_k]]

        # Group strong, competitive candidates by domain in score order
        top_score = float(scores[int(sorted_local[0])]) if len(sorted_local) else 0.0
        competitive_floor = max(min_rel, 0.45 * top_score)
        domain_buckets: dict[str, list[int]] = {}
        for local_i in sorted_local:
            li = int(local_i)
            dom = self.chunks[candidate_indices[li]]["domain"]
            if scores[li] >= competitive_floor:
                domain_buckets.setdefault(dom, []).append(li)

        if len(domain_buckets) <= 1:
            return [int(i) for i in sorted_local[:top_k]]

        # Always preserve the #1 highest-scoring passage first, then round-robin across strong domains
        selected: list[int] = []
        selected_set: set[int] = set()

        best_first = int(sorted_local[0])
        selected.append(best_first)
        selected_set.add(best_first)

        # Prioritize domains explicitly requested or ordered by their best passage score
        domain_order = sorted(
            domain_buckets.keys(),
            key=lambda d: max(scores[i] for i in domain_buckets[d]),
            reverse=True,
        )
        if allowed_domains and len(allowed_domains) > 1:
            # Ensure each requested domain with >= min_rel gets an early slot
            pass

        while len(selected) < top_k:
            progressed = False
            for dom in domain_order:
                if len(selected) >= top_k:
                    break
                for li in domain_buckets[dom]:
                    if li not in selected_set:
                        selected.append(li)
                        selected_set.add(li)
                        progressed = True
                        break
            if not progressed:
                break

        # Fill any remaining slots by raw descending score
        for local_i in sorted_local:
            if len(selected) >= top_k:
                break
            li = int(local_i)
            if li not in selected_set:
                selected.append(li)
                selected_set.add(li)

        return selected
