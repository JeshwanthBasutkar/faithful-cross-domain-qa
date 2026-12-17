"""Grounded answer generator supporting deterministic synthesis, Gemini/Groq LLMs, and general fallback."""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.ingest import load_config, split_sentences, tokenize_text
from src.retriever import RetrievedPassage

ABSTENTION_ANSWER = (
    "Insufficient evidence in the retrieved cross-domain documents to answer this question reliably."
)


@dataclass
class SelectedSentence:
    """An evidence sentence selected during grounded generation."""

    text: str
    passage_rank: int
    chunk_id: str
    domain: str
    source_file: str
    relevance_score: float


@dataclass
class GenerationResult:
    """Output from the answer generator including provenance, abstention, and fallback metadata."""

    answer: str
    abstained: bool
    backend_used: str
    fallback_reason: str | None = None
    unverified_fallback: bool = False
    abstention_details: dict[str, Any] = field(default_factory=dict)
    cited_ranks: list[int] = field(default_factory=list)
    selected_sentences: list[SelectedSentence] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GroundedGenerator:
    """Generates answers strictly grounded in retrieved cross-domain passages."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or load_config()

    def _resolve_api_key(self, provider: str, user_api_key: str | None) -> str:
        """Prefer request-provided API key, falling back to environment variables."""
        if user_api_key and user_api_key.strip():
            return user_api_key.strip()
        env_var = "GEMINI_API_KEY" if provider == "gemini" else "GROQ_API_KEY"
        return os.getenv(env_var, "").strip()

    def generate(
        self,
        query: str,
        passages: list[RetrievedPassage],
        backend: str | None = None,
        max_sentences: int | None = None,
        api_key: str | None = None,
        allow_general_fallback: bool = False,
    ) -> GenerationResult:
        """Generate a cited answer, or abstain / run optional general LLM fallback."""
        gen_cfg = self.config.get("generator", {})
        backend = (backend or gen_cfg.get("backend", "extractive_grounded")).lower()
        max_sentences = max_sentences or int(gen_cfg.get("max_answer_sentences", 3))
        abstention_threshold = float(gen_cfg.get("abstention_threshold", 0.14))
        min_cov_threshold = float(gen_cfg.get("min_coverage_threshold", 0.22))

        best_score = round(max((p.score for p in passages), default=0.0), 4)
        query_tokens = set(tokenize_text(query, remove_stopwords=True)) or set(
            tokenize_text(query, remove_stopwords=False)
        )
        union_tokens: set[str] = set()
        for p in passages:
            union_tokens |= set(tokenize_text(p.text, remove_stopwords=True))
        matched_terms = query_tokens & union_tokens
        query_coverage = round(len(matched_terms) / max(1, len(query_tokens)), 4)
        min_req_terms = 2 if len(query_tokens) >= 4 else 1

        # Gate 1: Retrieval score below calibrated abstention threshold
        if not passages or best_score < abstention_threshold:
            details = {
                "best_score": best_score,
                "abstention_threshold": abstention_threshold,
                "query_coverage": query_coverage,
                "min_coverage_threshold": min_cov_threshold,
                "reason": (
                    f"Best match score ({best_score:.3f}) is below the abstention threshold "
                    f"({abstention_threshold:.3f})."
                ),
            }
            return self._handle_abstention(
                query=query,
                backend=backend,
                api_key=api_key,
                allow_general_fallback=allow_general_fallback,
                details=details,
                gen_cfg=gen_cfg,
            )

        # Gate 2: Query term coverage across retrieved passages too low
        if len(matched_terms) < min_req_terms or query_coverage < min_cov_threshold:
            details = {
                "best_score": best_score,
                "abstention_threshold": abstention_threshold,
                "query_coverage": query_coverage,
                "min_coverage_threshold": min_cov_threshold,
                "reason": (
                    f"Query term coverage ({query_coverage * 100:.0f}%) is below the grounding threshold "
                    f"({min_cov_threshold * 100:.0f}%) with best match score {best_score:.3f}."
                ),
            }
            return self._handle_abstention(
                query=query,
                backend=backend,
                api_key=api_key,
                allow_general_fallback=allow_general_fallback,
                details=details,
                gen_cfg=gen_cfg,
            )

        # Grounded LLM backends (Gemini / Groq)
        if backend == "gemini":
            result, err = self._try_gemini(query, passages, gen_cfg, api_key, general_mode=False)
            if result is not None:
                if result.abstained and allow_general_fallback:
                    return self._run_general_fallback(query, "gemini", gen_cfg, api_key, result.abstention_details)
                return result
            fallback = self._generate_extractive(query, passages, max_sentences, abstention_threshold, min_cov_threshold)
            fallback.fallback_reason = err or "GEMINI_API_KEY missing or Gemini request failed; used extractive_grounded."
            return fallback

        if backend == "groq":
            result, err = self._try_groq(query, passages, gen_cfg, api_key, general_mode=False)
            if result is not None:
                if result.abstained and allow_general_fallback:
                    return self._run_general_fallback(query, "groq", gen_cfg, api_key, result.abstention_details)
                return result
            fallback = self._generate_extractive(query, passages, max_sentences, abstention_threshold, min_cov_threshold)
            fallback.fallback_reason = err or "GROQ_API_KEY missing or Groq request failed; used extractive_grounded."
            return fallback

        extractive_res = self._generate_extractive(
            query, passages, max_sentences, abstention_threshold, min_cov_threshold
        )
        if extractive_res.abstained and allow_general_fallback:
            return self._run_general_fallback(
                query, backend, gen_cfg, api_key, extractive_res.abstention_details
            )
        return extractive_res

    def _handle_abstention(
        self,
        query: str,
        backend: str,
        api_key: str | None,
        allow_general_fallback: bool,
        details: dict[str, Any],
        gen_cfg: dict[str, Any],
    ) -> GenerationResult:
        if allow_general_fallback:
            return self._run_general_fallback(query, backend, gen_cfg, api_key, details)
        return GenerationResult(
            answer=ABSTENTION_ANSWER,
            abstained=True,
            backend_used=backend,
            abstention_details=details,
        )

    def _run_general_fallback(
        self,
        query: str,
        preferred_backend: str,
        gen_cfg: dict[str, Any],
        user_api_key: str | None,
        details: dict[str, Any],
    ) -> GenerationResult:
        """Answer using unverified general LLM knowledge when user enables fallback toggle."""
        provider_order: list[str] = []
        if preferred_backend in {"gemini", "groq"}:
            provider_order.append(preferred_backend)
        for p in ("gemini", "groq"):
            if p not in provider_order:
                provider_order.append(p)

        errors: list[str] = []
        for provider in provider_order:
            key = self._resolve_api_key(provider, user_api_key if provider == preferred_backend else None)
            if not key:
                continue
            if provider == "gemini":
                res, err = self._try_gemini(query, [], gen_cfg, key, general_mode=True)
            else:
                res, err = self._try_groq(query, [], gen_cfg, key, general_mode=True)
            if res is not None:
                res.unverified_fallback = True
                res.abstained = False
                res.abstention_details = details
                res.fallback_reason = (
                    f"Not from indexed documents ({details.get('reason', 'Low corpus match')}). "
                    f"Answered using unverified {provider.upper()} general knowledge."
                )
                return res
            if err:
                errors.append(err)

        detail_msg = (
            " ".join(errors)
            if errors
            else "No Gemini or Groq API key was provided. Select Gemini or Groq and enter a free-tier API key (or set GEMINI_API_KEY / GROQ_API_KEY in .env) to enable general fallback answers."
        )
        return GenerationResult(
            answer=f"{ABSTENTION_ANSWER} General LLM Fallback could not run: {detail_msg}",
            abstained=True,
            backend_used=preferred_backend,
            unverified_fallback=True,
            abstention_details=details,
            fallback_reason=detail_msg,
        )

    def _build_llm_prompt(
        self, query: str, passages: list[RetrievedPassage], general_mode: bool = False
    ) -> tuple[str, str]:
        if general_mode:
            system_prompt = (
                "You are a helpful AI assistant answering a general-knowledge question because the user's "
                "local document corpus did not contain relevant evidence. Give a clear, accurate, concise "
                "2 to 4 sentence explanation. Do not invent fake document citations like [1]."
            )
            return system_prompt, f"Question: {query}\nAnswer:"

        system_prompt = (
            "You are a faithful cross-domain QA assistant. Answer the user's question using ONLY "
            "the provided numbered evidence passages. Synthesize a concise 2 to 4 sentence answer that "
            "preserves exact metrics, dates, laws, and numbers from the passages. Every sentence MUST include "
            "inline citations like [1] or [1][2]. Do not add outside facts. If the passages do not answer "
            f'the question, reply exactly: "{ABSTENTION_ANSWER}"'
        )
        context_blocks = [
            f"[{p.rank}] (Domain: {p.domain} | Source: {p.source_file} | Section: {p.section})\n{p.text}"
            for p in passages
        ]
        user_prompt = "Evidence Passages:\n\n" + "\n\n".join(context_blocks) + f"\n\nQuestion: {query}\nAnswer:"
        return system_prompt, user_prompt

    def _try_gemini(
        self,
        query: str,
        passages: list[RetrievedPassage],
        gen_cfg: dict[str, Any],
        user_api_key: str | None,
        general_mode: bool = False,
    ) -> tuple[GenerationResult | None, str | None]:
        api_key = self._resolve_api_key("gemini", user_api_key)
        if not api_key:
            return None, "Gemini API key not provided; fell back to offline extractive_grounded mode."

        try:
            from google import genai
        except Exception as exc:
            return None, f"google-genai package unavailable ({exc}); fell back to extractive_grounded."

        sys_prompt, user_prompt = self._build_llm_prompt(query, passages, general_mode=general_mode)
        configured = str(gen_cfg.get("gemini_model", "gemini-3.8-flash"))
        candidates = [configured] + [m for m in ("gemini-3.8-flash", "gemini-2.5-flash") if m != configured]

        errors: list[str] = []
        tried: set[str] = set()
        client = genai.Client(api_key=api_key)

        for model_name in candidates:
            tried.add(model_name)
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=f"{sys_prompt}\n\n{user_prompt}",
                )
                text = (response.text or "").strip()
                if text:
                    mode_label = "gemini_general_fallback" if general_mode else f"gemini ({model_name})"
                    return self._wrap_llm_response(text, mode_label, general_mode=general_mode), None
            except Exception as exc:
                errors.append(f"{model_name}: {exc}")

        # Dynamic fallback: discover active Gemini Flash models from the user's account if candidates returned 404
        if any("404" in err or "NOT_FOUND" in err for err in errors):
            try:
                discovered: list[str] = []
                for model_info in client.models.list():
                    raw_name = str(getattr(model_info, "name", "") or "")
                    short_name = raw_name.removeprefix("models/")
                    actions = [str(a) for a in (getattr(model_info, "supported_actions", None) or [])]
                    if (
                        short_name
                        and short_name not in tried
                        and "gemini" in short_name.lower()
                        and "embedding" not in short_name.lower()
                        and (not actions or any("generatecontent" in a.lower() for a in actions))
                    ):
                        discovered.append(short_name)
                discovered.sort(key=lambda n: ("flash" not in n.lower(), n), reverse=False)
                for model_name in discovered[:3]:
                    try:
                        response = client.models.generate_content(
                            model=model_name,
                            contents=f"{sys_prompt}\n\n{user_prompt}",
                        )
                        text = (response.text or "").strip()
                        if text:
                            mode_label = "gemini_general_fallback" if general_mode else f"gemini ({model_name})"
                            return self._wrap_llm_response(text, mode_label, general_mode=general_mode), None
                    except Exception as exc:
                        errors.append(f"{model_name}: {exc}")
            except Exception as list_exc:
                errors.append(f"model_discovery: {list_exc}")

        return None, f"Gemini API call failed ({' | '.join(errors)}); fell back to extractive_grounded."

    def _try_groq(
        self,
        query: str,
        passages: list[RetrievedPassage],
        gen_cfg: dict[str, Any],
        user_api_key: str | None,
        general_mode: bool = False,
    ) -> tuple[GenerationResult | None, str | None]:
        api_key = self._resolve_api_key("groq", user_api_key)
        if not api_key:
            return None, "Groq API key not provided; fell back to offline extractive_grounded mode."

        try:
            from groq import Groq
        except Exception as exc:
            return None, f"groq package unavailable ({exc}); fell back to extractive_grounded."

        sys_prompt, user_prompt = self._build_llm_prompt(query, passages, general_mode=general_mode)
        configured = str(gen_cfg.get("groq_model", "llama-3.3-70b-versatile"))
        candidates = [configured] + [
            m for m in ("llama-3.3-70b-versatile", "llama-3.1-8b-instant") if m != configured
        ]

        last_err = None
        client = Groq(api_key=api_key)
        for model_name in candidates:
            try:
                completion = client.chat.completions.create(
                    model=model_name,
                    temperature=float(gen_cfg.get("temperature", 0.1)),
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                text = (completion.choices[0].message.content or "").strip()
                if text:
                    mode_label = "groq_general_fallback" if general_mode else f"groq ({model_name})"
                    return self._wrap_llm_response(text, mode_label, general_mode=general_mode), None
            except Exception as exc:
                last_err = str(exc)
        return None, f"Groq API call failed ({last_err}); fell back to extractive_grounded."

    def _wrap_llm_response(
        self, text: str, backend_name: str, general_mode: bool = False
    ) -> GenerationResult:
        abstained = (not general_mode) and ("insufficient evidence" in text.lower())
        cited = [] if general_mode else sorted({int(m) for m in re.findall(r"\[(\d+)\]", text)})
        return GenerationResult(
            answer=text,
            abstained=abstained,
            backend_used=backend_name,
            unverified_fallback=general_mode,
            cited_ranks=cited,
        )

    def _generate_extractive(
        self,
        query: str,
        passages: list[RetrievedPassage],
        max_sentences: int,
        abstention_threshold: float,
        min_cov_threshold: float,
    ) -> GenerationResult:
        """Select concise, non-redundant, multi-domain, citation-tagged evidence sentences."""
        query_tokens = set(tokenize_text(query, remove_stopwords=True))
        if not query_tokens:
            query_tokens = set(tokenize_text(query, remove_stopwords=False))

        candidates: list[dict[str, Any]] = []
        for passage in passages:
            for sent in split_sentences(passage.text):
                if len(sent) < 25:
                    continue
                sent_tokens = set(tokenize_text(sent, remove_stopwords=True))
                candidates.append(
                    {
                        "text": sent,
                        "tokens": sent_tokens,
                        "passage": passage,
                    }
                )

        if not candidates:
            return GenerationResult(
                answer=ABSTENTION_ANSWER,
                abstained=True,
                backend_used="extractive_grounded",
                abstention_details={
                    "best_score": round(max((p.score for p in passages), default=0.0), 4),
                    "abstention_threshold": abstention_threshold,
                    "query_coverage": 0.0,
                    "min_coverage_threshold": min_cov_threshold,
                    "reason": "No well-formed candidate sentences were extracted from retrieved passages.",
                },
            )

        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        matrix = vectorizer.fit_transform([query] + [c["text"] for c in candidates])
        q_sims = cosine_similarity(matrix[0:1], matrix[1:]).ravel()

        for idx, cand in enumerate(candidates):
            overlap = len(query_tokens & cand["tokens"]) / max(1, len(query_tokens))
            cand["base_score"] = 0.45 * float(q_sims[idx]) + 0.35 * overlap + 0.20 * cand["passage"].score

        distinct_strong_domains = {p.domain for p in passages if p.score >= abstention_threshold}
        effective_max = min(4, max_sentences + (1 if len(distinct_strong_domains) >= 3 else 0))

        selected: list[dict[str, Any]] = []
        covered_query_tokens: set[str] = set()
        covered_domains: set[str] = set()
        remaining = list(candidates)

        while remaining and len(selected) < effective_max:
            best_cand = None
            best_gain = -1.0

            for cand in remaining:
                is_dup = any(
                    len(cand["tokens"] & s["tokens"]) / max(1, len(cand["tokens"] | s["tokens"])) > 0.60
                    for s in selected
                )
                if is_dup:
                    continue

                uncovered_hits = len((query_tokens - covered_query_tokens) & cand["tokens"])
                uncovered_overlap = uncovered_hits / max(1, len(query_tokens))
                domain_bonus = (
                    0.09
                    if (
                        cand["passage"].domain not in covered_domains
                        and uncovered_hits >= 1
                        and cand["base_score"] >= 0.16
                    )
                    else 0.0
                )
                length_penalty = 0.03 if len(cand["text"]) > 280 else 0.0
                gain = cand["base_score"] + 0.42 * uncovered_overlap + domain_bonus - length_penalty
                if gain > best_gain:
                    best_gain = gain
                    best_cand = cand

            if best_cand is None:
                break

            uncovered_best = len((query_tokens - covered_query_tokens) & best_cand["tokens"])
            if selected and (
                (uncovered_best == 0 and best_cand["base_score"] < 0.30)
                or (len(selected) >= 2 and uncovered_best < 2 and best_cand["base_score"] < 0.22)
            ):
                break

            selected.append(best_cand)
            covered_query_tokens |= best_cand["tokens"] & query_tokens
            covered_domains.add(best_cand["passage"].domain)
            remaining.remove(best_cand)

        if not selected or max(s["base_score"] for s in selected) < 0.10:
            best_p_score = round(max((p.score for p in passages), default=0.0), 4)
            return GenerationResult(
                answer=ABSTENTION_ANSWER,
                abstained=True,
                backend_used="extractive_grounded",
                abstention_details={
                    "best_score": best_p_score,
                    "abstention_threshold": abstention_threshold,
                    "query_coverage": round(len(covered_query_tokens) / max(1, len(query_tokens)), 4),
                    "min_coverage_threshold": min_cov_threshold,
                    "reason": (
                        f"Best sentence relevance fell below grounding threshold "
                        f"(best passage score {best_p_score:.3f}, threshold {abstention_threshold:.3f})."
                    ),
                },
            )

        selected.sort(key=lambda s: (s["passage"].rank, s["passage"].chunk_id))

        answer_parts: list[str] = []
        selected_records: list[SelectedSentence] = []
        cited_ranks: list[int] = []

        for item in selected:
            p: RetrievedPassage = item["passage"]
            clean_sent = item["text"].rstrip()
            if clean_sent.endswith((".", "!", "?")):
                cited_sent = f"{clean_sent[:-1]} [{p.rank}]{clean_sent[-1]}"
            else:
                cited_sent = f"{clean_sent} [{p.rank}]."
            answer_parts.append(cited_sent)
            if p.rank not in cited_ranks:
                cited_ranks.append(p.rank)
            selected_records.append(
                SelectedSentence(
                    text=clean_sent,
                    passage_rank=p.rank,
                    chunk_id=p.chunk_id,
                    domain=p.domain,
                    source_file=p.source_file,
                    relevance_score=round(float(item["base_score"]), 4),
                )
            )

        return GenerationResult(
            answer=" ".join(answer_parts),
            abstained=False,
            backend_used="extractive_grounded",
            cited_ranks=cited_ranks,
            selected_sentences=selected_records,
        )
