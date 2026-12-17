"""Explainability module producing citations, attribution scores, evidence spans, and rationales."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.generator import GenerationResult
from src.ingest import load_config, split_sentences, tokenize_text
from src.retriever import RetrievedPassage

CITATION_TAG_RE = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")
NUMBER_TOKEN_RE = re.compile(r"(?:\$|EUR\s*)?\d+(?:[.,]\d+)?%?")


@dataclass
class CitationAttribution:
    """Attribution linking an answer claim to a specific retrieved passage."""

    passage_rank: int
    chunk_id: str
    domain: str
    source_file: str
    section: str
    attribution_score: float
    matched_evidence_span: str
    explicitly_cited: bool


@dataclass
class ClaimExplanation:
    """Explainability breakdown for a single claim sentence in the answer."""

    claim_index: int
    claim_text: str
    explicit_citations: list[int]
    attributions: list[CitationAttribution] = field(default_factory=list)


@dataclass
class ExplanationReport:
    """Full explainability artifact for a generated cross-domain answer."""

    rationale: str
    domain_attributions: dict[str, float]
    claims: list[ClaimExplanation]
    cited_sources: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def strip_citations(text: str) -> str:
    """Remove inline citation brackets like [1] or [1, 2] for text comparison."""
    return CITATION_TAG_RE.sub("", text).strip()


def extract_numbers(text: str) -> set[str]:
    """Extract normalized numeric tokens (integers, decimals, percentages, currency) from text."""
    found = set()
    for raw in NUMBER_TOKEN_RE.findall(text):
        cleaned = re.sub(r"(?:EUR|\$|\s|,)", "", raw).rstrip(".")
        if cleaned:
            found.add(cleaned.lower())
    return found


def compute_claim_passage_score(claim_text: str, passage_text: str) -> tuple[float, str]:
    """Compute attribution score in [0, 1] and identify the best matching evidence sentence."""
    clean_claim = strip_citations(claim_text)
    claim_tokens = set(tokenize_text(clean_claim, remove_stopwords=True))
    if not claim_tokens:
        claim_tokens = set(tokenize_text(clean_claim, remove_stopwords=False))

    passage_sents = split_sentences(passage_text) or [passage_text]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform([clean_claim] + passage_sents)
    sent_sims = cosine_similarity(matrix[0:1], matrix[1:]).ravel()

    best_score = 0.0
    best_span = passage_sents[0]

    claim_nums = extract_numbers(clean_claim)

    for idx, p_sent in enumerate(passage_sents):
        p_tokens = set(tokenize_text(p_sent, remove_stopwords=True))
        token_recall = len(claim_tokens & p_tokens) / max(1, len(claim_tokens))
        tfidf_sim = float(sent_sims[idx])

        num_bonus = 0.0
        if claim_nums:
            p_nums = extract_numbers(p_sent)
            num_bonus = 0.15 * (len(claim_nums & p_nums) / len(claim_nums))

        score = min(1.0, 0.50 * token_recall + 0.40 * tfidf_sim + num_bonus)
        if score > best_score:
            best_score = score
            best_span = p_sent

    return round(best_score, 4), best_span


class AnswerExplainer:
    """Generates claim-level citations, attribution weights, and cross-domain rationales."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or load_config()

    def explain(
        self,
        query: str,
        generation: GenerationResult,
        passages: list[RetrievedPassage],
    ) -> ExplanationReport:
        """Produce structured explainability metadata for the generated answer."""
        if generation.unverified_fallback:
            reason_note = generation.abstention_details.get("reason", "Insufficient local corpus evidence.")
            return ExplanationReport(
                rationale=(
                    f"Not from indexed documents ({reason_note}) — answered using General LLM Knowledge (Unverified)."
                ),
                domain_attributions={},
                claims=[],
                cited_sources=[],
            )

        if generation.abstained or not passages:
            detail_reason = generation.abstention_details.get("reason", "")
            base_msg = (
                "The system abstained because retrieved passages did not meet the minimum "
                "relevance and grounding thresholds for this query."
            )
            return ExplanationReport(
                rationale=f"{detail_reason} {base_msg}".strip(),
                domain_attributions={},
                claims=[],
                cited_sources=[],
            )

        exp_cfg = self.config.get("explainer", {})
        min_attr = float(exp_cfg.get("min_claim_attribution", 0.18))
        max_cites = int(exp_cfg.get("max_citations_per_claim", 2))

        raw_claims = split_sentences(generation.answer)
        claim_explanations: list[ClaimExplanation] = []
        domain_raw_weights: dict[str, float] = {}
        cited_source_map: dict[str, dict[str, Any]] = {}

        for idx, raw_claim in enumerate(raw_claims, start=1):
            explicit_ranks = [int(r) for r in re.findall(r"\[(\d+)\]", raw_claim)]
            clean_claim = strip_citations(raw_claim)

            scored_attrs: list[CitationAttribution] = []
            for p in passages:
                attr_score, span = compute_claim_passage_score(clean_claim, p.text)
                is_explicit = p.rank in explicit_ranks
                if attr_score >= min_attr or is_explicit:
                    scored_attrs.append(
                        CitationAttribution(
                            passage_rank=p.rank,
                            chunk_id=p.chunk_id,
                            domain=p.domain,
                            source_file=p.source_file,
                            section=p.section,
                            attribution_score=attr_score,
                            matched_evidence_span=span,
                            explicitly_cited=is_explicit,
                        )
                    )

            scored_attrs.sort(
                key=lambda a: (a.explicitly_cited, a.attribution_score),
                reverse=True,
            )
            top_attrs = scored_attrs[:max_cites]

            for attr in top_attrs:
                domain_raw_weights[attr.domain] = domain_raw_weights.get(attr.domain, 0.0) + attr.attribution_score
                cited_source_map[attr.chunk_id] = {
                    "passage_rank": attr.passage_rank,
                    "chunk_id": attr.chunk_id,
                    "domain": attr.domain,
                    "source_file": attr.source_file,
                    "section": attr.section,
                    "max_attribution": max(
                        attr.attribution_score,
                        cited_source_map.get(attr.chunk_id, {}).get("max_attribution", 0.0),
                    ),
                }

            claim_explanations.append(
                ClaimExplanation(
                    claim_index=idx,
                    claim_text=clean_claim,
                    explicit_citations=explicit_ranks,
                    attributions=top_attrs,
                )
            )

        total_weight = sum(domain_raw_weights.values())
        domain_attributions = (
            {
                dom: round(weight / total_weight, 4)
                for dom, weight in sorted(domain_raw_weights.items(), key=lambda kv: -kv[1])
            }
            if total_weight > 0
            else {}
        )

        cited_sources = sorted(cited_source_map.values(), key=lambda item: item["passage_rank"])
        rationale = self._build_rationale(query, domain_attributions, cited_sources, len(claim_explanations))

        return ExplanationReport(
            rationale=rationale,
            domain_attributions=domain_attributions,
            claims=claim_explanations,
            cited_sources=cited_sources,
        )

    def _build_rationale(
        self,
        query: str,
        domain_attributions: dict[str, float],
        cited_sources: list[dict[str, Any]],
        num_claims: int,
    ) -> str:
        if not cited_sources:
            return "Answer generated from retrieved passages, though explicit claim-level attributions were weak."

        domain_summary = ", ".join(
            f"{dom.capitalize()} ({pct * 100:.0f}%)" for dom, pct in domain_attributions.items()
        )
        source_names = ", ".join(f"[{s['passage_rank']}] {s['source_file']} ({s['domain']})" for s in cited_sources)
        return (
            f"Synthesized {num_claims} grounded claim(s) across {len(domain_attributions)} domain(s) "
            f"[{domain_summary}] drawing directly from: {source_names}."
        )
