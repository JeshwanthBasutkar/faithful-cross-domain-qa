"""Faithfulness verification module checking claim-level grounding, numeric fidelity, and polarity."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from src.explainer import compute_claim_passage_score, extract_numbers, strip_citations
from src.generator import GenerationResult
from src.ingest import load_config, split_sentences, tokenize_text
from src.retriever import RetrievedPassage

NEGATION_WORDS = {
    "no", "not", "never", "neither", "nor", "without", "cannot", "cant", "can't",
    "wont", "won't", "dont", "don't", "doesnt", "doesn't", "isnt", "isn't",
    "prohibited", "forbidden", "unable", "lack", "lacks", "excluding", "except",
}


@dataclass
class ClaimVerification:
    """Verification outcome for a single atomic claim."""

    claim_index: int
    claim_text: str
    status: str  # SUPPORTED | PARTIALLY_SUPPORTED | UNSUPPORTED
    support_score: float
    best_passage_rank: int | None
    best_chunk_id: str | None
    best_domain: str | None
    cited_ranks_verified: bool
    missing_numbers: list[str] = field(default_factory=list)
    polarity_mismatch: bool = False
    evidence_snippet: str = ""


@dataclass
class FaithfulnessReport:
    """Overall faithfulness assessment of a generated answer against retrieved evidence."""

    verdict: str  # FAITHFUL | PARTIALLY_FAITHFUL | UNFAITHFUL | ABSTAINED
    faithfulness_score: float
    supported_claim_rate: float
    citation_precision: float
    total_claims: int
    supported_claims: int
    unsupported_claims: int
    warnings: list[str] = field(default_factory=list)
    claim_verifications: list[ClaimVerification] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FaithfulnessVerifier:
    """Verifies whether generated answers are strictly entailed by retrieved evidence."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or load_config()

    def verify(
        self,
        generation: GenerationResult,
        passages: list[RetrievedPassage],
    ) -> FaithfulnessReport:
        """Audit every claim in the generated answer against the retrieved passages."""
        if generation.unverified_fallback and not generation.abstained:
            return FaithfulnessReport(
                verdict="UNVERIFIED_GENERAL_KNOWLEDGE",
                faithfulness_score=0.0,
                supported_claim_rate=0.0,
                citation_precision=0.0,
                total_claims=len(split_sentences(generation.answer)),
                supported_claims=0,
                unsupported_claims=0,
                warnings=[
                    "Not from indexed documents: generated via General LLM Knowledge fallback (unverified)."
                ],
                claim_verifications=[],
            )

        if generation.abstained:
            return FaithfulnessReport(
                verdict="ABSTAINED",
                faithfulness_score=1.0,
                supported_claim_rate=1.0,
                citation_precision=1.0,
                total_claims=0,
                supported_claims=0,
                unsupported_claims=0,
                warnings=[],
                claim_verifications=[],
            )

        if not passages:
            return FaithfulnessReport(
                verdict="UNFAITHFUL",
                faithfulness_score=0.0,
                supported_claim_rate=0.0,
                citation_precision=0.0,
                total_claims=1,
                supported_claims=0,
                unsupported_claims=1,
                warnings=["Answer produced without any retrieved evidence passages."],
                claim_verifications=[],
            )

        f_cfg = self.config.get("faithfulness", {})
        support_thr = float(f_cfg.get("support_threshold", 0.38))
        partial_thr = float(f_cfg.get("partial_threshold", 0.22))
        strict_num = bool(f_cfg.get("strict_numeric_check", True))
        strict_neg = bool(f_cfg.get("strict_negation_check", True))

        passage_by_rank = {p.rank: p for p in passages}
        claims = split_sentences(generation.answer)
        verifications: list[ClaimVerification] = []
        warnings: list[str] = []

        total_citations = 0
        valid_citations = 0

        for idx, raw_claim in enumerate(claims, start=1):
            explicit_ranks = [int(r) for r in re.findall(r"\[(\d+)\]", raw_claim)]
            clean_claim = strip_citations(raw_claim)

            # Evaluate support against every retrieved passage
            best_score = -1.0
            best_passage: RetrievedPassage | None = None
            best_span = ""
            for p in passages:
                sc, span = compute_claim_passage_score(clean_claim, p.text)
                if sc > best_score:
                    best_score = sc
                    best_passage = p
                    best_span = span

            # Check numeric consistency across best passage + cited passages
            claim_nums = extract_numbers(clean_claim)
            evidence_pool_text = best_span
            for r in explicit_ranks:
                if r in passage_by_rank:
                    evidence_pool_text += " " + passage_by_rank[r].text
            evidence_nums = extract_numbers(evidence_pool_text)
            missing_nums = sorted(claim_nums - evidence_nums) if strict_num else []

            # Check negation/polarity mismatch against best evidence span
            polarity_mismatch = False
            if strict_neg and best_span:
                c_neg = sum(1 for tok in tokenize_text(clean_claim) if tok in NEGATION_WORDS)
                e_neg = sum(1 for tok in tokenize_text(best_span) if tok in NEGATION_WORDS)
                if (c_neg > 0) != (e_neg > 0) and best_score >= partial_thr:
                    polarity_mismatch = True

            # Verify explicit inline citations actually support the claim
            cited_ok = True
            if explicit_ranks:
                for r in explicit_ranks:
                    total_citations += 1
                    p_cited = passage_by_rank.get(r)
                    if p_cited is not None:
                        c_sc, _ = compute_claim_passage_score(clean_claim, p_cited.text)
                        if c_sc >= partial_thr:
                            valid_citations += 1
                        else:
                            cited_ok = False
                    else:
                        cited_ok = False

            # Apply strict numeric/polarity penalties to determine status
            effective_score = max(0.0, best_score)
            if missing_nums:
                effective_score *= 0.55
                warnings.append(
                    f"Claim {idx} contains unverified number(s): {', '.join(missing_nums)}."
                )
            if polarity_mismatch:
                effective_score *= 0.50
                warnings.append(f"Claim {idx} exhibits a negation/polarity mismatch with its top evidence.")

            if missing_nums or polarity_mismatch or effective_score < partial_thr:
                status = "UNSUPPORTED" if effective_score < partial_thr or missing_nums or polarity_mismatch else "PARTIALLY_SUPPORTED"
            elif effective_score >= support_thr:
                status = "SUPPORTED"
            else:
                status = "PARTIALLY_SUPPORTED"

            verifications.append(
                ClaimVerification(
                    claim_index=idx,
                    claim_text=clean_claim,
                    status=status,
                    support_score=round(effective_score, 4),
                    best_passage_rank=best_passage.rank if best_passage else None,
                    best_chunk_id=best_passage.chunk_id if best_passage else None,
                    best_domain=best_passage.domain if best_passage else None,
                    cited_ranks_verified=cited_ok,
                    missing_numbers=missing_nums,
                    polarity_mismatch=polarity_mismatch,
                    evidence_snippet=best_span,
                )
            )

        total_claims = len(verifications)
        supported_claims = sum(1 for v in verifications if v.status == "SUPPORTED")
        partial_claims = sum(1 for v in verifications if v.status == "PARTIALLY_SUPPORTED")
        unsupported_claims = sum(1 for v in verifications if v.status == "UNSUPPORTED")

        supported_rate = (supported_claims + 0.5 * partial_claims) / max(1, total_claims)
        faithfulness_score = sum(v.support_score for v in verifications) / max(1, total_claims)
        # Reward strict supported claims so extractive exact sentences score high in [0.75, 1.0]
        calibrated_score = min(1.0, 0.55 * supported_rate + 0.45 * min(1.0, faithfulness_score * 1.15))
        if unsupported_claims > 0:
            calibrated_score = min(calibrated_score, 0.65 * (1.0 - unsupported_claims / max(1, total_claims)))

        citation_precision = (valid_citations / total_citations) if total_citations > 0 else 1.0

        if unsupported_claims == 0 and partial_claims == 0 and citation_precision >= 0.99:
            verdict = "FAITHFUL"
        elif unsupported_claims == 0:
            verdict = "PARTIALLY_FAITHFUL"
        else:
            verdict = "UNFAITHFUL"

        return FaithfulnessReport(
            verdict=verdict,
            faithfulness_score=round(calibrated_score, 4),
            supported_claim_rate=round(supported_claims / max(1, total_claims), 4),
            citation_precision=round(citation_precision, 4),
            total_claims=total_claims,
            supported_claims=supported_claims,
            unsupported_claims=unsupported_claims,
            warnings=warnings,
            claim_verifications=verifications,
        )
