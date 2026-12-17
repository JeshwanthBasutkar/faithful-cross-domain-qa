"""End-to-end benchmark evaluation for retrieval, answer correctness, and faithfulness."""

from __future__ import annotations

import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.explainer import AnswerExplainer, strip_citations
from src.faithfulness import FaithfulnessVerifier
from src.generator import GroundedGenerator
from src.ingest import ingest_documents, load_config, tokenize_text
from src.retriever import CrossDomainRetriever, RetrievedPassage


def compute_token_f1(prediction: str, gold: str) -> float:
    """Compute token-level F1 score after stripping citation tags."""
    pred_tokens = tokenize_text(strip_citations(prediction), remove_stopwords=True)
    gold_tokens = tokenize_text(gold, remove_stopwords=True)
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return round(2 * precision * recall / (precision + recall), 4)


def compute_rouge_l_f1(prediction: str, gold: str) -> float:
    """Compute ROUGE-L F1 using longest common subsequence over normalized tokens."""
    pred_tokens = tokenize_text(strip_citations(prediction), remove_stopwords=False)
    gold_tokens = tokenize_text(gold, remove_stopwords=False)
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    m, n = len(pred_tokens), len(gold_tokens)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            temp = dp[j]
            if pred_tokens[i - 1] == gold_tokens[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp

    lcs = dp[n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    return round(2 * prec * rec / (prec + rec), 4)


def compute_tfidf_similarity(prediction: str, gold: str) -> float:
    """Compute TF-IDF cosine similarity between cleaned prediction and gold answer."""
    clean_pred = strip_citations(prediction)
    if not clean_pred.strip() or not gold.strip():
        return 0.0
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    mat = vec.fit_transform([clean_pred, gold])
    return round(float(cosine_similarity(mat[0:1], mat[1:2])[0, 0]), 4)


def _match_evidence(passage: RetrievedPassage, gold_ev: dict[str, Any]) -> bool:
    """Check whether a retrieved passage matches a gold evidence specification."""
    file_ok = passage.source_file.lower() == str(gold_ev.get("source_file", "")).lower()
    domain_ok = passage.domain.lower() == str(gold_ev.get("domain", "")).lower()
    phrase = str(gold_ev.get("key_phrase", "")).lower().strip()
    phrase_ok = (phrase in passage.text.lower()) if phrase else True
    return file_ok and domain_ok and phrase_ok


def run_evaluation(
    config: dict[str, Any] | None = None,
    reingest: bool = False,
    top_k: int | None = None,
    backend: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Run full cross-domain QA evaluation over data/eval_dataset.json."""
    cfg = config or load_config()
    if reingest:
        ingest_documents(cfg)

    eval_path = Path(cfg["paths"]["eval_dataset_path"])
    results_path = Path(cfg["paths"]["eval_results_path"])
    dataset = json.loads(eval_path.read_text(encoding="utf-8"))

    retriever = CrossDomainRetriever(cfg, auto_ingest=True)
    generator = GroundedGenerator(cfg)
    explainer = AnswerExplainer(cfg)
    verifier = FaithfulnessVerifier(cfg)

    per_question: list[dict[str, Any]] = []

    recall_scores: list[float] = []
    mrr_scores: list[float] = []
    domain_cov_scores: list[float] = []
    token_f1_scores: list[float] = []
    rouge_l_scores: list[float] = []
    semantic_scores: list[float] = []

    faithfulness_scores: list[float] = []
    supported_rates: list[float] = []
    citation_precisions: list[float] = []
    abstention_matches: list[bool] = []
    unfaithful_count = 0

    t0 = time.perf_counter()

    for item in dataset:
        qid = item["id"]
        question = item["question"]
        expected_domains = [d.lower() for d in item.get("domains", [])]
        answerable = bool(item.get("answerable", True))
        gold_answer = item.get("gold_answer", "")
        gold_evidence = item.get("gold_evidence", [])

        q_start = time.perf_counter()
        # Evaluate open cross-domain retrieval across all domains
        passages = retriever.retrieve(question, domains=None, top_k=top_k)
        gen_result = generator.generate(question, passages, backend=backend, api_key=api_key)
        explanation = explainer.explain(question, gen_result, passages)
        faith_report = verifier.verify(gen_result, passages)
        latency_ms = round((time.perf_counter() - q_start) * 1000, 2)

        # Retrieval metrics (for answerable items with gold evidence)
        if answerable and gold_evidence:
            matched_ev = sum(
                1 for ev in gold_evidence if any(_match_evidence(p, ev) for p in passages)
            )
            ev_recall = matched_ev / len(gold_evidence)
            recall_scores.append(ev_recall)

            first_rr = 0.0
            for p in passages:
                if any(_match_evidence(p, ev) for ev in gold_evidence):
                    first_rr = 1.0 / p.rank
                    break
            mrr_scores.append(first_rr)
        else:
            ev_recall = None
            first_rr = None

        retrieved_domains = {p.domain.lower() for p in passages}
        if answerable and expected_domains:
            dom_cov = len(set(expected_domains) & retrieved_domains) / len(set(expected_domains))
            domain_cov_scores.append(dom_cov)
        else:
            dom_cov = None

        # Correctness metrics (for answerable items)
        tok_f1 = compute_token_f1(gen_result.answer, gold_answer)
        rouge_l = compute_rouge_l_f1(gen_result.answer, gold_answer)
        sem_sim = compute_tfidf_similarity(gen_result.answer, gold_answer)
        if answerable:
            token_f1_scores.append(tok_f1)
            rouge_l_scores.append(rouge_l)
            semantic_scores.append(sem_sim)

        # Faithfulness & abstention metrics
        abstention_ok = gen_result.abstained == (not answerable)
        abstention_matches.append(abstention_ok)
        faithfulness_scores.append(faith_report.faithfulness_score)
        supported_rates.append(faith_report.supported_claim_rate)
        citation_precisions.append(faith_report.citation_precision)
        if faith_report.verdict == "UNFAITHFUL":
            unfaithful_count += 1

        per_question.append(
            {
                "id": qid,
                "question": question,
                "expected_domains": expected_domains,
                "retrieved_domains": sorted(retrieved_domains),
                "answerable": answerable,
                "abstained": gen_result.abstained,
                "abstention_correct": abstention_ok,
                "predicted_answer": gen_result.answer,
                "gold_answer": gold_answer,
                "metrics": {
                    "evidence_recall_at_k": round(ev_recall, 4) if ev_recall is not None else None,
                    "mrr": round(first_rr, 4) if first_rr is not None else None,
                    "domain_coverage": round(dom_cov, 4) if dom_cov is not None else None,
                    "token_f1": tok_f1,
                    "rouge_l_f1": rouge_l,
                    "semantic_similarity": sem_sim,
                    "faithfulness_score": faith_report.faithfulness_score,
                    "supported_claim_rate": faith_report.supported_claim_rate,
                    "citation_precision": faith_report.citation_precision,
                    "verdict": faith_report.verdict,
                },
                "rationale": explanation.rationale,
                "latency_ms": latency_ms,
            }
        )

    def _avg(values: list[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    summary = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "total_questions": len(dataset),
        "answerable_questions": sum(1 for d in dataset if d.get("answerable", True)),
        "unanswerable_questions": sum(1 for d in dataset if not d.get("answerable", True)),
        "total_runtime_ms": round((time.perf_counter() - t0) * 1000, 2),
        "aggregate_metrics": {
            "evidence_recall_at_k": _avg(recall_scores),
            "mrr": _avg(mrr_scores),
            "domain_coverage": _avg(domain_cov_scores),
            "token_f1": _avg(token_f1_scores),
            "rouge_l_f1": _avg(rouge_l_scores),
            "semantic_similarity": _avg(semantic_scores),
            "mean_faithfulness_score": _avg(faithfulness_scores),
            "mean_supported_claim_rate": _avg(supported_rates),
            "mean_citation_precision": _avg(citation_precisions),
            "abstention_accuracy": round(sum(abstention_matches) / max(1, len(abstention_matches)), 4),
            "hallucination_rate": round(unfaithful_count / max(1, len(dataset)), 4),
        },
        "results": per_question,
    }

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    report = run_evaluation(reingest=True)
    print("=== Faithful Cross-Domain QA Evaluation Summary ===")
    for k, v in report["aggregate_metrics"].items():
        print(f"  {k:28s}: {v:.4f}")
    print(f"Saved detailed results to {load_config()['paths']['eval_results_path']}")
