"""Qrels-based evaluation of final hybrid retrieval rankings.

This module is intentionally separate from ``eval_runner``: it does not call
the answer-generation pipeline or change the historical benchmark behavior.
Unjudged retrieved chunks remain unknown. Metrics that require a complete
judgment of the returned top five are reported as unavailable when any result
is unjudged; a separate judged-only precision is provided for diagnostics.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

DEFAULT_DATASET = "data/eval/legal_rag_eval_v2.json"
DEFAULT_QRELS = "data/eval/legal_rag_eval_v2_qrels.json"
DEFAULT_TOP_K = 5
RELEVANT_GRADE = 2


def _load_json(path: str):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def load_qrels(path: str) -> dict[str, dict[str, int]]:
    """Load qrels keyed by question and chunk; reject malformed/duplicate rows."""
    payload = _load_json(path)
    rows = payload.get("qrels") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError("Qrels JSON must contain a 'qrels' list.")

    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Qrel row {index} must be an object.")
        question_id = row.get("question_id")
        chunk_id = row.get("chunk_id")
        grade = row.get("relevance_grade")
        if not isinstance(question_id, str) or not question_id:
            raise ValueError(f"Qrel row {index} has no valid question_id.")
        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError(f"Qrel row {index} has no valid chunk_id.")
        if isinstance(grade, bool) or not isinstance(grade, int) or not 0 <= grade <= 3:
            raise ValueError(f"Qrel row {index} must have an integer grade from 0 to 3.")
        if chunk_id in qrels[question_id]:
            raise ValueError(
                f"Duplicate qrel for question {question_id!r}, chunk {chunk_id!r}."
            )
        qrels[question_id][chunk_id] = grade
    return dict(qrels)


def score_ranking(
    ranked_chunk_ids: list[str],
    qrels: dict[str, int],
    k: int = DEFAULT_TOP_K,
) -> dict:
    """Calculate top-k retrieval metrics without converting unknowns to zero.

    Binary relevance uses grade >= 2. Recall, MRR and hit rate are against the
    explicitly judged positive qrel pool. nDCG uses gain 2**grade - 1 and is
    available only when every returned result within k is judged. Precision@k
    is likewise strict; ``precision_at_5_judged_only`` is a conditional
    diagnostic over judged returned results, accompanied by judged coverage.
    """
    if k <= 0:
        raise ValueError("k must be positive.")
    if not isinstance(ranked_chunk_ids, list):
        raise TypeError("ranked_chunk_ids must be a list.")
    if len(ranked_chunk_ids) != len(set(ranked_chunk_ids)):
        raise ValueError("ranked_chunk_ids must not contain duplicates.")

    ranked = ranked_chunk_ids[:k]
    judged = [chunk_id in qrels for chunk_id in ranked]
    judged_count = sum(judged)
    returned_count = len(ranked)
    complete_top_k = all(judged)
    grades = [qrels[chunk_id] if is_judged else None
              for chunk_id, is_judged in zip(ranked, judged)]
    positives = {chunk_id for chunk_id, grade in qrels.items()
                 if grade >= RELEVANT_GRADE}
    relevant_retrieved = sum(
        1 for chunk_id, grade in zip(ranked, grades)
        if grade is not None and grade >= RELEVANT_GRADE
    )

    if qrels:
        judged_precision = (
            relevant_retrieved / judged_count if judged_count else None
        )
        precision = (
            relevant_retrieved / k if complete_top_k else None
        )
        precision_status = (
            "available" if complete_top_k
            else "unavailable: at least one returned top-k chunk is unjudged"
        )
    else:
        judged_precision = None
        precision = None
        precision_status = "unavailable: no qrels for question"

    first_known_relevant_rank = next(
        (rank for rank, grade in enumerate(grades, start=1)
         if grade is not None and grade >= RELEVANT_GRADE),
        None,
    )
    recall = relevant_retrieved / len(positives) if positives else None
    if positives and first_known_relevant_rank is not None:
        unknown_precedes_first_hit = any(
            grade is None for grade in grades[:first_known_relevant_rank - 1]
        )
        reciprocal_rank = (
            None if unknown_precedes_first_hit
            else 1.0 / first_known_relevant_rank
        )
        mrr_status = (
            "unavailable: an unjudged result precedes the first known relevant result"
            if unknown_precedes_first_hit else "available: judged-pool MRR"
        )
        hit_rate = 1.0
        hit_rate_status = "available: known relevant result retrieved"
    else:
        if positives and complete_top_k:
            reciprocal_rank = hit_rate = 0.0
            mrr_status = "available: no relevant result in fully judged top-k"
            hit_rate_status = "available: no relevant result in fully judged top-k"
        else:
            reciprocal_rank = hit_rate = None
            if not positives:
                mrr_status = hit_rate_status = (
                    "unavailable: no grade-2-or-higher qrels"
                )
            else:
                mrr_status = hit_rate_status = (
                    "unavailable: no known relevant result and at least one "
                    "top-k result is unjudged"
                )

    ndcg = None
    if qrels and complete_top_k:
        dcg = sum(
            (2**grade - 1) / math.log2(rank + 1)
            for rank, grade in enumerate(grades, start=1)
            if grade is not None
        )
        ideal_grades = sorted(qrels.values(), reverse=True)[:k]
        idcg = sum(
            (2**grade - 1) / math.log2(rank + 1)
            for rank, grade in enumerate(ideal_grades, start=1)
        )
        ndcg = dcg / idcg if idcg else 0.0

    if not qrels:
        ndcg_status = "unavailable: no qrels for question"
    elif not complete_top_k:
        ndcg_status = "unavailable: at least one returned top-k chunk is unjudged"
    else:
        ndcg_status = "available: judged-pool nDCG"

    return {
        f"precision_at_{k}": precision,
        f"precision_at_{k}_judged_only": judged_precision,
        f"precision_at_{k}_status": precision_status,
        f"recall_at_{k}_judged_pool": recall,
        f"mrr_at_{k}": reciprocal_rank,
        f"mrr_at_{k}_status": mrr_status,
        f"ndcg_at_{k}_judged_pool": ndcg,
        f"ndcg_at_{k}_status": ndcg_status,
        f"hit_rate_at_{k}": hit_rate,
        f"hit_rate_at_{k}_status": hit_rate_status,
        f"judged_coverage_at_{k}": (
            judged_count / returned_count if returned_count else None
        ),
        f"judged_retrieved_count_at_{k}": judged_count,
        f"returned_count_at_{k}": returned_count,
        f"known_relevant_qrel_count": len(positives),
    }


def _extract_chunk_ids(chunks: list[dict]) -> list[str]:
    chunk_ids = []
    for rank, chunk in enumerate(chunks):
        metadata = chunk.get("metadata") or {}
        chunk_id = metadata.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError(f"Retrieved chunk at rank {rank + 1} has no chunk_id.")
        chunk_ids.append(chunk_id)
    return chunk_ids


def run_retrieval_evaluation(
    dataset_path: str = DEFAULT_DATASET,
    qrels_path: str = DEFAULT_QRELS,
    output_path: str = "data/eval/retrieval_eval_v2.json",
    split: str = "all",
    retriever=None,
    retrieval_fn: Callable | None = None,
    k: int = DEFAULT_TOP_K,
) -> dict:
    """Evaluate final top-k results returned by the existing retriever API.

    ``retrieval_fn`` is an injection point for synthetic tests or a caller with
    an explicit filter policy. By default, this invokes ``HybridRetriever``'s
    existing ``retrieve`` method directly; it does not run RAG generation or
    query rewriting.
    """
    if split not in {"all", "development", "held_out_test"}:
        raise ValueError("split must be all, development, or held_out_test.")
    if k <= 0:
        raise ValueError("k must be positive.")

    dataset = _load_json(dataset_path)
    if not isinstance(dataset, list):
        raise ValueError("Evaluation dataset JSON must be a list.")
    question_records = {}
    for item in dataset:
        if not isinstance(item, dict):
            raise ValueError("Each evaluation dataset record must be an object.")
        question_id = item.get("question_id")
        if not isinstance(question_id, str) or not question_id:
            raise ValueError("Each evaluation record must have a question_id.")
        if question_id in question_records:
            raise ValueError(f"Duplicate question_id in dataset: {question_id!r}.")
        question_records[question_id] = item
    selected = [item for item in dataset if split == "all" or item.get("split") == split]
    qrels_payload = _load_json(qrels_path)
    qrels_by_question = load_qrels(qrels_path)
    known_ids = set(question_records)
    unknown_qrel_questions = set(qrels_by_question) - known_ids
    if unknown_qrel_questions:
        raise ValueError(
            "Qrels refer to question IDs absent from the selected dataset file: "
            + ", ".join(sorted(unknown_qrel_questions))
        )
    for row in qrels_payload["qrels"]:
        qrel_split = row.get("split")
        dataset_split = question_records[row["question_id"]].get("split")
        if qrel_split and dataset_split and qrel_split != dataset_split:
            raise ValueError(
                f"Split mismatch for qrel question {row['question_id']!r}: "
                f"dataset={dataset_split!r}, qrels={qrel_split!r}."
            )

    if retrieval_fn is None:
        if retriever is None:
            from src.retrieval.hybrid_retriever import HybridRetriever
            retriever = HybridRetriever(chunks_path="data/processed/chunks.json")

        def retrieval_fn(question, item, top_k):
            return retriever.retrieve(
                query=question,
                top_k=top_k,
                filter_case_type=item.get("filter_case_type"),
                filter_court_type=item.get("filter_court_type"),
                filter_year=item.get("filter_year"),
            )

    results = []
    metric_names = [
        f"precision_at_{k}", f"precision_at_{k}_judged_only",
        f"recall_at_{k}_judged_pool", f"mrr_at_{k}",
        f"ndcg_at_{k}_judged_pool", f"hit_rate_at_{k}",
    ]
    sums = {name: 0.0 for name in metric_names}
    counts = {name: 0 for name in metric_names}
    diagnostic_counts = {name: 0 for name in metric_names}
    diagnostic_sums = {name: 0.0 for name in metric_names}

    for item in selected:
        question_id = item.get("question_id")
        if not isinstance(question_id, str) or not question_id:
            raise ValueError("Each evaluation record must have a question_id.")
        answerability = item.get("answerability", "answerable_from_corpus")
        record = {
            "question_id": question_id,
            "question": item.get("question", ""),
            "split": item.get("split"),
            "answerability": answerability,
            "retrieved_chunk_ids": [],
            "retrieved_ranking": [],
            "retrieval_latency_ms": None,
            "qrel_count": len(qrels_by_question.get(question_id, {})),
            "metrics": None,
            "metric_status": "not_run",
        }

        if answerability == "requires_clarification":
            record["metric_status"] = "not_applicable: clarification expected before retrieval"
            results.append(record)
            continue

        started = time.perf_counter()
        try:
            chunks = retrieval_fn(item.get("question", ""), item, k)
            if not isinstance(chunks, list):
                raise TypeError("Retriever must return a list of ranked chunks.")
            ranked_ids = _extract_chunk_ids(chunks[:k])
            elapsed_ms = (time.perf_counter() - started) * 1000
            question_qrels = qrels_by_question.get(question_id, {})
            metrics = score_ranking(ranked_ids, question_qrels, k=k)
            record.update({
                "retrieved_chunk_ids": ranked_ids,
                "retrieved_ranking": [
                    {
                        "rank": rank,
                        "chunk_id": chunk_id,
                        "judgment_status": (
                            "judged" if chunk_id in question_qrels else "unjudged"
                        ),
                        "relevance_grade": question_qrels.get(chunk_id),
                    }
                    for rank, chunk_id in enumerate(ranked_ids, start=1)
                ],
                "retrieval_latency_ms": round(elapsed_ms, 3),
                "metrics": metrics,
                "metric_availability": {
                    f"precision_at_{k}": metrics[f"precision_at_{k}_status"],
                    f"precision_at_{k}_judged_only": (
                        "available" if metrics[f"precision_at_{k}_judged_only"] is not None
                        else "unavailable: no retrieved top-k chunk has a qrel"
                    ),
                    f"recall_at_{k}_judged_pool": (
                        "available" if metrics[f"recall_at_{k}_judged_pool"] is not None
                        else "unavailable: no grade-2-or-higher qrels"
                    ),
                    f"mrr_at_{k}": (
                        metrics[f"mrr_at_{k}_status"]
                    ),
                    f"ndcg_at_{k}_judged_pool": metrics[f"ndcg_at_{k}_status"],
                    f"hit_rate_at_{k}": (
                        metrics[f"hit_rate_at_{k}_status"]
                    ),
                },
            })
            if answerability == "insufficient_evidence_in_searched_corpus":
                record["metric_status"] = "diagnostic_only: insufficient-evidence query"
                record["diagnostic_definition"] = (
                    "Retrieval metrics describe only explicitly qrel-judged related "
                    "material; they do not measure abstention or prove corpus absence."
                )
                for name in metric_names:
                    value = metrics.get(name)
                    if value is not None:
                        diagnostic_sums[name] += value
                        diagnostic_counts[name] += 1
            else:
                record["metric_status"] = (
                    "unavailable: no qrels for question" if not question_qrels
                    else "available with per-metric judgment limitations"
                )
                for name in metric_names:
                    value = metrics.get(name)
                    if value is not None:
                        sums[name] += value
                        counts[name] += 1
        except Exception as exc:
            record["metric_status"] = "retrieval_error"
            record["error_type"] = type(exc).__name__
            record["retrieval_latency_ms"] = round(
                (time.perf_counter() - started) * 1000, 3
            )
        results.append(record)

    def aggregate(metric_sums, metric_counts):
        return {
            "metrics": {
                name: (round(metric_sums[name] / metric_counts[name], 4)
                       if metric_counts[name] else None)
                for name in metric_names
            },
            "metric_sample_counts": dict(metric_counts),
        }

    ordinary_results = [
        result for result in results
        if result["answerability"] == "answerable_from_corpus"
    ]
    insufficient_results = [
        result for result in results
        if result["answerability"] == "insufficient_evidence_in_searched_corpus"
    ]
    measured_latencies = [
        result["retrieval_latency_ms"] for result in results
        if result["retrieval_latency_ms"] is not None
    ]
    output = {
        "evaluation": "retrieval_only",
        "dataset_path": dataset_path,
        "qrels_path": qrels_path,
        "split": split,
        "top_k": k,
        "binary_relevance_grade_cutoff": RELEVANT_GRADE,
        "nDCG_gain": "2^grade - 1",
        "unjudged_policy": (
            "Unknown, never implicitly grade 0. Strict Precision@K and nDCG@K "
            "are unavailable if any returned top-K chunk is unjudged; judged-only "
            "precision and judged coverage are reported separately. Recall is "
            "against the explicitly judged positive qrel pool only. MRR is "
            "unavailable if an unjudged result precedes the first known relevant "
            "result, or if no known relevant result is found while any result is "
            "unjudged. Hit Rate is unavailable when no known relevant result is "
            "found and any result is unjudged."
        ),
        "limitations": [
            "The qrels are incomplete and have no grade-0 judgments; judged-pool "
            "metrics are not estimates of corpus-wide relevance.",
            "This retrieval-only runner calls HybridRetriever.retrieve directly. "
            "It does not invoke LLM-backed query rewriting/self-healing.",
            "No answer-generation, abstention-quality, or legal-correctness score is computed.",
        ],
        "summary": {
            "selected_question_count": len(selected),
            "answerable_question_count": len(ordinary_results),
            "insufficient_evidence_question_count": len(insufficient_results),
            "clarification_question_count": sum(
                result["answerability"] == "requires_clarification" for result in results
            ),
            "retrieval_error_count": sum(
                result["metric_status"] == "retrieval_error" for result in results
            ),
            "mean_retrieval_latency_ms": (
                round(sum(measured_latencies) / len(measured_latencies), 3)
                if measured_latencies else None
            ),
            "retrieval_latency_sample_count": len(measured_latencies),
            **aggregate(sums, counts),
            "insufficient_evidence_diagnostic": aggregate(
                diagnostic_sums, diagnostic_counts
            ),
        },
        "results": results,
    }
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate final retrieval rankings against explicit chunk qrels."
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--qrels", default=DEFAULT_QRELS)
    parser.add_argument("--output", default="data/eval/retrieval_eval_v2.json")
    parser.add_argument(
        "--split", choices=("all", "development", "held_out_test"), default="all"
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output = run_retrieval_evaluation(
        dataset_path=args.dataset,
        qrels_path=args.qrels,
        output_path=args.output,
        split=args.split,
        k=args.top_k,
    )
    logger.info(
        "Retrieval evaluation complete: %d questions, split=%s, output=%s",
        output["summary"]["selected_question_count"], args.split, args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
