"""Offline runner for the separate answer-generation evaluation stage.

The runner makes one call to the existing RAG pipeline per selected record.
It never invokes retrieval separately and never calls an evaluation judge.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.evaluation.answer_eval import AGGREGATED_METRICS, evaluate_answer

logger = logging.getLogger(__name__)

DEFAULT_DATASET = "data/eval/legal_rag_eval_v2.json"
DEFAULT_METADATA = "data/eval/legal_rag_eval_v2_metadata.json"
DEFAULT_OUTPUT_STEM = "data/eval/answer_eval_v2"
JUDGE_DIMENSIONS = (
    "answer_relevance", "correctness", "completeness", "faithfulness",
    "citation_accuracy",
)


def _load_json(path: str):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def _safe_error_status(exc: Exception) -> tuple[str, str | None]:
    cause = getattr(exc, "cause", exc)
    status = "truncated" if getattr(cause, "finish_reason", None) == "length" else "failed"
    stage = getattr(exc, "stage", None)
    return status, stage if isinstance(stage, str) else None


def _aggregate(records: list[dict]) -> dict:
    metrics = {}
    counts = {}
    for name in AGGREGATED_METRICS:
        values = [
            record["metrics"][name]["value"]
            for record in records
            if record.get("metrics", {}).get(name, {}).get("status") == "available"
            and isinstance(record["metrics"][name].get("value"), (int, float))
            and not isinstance(record["metrics"][name].get("value"), bool)
        ]
        counts[name] = len(values)
        metrics[name] = round(sum(values) / len(values), 4) if values else None
    return {
        "question_count": len(records),
        "metrics": metrics,
        "metric_sample_counts": counts,
    }


def _judge_placeholder(status: str, model: str | None = None, reason: str | None = None) -> dict:
    return {
        "judge_provider": "groq",
        "judge_model": model,
        "judge_status": status,
        "judge_scores": {name: None for name in JUDGE_DIMENSIONS},
        "judge_explanations": {name: None for name in JUDGE_DIMENSIONS},
        "judge_failure_reason": reason,
        "judge_evidence_truncated": False,
        "judge_input_truncated": False,
        "judge_source_metadata_missing": False,
    }


def _judge_aggregate(records: list[dict]) -> dict:
    dimensions = {}
    for name in JUDGE_DIMENSIONS:
        values = [
            scores[name]
            for record in records
            if record.get("judge_status") == "available"
            and isinstance((scores := record.get("judge_scores")), dict)
            and isinstance(scores.get(name), int)
            and not isinstance(scores.get(name), bool)
        ]
        dimensions[name] = {
            "mean": round(sum(values) / len(values), 4) if values else None,
            "successful_count": len(values),
            "unavailable_count": sum(record.get("judge_status") == "unavailable" for record in records),
            "failed_count": sum(record.get("judge_status") == "failed" for record in records),
        }
    return dimensions


def run_answer_evaluation(
    dataset_path: str = DEFAULT_DATASET,
    metadata_path: str = DEFAULT_METADATA,
    output_path: str = f"{DEFAULT_OUTPUT_STEM}_all.json",
    split: str = "all",
    retriever=None,
    query_fn: Callable | None = None,
    top_k: int = 5,
    delay_seconds: float = 1.0,
    llm_judge: bool = False,
    judge_fn: Callable | None = None,
) -> dict:
    """Run answer diagnostics over a dataset split and save a separate report."""
    if split not in {"all", "development", "held_out_test"}:
        raise ValueError("split must be all, development, or held_out_test.")
    if top_k <= 0:
        raise ValueError("top_k must be positive.")
    if delay_seconds < 0:
        raise ValueError("delay_seconds must not be negative.")

    dataset = _load_json(dataset_path)
    if not isinstance(dataset, list):
        raise ValueError("Evaluation dataset JSON must be a list.")
    metadata = _load_json(metadata_path) if metadata_path and Path(metadata_path).exists() else {}
    if not isinstance(metadata, dict):
        raise ValueError("Dataset metadata JSON must be an object.")

    seen_ids = set()
    for item in dataset:
        if not isinstance(item, dict):
            raise ValueError("Each evaluation record must be an object.")
        question_id = item.get("question_id")
        if not isinstance(question_id, str) or not question_id:
            raise ValueError("Each evaluation record must have a question_id.")
        if question_id in seen_ids:
            raise ValueError(f"Duplicate question_id: {question_id!r}.")
        seen_ids.add(question_id)

    selected = [
        item for item in dataset
        if split == "all" or item.get("split") == split
    ]
    if query_fn is None:
        if retriever is None:
            from src.retrieval.hybrid_retriever import HybridRetriever

            retriever = HybridRetriever(chunks_path="data/processed/chunks.json")
        from src.api.rag_pipeline import rag_query

        def query_fn(question, active_retriever, top_k):
            return rag_query(
                query=question,
                retriever=active_retriever,
                top_k=top_k,
                include_evaluation_context=True,
            )

    results = []
    for item in selected:
        question_id = item["question_id"]
        question = item.get("question", "")
        started = time.perf_counter()
        rag_result = None
        final_chunks = None
        answer = None
        answer_status = "failed"
        error_type = None
        failure_stage = None
        try:
            rag_result = query_fn(question, retriever, top_k=top_k)
            answer = rag_result.get("answer") if isinstance(rag_result, dict) else None
            answer_status = (
                "completed" if isinstance(answer, str) and answer.strip() else "empty"
            )
            context = rag_result.get("_evaluation_context") or {}
            if isinstance(context, dict) and isinstance(context.get("chunks"), list):
                final_chunks = context["chunks"]
        except Exception as exc:
            answer_status, failure_stage = _safe_error_status(exc)
            error_type = type(exc).__name__
            context = getattr(exc, "_evaluation_context", None)
            if isinstance(context, dict) and isinstance(context.get("chunks"), list):
                final_chunks = context["chunks"]
            logger.warning(
                "Answer evaluation query %s failed at %s (%s)",
                question_id, failure_stage or "unknown stage", error_type,
            )

        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        annotations_reviewed = item.get("annotation_review_status") == "human_reviewed"
        answerability = item.get("answerability", "answerable_from_corpus")
        evaluation = evaluate_answer(
            question=question,
            answer=answer,
            rag_result=rag_result,
            final_retrieved_chunks=final_chunks,
            reference_answer=item.get("reference_answer"),
            required_answer_points=item.get("required_answer_points"),
            expected_citations=item.get("expected_citations"),
            expected_behavior=item.get("expected_behavior"),
            answerability=answerability,
            expected_behavior_type=item.get("expected_behavior_type"),
            clarification_required=item.get("clarification_required"),
            answer_status=answer_status,
            annotations_reviewed=annotations_reviewed,
            human_scores=item.get("human_evaluation_scores"),
        )
        record = {
            "question_id": question_id,
            "split": item.get("split"),
            "question": question,
            "answerability": answerability,
            "verification_status": item.get("verification_status"),
            "annotation_review_status": item.get("annotation_review_status", "unreviewed"),
            "answer": answer,
            "answer_status": answer_status,
            "rag_query_latency_ms": elapsed_ms,
            "retrieved_chunk_ids": evaluation["metrics"]["evidence_availability"].get("details", {}).get("retrieved_chunk_ids", []),
            "sources": rag_result.get("sources", []) if isinstance(rag_result, dict) else [],
            "citation_validation": rag_result.get("citation_validation") if isinstance(rag_result, dict) else None,
            "metrics": evaluation["metrics"],
            "evaluation_limitations": evaluation["evaluation_limitations"],
        }
        if llm_judge:
            try:
                if judge_fn is None:
                    from src.evaluation.llm_judge import evaluate_with_groq_judge

                    judge_fn = evaluate_with_groq_judge
                judge_result = judge_fn(
                    question=question,
                    answer=answer,
                    final_retrieved_chunks=final_chunks,
                    rag_result=rag_result,
                )
                if not isinstance(judge_result, dict):
                    raise TypeError("Judge returned an invalid result object.")
                record.update(_judge_placeholder(
                    judge_result.get("judge_status", "failed"),
                    judge_result.get("judge_model"),
                    judge_result.get("judge_failure_reason"),
                ))
                for name in (
                    "judge_scores", "judge_explanations", "judge_evidence_truncated",
                    "judge_input_truncated", "judge_source_metadata_missing",
                    "judge_input_limitation",
                ):
                    if name in judge_result:
                        record[name] = judge_result[name]
                record["judge_provider"] = judge_result.get("judge_provider", "groq")
            except Exception as exc:
                # A judge failure is isolated to this record and never includes
                # the provider's raw message, which can contain request details.
                record.update(_judge_placeholder(
                    "failed", os.getenv("GROQ_JUDGE_MODEL") or None,
                    f"Judge evaluation failed ({type(exc).__name__}); no scores were recorded.",
                ))
        else:
            record.update(_judge_placeholder("not_requested"))
        if error_type:
            record["error_type"] = error_type
            record["failure_stage"] = failure_stage
        results.append(record)
        if delay_seconds:
            time.sleep(delay_seconds)

    groups = defaultdict(list)
    group_name = {
        "answerable_from_corpus": "answerable",
        "insufficient_evidence_in_searched_corpus": "insufficient_evidence",
        "requires_clarification": "requires_clarification",
    }
    for record in results:
        groups[group_name.get(record["answerability"], "other")].append(record)
    group_reports = {name: _aggregate(rows) for name, rows in groups.items()}
    answerable_report = group_reports.get("answerable", _aggregate([]))
    output = {
        "evaluation": "answer_generation_diagnostics",
        "dataset_path": dataset_path,
        "metadata_path": metadata_path,
        "split": split,
        "top_k": top_k,
        "judge": {
            "enabled": llm_judge,
            "provider": "groq" if llm_judge else None,
            "model": (os.getenv("GROQ_JUDGE_MODEL") or "").strip() or None if llm_judge else None,
            "score_label": "Automated LLM judge estimates; not objectively verified legal correctness.",
            "aggregate_by_answerability": {
                group: _judge_aggregate(rows) for group, rows in groups.items()
            } if llm_judge else {},
            "aggregate_all_selected": _judge_aggregate(results) if llm_judge else {},
        },
        "annotation_provenance": {
            "dataset_status": metadata.get("status", "not recorded"),
            "verification_method": metadata.get("verification_method", "not recorded"),
            "human_review_required": True,
            "metric_policy": "Reference-based metrics are aggregated only for records explicitly marked annotation_review_status=human_reviewed.",
        },
        "summary": {
            "selected_question_count": len(selected),
            "answerable": answerable_report,
            "by_answerability": group_reports,
            "generation_failure_count": sum(
                record["answer_status"] in {"failed", "truncated"} for record in results
            ),
            "empty_answer_count": sum(record["answer_status"] == "empty" for record in results),
            "annotation_reviewed_count": sum(
                record["annotation_review_status"] == "human_reviewed" for record in results
            ),
        },
        "limitations": [
            "Reference annotations in the current candidate dataset are Codex self-reviewed, not human-validated.",
            "The report does not call an LLM judge and does not establish legal correctness or semantic entailment.",
            "Final retrieved passage text is consumed internally and is not copied into the report; only chunk IDs and source metadata are saved.",
            "This runner calls the existing RAG pipeline once per selected question; it does not run a second retrieval pass.",
        ],
        "results": results,
    }
    if llm_judge:
        output["limitations"] = [
            limitation for limitation in output["limitations"]
            if limitation != "The report does not call an LLM judge and does not establish legal correctness or semantic entailment."
        ] + [
            "LLM judge values are automated estimates, not human-validated legal correctness or proof of semantic entailment.",
            "Judge inputs are bounded; per-record fields disclose when evidence or other judge input was truncated or omitted.",
        ]
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate generated answers against reviewed annotations and retrieved evidence."
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--metadata", default=DEFAULT_METADATA)
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--split", choices=("all", "development", "held_out_test"), default="all"
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--delay-seconds", type=float, default=1.0)
    parser.add_argument(
        "--llm-judge", action="store_true",
        help="Opt in to the separate Groq judge for each answer (uses GROQ_JUDGE_API_KEY or GROQ_API_KEY).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_path = args.output or f"{DEFAULT_OUTPUT_STEM}_{args.split}.json"
    report = run_answer_evaluation(
        dataset_path=args.dataset,
        metadata_path=args.metadata,
        output_path=output_path,
        split=args.split,
        top_k=args.top_k,
        delay_seconds=args.delay_seconds,
        llm_judge=args.llm_judge,
    )
    logger.info(
        "Answer evaluation complete: %d questions, split=%s, output=%s",
        report["summary"]["selected_question_count"], args.split, output_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
