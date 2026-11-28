"""Deterministic diagnostics for generated answers and their citations.

This module does not call retrieval, a language model, or an external service.
Lexical checks are diagnostics only; they are not legal correctness or entailment
judgments. Reference-based checks require an explicitly human-reviewed record.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence


METRIC_NAMES = (
    "reference_answer_overlap",
    "required_answer_point_coverage",
    "citation_id_validity",
    "expected_citation_coverage",
    "expected_behavior_check",
    "evidence_availability",
    "answer_relevance",
    "correctness",
    "completeness",
    "semantic_faithfulness",
    "citation_accuracy",
    "legacy_rule_based_faithfulness",
)

AGGREGATED_METRICS = tuple(
    name for name in METRIC_NAMES if name != "evidence_availability"
)

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "of", "in", "on", "at", "to",
    "for", "with", "by", "from", "and", "or", "but", "if", "that", "this",
    "it", "its", "state", "address", "include", "mention", "explain", "identify",
    "report", "describe", "list", "provide", "give", "answer",
}
_DIRECTIVE_PREFIX = re.compile(
    r"^(?:(?:state|address|include|mention|explain|identify|report|describe|list|provide|give)\s+)+"
    r"(?:that\s+)?",
    re.IGNORECASE,
)
_BRACKETED_SOURCE = re.compile(
    r"\[\s*Source\s+(\d+)(?:\s*:[^\]]*)?\s*\]", re.IGNORECASE,
)
_CLARIFICATION_CUES = re.compile(
    r"\?|\b(?:clarify|clarification|specify|which|what|please provide|could you)\b",
    re.IGNORECASE,
)
_ABSTENTION_CUES = re.compile(
    r"\b(?:cannot determine|can't determine|cannot answer|can't answer|"
    r"insufficient evidence|evidence is insufficient|not enough (?:information|evidence)|"
    r"(?:corpus|dataset|sources?) (?:do|does) not contain|"
    r"no direct evidence|unable to answer|not available in the (?:corpus|sources?)|"
    r"outside (?:the )?(?:available )?(?:corpus|coverage))\b",
    re.IGNORECASE,
)
_CORPUS_SCOPE_CUES = re.compile(
    r"\b(?:corpus|dataset|available sources?|searched sources?|collection|coverage)\b",
    re.IGNORECASE,
)


def _metric(value, status: str, reason: str, **details) -> dict:
    result = {"value": value, "status": status, "reason": reason}
    if details:
        result["details"] = details
    return result


def _normalize_url(value) -> str:
    return value.strip().rstrip("/") if isinstance(value, str) else ""


def _answer_status(answer, supplied: str | None) -> str:
    if supplied in {"completed", "empty", "failed", "truncated"}:
        if supplied == "completed" and not (isinstance(answer, str) and answer.strip()):
            return "empty"
        return supplied
    return "completed" if isinstance(answer, str) and answer.strip() else "empty"


def _reviewed_annotations(value: bool) -> bool:
    return value is True


def _answerable(answerability: str) -> bool:
    return answerability == "answerable_from_corpus"


def _content_tokens(text: str) -> set[str]:
    text = unicodedata.normalize("NFKC", _DIRECTIVE_PREFIX.sub("", text))
    return {
        token.casefold()
        for token in re.findall(r"[\w]+", text, flags=re.UNICODE)
        if token.casefold() not in _STOPWORDS
    }


def _citation_ids(answer: str) -> list[str]:
    return list(dict.fromkeys(_BRACKETED_SOURCE.findall(answer)))


def _expected_identity(row: dict) -> dict:
    return {
        "judgment_id": row.get("judgment_id"),
        "chunk_id": row.get("chunk_id"),
        "doc_url": _normalize_url(row.get("doc_url")),
    }


def _source_identity(source: dict, source_context: dict | None) -> dict:
    context = source_context or {}
    chunk_ids = context.get("chunk_ids") or []
    judgment_id = context.get("judgment_id")
    if not judgment_id:
        for chunk_id in chunk_ids:
            if isinstance(chunk_id, str):
                match = re.match(r"^(.*)_chunk_\d+$", chunk_id)
                if match:
                    judgment_id = match.group(1)
                    break
    return {
        "judgment_id": judgment_id,
        "chunk_ids": set(chunk_ids),
        "doc_url": _normalize_url(source.get("url") or context.get("doc_url")),
    }


def _expected_citation_match(expected: dict, actual: dict) -> bool:
    if expected["chunk_id"] and expected["chunk_id"] in actual["chunk_ids"]:
        return True
    if expected["judgment_id"] and expected["judgment_id"] == actual["judgment_id"]:
        return True
    if expected["doc_url"] and expected["doc_url"] == actual["doc_url"]:
        return True
    return False


def _behavior_check(
    answer: str,
    expected_behavior_type: str | None,
    expected_behavior: str | None,
    clarification_required: str | None,
    annotations_reviewed: bool,
    answer_status: str,
) -> dict:
    if expected_behavior_type not in {
        "request_clarification", "outside_available_corpus_coverage",
        "abstain_insufficient_evidence",
    }:
        return _metric(None, "not_applicable", "No expected abstention or clarification behavior is annotated.")
    if not annotations_reviewed:
        return _metric(
            None, "unavailable",
            "Expected-behavior annotation is not marked human-reviewed.",
        )
    if answer_status != "completed":
        return _metric(
            None, "unavailable",
            f"Cannot assess expected behavior because answer status is {answer_status}.",
        )
    if not isinstance(expected_behavior, str) or not expected_behavior.strip():
        return _metric(None, "unavailable", "Expected behavior text is missing.")

    if expected_behavior_type == "request_clarification":
        passed = bool(_CLARIFICATION_CUES.search(answer))
        if clarification_required and passed:
            expected_terms = _content_tokens(clarification_required)
            answer_terms = _content_tokens(answer)
            passed = not expected_terms or bool(expected_terms & answer_terms)
        reason = (
            "Heuristic checks for a question/request cue and overlap with the annotated clarification; "
            "it does not judge whether the clarification is legally sufficient."
        )
    else:
        has_abstention = bool(_ABSTENTION_CUES.search(answer))
        has_scope = (
            expected_behavior_type != "outside_available_corpus_coverage"
            or bool(_CORPUS_SCOPE_CUES.search(answer))
        )
        passed = has_abstention and has_scope
        reason = (
            "Heuristic checks for explicit abstention language"
            + (" and a corpus/coverage reference" if has_scope and expected_behavior_type == "outside_available_corpus_coverage" else "")
            + "; it does not establish corpus-wide absence or legal correctness."
        )
    return _metric(1.0 if passed else 0.0, "available", reason)


def evaluate_answer(
    question: str,
    answer: str | None,
    rag_result: dict | None = None,
    final_retrieved_chunks: Sequence[dict] | None = None,
    reference_answer: str | None = None,
    required_answer_points: Sequence[str] | None = None,
    expected_citations: Sequence[dict] | None = None,
    expected_behavior: str | None = None,
    *,
    answerability: str = "answerable_from_corpus",
    expected_behavior_type: str | None = None,
    clarification_required: str | None = None,
    answer_status: str | None = None,
    annotations_reviewed: bool = False,
    human_scores: Mapping[str, int | float] | None = None,
) -> dict:
    """Score one existing RAG result without performing retrieval or generation.

    Required-point matching is a conservative lexical token-subset diagnostic.
    Only candidates explicitly marked human-reviewed may be used for
    reference-based metrics. ``human_scores`` can carry reviewer-entered 0--4
    ratings; they remain reviewer judgments, not a legal certification.
    """
    rag_result = rag_result if isinstance(rag_result, dict) else {}
    answer = answer if isinstance(answer, str) else None
    status = _answer_status(answer, answer_status)
    has_completed_answer = status == "completed" and answer is not None
    is_answerable = _answerable(answerability)
    reviewed = _reviewed_annotations(annotations_reviewed)
    metrics = {}

    if not is_answerable:
        metrics["reference_answer_overlap"] = _metric(
            None, "not_applicable", "Reference-answer comparison is not applicable to non-answerable records."
        )
        metrics["required_answer_point_coverage"] = _metric(
            None, "not_applicable", "Ordinary required-point coverage is not applicable to this answerability category."
        )
    elif not isinstance(reference_answer, str) or not reference_answer.strip():
        metrics["reference_answer_overlap"] = _metric(
            None, "unavailable", "No reference answer is available."
        )
    elif not reviewed:
        metrics["reference_answer_overlap"] = _metric(
            None, "unavailable", "Reference answer is a candidate annotation not marked human-reviewed."
        )
    elif not has_completed_answer:
        metrics["reference_answer_overlap"] = _metric(
            None, "unavailable", f"Generated answer status is {status}; overlap requires a completed answer."
        )
    else:
        from src.evaluation.eval_runner import compute_token_overlap

        metrics["reference_answer_overlap"] = _metric(
            compute_token_overlap(reference_answer, answer),
            "available",
            "Legacy whitespace-token set F1 against the reference; lexical similarity is not correctness or semantic relevance.",
        )

    if not is_answerable:
        metrics["required_answer_point_coverage"] = _metric(
            None, "not_applicable", "Ordinary required-point coverage is not applicable to this answerability category."
        )
    elif not isinstance(required_answer_points, Sequence) or isinstance(required_answer_points, (str, bytes)) or not required_answer_points:
        metrics["required_answer_point_coverage"] = _metric(
            None, "unavailable", "Required answer-point annotations are missing."
        )
    elif not reviewed:
        metrics["required_answer_point_coverage"] = _metric(
            None, "unavailable", "Required answer points are candidate annotations not marked human-reviewed."
        )
    elif not has_completed_answer:
        metrics["required_answer_point_coverage"] = _metric(
            None, "unavailable", f"Generated answer status is {status}; point coverage requires a completed answer."
        )
    else:
        point_tokens = [_content_tokens(point) for point in required_answer_points if isinstance(point, str)]
        point_tokens = [tokens for tokens in point_tokens if tokens]
        if not point_tokens:
            metrics["required_answer_point_coverage"] = _metric(
                None, "unavailable", "No usable required-answer-point annotation was supplied."
            )
        else:
            answer_tokens = _content_tokens(answer)
            covered = [tokens.issubset(answer_tokens) for tokens in point_tokens]
            matched = sum(covered)
            metrics["required_answer_point_coverage"] = _metric(
                matched / len(point_tokens),
                "available",
                "Fraction of points whose non-stopword tokens all occur in the answer; paraphrase, polarity, and legal support are not validated.",
                covered_points=matched,
                total_points=len(point_tokens),
                uncovered_point_indices=[i for i, value in enumerate(covered) if not value],
            )

    sources_present = isinstance(rag_result.get("sources"), list)
    sources = rag_result.get("sources") if sources_present else []
    referenced_ids = _citation_ids(answer or "") if has_completed_answer else []
    if not has_completed_answer:
        metrics["citation_id_validity"] = _metric(
            None, "unavailable", f"Citation IDs cannot be assessed because answer status is {status}."
        )
    elif not referenced_ids:
        metrics["citation_id_validity"] = _metric(
            None, "not_applicable", "The completed answer contains no bracketed [Source N] references."
        )
    elif not sources_present:
        metrics["citation_id_validity"] = _metric(
            None, "unavailable", "The RAG result does not contain source records for validation."
        )
    else:
        valid_ids = {
            str(source.get("source_id"))
            for source in sources
            if isinstance(source, dict) and source.get("source_id") is not None
        }
        invalid = [source_id for source_id in referenced_ids if source_id not in valid_ids]
        metrics["citation_id_validity"] = _metric(
            (len(referenced_ids) - len(invalid)) / len(referenced_ids),
            "available",
            "Checks only whether each parsed source ID exists in the returned source records; it does not verify claim support.",
            referenced_source_ids=referenced_ids,
            unknown_source_ids=invalid,
        )

    if not is_answerable or not expected_citations:
        metrics["expected_citation_coverage"] = _metric(
            None,
            "not_applicable" if not is_answerable else "unavailable",
            "Expected citation annotations are not applicable." if not is_answerable else "Expected citation annotations are missing.",
        )
    elif not reviewed:
        metrics["expected_citation_coverage"] = _metric(
            None, "unavailable", "Expected citations are candidate annotations not marked human-reviewed."
        )
    elif not has_completed_answer:
        metrics["expected_citation_coverage"] = _metric(
            None, "unavailable", f"Generated answer status is {status}; expected citation coverage requires a completed answer."
        )
    elif not sources_present:
        metrics["expected_citation_coverage"] = _metric(
            None, "unavailable", "The RAG result does not contain source records."
        )
    else:
        context = rag_result.get("_evaluation_context") or {}
        source_contexts = {
            str(source.get("source_id")): source
            for source in context.get("sources", [])
            if isinstance(source, dict) and source.get("source_id") is not None
        }
        cited = set(referenced_ids)
        actual_cited = [
            source for source in sources
            if isinstance(source, dict) and str(source.get("source_id")) in cited
        ]
        actual_identities = [
            _source_identity(source, source_contexts.get(str(source.get("source_id"))))
            for source in actual_cited
        ]
        expected = [row for row in expected_citations if isinstance(row, dict)]
        if not expected:
            metrics["expected_citation_coverage"] = _metric(
                None, "unavailable", "Expected citation rows are malformed or empty."
            )
        else:
            matched = [
                any(_expected_citation_match(_expected_identity(row), actual) for actual in actual_identities)
                for row in expected
            ]
            metrics["expected_citation_coverage"] = _metric(
                sum(matched) / len(matched),
                "available",
                "Fraction of annotated expected judgments/chunks represented by cited source IDs; does not establish support for a claim.",
                matched_expected_count=sum(matched),
                expected_count=len(matched),
            )

    if final_retrieved_chunks is None:
        metrics["evidence_availability"] = _metric(
            None, "unavailable", "Final retrieved passages were not supplied to the evaluator."
        )
    else:
        chunk_count = sum(isinstance(item, dict) for item in final_retrieved_chunks)
        metrics["evidence_availability"] = _metric(
            1.0 if chunk_count else 0.0,
            "available",
            "Reports whether final retrieved passage records were supplied; this does not assess their relevance or support.",
            retrieved_chunk_count=chunk_count,
            retrieved_chunk_ids=[
                item.get("chunk_id") for item in final_retrieved_chunks
                if isinstance(item, dict) and item.get("chunk_id")
            ],
        )

    behavior = _behavior_check(
        answer or "", expected_behavior_type, expected_behavior,
        clarification_required, reviewed, status,
    )
    if is_answerable and expected_behavior_type is None:
        behavior = _metric(None, "not_applicable", "No abstention/clarification behavior is expected for this answerable question.")
    metrics["expected_behavior_check"] = behavior

    supplied_scores = human_scores if isinstance(human_scores, Mapping) else {}
    for name in ("answer_relevance", "correctness", "completeness", "semantic_faithfulness", "citation_accuracy"):
        score = supplied_scores.get(name)
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 4:
            metrics[name] = _metric(
                None, "unavailable",
                "No human-provided 0-4 score or implemented defensible semantic evaluator is available.",
            )
        else:
            metrics[name] = _metric(
                float(score), "available",
                "Reviewer-provided 0-4 rubric score; this is not a certification of legal correctness.",
            )

    old_faithfulness = (rag_result.get("scores") or {}).get("faithfulness")
    if not has_completed_answer:
        metrics["legacy_rule_based_faithfulness"] = _metric(
            None, "unavailable",
            f"The existing rule-based score is not interpreted for an answer with status {status}.",
        )
    elif isinstance(old_faithfulness, bool) or not isinstance(old_faithfulness, (int, float)):
        metrics["legacy_rule_based_faithfulness"] = _metric(
            None, "unavailable", "The RAG result did not include its legacy rule-based score."
        )
    else:
        metrics["legacy_rule_based_faithfulness"] = _metric(
            float(old_faithfulness), "available",
            "Copied diagnostic from rag_pipeline.score_faithfulness; only numeric/legal-reference substring presence is checked, not entailment.",
        )

    return {
        "question": question,
        "answer_status": status,
        "answerability": answerability,
        "metrics": metrics,
        "evaluation_limitations": [
            "Deterministic lexical checks do not prove legal correctness or semantic support.",
            "Source-ID validity and expected-citation coverage do not establish that a cited judgment supports a particular claim.",
            "Reference-based metrics are unavailable until annotations are explicitly marked human-reviewed.",
        ],
    }
