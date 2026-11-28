"""Optional, bounded Groq LLM-as-a-judge evaluation.

The judge is separate from normal RAG generation, receives only the current
query's final retrieved evidence, and never treats its estimates as verified
legal correctness. This module is lazy: importing it does not create a client.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping, Sequence


JUDGE_PROVIDER = "groq"
JUDGE_DIMENSIONS = (
    "answer_relevance",
    "correctness",
    "completeness",
    "faithfulness",
    "citation_accuracy",
)
JUDGE_MAX_COMPLETION_TOKENS = 1200
MAX_QUESTION_CHARS = 4000
MAX_ANSWER_CHARS = 12000
MAX_PASSAGE_CHARS = 6000
MAX_EVIDENCE_CHARS = 24000
MAX_SOURCE_RECORDS = 10

_SYSTEM_PROMPT = """You are an evidence-based evaluator of answers to legal research questions.
The generated answer may be wrong. Do not assume it is correct. Assess only the
question, answer, supplied retrieved passages, and source metadata. For each
answer claim, distinguish direct support, reasonable inference, unsupported
content, and contradiction. Judge citation accuracy by whether the cited
retrieved passage supports the claim attributed to it. A matching source ID or
legal citation alone is not support. This is an automated estimate, not legal
advice or a determination of legal correctness.

Score each dimension from 0 to 4: 0 completely incorrect/irrelevant/unsupported;
1 major problems; 2 partly satisfactory with significant gaps; 3 mostly
satisfactory with minor issues; 4 strongly supported and satisfactory. Return
only one JSON object with all five dimensions, each containing integer `score`
and non-empty concise string `reason`. Do not include an overall score.
"""


def _empty_result(status: str, reason: str | None, model: str | None) -> dict:
    return {
        "judge_provider": JUDGE_PROVIDER,
        "judge_model": model,
        "judge_status": status,
        "judge_scores": {name: None for name in JUDGE_DIMENSIONS},
        "judge_explanations": {name: None for name in JUDGE_DIMENSIONS},
        "judge_failure_reason": reason,
        "judge_evidence_truncated": False,
        "judge_input_truncated": False,
        "judge_source_metadata_missing": False,
    }


def _bounded(value: str, limit: int) -> tuple[str, bool]:
    return (value[:limit], len(value) > limit)


def _prepare_evidence(
    chunks: Sequence[dict],
    source_records: Sequence[dict],
) -> tuple[list[dict], bool, bool]:
    source_by_chunk = {}
    for source in source_records:
        if not isinstance(source, dict):
            continue
        safe_source = {
            key: source.get(key)
            for key in ("source_id", "judgment_id", "title", "court", "year", "url", "doc_url")
            if isinstance(source.get(key), (str, int, float))
        }
        for chunk_id in source.get("chunk_ids", []):
            if isinstance(chunk_id, str):
                source_by_chunk[chunk_id] = safe_source

    prepared = []
    evidence_truncated = False
    omitted_or_truncated = False
    used_chars = 0
    for chunk in chunks:
        if not isinstance(chunk, dict):
            omitted_or_truncated = True
            continue
        text = chunk.get("text")
        if not isinstance(text, str) or not text.strip():
            omitted_or_truncated = True
            continue
        remaining = MAX_EVIDENCE_CHARS - used_chars
        if remaining <= 0:
            evidence_truncated = True
            omitted_or_truncated = True
            break
        passage, passage_cut = _bounded(text, min(MAX_PASSAGE_CHARS, remaining))
        evidence_truncated = evidence_truncated or passage_cut or len(text) > remaining
        omitted_or_truncated = omitted_or_truncated or passage_cut or len(text) > remaining
        metadata = chunk.get("metadata") if isinstance(chunk.get("metadata"), dict) else {}
        chunk_id = chunk.get("chunk_id") or metadata.get("chunk_id")
        prepared.append({
            "chunk_id": chunk_id if isinstance(chunk_id, str) else None,
            "source": source_by_chunk.get(chunk_id, {}),
            "metadata": {
                key: value for key, value in metadata.items()
                if key in {"judgment_title", "court_type", "year", "case_type", "doc_url"}
                and isinstance(value, (str, int, float))
            },
            "passage": passage,
            "passage_truncated": passage_cut or len(text) > remaining,
        })
        used_chars += len(passage)
    return prepared, evidence_truncated, omitted_or_truncated


def _parse_judge_json(content: str) -> tuple[dict, dict]:
    try:
        parsed = json.loads(content)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Judge response was not valid JSON.") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Judge response must be a JSON object.")

    scores = {}
    explanations = {}
    for dimension in JUDGE_DIMENSIONS:
        item = parsed.get(dimension)
        if not isinstance(item, dict):
            raise ValueError("Judge response is missing a required dimension.")
        score = item.get("score")
        reason = item.get("reason")
        if isinstance(score, bool) or not isinstance(score, int) or not 0 <= score <= 4:
            raise ValueError("Judge response contains an invalid score.")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Judge response contains an empty explanation.")
        scores[dimension] = score
        explanations[dimension] = reason.strip()[:1000]
    return scores, explanations


def evaluate_with_groq_judge(
    question: str,
    answer: str | None,
    final_retrieved_chunks: Sequence[dict] | None,
    rag_result: dict | None,
    *,
    client_factory: Callable | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict:
    """Evaluate one completed answer, without retrieval or answer generation."""
    env = os.environ if environ is None else environ
    model_value = env.get("GROQ_JUDGE_MODEL", "")
    model = model_value.strip() if isinstance(model_value, str) and model_value.strip() else None
    result = _empty_result("unavailable", None, model)

    if not isinstance(answer, str) or not answer.strip():
        result["judge_failure_reason"] = "A completed non-empty answer is required."
        return result
    if not isinstance(final_retrieved_chunks, Sequence) or isinstance(final_retrieved_chunks, (str, bytes)):
        result["judge_failure_reason"] = "Final retrieved evidence was not supplied to the judge."
        return result

    rag_result = rag_result if isinstance(rag_result, dict) else {}
    context = rag_result.get("_evaluation_context")
    context = context if isinstance(context, dict) else {}
    context_sources = context.get("sources")
    api_sources = rag_result.get("sources")
    sources = []
    if isinstance(context_sources, list):
        api_by_id = {
            str(source.get("source_id")): source
            for source in (api_sources if isinstance(api_sources, list) else [])
            if isinstance(source, dict) and source.get("source_id") is not None
        }
        for context_source in context_sources:
            if isinstance(context_source, dict):
                api_source = api_by_id.get(str(context_source.get("source_id")), {})
                sources.append({**api_source, **context_source})
    elif isinstance(api_sources, list):
        sources = api_sources
    evidence, evidence_truncated, evidence_limited = _prepare_evidence(
        final_retrieved_chunks, sources[:MAX_SOURCE_RECORDS],
    )
    result["judge_evidence_truncated"] = evidence_truncated
    source_metadata_missing = not sources or any(
        not isinstance(item.get("source"), dict)
        or item["source"].get("source_id") is None
        for item in evidence
    )
    result["judge_source_metadata_missing"] = source_metadata_missing
    if not evidence:
        result["judge_failure_reason"] = "No usable retrieved passage text was available."
        return result
    if not model:
        result["judge_failure_reason"] = "GROQ_JUDGE_MODEL is not configured."
        return result

    api_key = (env.get("GROQ_JUDGE_API_KEY") or env.get("GROQ_API_KEY") or "").strip()
    if not api_key:
        result["judge_failure_reason"] = (
            "No judge credential is configured; set GROQ_JUDGE_API_KEY or GROQ_API_KEY."
        )
        return result

    timeout_raw = env.get("LLM_REQUEST_TIMEOUT_SECONDS", "60")
    try:
        timeout = float(timeout_raw)
        if timeout <= 0 or timeout == float("inf"):
            raise ValueError
    except (TypeError, ValueError):
        result["judge_failure_reason"] = "LLM_REQUEST_TIMEOUT_SECONDS is invalid for the judge request."
        return result

    question_text, question_cut = _bounded(question if isinstance(question, str) else "", MAX_QUESTION_CHARS)
    answer_text, answer_cut = _bounded(answer, MAX_ANSWER_CHARS)
    source_metadata = []
    for source in sources[:MAX_SOURCE_RECORDS]:
        if isinstance(source, dict):
            source_metadata.append({
                key: source.get(key)
                for key in ("source_id", "judgment_id", "title", "court", "year", "url", "doc_url", "chunk_ids")
                if isinstance(source.get(key), (str, int, float, list))
            })
    input_truncated = question_cut or answer_cut or evidence_limited or len(sources) > MAX_SOURCE_RECORDS
    result["judge_input_truncated"] = input_truncated
    payload = {
        "question": question_text,
        "generated_answer": answer_text,
        "retrieved_evidence": evidence,
        "source_records": source_metadata,
        "input_limitations": {
            "question_truncated": question_cut,
            "answer_truncated": answer_cut,
            "evidence_truncated_or_omitted": evidence_limited,
            "source_metadata_missing": source_metadata_missing,
            "source_records_limited": len(sources) > MAX_SOURCE_RECORDS,
        },
    }

    try:
        if client_factory is None:
            from openai import OpenAI

            client_factory = OpenAI
        client = client_factory(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
            timeout=timeout,
        )
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            temperature=0,
            max_completion_tokens=JUDGE_MAX_COMPLETION_TOKENS,
        )
    except Exception as exc:  # provider exceptions can include sensitive request data
        result["judge_status"] = "failed"
        result["judge_failure_reason"] = (
            f"Groq judge request failed ({type(exc).__name__}); no scores were recorded."
        )
        return result

    choices = getattr(response, "choices", None)
    choice = choices[0] if isinstance(choices, (list, tuple)) and choices else None
    finish_reason = getattr(choice, "finish_reason", None)
    message = getattr(choice, "message", None)
    content = getattr(message, "content", None)
    if finish_reason == "length" or not isinstance(content, str) or not content.strip():
        result["judge_status"] = "failed"
        result["judge_failure_reason"] = "Groq judge response was empty or truncated; no scores were recorded."
        return result
    try:
        scores, explanations = _parse_judge_json(content)
    except ValueError as exc:
        result["judge_status"] = "failed"
        result["judge_failure_reason"] = f"{exc} No scores were recorded."
        return result

    result.update({
        "judge_status": "available",
        "judge_scores": scores,
        "judge_explanations": explanations,
        "judge_failure_reason": None,
    })
    if input_truncated or source_metadata_missing:
        result["judge_evidence_truncated"] = evidence_limited
        limitations = []
        if input_truncated:
            limitations.append("Some judge input was bounded or omitted")
        if source_metadata_missing:
            limitations.append("source identifiers or metadata are incomplete")
        result["judge_input_limitation"] = "; ".join(limitations) + "; scores are estimates over the supplied subset."
    return result

