import os
import logging
import json
import re
import time
from collections.abc import Mapping
from math import isfinite
from numbers import Real
from urllib.parse import urlsplit, urlunsplit
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "").strip()
if not LLM_MODEL:
    raise RuntimeError(
        "LLM_MODEL is required. Set LLM_MODEL=<model-name> in your .env file."
    )

try:
    LLM_REQUEST_TIMEOUT_SECONDS = float(
        os.getenv("LLM_REQUEST_TIMEOUT_SECONDS", "60")
    )
except ValueError as exc:
    raise RuntimeError("LLM_REQUEST_TIMEOUT_SECONDS must be a positive number.") from exc
if not LLM_REQUEST_TIMEOUT_SECONDS > 0 or LLM_REQUEST_TIMEOUT_SECONDS == float("inf"):
    raise RuntimeError("LLM_REQUEST_TIMEOUT_SECONDS must be a positive number.")

try:
    LLM_MAX_OUTPUT_TOKENS = int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "4096"))
except ValueError as exc:
    raise RuntimeError("LLM_MAX_OUTPUT_TOKENS must be a positive integer.") from exc
if LLM_MAX_OUTPUT_TOKENS <= 0:
    raise RuntimeError("LLM_MAX_OUTPUT_TOKENS must be a positive integer.")

try:
    LLM_MAX_REWRITE_TOKENS = int(os.getenv("LLM_MAX_REWRITE_TOKENS", "2048"))
except ValueError as exc:
    raise RuntimeError("LLM_MAX_REWRITE_TOKENS must be a positive integer.") from exc
if LLM_MAX_REWRITE_TOKENS <= 0:
    raise RuntimeError("LLM_MAX_REWRITE_TOKENS must be a positive integer.")

MAX_DECOMPOSED_QUESTIONS = 3
MAX_DECOMPOSITION_OUTPUT_TOKENS = 512

groq_client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    timeout=LLM_REQUEST_TIMEOUT_SECONDS,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s"
)
logger = logging.getLogger(__name__)

from src.retrieval.hybrid_retriever import HybridRetriever, print_results


class LLMResponseError(RuntimeError):
    """Raised when the configured LLM returns no usable assistant text."""

    def __init__(self, message: str, finish_reason: str | None = None):
        self.finish_reason = finish_reason
        super().__init__(message)


class QueryRewriteError(LLMResponseError):
    """Rewrite response failure that records provider and validation state."""

    def __init__(self, message: str, provider_succeeded: bool, validation_status: str):
        self.provider_succeeded = provider_succeeded
        self.validation_status = validation_status
        super().__init__(message)


# Retain the former exception name for callers that imported it directly.
OpenRouterResponseError = LLMResponseError


class RAGGenerationError(RuntimeError):
    """Generation failure carrying the retrieval score already computed."""

    def __init__(self, stage: str, relevance_score: float,
                 self_healed: bool, cause: Exception,
                 rewrite_attempted: bool = False,
                 retry_attempted: bool = False,
                 rewrite_succeeded: bool = False,
                 rewrite_failed: bool = False,
                 retry_succeeded: bool = False,
                 retry_failed: bool = False,
                 retrieval_diagnostics: dict | None = None):
        self.stage = stage
        self.relevance_score = relevance_score
        self.self_healed = self_healed
        self.rewrite_attempted = rewrite_attempted
        self.retry_attempted = retry_attempted
        self.rewrite_succeeded = rewrite_succeeded
        self.rewrite_failed = rewrite_failed
        self.retry_succeeded = retry_succeeded
        self.retry_failed = retry_failed
        self.retrieval_diagnostics = retrieval_diagnostics or {}
        self.cause = cause
        super().__init__(f"{stage} failed after retrieval: {cause}")


def _stage_duration_ms(stages, name: str) -> float:
    """Return a finite, non-negative stage duration or zero if unavailable."""
    if not isinstance(stages, Mapping):
        return 0.0
    value = stages.get(name, 0.0)
    if isinstance(value, bool) or not isinstance(value, Real):
        return 0.0
    value = float(value)
    if not isfinite(value) or value < 0:
        return 0.0
    return round(value, 3)


def extract_response_text(response, stage: str) -> str:
    choices = getattr(response, "choices", None)
    if not choices:
        raise LLMResponseError(
            f"LLM {stage} response contained no choices."
        )

    choice = choices[0]
    finish_reason = getattr(choice, "finish_reason", None)
    if finish_reason == "length":
        response_id = getattr(response, "id", None)
        raise LLMResponseError(
            f"LLM {stage} response was truncated at the token limit "
            f"(finish_reason='length', response_id={response_id!r}).",
            finish_reason=finish_reason,
        )

    message = getattr(choice, "message", None)
    content = getattr(message, "content", None)
    if content is None:
        # A refusal is still useful assistant text; otherwise the response is
        # unavailable and must not be scored as an empty answer.
        content = getattr(message, "refusal", None)

    if not isinstance(content, str) or not content.strip():
        response_id = getattr(response, "id", None)
        raise LLMResponseError(
            f"LLM {stage} response contained no assistant text "
            f"(finish_reason={finish_reason!r}, response_id={response_id!r}).",
            finish_reason=finish_reason,
        )
    return content.strip()

# confidence thresholds
# below these — self healing kicks in
FAITHFULNESS_THRESHOLD = 0.60
RELEVANCE_THRESHOLD = 0.55


def classify_query_intent(query: str) -> dict:
    """
    Classify what kind of legal query this is.
    Determines metadata filters to apply before retrieval.

    Why do this before retrieval?
    "What did the court hold on bail in criminal cases?"
    Without classification — searches all 34k chunks
    With classification — searches only 5,675 Criminal chunks
    Precision improves dramatically.
    """
    query_lower = query.lower()
    topic_terms = {
        "Criminal": (
            "bail", "criminal", "accused", "arrested", "arrest", "fir",
            "murder", "theft", "ipc", "crpc", "bnss", "warrant", "fine", "fines",
        ),
        "Land&Property": (
            "land", "property", "immovable", "attachment", "acquisition",
            "compensation", "eviction", "rent", "lease", "possession",
        ),
        "Tax": ("tax", "income", "gst", "revenue", "assessment", "penalty", "refund", "deduction"),
        "Industrial&Labour": (
            "labour", "worker", "employee", "termination", "industrial", "strike", "union", "wages",
        ),
        "Constitution": (
            "constitution", "fundamental", "article", "rights", "writ", "mandamus", "certiorari",
        ),
    }
    detected_case_types = [
        case_type for case_type, terms in topic_terms.items()
        if any(re.search(rf"\b{re.escape(term)}\b", query_lower) for term in terms)
    ]
    # The retriever accepts only one case-type filter. Keep the historical
    # scalar for single-topic queries; for mixed topics expose every detected
    # type and avoid silently filtering away a secondary topic.
    case_type = detected_case_types[0] if len(detected_case_types) == 1 else None
    detected_intent = (
        detected_case_types[0] if len(detected_case_types) == 1
        else " + ".join(detected_case_types) if detected_case_types
        else "General"
    )

    # court type preference
    court_type = None
    if any(word in query_lower for word in [
        "supreme court", "apex court", "sc judgment"
    ]):
        court_type = "Supreme_Court"

    return {
        "case_type": case_type,
        "case_types": detected_case_types,
        "court_type": court_type,
        "detected_intent": detected_intent,
    }


def analyze_query_complexity(query: str) -> dict:
    """Identify strong linguistic signals that merit an LLM query decision."""
    signals = []
    if re.search(r"\b(?:compare|comparison|contrast|difference between|distinguish|versus|vs\.?)\b", query, re.I):
        signals.append("explicit_comparison")

    interrogatives = re.findall(
        r"\b(?:what|how|why|when|where|which|who|whether)\b", query, re.I,
    )
    if query.count("?") > 1:
        signals.append("multiple_question_marks")
    if len(interrogatives) > 1 and re.search(
        r"[,;:]\s*(?:(?:and|or)\s+)?(?:what|how|why|when|where|which|who|whether)\b|"
        r"\b(?:and|or)\s+(?:what|how|why|when|where|which|who|whether)\b",
        query, re.I,
    ):
        signals.append("multiple_interrogative_clauses")

    topic_terms = {
        "criminal": r"\b(?:bail|warrant|criminal|accused|arrest(?:ed)?|fir|murder|theft|fine|fines|ipc|crpc|bnss)\b",
        "property": r"\b(?:land|property|immovable|attachment|acquisition|compensation|eviction|rent|lease|possession)\b",
        "tax": r"\b(?:tax|income|gst|revenue|assessment|penalty|refund|deduction)\b",
        "labour": r"\b(?:labou?r|worker|employee|termination|industrial|strike|union|wages)\b",
        "constitutional": r"\b(?:constitution|fundamental|article|rights|writ|mandamus|certiorari)\b",
    }
    coordination = list(re.finditer(r"\b(?:and|or|as well as)\b", query, re.I))
    for connector in coordination:
        left = query[max(0, connector.start() - 140):connector.start()]
        right = query[connector.end():min(len(query), connector.end() + 140)]
        left_topics = {name for name, pattern in topic_terms.items() if re.search(pattern, left, re.I)}
        right_topics = {name for name, pattern in topic_terms.items() if re.search(pattern, right, re.I)}
        if left_topics and right_topics and left_topics != right_topics:
            signals.append("coordinated_legal_topics")
            break

    action_patterns = (
        r"\b(?:appeal|challenge|file|grant|deny|arrest|charge|convict|dismiss|reinstate|"
        r"award|cancel(?:lation|led)?|quash|review|enforce(?:ment)?|recover(?:y|ed)?|"
        r"detain|release|investigate|prosecute|modify|reduce|attach(?:ment|ed)?|assess)\b",
    )
    action_matches = [match.span() for pattern in action_patterns
                      for match in re.finditer(pattern, query, re.I)]
    for connector in coordination:
        before = [span for span in action_matches if span[1] <= connector.start()]
        after = [span for span in action_matches if span[0] >= connector.end()]
        if before and after and connector.start() - before[-1][1] <= 100 and after[0][0] - connector.end() <= 100:
            signals.append("coordinated_legal_actions")
            break
    if re.search(r"\b(?:both\b.{1,100}\band|on the one hand.{1,150}on the other hand)\b", query, re.I):
        signals.append("coordinated_issues")
    if re.search(
        r"\b(?:before.{1,100}\bafter|after.{1,100}\bbefore|"
        r"conditions?\b.{1,100}\b(?:consequences?|effect|result)|"
        r"(?:consequences?|effect|result)\b.{1,100}\bconditions?|"
        r"what happens if|how\b.{1,80}\baffects?|whether\b.{1,100}\band\s+(?:how|whether)|"
        r"(?:again|reapply|renew|regrant|granted again)\b.{0,80}\bafter\b.{0,100}\b(?:cancel|revok)|"
        r"\bafter\b.{0,100}\b(?:cancel|revok).{0,100}\b(?:failure to|because|due to|for failing))\b",
        query, re.I,
    ):
        signals.append("multi_hop_relationship")
    if re.search(r"\b(?:if|unless|provided that|subject to|in the event that)\b", query, re.I):
        signals.append("conditional_relationship")

    # Deduplicate overlapping deterministic signals while preserving order.
    signals = list(dict.fromkeys(signals))

    reason = (
        "Potentially multiple legal issues or a comparison were detected."
        if signals else "No strong comparison, multi-issue, or multi-hop signal was detected."
    )
    return {"candidate": bool(signals), "signals": signals, "reason": reason}


def looks_compound_query(query: str) -> bool:
    """Compatibility wrapper for deterministic candidate detection."""
    return analyze_query_complexity(query)["candidate"]


def _validate_query_decision(payload: object, query: str) -> dict:
    if not isinstance(payload, dict):
        raise LLMResponseError("Query analysis returned an invalid JSON object.")
    if set(payload) != {"decision", "reason", "sub_questions"}:
        raise LLMResponseError("Query analysis returned an unexpected JSON shape.")
    decision = payload.get("decision")
    reason = payload.get("reason")
    questions = payload.get("sub_questions")
    if decision not in {"single", "decompose", "clarify"}:
        raise LLMResponseError("Query analysis returned an invalid decision.")
    if not isinstance(reason, str) or not reason.strip() or len(reason.strip()) > 300:
        raise LLMResponseError("Query analysis returned an invalid decision reason.")
    if not isinstance(questions, list):
        raise LLMResponseError("Query analysis returned invalid sub-questions.")
    if decision in {"single", "clarify"}:
        if questions:
            raise LLMResponseError("Single/clarify decisions must not include sub-questions.")
        return {"decision": decision, "reason": reason.strip(), "sub_questions": []}
    if not 2 <= len(questions) <= MAX_DECOMPOSED_QUESTIONS:
        raise LLMResponseError("Query analysis returned an invalid sub-question count.")

    normalized = []
    for question in questions:
        if (not isinstance(question, str) or not question.strip()
                or not question.strip().endswith("?") or len(question.strip()) > 500
                or "\n" in question):
            raise LLMResponseError("Query analysis returned an invalid sub-question.")
        normalized.append(question.strip())
    if len({question.casefold() for question in normalized}) != len(normalized):
        raise LLMResponseError("Query analysis returned duplicate sub-questions.")

    def content_tokens(value: str) -> set[str]:
        ignored = {
            "a", "an", "the", "and", "or", "of", "to", "for", "in", "on", "at",
            "by", "with", "is", "are", "was", "were", "be", "being", "been",
            "what", "how", "why", "when", "where", "which", "who", "whether",
            "do", "does", "did", "can", "could", "may", "might", "should", "would",
            "under", "from", "about", "into", "as", "after", "before", "it", "they",
            "their", "this", "that", "these", "those", "court", "consider", "considered",
        }
        return {token.casefold() for token in re.findall(r"[\w]+", value)
                if len(token) > 1 and token.casefold() not in ignored}

    original_tokens = content_tokens(query)
    for question in normalized:
        if not content_tokens(question).intersection(original_tokens):
            raise LLMResponseError("Query analysis returned an irrelevant sub-question.")

    # Preserve named statutory references, years, acronyms, and case names;
    # reject the same kinds of unsupported authority additions as before.
    protected_patterns = (
        r"\b(?:section|sec\.?|article)\s*\d+[a-z]?\b",
        r"\b\d{4}\b",
        r"\b[A-Z][A-Za-z]*(?:\s+[A-Z][A-Za-z]*){0,5}\s+(?:Act|Code|Rules|Constitution)\b",
        r"\b[A-Z]{2,}\b",
        r"\b[A-Z][\w.&'-]*(?:\s+[A-Z][\w.&'-]*){0,4}\s+(?:v\.?|vs\.?|versus)\s+[A-Z][\w.&'-]*(?:\s+[A-Z][\w.&'-]*){0,4}\b",
    )
    original = query.casefold()
    joined = " ".join(normalized)
    for index, pattern in enumerate(protected_patterns):
        # Named statute, acronym, and case-name patterns are case-sensitive;
        # otherwise ordinary lowercase words would be mistaken for entities.
        flags = re.IGNORECASE if index < 2 else 0
        original_entities = {
            match.group(0).casefold()
            for match in re.finditer(pattern, query, flags=flags)
        }
        output_entities = {
            match.group(0).casefold()
            for match in re.finditer(pattern, joined, flags=flags)
        }
        if original_entities - output_entities:
            raise LLMResponseError("Query analysis omitted a named legal reference.")
        if any(entity not in original for entity in output_entities):
            raise LLMResponseError("Query analysis introduced an unsupported legal reference.")
    return {"decision": decision, "reason": reason.strip(), "sub_questions": normalized}


def decompose_query(query: str) -> dict:
    """Ask the configured provider whether to keep, decompose, or clarify a candidate query."""
    prompt = f"""Analyze the user's legal research query. Decide whether it should remain one query, be split into independent legal research questions, or needs clarification because its intended issues are ambiguous.
Return only valid JSON with exactly these fields: {{"decision":"single|decompose|clarify","reason":"brief reason","sub_questions":[]}}.
For single or clarify, sub_questions MUST be empty. For decompose, provide 2 or 3 focused, independently searchable questions.
Preserve user intent and all named parties, statutes, sections, case names, dates, and factual details. Do not add legal facts, authorities, assumptions, or topics. Each sub-question must be relevant to the user's query. Do not answer the query.

User query: {query}"""
    response = groq_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_completion_tokens=MAX_DECOMPOSITION_OUTPUT_TOKENS,
        temperature=0,
        reasoning_effort="low",
    )
    raw = extract_response_text(response, "query decomposition")
    try:
        payload = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise LLMResponseError("Query analysis returned invalid JSON.") from exc
    return _validate_query_decision(payload, query)


def extract_statutory_section_reference(query: str) -> str | None:
    """Return one explicit section reference in a stable searchable form."""
    match = re.search(
        r"\b(?:section|sec\.?)\s*(\d+)\s*[-‐‑‒–—−\s]*([A-Za-z]?)\b",
        query,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    return f"section {match.group(1)}{match.group(2).lower()}"


def score_relevance(query: str, chunks: list[dict]) -> float:
    """Return the mean reranker score linearly normalized to [0, 1].

    This is a retrieval ranking score, not a probability of correctness.
    """
    if not chunks:
        return 0.0
    scores = [c.get("rerank_score", 0) for c in chunks]
    avg_score = sum(scores) / len(scores)
    # cross-encoder range is roughly -10 to +10
    # normalize to 0-1
    normalized = (avg_score + 10) / 20.0
    return max(0.0, min(1.0, normalized))


def score_faithfulness(answer: str, chunks: list[dict]) -> float:
    """
    Apply a narrow rule-based check for numeric and legal-reference claims.
    This does not assess semantic entailment or legal correctness.

    Simple but effective approach:
    1. Extract key phrases from answer
    2. Check how many appear in source chunks
    3. Score = fraction of answer phrases found in sources

    Why not use RAGAS here?
    RAGAS would require a separate judge integration. This rule-based
    score is independent of the OpenRouter generation provider.
    This rule-based approach catches the most dangerous
    failure mode — numbers and names not in source.

    A zero means no extracted numeric/legal-reference claim matched the
    retrieved text (or that the answer/chunk input was empty).
    """
    if not answer or not chunks:
        return 0.0

    combined_source = " ".join(c["text"] for c in chunks).lower()

    # extract numbers — most dangerous hallucination type in legal
    answer_numbers = re.findall(r'\b\d+\b', answer)
    answer_legal_refs = re.findall(
        r'section\s+\d+|article\s+\d+|act\s+\d{4}',
        answer.lower()
    )

    all_claims = answer_numbers + answer_legal_refs

    if not all_claims:
        # no verifiable claims — give moderate score
        return 0.70

    # check how many claims appear in source
    found = sum(
        1 for claim in all_claims
        if claim.lower() in combined_source
    )

    faithfulness = found / len(all_claims)
    return faithfulness


def rewrite_query(query: str, previous_results_summary: str) -> str:
    prompt = f"""Rewrite the original as one concise search query for Indian court judgments.
Preserve every legal/content term in the original and keep those terms in the
same order. You may remove only articles (a, an, the). Do not add facts, parties,
statutes, section numbers, case names, or assumptions absent from the original.
Return only one query of at most 20 words, with no explanation, alternatives,
markdown, or label.

Original query: {query}"""

    response = groq_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_completion_tokens=LLM_MAX_REWRITE_TOKENS,
        temperature=0,
        reasoning_effort="low",
    )
    try:
        rewritten = extract_response_text(response, "query rewrite")
    except Exception as exc:
        raise QueryRewriteError(
            f"The query rewrite response was unusable: {exc}",
            provider_succeeded=True,
            validation_status="rejected",
        ) from exc
    words = rewritten.split()
    original_lower = query.casefold()
    articles = {"a", "an", "the"}

    def content_tokens(text: str) -> list[str]:
        return [
            token.casefold()
            for token in re.findall(r"\b[\w]+\b", text)
            if token.casefold() not in articles
        ]

    preserves_query_terms = content_tokens(rewritten) == content_tokens(query)
    reference_patterns = (
        # Common Indian statute abbreviations and named legal instruments.
        r"\b(?:IPC|CrPC|BNSS|BNS|IEA|BSA|CPC|Companies Act|"
        r"Indian Penal Code|Code of Criminal Procedure|"
        r"Constitution of India)\b",
        r"\b(?:[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){0,5}\s+"
        r"(?:Act|Code|Rules|Constitution))\b",
        r"\b(?:section|sec\.?|article)\s+\d+[A-Za-z]?\b",
        r"\b\d{4}\b",
        # Case-name form, including common v./vs./versus spellings.
        r"\b[A-Z][\w.&'-]*(?:\s+[A-Z][\w.&'-]*){0,5}\s+"
        r"v(?:s\.?|ersus)\s+[A-Z][\w.&'-]*(?:\s+[A-Z][\w.&'-]*){0,5}\b",
    )
    unsupported_reference = any(
        match.group(0).casefold() not in original_lower
        for pattern in reference_patterns
        for match in re.finditer(pattern, rewritten, flags=re.IGNORECASE)
    )
    unsupported_case_name = any(
        match.group(0).casefold() not in original_lower
        for match in re.finditer(
            r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,4}\b", rewritten
        )
    )
    if (
        len(words) > 20
        or "\n" in rewritten
        or rewritten.startswith(("-", "*", "1.", "Query:"))
        or rewritten.startswith(('"', "'"))
        or rewritten.endswith(('"', "'"))
        or not preserves_query_terms
        or unsupported_reference
        or unsupported_case_name
    ):
        raise QueryRewriteError(
            "LLM query rewrite response was not one safe, concise query.",
            provider_succeeded=True,
            validation_status="rejected",
        )
    logger.info(f"Query rewritten: '{query}' → '{rewritten}'")
    return rewritten


def generate_answer(
    query: str,
    chunks: list[dict],
    query_intent: dict,
    sub_questions: list[str] | None = None,
) -> str:
    """
    Generate a bounded, grounded answer using the configured Groq model.
    Context is assembled from retrieved chunks with source citations.
    """
    # Number sources at judgment level, matching the API source records.
    sources = build_judgment_sources(chunks)
    context_parts = []
    for source in sources:
        label_title = source["title"][:60] or "Judgment metadata unavailable"
        court_year = ", ".join(value for value in (
            source["court"], source["year"],
        ) if value)
        suffix = f" ({court_year})" if court_year else ""
        label = f"[Source {source['source_id']}: {label_title}{suffix}]"
        chunk_ids = source.get("chunk_ids", [])
        judgment_id = None
        for chunk_id in chunk_ids:
            match = re.match(r"^(.*)_chunk_\d+$", chunk_id)
            if match:
                judgment_id = match.group(1)
                break
        metadata_lines = []
        if judgment_id:
            metadata_lines.append(f"Judgment ID: {judgment_id}")
        if source.get("case_type"):
            metadata_lines.append(f"Case type metadata: {source['case_type']}")
        if source.get("url"):
            metadata_lines.append(f"Document URL metadata: {source['url']}")
        if chunk_ids:
            metadata_lines.append(f"Passage chunk IDs: {', '.join(chunk_ids)}")
        if sub_questions and source.get("sub_question_ids"):
            associated = ", ".join(
                f"Sub-question {number}: {sub_questions[number - 1]}"
                for number in source["sub_question_ids"]
            )
            label += f"\nRelevant to: {associated}"
        passages = "\n\n".join(source["passages"])
        metadata = "\n".join(metadata_lines)
        context_parts.append(f"{label}\n{metadata}\n{passages}" if metadata else f"{label}\n{passages}")

    context = "\n\n---\n\n".join(context_parts)

    if sub_questions:
        question_section = "Address every sub-question separately, using a clear heading for each. If evidence is insufficient for one, say so for that part."
        question_section += "\n\n" + "\n".join(
            f"Sub-question {index}: {sub_question}"
            for index, sub_question in enumerate(sub_questions, start=1)
        )
        question_section += f"\n\nOriginal query: {query}"
    else:
        question_section = f"Question: {query}"

    prompt = f"""You are an Indian legal research assistant. Answer only from the judgment passages supplied below. Do not fill gaps with remembered law or general legal knowledge.

STRICT EVIDENCE AND ATTRIBUTION RULES:
1. Every legal or factual claim must be directly supported by the supplied passage text. A source label, title, metadata, or topical similarity alone is not evidence that the judgment supports a claim.
2. Cite a claim as [Source N] only when that judgment's supplied passage supports that specific claim. Source IDs identify the supplied judgments; they do not certify legal correctness or claim support.
3. Do not invent, infer, or import statutory provisions or section numbers, case names, legal tests, procedural rules, facts, or holdings that are absent from the supplied passages.
4. If the passages do not establish a requested point, say that the available retrieved judgment evidence is insufficient to establish it. Do not guess or present an unsupported answer confidently.
5. Distinguish the court's holding and reasoning from a party's submission, quoted authority, procedural history, or background statement. Attribute each accurately; never present counsel's argument as the court's holding.
6. If the supplied judgments express different, qualified, or uncertain positions, describe and attribute those positions. Do not present them as one settled rule.
7. For a comparison, discuss only aspects supported by the supplied passages. State when evidence for one side or aspect is missing.
8. Use only source IDs present in the supplied context. Do not fabricate or renumber citations.
9. Keep the answer focused and precise; use no more than 400 words.

{question_section}

Legal Sources:
{context}

Answer:"""

    response = groq_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_completion_tokens=LLM_MAX_OUTPUT_TOKENS,
        temperature=0.1,  # low temperature — factual legal answers
        reasoning_effort="low",
    )

    return extract_response_text(response, "answer generation")


def build_judgment_sources(chunks: list[dict]) -> list[dict]:
    """Group retrieved passages by document identity and assign query-local IDs.

    URLs are preferred. When unavailable, the judgment prefix in chunk_id is
    used. Chunks lacking both document identities are omitted: title alone is
    not enough to safely identify or cite a judgment.
    """
    grouped = {}
    for chunk in chunks:
        meta = chunk.get("metadata") or {}
        url = meta.get("doc_url")
        url_key = url.strip().rstrip("/") if isinstance(url, str) else ""
        chunk_id = meta.get("chunk_id")
        chunk_id = chunk_id if isinstance(chunk_id, str) else ""
        match = re.match(r"^(.*)_chunk_\d+$", chunk_id)
        if not url_key and not match:
            continue
        identity = ("url", url_key) if url_key else ("judgment", match.group(1))
        if identity not in grouped:
            grouped[identity] = {
                "source_id": str(len(grouped) + 1),
                "title": str(meta.get("judgment_title") or ""),
                "court": str(meta.get("court_type") or ""),
                "year": str(meta.get("year") or ""),
                "case_type": str(meta.get("case_type") or ""),
                "url": url.strip() if isinstance(url, str) else "",
                "relevance_score": round(chunk.get("rerank_score", 0), 3),
                "passages": [],
                "chunk_ids": [],
            }
        text = chunk.get("text")
        if isinstance(text, str) and text.strip():
            grouped[identity]["passages"].append(text)
        if chunk_id and chunk_id not in grouped[identity]["chunk_ids"]:
            grouped[identity]["chunk_ids"].append(chunk_id)
        for sub_question_id in chunk.get("_sub_question_ids", []):
            sub_question_ids = grouped[identity].setdefault("sub_question_ids", [])
            if sub_question_id not in sub_question_ids:
                sub_question_ids.append(sub_question_id)
    sources = [source for source in grouped.values() if source["passages"]]
    # IDs are assigned after removing empty passages so prompt and API numbers
    # remain contiguous and only identify evidence actually supplied to the LLM.
    for source_id, source in enumerate(sources, start=1):
        source["source_id"] = str(source_id)
    return sources


def _build_evaluation_context(chunks: list[dict], sources: list[dict] | None = None) -> dict:
    """Build private evidence provenance for the offline answer evaluator."""
    sources = sources if sources is not None else build_judgment_sources(chunks)
    source_records = []
    for source in sources:
        chunk_ids = list(source.get("chunk_ids") or [])
        judgment_id = None
        for chunk_id in chunk_ids:
            match = re.match(r"^(.*)_chunk_\d+$", chunk_id)
            if match:
                judgment_id = match.group(1)
                break
        source_records.append({
            "source_id": str(source.get("source_id", "")),
            "judgment_id": judgment_id,
            "chunk_ids": chunk_ids,
            "doc_url": source.get("url", ""),
        })

    evidence = []
    for chunk in chunks:
        meta = chunk.get("metadata") or {}
        evidence.append({
            "chunk_id": meta.get("chunk_id"),
            "text": chunk.get("text", ""),
            "metadata": {
                key: meta.get(key)
                for key in (
                    "doc_url", "judgment_title", "court_type", "year", "case_type",
                )
                if meta.get(key) is not None
            },
        })
    return {"chunks": evidence, "sources": source_records}


def validate_source_references(answer: str, sources: list[dict]) -> dict:
    """Check citation IDs exist; this does not assess evidentiary support."""
    valid_ids = {str(source.get("source_id")) for source in sources}
    referenced = list(dict.fromkeys(
        re.findall(
            r"\[\s*Source\s+(\d+)(?:\s*:[^\]]*)?\s*\]",
            answer or "",
            re.IGNORECASE,
        )
    ))
    return {
        "referenced_source_ids": referenced,
        "unknown_source_ids": [source_id for source_id in referenced if source_id not in valid_ids],
    }


def _bounded_chunk_diagnostics(chunks: list[dict], excerpt_limit: int = 240) -> list[dict]:
    """Return only bounded, non-secret retrieval provenance for debug logging."""
    records = []
    for chunk in chunks:
        meta = chunk.get("metadata") or {}
        raw_url = meta.get("doc_url")
        normalized_url = ""
        if isinstance(raw_url, str) and raw_url.strip():
            try:
                parsed = urlsplit(raw_url.strip())
                host = parsed.hostname or ""
                if ":" in host and not host.startswith("["):
                    host = f"[{host}]"
                if parsed.port:
                    host = f"{host}:{parsed.port}"
                normalized_url = urlunsplit((
                    parsed.scheme.lower(), host.lower(),
                    parsed.path.rstrip("/"), "", "",
                ))
            except ValueError:
                normalized_url = ""
        text = chunk.get("text")
        excerpt = " ".join(text.split())[:excerpt_limit] if isinstance(text, str) else ""
        records.append({
            "chunk_id": meta.get("chunk_id"),
            "judgment_title": str(meta.get("judgment_title") or "")[:200],
            "document_url": normalized_url[:500],
            "case_type": meta.get("case_type"),
            "rerank_score": chunk.get("rerank_score"),
            "excerpt": excerpt,
        })
    return records


def _rewrite_trace(
    query: str,
    *,
    attempted: bool = False,
    provider_succeeded: bool | None = None,
    changed: bool | None = None,
    validation_status: str = "not_attempted",
    rewritten_query: str | None = None,
    retry_executed: bool = False,
    retrieval_outcome: str = "not_attempted",
) -> dict:
    return {
        "attempted": attempted,
        "provider_succeeded": provider_succeeded,
        "changed": changed,
        "validation_status": validation_status,
        "original_query": query,
        "rewritten_query": rewritten_query,
        "retry_executed": retry_executed,
        "retrieval_outcome": retrieval_outcome,
    }


def _rag_query_decomposed(
    query: str,
    sub_questions: list[str],
    retriever: HybridRetriever,
    top_k: int,
    filter_case_type: str | None,
    pipeline_started: float,
    include_evaluation_context: bool,
    decomposition_ms: float,
    decomposition_trace: dict,
) -> dict:
    """Run one bounded retrieval per sub-question and answer them together."""
    retrieval_started = time.perf_counter()
    stage_totals = {}
    retrieval_units = []
    reset_timings = getattr(retriever, "reset_stage_timings", None)
    get_timings = getattr(retriever, "get_stage_timings", None)
    try:
        ranked_lists = []
        intents = []
        for sub_question in sub_questions:
            intent = classify_query_intent(sub_question)
            intents.append(intent)
            if callable(reset_timings):
                reset_timings()
            applied_filters = {}
            if intent["court_type"] is not None:
                applied_filters["court_type"] = intent["court_type"]
            case_type_filter = filter_case_type or intent["case_type"]
            ranked = retriever.retrieve(
                query=sub_question,
                top_k=top_k,
                filter_case_type=case_type_filter,
                filter_court_type=intent["court_type"],
            )
            retrieval_units.append({
                "query": sub_question,
                "detected_intent": intent["detected_intent"],
                "case_type_filter": case_type_filter,
                "filters": applied_filters,
            })
            ranked_lists.append(ranked)
            stages = get_timings() if callable(get_timings) else {}
            if isinstance(stages, Mapping):
                for name in stages:
                    stage_totals[name] = stage_totals.get(name, 0.0) + _stage_duration_ms(
                        stages, name,
                    )
        chunks = _merge_decomposed_results(ranked_lists, top_k)
    except Exception as exc:
        raise RAGGenerationError("Decomposed retrieval", 0.0, False, exc) from exc
    retrieval_ms = (time.perf_counter() - retrieval_started) * 1000

    relevance_values = [
        score_relevance(sub_question, ranked)
        for sub_question, ranked in zip(sub_questions, ranked_lists)
    ]
    relevance_score = sum(relevance_values) / len(relevance_values)
    answer_started = time.perf_counter()
    try:
        answer = generate_answer(query, chunks, intents[0], sub_questions=sub_questions)
    except Exception as exc:
        error = RAGGenerationError("Answer generation", relevance_score, False, exc)
        if include_evaluation_context:
            error._evaluation_context = _build_evaluation_context(chunks)
        raise error from exc
    answer_ms = (time.perf_counter() - answer_started) * 1000

    faithfulness_started = time.perf_counter()
    faithfulness_score = score_faithfulness(answer, chunks)
    faithfulness_ms = (time.perf_counter() - faithfulness_started) * 1000
    grouped_sources = build_judgment_sources(chunks)
    sources = [{key: source[key] for key in (
        "source_id", "title", "court", "year", "case_type", "url",
        "relevance_score",
    )} for source in grouped_sources]
    citation_validation = validate_source_references(answer, sources)
    timings = {
        "query_decomposition_ms": round(decomposition_ms, 3),
        "initial_retrieval_ms": round(retrieval_ms, 3),
        "initial_dense_retrieval_ms": _stage_duration_ms(stage_totals, "dense_retrieval_ms"),
        "initial_sparse_retrieval_ms": _stage_duration_ms(stage_totals, "sparse_retrieval_ms"),
        "initial_rrf_fusion_ms": _stage_duration_ms(stage_totals, "rrf_fusion_ms"),
        "initial_cross_encoder_reranking_ms": _stage_duration_ms(stage_totals, "cross_encoder_reranking_ms"),
        "query_rewriting_ms": 0.0,
        "retry_retrieval_ms": 0.0,
        "retry_dense_retrieval_ms": 0.0,
        "retry_sparse_retrieval_ms": 0.0,
        "retry_rrf_fusion_ms": 0.0,
        "retry_cross_encoder_reranking_ms": 0.0,
        "answer_generation_ms": round(answer_ms, 3),
        "faithfulness_check_ms": round(faithfulness_ms, 3),
        "total_pipeline_ms": round((time.perf_counter() - pipeline_started) * 1000, 3),
    }
    result = {
        "query": query,
        "answer": answer,
        "sources": sources,
        "citation_validation": citation_validation,
        "scores": {
            "relevance": round(relevance_score, 3),
            "faithfulness": round(faithfulness_score, 3),
        },
        "metadata": {
            "detected_intent": ", ".join(dict.fromkeys(
                intent["detected_intent"] for intent in intents
            )),
            "self_healed": False,
            "rewrite_attempted": False,
            "rewrite_succeeded": False,
            "rewrite_failed": False,
            "rewritten_query": None,
            "retry_attempted": False,
            "retry_succeeded": False,
            "retry_failed": False,
            "initial_chunk_ids": [
                chunk.get("metadata", {}).get("chunk_id") for chunk in chunks
            ],
            "fallback_candidate_ids": [],
            "fallback_chunk_ids": [],
            "final_chunk_ids": [
                chunk.get("metadata", {}).get("chunk_id") for chunk in chunks
            ],
            "fallback_activated": False,
            "reference_recovered": False,
            "fallback_error": None,
            "chunks_retrieved": len(chunks),
            "model": LLM_MODEL,
            "case_type_filter": {
                "initial_status": "retained_explicit" if filter_case_type else "applied_per_sub_question",
                "initial_value": filter_case_type or [intent["case_type"] for intent in intents],
                "retry_status": "not_attempted",
                "retry_value": None,
            },
            "timings_ms": timings,
        },
        "warning": (
            "; ".join(filter(None, [
                "Low faithfulness — verify answer against sources"
                if faithfulness_score < FAITHFULNESS_THRESHOLD else None,
                "Answer cites unknown source ID(s): " + ", ".join(
                    citation_validation["unknown_source_ids"]
                ) if citation_validation["unknown_source_ids"] else None,
            ])) or None
        ),
        "execution_trace": {
            "decomposition": decomposition_trace,
            "retrieval_units": retrieval_units,
            "rewrite": _rewrite_trace(query),
        },
    }
    if include_evaluation_context:
        result["_evaluation_context"] = _build_evaluation_context(chunks, grouped_sources)
    return result


def _merge_decomposed_results(ranked_lists, top_k):
    """Interleave result ranks and deduplicate by chunk ID."""
    merged = []
    by_chunk_id = {}
    positions = [0] * len(ranked_lists)
    while True:
        made_progress = False
        for list_index, ranked in enumerate(ranked_lists):
            position = positions[list_index]
            if position >= len(ranked):
                continue
            made_progress = True
            positions[list_index] += 1
            chunk = ranked[position]
            metadata = chunk.get("metadata") or {}
            chunk_id = metadata.get("chunk_id")
            if isinstance(chunk_id, str) and chunk_id in by_chunk_id:
                associations = by_chunk_id[chunk_id]["_sub_question_ids"]
                if list_index + 1 not in associations:
                    associations.append(list_index + 1)
                continue
            copied = dict(chunk)
            copied["_sub_question_ids"] = [list_index + 1]
            merged.append(copied)
            if isinstance(chunk_id, str):
                by_chunk_id[chunk_id] = copied
        if not made_progress:
            break
    return merged[:top_k]


def _clarification_result(query: str, decomposition_trace: dict, pipeline_started: float) -> dict:
    """Return a clarification prompt without retrieval or legal generation."""
    return {
        "query": query,
        "answer": "Please clarify which legal issue or outcome you want researched. No legal answer was generated for this query.",
        "sources": [],
        "citation_validation": {"referenced_source_ids": [], "unknown_source_ids": []},
        "scores": {"relevance": None, "faithfulness": None},
        "metadata": {
            "detected_intent": "General",
            "self_healed": False,
            "rewrite_attempted": False,
            "rewrite_succeeded": False,
            "rewrite_failed": False,
            "rewritten_query": None,
            "retry_attempted": False,
            "retry_succeeded": False,
            "retry_failed": False,
            "initial_chunk_ids": [],
            "fallback_candidate_ids": [],
            "fallback_chunk_ids": [],
            "final_chunk_ids": [],
            "fallback_activated": False,
            "reference_recovered": False,
            "fallback_error": None,
            "chunks_retrieved": 0,
            "model": LLM_MODEL,
            "case_type_filter": {
                "initial_status": "not_applied",
                "initial_value": None,
                "retry_status": "not_attempted",
                "retry_value": None,
            },
            "timings_ms": {
                "query_decomposition_ms": decomposition_trace["duration_ms"],
                "total_pipeline_ms": round((time.perf_counter() - pipeline_started) * 1000, 3),
            },
        },
        "warning": "Clarification required; no retrieval or legal answer was produced.",
        "execution_trace": {
            "decomposition": decomposition_trace,
            "retrieval_units": [],
            "rewrite": _rewrite_trace(query),
        },
    }


def rag_query(
    query: str,
    retriever: HybridRetriever,
    top_k: int = 5,
    filter_case_type: str = None,
    *,
    include_evaluation_context: bool = False,
) -> dict:
    """
    Full RAG pipeline with self-healing.

    Flow:
    1. Classify query intent → metadata filters
    2. Retrieve with hybrid search
    3. Score relevance
    4. If relevance low → rewrite query → retry (self-healing)
    5. Generate grounded answer
    6. Score faithfulness
    7. If faithfulness low → flag response
    8. Return answer with full provenance

    This is the function your FastAPI endpoint calls.
    """
    pipeline_started = time.perf_counter()
    logger.info(f"Processing query: {query[:80]}")

    analysis = analyze_query_complexity(query)
    decomposition_trace = {
        "analysis_ran": True,
        "candidate": analysis["candidate"],
        "detection_signals": analysis["signals"],
        "detection_reason": analysis["reason"],
        "decision_requested": False,
        "llm_decision": None,
        "decision_reason": None,
        "validation_status": "not_applicable",
        "triggered": analysis["candidate"],
        "status": "not_applicable",
        "original_query": query,
        "sub_questions": [],
        "fallback_reason": None,
        "duration_ms": None,
    }
    if analysis["candidate"]:
        decomposition_trace["decision_requested"] = True
        decomposition_started = time.perf_counter()
        try:
            decision = decompose_query(query)
        except Exception as exc:
            decomposition_trace.update({
                "status": "fallback",
                "validation_status": "failed",
                "fallback_reason": f"Query analysis failed ({type(exc).__name__}); the original query was used.",
                "duration_ms": round((time.perf_counter() - decomposition_started) * 1000, 3),
            })
            logger.warning(
                "Query analysis failed (%s); continuing with the original query.",
                type(exc).__name__,
            )
        else:
            decomposition_trace.update({
                "llm_decision": decision["decision"],
                "decision_reason": decision["reason"],
                "validation_status": "passed",
                "duration_ms": round((time.perf_counter() - decomposition_started) * 1000, 3),
            })
            if decision["decision"] == "decompose":
                sub_questions = decision["sub_questions"]
                decomposition_trace.update({
                    "status": "success",
                    "sub_questions": sub_questions,
                })
                return _rag_query_decomposed(
                    query=query,
                    sub_questions=sub_questions,
                    retriever=retriever,
                    top_k=top_k,
                    filter_case_type=filter_case_type,
                    pipeline_started=pipeline_started,
                    include_evaluation_context=include_evaluation_context,
                    decomposition_ms=(time.perf_counter() - decomposition_started) * 1000,
                    decomposition_trace=decomposition_trace,
                )
            if decision["decision"] == "clarify":
                decomposition_trace["status"] = "clarify"
                return _clarification_result(query, decomposition_trace, pipeline_started)
            decomposition_trace["status"] = "single"

    # step 1 — classify intent
    intent = classify_query_intent(query)
    logger.info(f"Detected intent: {intent['detected_intent']}")

    # step 2 — retrieve
    requested_case_type = filter_case_type or intent["case_type"]
    retrieval_units = [{
        "query": query,
        "detected_intent": intent["detected_intent"],
        "case_type_filter": requested_case_type,
        "filters": ({"court_type": intent["court_type"]}
                    if intent["court_type"] is not None else {}),
    }]
    required_reference = extract_statutory_section_reference(query)
    retrieval_diagnostics = {
        "initial_chunk_ids": [],
        "fallback_candidate_ids": [],
        "fallback_chunk_ids": [],
        "final_chunk_ids": [],
        "fallback_activated": False,
        "reference_recovered": False,
        "fallback_error": None,
    }
    reset_timings = getattr(retriever, "reset_stage_timings", None)
    get_timings = getattr(retriever, "get_stage_timings", None)
    if callable(reset_timings):
        reset_timings()
    initial_retrieval_started = time.perf_counter()
    reference_retrieval = getattr(
        type(retriever), "retrieve_with_reference_fallback", None
    )
    if required_reference and reference_retrieval is not None:
        chunks, retrieval_diagnostics = retriever.retrieve_with_reference_fallback(
            query=query,
            required_reference=required_reference,
            top_k=top_k,
            filter_case_type=requested_case_type,
            # Keep explicit caller filters; remove only the inferred filter.
            fallback_case_type=filter_case_type,
            filter_court_type=intent["court_type"],
        )
        retrieval_diagnostics.setdefault("initial_chunks", chunks)
        retrieval_diagnostics.setdefault("final_chunks", chunks)
    else:
        chunks = retriever.retrieve(
            query=query,
            top_k=top_k,
            filter_case_type=requested_case_type,
            filter_court_type=intent["court_type"]
        )
        retrieval_diagnostics["initial_chunk_ids"] = [
            c.get("metadata", {}).get("chunk_id") for c in chunks
        ]
        retrieval_diagnostics["final_chunk_ids"] = list(
            retrieval_diagnostics["initial_chunk_ids"]
        )
        retrieval_diagnostics["initial_chunks"] = list(chunks)
        retrieval_diagnostics["final_chunks"] = list(chunks)

    initial_retrieval_ms = (time.perf_counter() - initial_retrieval_started) * 1000
    initial_stages = get_timings() if callable(get_timings) else {}
    if retrieval_diagnostics.get("initial_timings") is not None:
        initial_stages = retrieval_diagnostics["initial_timings"]
        initial_retrieval_ms = _stage_duration_ms(
            {"value": retrieval_diagnostics.get(
                "initial_retrieval_ms", initial_retrieval_ms,
            )},
            "value",
        )

    # step 3 — score relevance
    relevance_score = score_relevance(query, chunks)
    logger.info(f"Relevance score: {relevance_score:.3f}")

    # step 4 — self-healing if relevance low
    rewrite_attempted = False
    rewrite_succeeded = False
    rewrite_failed = False
    retry_attempted = False
    retry_succeeded = False
    retry_failed = False
    healed = False
    fallback_activated = retrieval_diagnostics.get("fallback_activated", False)
    rewritten_query = None
    rewrite_provider_succeeded = False
    rewrite_changed = None
    rewrite_validation_status = "not_attempted"
    rewrite_query_ms = 0.0
    retry_retrieval_ms = 0.0
    retry_stages = {}
    retry_filter_case_type = None
    retry_retrieval_outcome = "not_attempted"
    if fallback_activated:
        # The reference fallback consumes the single recovery/retry budget.
        # retry_succeeded means retrieval completed without an exception;
        # self_healed separately requires the reference to be recovered.
        retry_attempted = True
        retry_failed = bool(retrieval_diagnostics.get("fallback_error"))
        retry_succeeded = not retry_failed
        retry_retrieval_outcome = "failed" if retry_failed else "completed"
        retry_retrieval_ms = _stage_duration_ms(
            {"value": retrieval_diagnostics.get("fallback_retrieval_ms", 0.0)},
            "value",
        )
        retry_stages = retrieval_diagnostics.get("fallback_timings", {})
    if relevance_score < RELEVANCE_THRESHOLD and not fallback_activated:
        logger.warning(
            f"Low relevance ({relevance_score:.3f}) — triggering self-heal"
        )

        # rewrite query
        rewrite_attempted = True
        retry_query = query
        rewrite_started = time.perf_counter()
        try:
            rewritten_query = rewrite_query(query, "")
            rewrite_provider_succeeded = True
            rewrite_succeeded = True
            rewrite_changed = rewritten_query.strip() != query.strip()
            rewrite_validation_status = "accepted"
            retry_query = rewritten_query
        except Exception as exc:
            rewrite_failed = True
            if isinstance(exc, QueryRewriteError):
                rewrite_provider_succeeded = exc.provider_succeeded
                rewrite_validation_status = exc.validation_status
            else:
                rewrite_validation_status = "not_run"
            logger.warning(
                "Query rewrite failed (%s); retrying the original query with "
                "the broader filter.", type(exc).__name__,
            )
        finally:
            rewrite_query_ms = (time.perf_counter() - rewrite_started) * 1000

        # Retry once. A rewrite failure falls back to the original query.
        retry_attempted = True
        retry_retrieval_outcome = "failed"
        retry_filter_case_type = filter_case_type
        if callable(reset_timings):
            reset_timings()
        retry_started = time.perf_counter()
        try:
            chunks = retriever.retrieve(
                query=retry_query,
                top_k=top_k,
                filter_case_type=filter_case_type,  # preserve caller filter
                filter_court_type=None
            )
        except Exception as exc:
            retry_failed = True
            retry_retrieval_ms = (time.perf_counter() - retry_started) * 1000
            retry_stages = get_timings() if callable(get_timings) else {}
            raise RAGGenerationError(
                "Retry retrieval", relevance_score, False, exc,
                rewrite_attempted=rewrite_attempted,
                retry_attempted=retry_attempted,
                rewrite_succeeded=rewrite_succeeded,
                rewrite_failed=rewrite_failed,
                retry_succeeded=retry_succeeded,
                retry_failed=retry_failed,
                retrieval_diagnostics=retrieval_diagnostics,
            ) from exc

        retry_retrieval_ms = (time.perf_counter() - retry_started) * 1000
        retry_stages = get_timings() if callable(get_timings) else {}

        # A successful retrieval call is not itself a successful recovery.
        retry_succeeded = True
        retry_retrieval_outcome = "completed"
        retrieval_diagnostics["final_chunk_ids"] = [
            c.get("metadata", {}).get("chunk_id") for c in chunks
        ]
        new_relevance = score_relevance(retry_query, chunks)
        logger.info(f"Post-heal relevance: {new_relevance:.3f}")

        # A retry counts as a recovery only when it crosses the same threshold
        # that triggered self-healing.
        recovery_candidate = new_relevance >= RELEVANCE_THRESHOLD
        relevance_score = new_relevance
    else:
        recovery_candidate = bool(
            fallback_activated
            and retrieval_diagnostics.get("reference_recovered")
            and not retrieval_diagnostics.get("fallback_error")
        )

    # step 5 — generate answer
    answer_generation_ms = 0.0
    generation_started = time.perf_counter()
    try:
        answer = generate_answer(query, chunks, intent)
    except Exception as exc:
        answer_generation_ms = (time.perf_counter() - generation_started) * 1000
        error = RAGGenerationError(
            "Answer generation", relevance_score, False, exc,
            rewrite_attempted=rewrite_attempted,
            retry_attempted=retry_attempted,
            rewrite_succeeded=rewrite_succeeded,
            rewrite_failed=rewrite_failed,
            retry_succeeded=retry_succeeded,
            retry_failed=retry_failed,
            retrieval_diagnostics=retrieval_diagnostics,
        )
        if include_evaluation_context:
            error._evaluation_context = _build_evaluation_context(chunks)
        raise error from exc
    answer_generation_ms = (time.perf_counter() - generation_started) * 1000

    # Recovery requires adequate retry relevance and a completed answer.
    healed = recovery_candidate

    # step 6 — score faithfulness
    faithfulness_started = time.perf_counter()
    faithfulness_score = score_faithfulness(answer, chunks)
    faithfulness_check_ms = (time.perf_counter() - faithfulness_started) * 1000
    logger.info(f"Faithfulness score: {faithfulness_score:.3f}")

    # Use the same judgment-level IDs and identity rules as the prompt.
    grouped_sources = build_judgment_sources(chunks)
    sources = [
        {key: source[key] for key in (
            "source_id", "title", "court", "year", "case_type", "url",
            "relevance_score",
        )}
        for source in grouped_sources
    ]
    citation_validation = validate_source_references(answer, sources)

    initial_chunks = retrieval_diagnostics.get("initial_chunks") or []
    final_chunks = retrieval_diagnostics.get("final_chunks") or chunks
    if retry_attempted and not fallback_activated:
        final_chunks = chunks
    initial_filter_status = (
        "retained_explicit" if filter_case_type else
        "applied_inferred" if requested_case_type else "not_applied"
    )
    retry_filter_status = "not_attempted"
    if fallback_activated:
        retry_filter_case_type = filter_case_type
        retry_filter_status = (
            "retained_explicit" if filter_case_type else "removed_inferred"
        )
    elif retry_attempted:
        retry_filter_status = (
            "retained_explicit" if filter_case_type else "removed_inferred"
        )
    timing_fields = {
        "initial_retrieval_ms": _stage_duration_ms(
            {"value": initial_retrieval_ms}, "value",
        ),
        "initial_dense_retrieval_ms": _stage_duration_ms(initial_stages, "dense_retrieval_ms"),
        "initial_sparse_retrieval_ms": _stage_duration_ms(initial_stages, "sparse_retrieval_ms"),
        "initial_rrf_fusion_ms": _stage_duration_ms(initial_stages, "rrf_fusion_ms"),
        "initial_cross_encoder_reranking_ms": _stage_duration_ms(initial_stages, "cross_encoder_reranking_ms"),
        "query_rewriting_ms": _stage_duration_ms({"value": rewrite_query_ms}, "value"),
        "retry_retrieval_ms": _stage_duration_ms({"value": retry_retrieval_ms}, "value"),
        "retry_dense_retrieval_ms": _stage_duration_ms(retry_stages, "dense_retrieval_ms"),
        "retry_sparse_retrieval_ms": _stage_duration_ms(retry_stages, "sparse_retrieval_ms"),
        "retry_rrf_fusion_ms": _stage_duration_ms(retry_stages, "rrf_fusion_ms"),
        "retry_cross_encoder_reranking_ms": _stage_duration_ms(retry_stages, "cross_encoder_reranking_ms"),
        "answer_generation_ms": _stage_duration_ms({"value": answer_generation_ms}, "value"),
        "faithfulness_check_ms": _stage_duration_ms({"value": faithfulness_check_ms}, "value"),
        "total_pipeline_ms": round((time.perf_counter() - pipeline_started) * 1000, 3),
    }
    trace = {
        "initial_chunks": _bounded_chunk_diagnostics(initial_chunks),
        "final_chunks": _bounded_chunk_diagnostics(final_chunks),
        "case_type_filter": {
            "initial_status": initial_filter_status,
            "initial_value": requested_case_type,
            "retry_status": retry_filter_status,
            "retry_value": retry_filter_case_type,
        },
        "retry_attempted": retry_attempted,
        "retry_succeeded": retry_succeeded,
        "self_healed": healed,
        "rewritten_query": rewritten_query,
        "rewrite": _rewrite_trace(
            query,
            attempted=rewrite_attempted,
            provider_succeeded=rewrite_provider_succeeded if rewrite_attempted else None,
            changed=rewrite_changed,
            validation_status=rewrite_validation_status,
            rewritten_query=rewritten_query,
            retry_executed=retry_attempted,
            retrieval_outcome=retry_retrieval_outcome,
        ),
        "timings_ms": timing_fields,
    }
    if os.getenv("RAG_DIAGNOSTICS", "").strip().lower() in {"1", "true", "yes"}:
        logger.info("rag_diagnostics=%s", json.dumps(trace, ensure_ascii=False))

    result = {
        "query": query,
        "answer": answer,
        "sources": sources,
        "citation_validation": citation_validation,
        "scores": {
            "relevance": round(relevance_score, 3),
            "faithfulness": round(faithfulness_score, 3),
        },
        "metadata": {
            "detected_intent": intent["detected_intent"],
            "self_healed": healed,
            "rewrite_attempted": rewrite_attempted,
            "rewrite_succeeded": rewrite_succeeded,
            "rewrite_failed": rewrite_failed,
            "rewritten_query": rewritten_query,
            "rewrite_provider_succeeded": rewrite_provider_succeeded if rewrite_attempted else None,
            "rewrite_changed": rewrite_changed,
            "rewrite_validation_status": rewrite_validation_status,
            "retry_attempted": retry_attempted,
            "retry_succeeded": retry_succeeded,
            "retry_failed": retry_failed,
            "initial_chunk_ids": retrieval_diagnostics.get("initial_chunk_ids", []),
            "fallback_candidate_ids": retrieval_diagnostics.get("fallback_candidate_ids", []),
            "fallback_chunk_ids": retrieval_diagnostics.get("fallback_chunk_ids", []),
            "final_chunk_ids": retrieval_diagnostics.get("final_chunk_ids", []),
            "fallback_activated": fallback_activated,
            "reference_recovered": retrieval_diagnostics.get("reference_recovered", False),
            "fallback_error": retrieval_diagnostics.get("fallback_error"),
            "chunks_retrieved": len(chunks),
            "model": LLM_MODEL,
            "case_type_filter": trace["case_type_filter"],
            "retry_attempted": retry_attempted,
            "retry_succeeded": retry_succeeded,
            "timings_ms": timing_fields,
        },
        "warning": (
            "; ".join(filter(None, [
                "Low faithfulness — verify answer against sources"
                if faithfulness_score < FAITHFULNESS_THRESHOLD else None,
                "Answer cites unknown source ID(s): " + ", ".join(
                    citation_validation["unknown_source_ids"]
                ) if citation_validation["unknown_source_ids"] else None,
            ])) or None
        ),
        "execution_trace": {
            "decomposition": decomposition_trace,
            "retrieval_units": retrieval_units,
            "rewrite": trace["rewrite"],
        },
    }
    # Evaluation-only passage text is opt-in and is not part of QueryResponse.
    if include_evaluation_context:
        result["_evaluation_context"] = _build_evaluation_context(
            chunks, grouped_sources,
        )
    return result


if __name__ == "__main__":
    import json

    retriever = HybridRetriever(
        chunks_path="data/processed/chunks.json"
    )

    queries = [
        "What are the conditions for granting anticipatory bail?",
        "How is compensation determined in land acquisition cases?",
        "What is the court's position on wrongful termination of employees?"
    ]

    for query in queries:
        print(f"\n{'='*60}")
        result = rag_query(query, retriever)
        print(f"Query: {result['query']}")
        print(f"\nAnswer:\n{result['answer']}")
        print(f"\nScores: {result['scores']}")
        print(f"Self-healed: {result['metadata']['self_healed']}")
        print(f"Warning: {result['warning']}")
        print(f"\nSources:")
        for s in result['sources']:
            print(f"  - {s['title'][:60]} ({s['year']})")
