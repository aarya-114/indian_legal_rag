# Legal RAG Evaluation v2 ? Candidate Dataset Report

**Status:** candidate set for human review; not ready for evaluator integration. Verification is Codex single-model self-review only.

## Counts

- Generated: 100 candidates.
- Active: 99 questions (55 self-review-passed, 44 flagged).
- Rejected: 1 (C95).
- Split: 80 development / 19 held-out test (80.8% / 19.2%). Exact 80/20 counts are impossible with 99 active questions without adding a genuinely new question.
- Categories: ambiguous_incomplete=5, case_law_precedent=15, cross_judgment_reasoning=10, direct_legal_question=20, insufficient_evidence=10, judgment_comparison=9, multi_condition_reasoning=15, statutory_interpretation=15.
- qrels: 108; grades: 103 grade 3, 4 grade 1 and 1 grade 2; no grade 0.

## Cleanup and remaining limits

- C57 asks about petitioners' counsel's recorded contention and cites the contextual chunk identifying counsel. It remains flagged and must not be read as the Court's holding.
- C95 is rejected as duplicative of C09, C26 and C36.
- C63's punctuation was reconstructed from its exact supporting excerpt. Objectively recoverable apostrophe substitutions in the audited records were corrected only where internal punctuation made the apostrophe unambiguous.
- C97-C100 now specify outside-coverage abstention behavior; no absolute corpus-absence claim is made.
- C96 moved to development because of historical baseline B09 overlap.
- All 84 retained answerable records have point-level evidence mappings. Shared or multi-passage support is labeled; mappings remain Codex-authored and require human review.
- Judgment IDs do not cross the revised split. Proposition checks found within-split clusters: C09/C26/C36 and C92/C94 (plus related HMA context C49/C93). Held-out ambiguity questions C60/C69/C78/C87 overlap broad development or historical-baseline topics, so complete topic independence is not established.
- The historical benchmark and results are unchanged.
