# legal_rag_eval_v2 cleanup report

## Disposition

- Generated: 100 candidates.
- Active/retained: 99 questions (55 self-review-passed; 44 flagged).
- Rejected and removed from the active dataset: C95.
- The active dataset is **99 questions**, not 100 accepted questions.
- Split: 80 development / 19 held-out test. With 99 active questions, an exact 80/20 integer split is impossible without adding a new question. No replacement question was invented.

## Modified question IDs

C01, C02, C03, C04, C05, C06, C07, C08, C09, C10, C11, C12, C13, C14, C15, C16, C17, C18, C19, C20, C21, C22, C23, C24, C25, C26, C27, C28, C29, C30, C31, C32, C33, C34, C35, C36, C37, C38, C39, C40, C41, C42, C43, C44, C45, C46, C47, C48, C49, C50, C51, C52, C53, C54, C55, C56, C57, C58, C59, C60, C61, C62, C63, C64, C65, C66, C67, C68, C69, C70, C71, C72, C73, C74, C75, C76, C77, C78, C79, C80, C81, C82, C83, C84, C85, C86, C87, C88, C89, C90, C91, C92, C93, C94, C96, C97, C98, C99, C100

All active answerable records received point-level evidence mappings. Ambiguous and insufficient-evidence records received explicit behavior annotations; C96 also moved to development. The audited punctuation repairs were limited to objectively recoverable apostrophe substitutions and C63's exact source-supported punctuation.

## Retained active question IDs

C01, C02, C03, C04, C05, C06, C07, C08, C09, C10, C11, C12, C13, C14, C15, C16, C17, C18, C19, C20, C21, C22, C23, C24, C25, C26, C27, C28, C29, C30, C31, C32, C33, C34, C35, C36, C37, C38, C39, C40, C41, C42, C43, C44, C45, C46, C47, C48, C49, C50, C51, C52, C53, C54, C55, C56, C57, C58, C59, C60, C61, C62, C63, C64, C65, C66, C67, C68, C69, C70, C71, C72, C73, C74, C75, C76, C77, C78, C79, C80, C81, C82, C83, C84, C85, C86, C87, C88, C89, C90, C91, C92, C93, C94, C96, C97, C98, C99, C100

## Retained but unresolved/flagged question IDs

C02, C03, C06, C07, C08, C10, C12, C15, C18, C19, C20, C22, C23, C24, C28, C30, C32, C33, C34, C35, C37, C39, C40, C44, C46, C49, C53, C54, C56, C57, C59, C64, C68, C71, C74, C76, C83, C85, C90, C94, C97, C98, C99, C100

These remain flagged and require human/legal review; the status is not an approval. C57's wording now tests counsel's recorded contention rather than a court holding.

## Rejected question ID

- **C95** ? removed from the active dataset and qrels because it substantially duplicates the Section 304B/113B proposition already covered by C09, C26 and C36. The rejected record remains in `batch_10.json` as an audit trail.

## Split and proposition review

- Development: 80. Held-out test: 19. Judgment-ID overlap: 0.
- Within-split clusters remain: C09/C26/C36 (Section 304B/113B) and C92/C94 (irretrievable-breakdown/Article 142); related HMA context includes C49/C93.
- Held-out ambiguous probes C60/C69/C78/C87 share broad topics with development or historical baseline items. Exact proposition overlap was not established, but full topic independence is not established either. C96 moved to development because historical baseline B09 asks about Section 11A.

## Validation scope

- JSON and batch disposition consistency checked.
- Point-level mappings cover every required answer point in each retained answerable record and reference existing qrel/evidence chunks.
- Evidence excerpts were checked against the saved corpus-derived cache; C57's new contextual chunk was separately checked against `data/processed/chunks.json`.
- Historical `data/eval/eval_dataset.json` SHA-256 was unchanged across cleanup. No evaluation or benchmark was run.
