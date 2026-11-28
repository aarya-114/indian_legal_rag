# Legal RAG Evaluation v2 Batch Progress

Offline generation. Verification is Codex single-model self-review only; no human validation.

| Batch | Generated | Active | Passed | Flagged | Rejected |
|---|---:|---:|---:|---:|---:|
| 01 | 10 | 10 | 4 | 6 | 0 |
| 02 | 10 | 10 | 5 | 5 | 0 |
| 03 | 10 | 10 | 5 | 5 | 0 |
| 04 | 10 | 10 | 3 | 7 | 0 |
| 05 | 10 | 10 | 7 | 3 | 0 |
| 06 | 10 | 10 | 5 | 5 | 0 |
| 07 | 10 | 10 | 8 | 2 | 0 |
| 08 | 10 | 10 | 7 | 3 | 0 |
| 09 | 10 | 10 | 7 | 3 | 0 |
| 10 | 10 | 9 | 4 | 5 | 1 |

Generated 100 candidates; active dataset contains 99 (55 self-review-passed, 44 flagged); 1 rejected (C95).
C96 moved to development due overlap with historical baseline B09. Current split is 80 development / 19 held-out test; exact 80/20 counts cannot be maintained with 99 active candidates without adding a new question.
No absolute corpus-absence claims are made.
