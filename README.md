# Indian Legal RAG

Indian Legal RAG is a portfolio and research prototype for searching a prepared corpus of Indian court judgments and generating evidence-grounded research responses. It demonstrates a local hybrid retrieval pipeline with a Groq-hosted language model. It is **not a legal advice system**; returned passages, citations and evaluation scores do not establish legal correctness.

## How it works

The corpus preparation and query-serving paths are separate. Judgment text is cleaned and chunked offline, then stored as both dense vectors and a persisted BM25 index. At runtime, the API retrieves and reranks passages, assembles judgment-level sources, and asks the configured model to answer using those passages.

```mermaid
flowchart LR
  subgraph Prepare[Offline preparation]
    HF[OpenNyAI judgment data] --> Clean[Clean and chunk judgments]
    Clean --> Chunks[chunks.json]
    Chunks --> Embed[Sentence Transformers]
    Embed --> Chroma[(ChromaDB collection)]
    Chunks --> Builder[Explicit BM25 builder]
    Builder --> BM25[(Persisted BM25 index)]
  end

  subgraph Serve[Query serving]
    Browser[Browser] --> API[FastAPI: validation and limits]
    API --> RAG[Classify query and select filters]
    RAG --> Dense[Dense Chroma retrieval]
    RAG --> Sparse[BM25 retrieval]
    Dense --> RRF[RRF fusion]
    Sparse --> RRF
    RRF --> Rerank[Cross-encoder reranking]
    Rerank --> Recover[Bounded reference/relevance recovery]
    Recover --> Generate[Groq-compatible answer generation]
    Generate --> Sources[Answer, judgment sources and ID validation]
    Sources --> API
    API -. optional query logging .-> PostgreSQL[(PostgreSQL)]
  end
```

The diagram describes code paths; it does not imply that each query triggers recovery. PostgreSQL is optional query telemetry, not storage for the legal corpus or vectors.

## Retrieval and query handling

- **Dense retrieval:** Sentence Transformers embeds the query; ChromaDB searches the persistent `indian_legal_judgments` collection.
- **Sparse retrieval:** `rank-bm25` scores the prepared chunks. The same legal-reference-aware preprocessing is used for indexed text and queries.
- **Fusion and reranking:** Dense and BM25 candidate ranks are combined with Reciprocal Rank Fusion (RRF, `k=60`). A cross-encoder reranks the fused candidates; the API returns up to the requested `top_k` (default 5, maximum 10).
- **Metadata filters:** The query classifier can infer supported case types and a Supreme Court filter. An explicit `filter_case_type` request value is retained. Mixed detected topics do not force one inferred case-type filter.
- **Bounded recovery:** If a query contains a statutory reference missing from initial top-five evidence, one fallback can remove the inferred case-type filter while preserving an explicit caller filter. Otherwise, low reranker relevance (below `0.55`) can trigger guarded rewriting and a retrieval retry. The shared recovery path is bounded. A retry or matching source ID is not proof that evidence supports a legal claim.
- **Answer and sources:** The configured Groq-compatible model receives retrieved judgment passages and query-local `[Source N]` labels. Sources are grouped by judgment. Citation validation checks that referenced source IDs exist in the response; it does not verify claim-to-passage support. The faithfulness score is a rule-based heuristic, not semantic entailment or legal review.

The implementation is in `src/api/rag_pipeline.py` and `src/retrieval/hybrid_retriever.py`. See [PROJECT_DEEP_DIVE.md](PROJECT_DEEP_DIVE.md) for a longer personal technical walkthrough.

## Data, indexes and models

The loader in `src/ingestion/data_loader.py` reads the Hugging Face datasets `opennyaiorg/InJudgements_dataset` and `opennyaiorg/InRhetoricalRoles`. Its raw outputs include `data/raw/judgment_metadata.json` and `data/raw/rhetorical_spans.json`. The cleaner writes `data/processed/judgments_clean.json` and `data/processed/rhetorical_spans_clean.json`; the chunker writes `data/processed/chunks.json`.

At runtime, the retriever requires these matching local artifacts:

| Path | Purpose |
| --- | --- |
| `data/processed/chunks.json` | Chunk text and metadata used by BM25 and retrieval. |
| `data/chroma_db/` | Persistent ChromaDB data, including `indian_legal_judgments`. |
| `data/indexes/bm25_index.pkl` | Persisted BM25 index; configurable with `BM25_INDEX_PATH`. |

The API loads the retriever and its models at startup. It does not create a missing BM25 index; a missing, stale, or incompatible index prevents normal retriever initialization. The embedding model is `sentence-transformers/all-MiniLM-L6-v2`, and the reranker is `cross-encoder/ms-marco-MiniLM-L-6-v2`. Hugging Face model files must be available locally or downloadable at runtime. `HF_TOKEN` is optional for dataset/model access that requires authentication; it is not a substitute for the LLM credential.

If preparing data from scratch, the scripts run from the repository root in this order and can require substantial time, memory and disk space:

```powershell
python src/ingestion/data_loader.py
python src/ingestion/text_cleaner.py
python src/chunking/legal_chunker.py
python src/embeddings/embedder.py
python -m src.retrieval.bm25_index --chunks data/processed/chunks.json --index data/indexes/bm25_index.pkl
```

The chunker processes all judgments by default; its optional `--limit` is for bounded runs. Do not rerun embedding or index-building commands if you already have the corresponding corpus artifacts. To intentionally rebuild BM25 at a chosen path, configure `BM25_INDEX_PATH` or pass `--index`; `--force` is required to replace an existing target. The builder and runtime must point at the same compatible index.

## Local setup

Use Python 3.11. From PowerShell at the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` with your own local settings. `LLM_MODEL` is required; put your provider credential in `GROQ_API_KEY`. Do not share or commit `.env`. Confirm the data and index paths above exist, then start the API and frontend together:

```powershell
uvicorn src.api.main:app --reload
```

Open `http://127.0.0.1:8000/` for the frontend and `http://127.0.0.1:8000/docs` for interactive API documentation. The frontend uses the same origin by default (`frontend/config.js` sets an empty API base URL). No separate frontend server is needed for this setup.

### Configuration

Use `.env.example` as the source for the current variable names and defaults. Key settings include:

| Variable | Use |
| --- | --- |
| `GROQ_API_KEY` | Groq-compatible answer generation and query rewriting credential. |
| `LLM_MODEL` | Required configured model identifier; there is no Python fallback model. |
| `LLM_REQUEST_TIMEOUT_SECONDS`, `LLM_MAX_OUTPUT_TOKENS`, `LLM_MAX_REWRITE_TOKENS` | Bounded provider timeout and output budgets. |
| `BM25_INDEX_PATH` | Persisted BM25 artifact path; default is `data/indexes/bm25_index.pkl`. |
| `DATABASE_URL` | Optional PostgreSQL query telemetry connection. |
| `HF_TOKEN` | Optional Hugging Face credential. |
| `QUERY_RATE_LIMIT_REQUESTS`, `QUERY_RATE_LIMIT_WINDOW_SECONDS` | Process-local `/query` request limit. |
| `RAG_DIAGNOSTICS` | Enables bounded server-side diagnostic logging when supported. |
| `GROQ_JUDGE_API_KEY`, `GROQ_JUDGE_MODEL` | Optional answer-evaluation judge settings; judge execution is opt-in in the evaluation runner. |

The browser does not need or receive provider credentials. Use placeholders such as `your-provider-key` and `your-model-id` in shared examples.

## API

| Route | Behavior |
| --- | --- |
| `GET /health` | Reports service status and whether the retriever is loaded. It is not a provider, database, or full dependency readiness check. |
| `POST /query` | Accepts a question, optional `top_k` (1–10), and optional `filter_case_type`; returns an answer, judgment sources, citation-ID validation, scores, metadata, execution trace and disclaimer. Query length is limited to 4,000 characters and the request body to 65,536 bytes. The in-memory rate limit defaults to 30 requests per 60 seconds per process. |
| `GET /stats` | Returns PostgreSQL-backed query statistics when configured and available; otherwise reports that PostgreSQL is unavailable/not configured. |
| `GET /evaluation/reports/{evaluation_type}/{split}` | Reads a known saved retrieval or answer report for `development` or `held_out_test`; it does not start an evaluation. |

PostgreSQL logging is optional: a logging failure is handled without discarding an otherwise successful query response. The API currently configures permissive CORS; review this before exposing the service to an untrusted browser origin. There is no authentication layer in the application.

## Docker

The root `Dockerfile` uses Python 3.11, installs `requirements.txt`, copies `src/` and `frontend/`, and starts `python -m src.secrets_bootstrap` on port 8000. `.dockerignore` excludes `data/`, `.env`, caches and Git metadata. Consequently, the image does **not** contain the chunk file, ChromaDB collection, BM25 index, or local model cache. Supply matching persistent data at runtime, conventionally by mounting a host or volume data directory at `/app/data`; mount a model cache at `/models/huggingface` if persistence is desired.

Important: the container entry point contacts AWS Secrets Manager before starting Uvicorn. The local `uvicorn` command above does not use that bootstrap. A Docker container therefore needs AWS credentials with access to the configured secret, plus non-secret runtime settings such as `LLM_MODEL` and `BM25_INDEX_PATH` passed through its environment. Do not put credentials in the image or browser bundle.

Build the image from the repository root:

```powershell
docker build -t indian-legal-rag .
```

## AWS EC2 deployment

The project owner reports that an EC2 deployment was tested. That does not mean the instance is currently running or that the API is continuously available. The repository contains a Docker entry point and Secrets Manager bootstrap, but no automated EC2 provisioning/deployment workflow; no uptime, performance or security guarantee is implied here.

The implemented startup integration in `src/secrets_bootstrap.py` uses Boto3 to read secret `indian-legal-rag/credentials` in region `ap-south-1`. It loads the configured keys `GROQ_API_KEY`, `GROQ_JUDGE_API_KEY`, `HF_TOKEN` and `DATABASE_URL` from the secret's JSON `SecretString`, then starts Uvicorn. On EC2, Boto3 can obtain credentials through the instance profile attached to the instance. The repository does not define or verify an IAM role name or policy. Configure the instance profile with least-privilege `secretsmanager:GetSecretValue` access scoped to the actual secret; the secret identifier/ARN and account-specific policy must be supplied in AWS, not copied from this README.

Deployment checklist:

1. Prepare an EC2 Linux host with Docker and attach the instance profile described above. Store the expected credential keys as JSON values in the Secrets Manager secret.
2. Make the built image available to that host using the image-transfer method used for your deployment. No registry or image-publishing workflow is configured in this repository.
3. Attach persistent storage containing the matching `data/processed/chunks.json`, `data/chroma_db/`, and BM25 index. The container must see them under `/app/data`; do not rebuild these artifacts as part of container startup.
4. Supply non-secret runtime configuration (at minimum `LLM_MODEL`, and `BM25_INDEX_PATH` if not using the default) to the container. Keep credentials in Secrets Manager.
5. Run the image with port 8000 exposed and the persistent data mounted. Template only; replace placeholders with the paths and image tag from your deployment:

   ```bash
   docker run -d --restart unless-stopped \
     -p 8000:8000 \
     --env-file /path/to/runtime-settings.env \
     -v /path/to/persistent-data:/app/data \
     -v /path/to/huggingface-cache:/models/huggingface \
     indian-legal-rag:replace-with-tag
   ```

   The runtime settings file should contain non-secret configuration only. The bootstrap fetches credentials from Secrets Manager.
6. Check `http://<EC2-public-DNS-or-domain>:8000/health` and open the root URL for the frontend. The health endpoint reports retriever-loaded state; it does not verify provider access or answer quality. Network exposure, TLS and domain setup are AWS/operator configuration and are not implemented by this repository.

An EC2 host and persistent volume are operational responsibilities and may incur charges while allocated. The model, corpus, vector database and BM25 index can require meaningful disk and memory; size the instance and storage against the actual artifacts. Additional AWS services are not required by the code path described here, though secret retrieval requires Secrets Manager and an instance role. No current resource inventory or bill is available in the repository.

## Evaluation and verification

The repository has separate historical, retrieval and answer-evaluation paths:

- `src/evaluation/eval_runner.py` retains the historical small benchmark and its existing scoring/gate behavior.
- `src/evaluation/retrieval_eval.py` calculates Precision@5, judged-pool Recall@5, MRR@5, nDCG@5 and Hit Rate@5 from qrels, with judged coverage and metric availability reporting.
- `src/evaluation/answer_eval.py` reports deterministic answer diagnostics; `src/evaluation/llm_judge.py` optionally requests model-judged dimensions when explicitly enabled.

The v2 dataset and its qrels are candidate annotations pending human review. Qrels are incomplete: an unjudged chunk is unknown, not a grade-0 irrelevant result. Retrieval scores therefore describe the judged pool, not corpus-wide recall or legal quality; some metrics can be unavailable. Lexical answer checks do not establish semantic support. The LLM judge is an automated estimate, not human validation or legal correctness. No benchmark numbers are asserted here, and normal application startup or `/query` does not run the benchmark.

Run the focused suites without starting live provider evaluation:

```powershell
python -m unittest tests.test_phase1 -v
python -m unittest tests.test_self_healing_telemetry -v
python -m unittest tests.test_retrieval_eval tests.test_answer_eval tests.test_llm_judge -v
```

The exact lightweight CI test list and Docker build check are in `.github/workflows/rag-eval.yml`. CI uses Python 3.11 and does not download the legal corpus, build the ChromaDB/BM25 indexes, or run the full candidate benchmark. An image build is not a deployment or runtime test.

## Limitations

- This is a portfolio/research prototype, not legal advice, a verified legal authority, or a production-readiness claim.
- The corpus consists of prepared judgments; the repository does not demonstrate comprehensive coverage of current statutes or all relevant authorities.
- Chunking and metadata do not capture every legal structure, argument/holding distinction, or provision-to-paragraph relationship.
- Retrieval relevance and citation-ID validity do not prove that a cited passage supports a claim. The rule-based faithfulness score is limited.
- The rate limiter is in-memory and process-local. The API has no authentication, and its CORS policy is permissive.
- The running EC2 instance may be stopped, so the deployed API is not guaranteed to be continuously available. AWS resource configuration and availability must be checked in the AWS account.


