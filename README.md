# Indian Legal RAG

An experimental legal research assistant that retrieves passages from a prepared corpus of Indian court judgments and uses them as context for a generated answer. It is intended for learning, portfolio demonstrations and technical review. It is not a source of legal advice, and its scores and citations do not establish that an answer is legally correct.

## What is implemented

- Offline scripts load OpenNyAI judgment data, clean text, extract available metadata, split judgments into overlapping chunks, and create local embeddings in ChromaDB.
- Runtime retrieval combines Sentence Transformers dense search and BM25 lexical search with Reciprocal Rank Fusion (RRF), then reranks candidates with a cross-encoder.
- The API classifies queries for metadata filtering and has bounded statutory-reference and low-relevance recovery paths.
- A Groq-hosted model generates an answer from retrieved passages. Response source IDs are checked against the sources supplied for that request.
- FastAPI exposes query, health and optional statistics routes. A separate static HTML/CSS/JavaScript frontend calls the API.
- Historical, retrieval and answer-evaluation code exists. A separate optional Groq LLM-as-a-Judge path is available in answer evaluation.

These features do not provide semantic proof that a passage supports a claim, comprehensive corpus coverage, or current legal advice. See [PROJECT_DEEP_DIVE.md](PROJECT_DEEP_DIVE.md) for implementation details and limitations.

## Architecture

```mermaid
flowchart LR
  subgraph Offline[Offline preparation]
    HF[OpenNyAI datasets] --> Load[Load and clean]
    Load --> Chunks[Judgment chunks and metadata]
    Chunks --> Embed[Sentence Transformers embeddings]
    Embed --> Chroma[(Persistent ChromaDB)]
    Chunks --> Build[Explicit BM25 index builder]
    Build --> BM25File[(Serialized BM25 index)]
  end

  subgraph Runtime[Query runtime]
    Client[Browser or API client] --> API[FastAPI validation and limits]
    API --> RAG[Query classification and RAG orchestration]
    RAG --> Dense[Dense Chroma search]
    RAG --> Sparse[BM25 search]
    Dense --> RRF[RRF fusion]
    Sparse --> RRF
    RRF --> Rank[Cross-encoder reranking]
    Rank --> Recovery[Bounded reference/relevance recovery]
    Recovery --> LLM[Groq-compatible generation]
    LLM --> Sources[Judgment-level sources and ID validation]
    Sources --> API
    API -. optional query telemetry .-> PG[(PostgreSQL)]
  end

  subgraph Checks[Evaluation and build checks]
    Data[Evaluation annotations and qrels] --> Eval[Historical, retrieval and answer evaluators]
    Eval --> Reports[Separate evaluation reports]
    Tests[Lightweight tests] --> CI[GitHub Actions]
    CI --> Docker[Docker build check]
  end
```

The preparation path is separate from serving: the API expects the processed chunks, persistent Chroma collection and compatible BM25 index to be available. PostgreSQL is optional query telemetry, not corpus or vector storage. Evaluation and CI are not part of the online query response.

## Retrieval and answer flow

For each request, the API validates the query, applies the body-size and in-memory rate limits, then calls `src/api/rag_pipeline.py`. Query classification can infer a case type; explicit caller filters are preserved. Dense and sparse retrieval each produce ranked candidates, RRF combines their ranks, and the cross-encoder reranks the fused candidates before the final top results are selected.

The RAG orchestration can use one bounded recovery opportunity: if an explicit statutory reference is missing from initial evidence it can retry without an inferred case-type constraint; otherwise low initial relevance can lead to a guarded query rewrite and retry. Recovery is bounded and does not guarantee better evidence. The answer prompt receives passages grouped by judgment and labeled with query-local source IDs. The response includes source records and checks whether cited IDs exist among those records; this is ID validation, not claim-level legal verification.

## Technology

| Component | Use in this repository |
| --- | --- |
| Python / FastAPI / Pydantic | API routes, request validation and response models. |
| Sentence Transformers | Local query/document embeddings and cross-encoder reranking. |
| ChromaDB | Persistent dense vector collection. |
| rank-bm25 | Sparse lexical retrieval over prepared chunk text. |
| OpenAI Python client | OpenAI-compatible client configured for the Groq endpoint. |
| PostgreSQL / psycopg2 | Optional query statistics/logging only. |
| Plain HTML, CSS, JavaScript | Static frontend; no frontend framework is required. |
| Docker / GitHub Actions | Container image build and lightweight CI checks. |

## Data and indexes

`src/ingestion/data_loader.py` loads OpenNyAI judgment and rhetorical-role datasets. `src/ingestion/text_cleaner.py` cleans judgment text and writes UTF-8 JSON. `src/chunking/legal_chunker.py` splits text using sentence/numbered-paragraph boundaries with a character target and overlap; it is not a semantic or full legal-document-structure parser. `src/embeddings/embedder.py` creates normalized local embeddings and persists the `indian_legal_judgments` collection in `data/chroma_db`.

BM25 persistence is built explicitly from the processed chunks; the API does not silently rebuild a missing or stale index. On startup, the retriever loads the configured BM25 artifact and validates its corpus fingerprint. The JSON chunks, Chroma database and BM25 artifact must correspond to the same corpus version.

After preparing `data/processed/chunks.json` and ChromaDB using the ingestion/chunking/embedding scripts, build BM25 from the repository root:

```powershell
python -m src.retrieval.bm25_index --chunks data/processed/chunks.json --index data/indexes/bm25_index.pkl
```

For an intentional rebuild, pass `--force`. The builder reads/tokenizes the full chunk collection and can use substantial RAM; do not run it casually. The corpus and index are local data artifacts and are not included in the Docker build context.

The full preparation sequence is separate and can take significant time and storage. Run it only when intentionally creating the local corpus and vector index:

```powershell
python src/ingestion/data_loader.py
python src/ingestion/text_cleaner.py
python src/chunking/legal_chunker.py
python src/embeddings/embedder.py
python -m src.retrieval.bm25_index --chunks data/processed/chunks.json --index data/indexes/bm25_index.pkl
```

Embedding and BM25 construction operate on the full prepared inputs unless their CLI options specify otherwise. Skip these commands if the matching processed data and indexes already exist.

## Run locally

Use Python 3.11 and install the declared dependencies in a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set the required provider configuration in `.env` using your own secret locally. Do not commit `.env`. Then start the API from the repository root:

```powershell
uvicorn src.api.main:app --reload
```

The API defaults to port 8000. Open `http://127.0.0.1:8000/docs` for the schema-backed API documentation. Serve the static frontend separately, for example:

```powershell
python -m http.server 5500 --directory frontend
```

Open `http://127.0.0.1:5500`. `frontend/config.js` defaults the API URL to `http://127.0.0.1:8000`; change its configured base URL for another deployment. Browser cross-origin requests are permitted by the current API CORS configuration. The frontend never receives the provider API key.

### Environment configuration

Start from `.env.example`; variable names and defaults can change as code evolves. Important settings include:

| Variable | Purpose |
| --- | --- |
| `GROQ_API_KEY`, `LLM_MODEL` | Answer generation and query rewriting provider credentials/model. |
| `LLM_REQUEST_TIMEOUT_SECONDS`, `LLM_MAX_OUTPUT_TOKENS`, `LLM_MAX_REWRITE_TOKENS` | Provider timeout and bounded generation/rewrite budgets. |
| `GROQ_JUDGE_API_KEY`, `GROQ_JUDGE_MODEL` | Optional LLM judge for answer evaluation. |
| `BM25_INDEX_PATH` | BM25 artifact path; default is `data/indexes/bm25_index.pkl`. |
| `DATABASE_URL` | Optional PostgreSQL query telemetry connection. |
| `HF_TOKEN` | Optional Hugging Face access for dataset loading where needed. |
| `QUERY_RATE_LIMIT_REQUESTS`, `QUERY_RATE_LIMIT_WINDOW_SECONDS` | Per-process `/query` rate limit. |
| `RAG_DIAGNOSTICS` | Controls opt-in diagnostic details where implemented. |

Use placeholders only in shared configuration. Never place secrets in browser files, Docker images, logs or Git.

## API and frontend

- `GET /health` reports service/retriever state; it is not a provider or database readiness probe.
- `POST /query` accepts a validated question and optional query settings, and returns an answer, source records, citation-ID validation, scores, metadata and disclaimer.
- `GET /stats` reports optional PostgreSQL-backed query statistics where available.

The API enforces query length and request-body limits and returns bounded client errors for invalid input, body size, rate limits and processing/provider failures. PostgreSQL logging is optional and should not discard a successful answer if logging fails. The frontend renders answer content safely, links resolved inline source IDs to original judgment URLs, shows supporting judgment cards, and keeps diagnostics separate from the legal disclaimer.

## Evaluation

There are three separate evaluation paths:

- `src/evaluation/eval_runner.py` preserves the historical small question set and existing scoring/gate behavior.
- `src/evaluation/retrieval_eval.py` evaluates top-five retrieval against qrels with Precision@5, judged-pool Recall@5, MRR@5, nDCG@5 and Hit Rate@5, plus judged coverage and availability.
- `src/evaluation/answer_eval.py` and `answer_eval_runner.py` calculate deterministic answer diagnostics and can optionally call the Groq judge in `src/evaluation/llm_judge.py`.

`data/eval/legal_rag_eval_v2.json` and its metadata/qrels are candidate annotations pending human review, not a validated legal benchmark. Qrels are incomplete: a missing judgment is *unjudged*, not irrelevant. Retrieval metrics therefore describe the judged pool and can be unavailable when top results are unjudged. The deterministic answer checks are lexical/annotation checks, not legal entailment. LLM-judge outputs are model judgments, not human validation. No live benchmark is run as part of ordinary API use.

Lightweight checks can be run with:

```powershell
python -m unittest tests.test_phase1 tests.test_self_healing_telemetry
python -m unittest tests.test_retrieval_eval tests.test_answer_eval tests.test_llm_judge
```

GitHub Actions runs the test modules explicitly listed in `.github/workflows/rag-eval.yml` and a Linux Docker image build. It does not download the legal corpus, build Chroma/BM25 indexes, call the provider or run the full candidate benchmark. Check the workflow file for the exact current module list.

## Docker

The Dockerfile packages the API application and Python dependencies; it intentionally omits the large corpus, ChromaDB files, frontend and BM25 artifact. Provide matching runtime data through a mounted persistent volume and set `BM25_INDEX_PATH` to its BM25 file. Provider credentials belong in runtime environment/secret configuration, not in the image. The container listens on port 8000. The image build alone does not demonstrate that the required models and data are mounted or that a deployed service is healthy.

With the expected local data tree and a private `.env` in the repository root, basic local commands are:

```powershell
docker build -t indian-legal-rag .
docker run --rm -p 8000:8000 --env-file .env -v "${PWD}/data:/app/data" -v "${PWD}/model_cache:/models/huggingface" indian-legal-rag
```

These bind mounts are examples for local Docker Desktop; verify path syntax and volume permissions on the target host. Do not bake `.env` into an image.

## Limitations and future deployment

- Chunking preserves basic metadata but does not model all legal structure, argument/holding roles or provision-to-paragraph links.
- Retrieval can return semantically related but insufficient passages; metadata filtering and bounded retries cannot establish corpus completeness.
- Relevance is based on reranker score normalization, not probability of correctness. Faithfulness checks are limited heuristics. Citation validation checks IDs, not support.
- BM25 construction and runtime loading have material memory costs. Model startup and reranking add latency.
- The rate limiter is in-memory and process-local; no authentication or distributed limiter is implemented.
- The README’s AWS deployment direction is a proposal only. No AWS resources or deployed service are represented as complete or verified here.

### AWS direction (proposal, not validated)

A minimal portfolio deployment could use one Linux EC2 instance with Docker and a persistent EBS volume for the prepared chunk JSON, ChromaDB and BM25 artifact; the static frontend could be served by a web server on that host or hosted separately after configuring its public API base URL and reviewing CORS. Keep Groq/database credentials in runtime secret configuration. EC2/EBS adds host maintenance and a single failure domain, while ECS/Fargate and separate static hosting introduce additional image, storage and networking decisions. No resources have been created, no deployment steps have been validated, and actual memory/storage sizing must be measured against the real artifacts before choosing an instance.

See [PROJECT_DEEP_DIVE.md](PROJECT_DEEP_DIVE.md) for a detailed source-grounded walkthrough, metric definitions, dataset caveats and interview preparation.
