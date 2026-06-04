# RAG PDF Assistant

Chat with your PDFs. A local-first Retrieval-Augmented Generation (RAG) app built with **FastAPI**, **Inngest**, **Qdrant**, **llama-index**, **sentence-transformers**, **OpenRouter**, and **Streamlit**.

Drop in a PDF, the app chunks it, embeds it locally, stores the vectors in Qdrant, and lets you ask natural-language questions answered by an LLM grounded in the PDF's contents — with cited sources, durable workflows, retries, and rate limiting handled by Inngest.

---

## Table of Contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Tech stack — what each piece does and why](#tech-stack--what-each-piece-does-and-why)
- [Project structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Setup](#setup)
- [Running the app](#running-the-app)
- [Environment variables](#environment-variables)
- [Code walkthrough](#code-walkthrough)
- [Tuning knobs](#tuning-knobs)
- [Troubleshooting](#troubleshooting)
- [Future improvements](#future-improvements)

---

## What it does

The application has two flows, both orchestrated as Inngest functions and exposed through FastAPI, then driven by a Streamlit UI:

1. **Ingest** — Upload a PDF. The PDF is parsed, split into overlapping text chunks, embedded into 768-dimensional vectors, and upserted into a Qdrant collection.
2. **Query** — Type a question. The question is embedded, the top-k most similar chunks are retrieved from Qdrant, the chunks plus the question are sent to an LLM via OpenRouter, and the answer is returned with the source documents listed.

Because both flows run as **Inngest functions**, you get observability (the Inngest dev UI shows every event, every step, every retry), durable execution (steps are checkpointed; failures retry without losing progress), and rate limiting (ingest is throttled to 2 PDFs per minute by default).

---

## Architecture

### High-level component diagram

```mermaid
flowchart LR
    User([User])
    UI["Streamlit UI<br/>streamlit_app.py"]
    Inngest["Inngest Dev Server<br/>:8288"]
    API["FastAPI app<br/>main.py :8000"]
    Embed["sentence-transformers<br/>BAAI/bge-base-en-v1.5"]
    Loader["llama-index<br/>PDFReader + SentenceSplitter"]
    Qdrant["Qdrant vector DB<br/>:6333 (Docker)"]
    LLM["OpenRouter LLM<br/>e.g. Gemma / GPT / Claude"]

    User -->|uploads PDF / asks question| UI
    UI -->|client.send Event| Inngest
    Inngest -->|invokes function steps| API
    API --> Loader
    API --> Embed
    API -->|upsert / search vectors| Qdrant
    API -->|chat completion| LLM
    UI -->|GET /v1/events/:id/runs| Inngest
```

### Ingest flow

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant S as Streamlit
    participant I as Inngest Dev Server
    participant F as FastAPI (main.py)
    participant Q as Qdrant

    U->>S: Upload PDF
    S->>S: save_uploaded_pdf -> ./uploads/<name>.pdf
    S->>I: send Event "rag/ingest_pdf"<br/>{pdf_path, source_id}
    I->>F: invoke step "load_and_chunk"
    F->>F: PDFReader + SentenceSplitter<br/>(chunk_size=1000, overlap=200)
    F-->>I: RAGChunkAndSrc (list of chunks)
    I->>F: invoke step "embed_and_upsert"
    F->>F: SentenceTransformer.encode<br/>(normalized, 768-dim)
    F->>Q: upsert points (id, vector, payload)
    F-->>I: RAGUpsertResult (ingested=N)
```

### Query flow

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant S as Streamlit
    participant I as Inngest Dev Server
    participant F as FastAPI (main.py)
    participant Q as Qdrant
    participant L as OpenRouter LLM

    U->>S: Ask question + choose top_k
    S->>I: send Event "rag/query_pdf_ai"<br/>{question, top_k}
    I-->>S: event_id
    S->>I: poll GET /events/{id}/runs (loop)
    I->>F: invoke step "embed_and_search"
    F->>F: embed_text([question])
    F->>Q: query_points(top_k)
    Q-->>F: matching chunks + sources
    F-->>I: RAGSearchResult (context, sources)
    I->>F: invoke step "llm-answer" (ai.openai.Adapter)
    F->>L: chat completion with context+question
    L-->>F: answer
    F-->>I: {answer, sources, num_context}
    I-->>S: run output
    S->>U: render answer + sources
```

---

## Tech stack — what each piece does and why

| Layer | Library / Service | Role in this project |
|---|---|---|
| **Frontend** | [Streamlit](https://streamlit.io/) `>=1.58.0` | Single-file UI for upload + Q&A. Cheapest way to ship a usable, interactive frontend in Python with zero JavaScript. |
| **Backend HTTP** | [FastAPI](https://fastapi.tiangolo.com/) `>=0.136.3` + [Uvicorn](https://www.uvicorn.org/) `>=0.48.0` | Hosts the `/api/inngest` endpoint that Inngest calls back into to execute function steps. |
| **Workflow / orchestration** | [Inngest Python SDK](https://www.inngest.com/docs) `>=0.5.18` + [`inngest-cli`](https://www.npmjs.com/package/inngest-cli) (npx) | Turns ingest + query into durable, observable, retryable workflows. The dev server provides a local UI on :8288. The SDK's `ai.openai.Adapter` makes the LLM call a tracked, retryable Inngest step. |
| **PDF parsing + chunking** | [llama-index-core](https://docs.llamaindex.ai/) `>=0.14.22` + [`llama-index-readers-file`](https://pypi.org/project/llama-index-readers-file/) `>=0.6.0` | `PDFReader` extracts text per page; `SentenceSplitter` makes semantically reasonable, overlapping chunks (chunk_size=1000 chars, overlap=200) so context isn't cut mid-sentence. |
| **Embedding model** | [sentence-transformers](https://www.sbert.net/) `>=5.5.1` (`BAAI/bge-base-en-v1.5`, 768-dim) | Converts text into vectors locally, no external API calls or per-token cost. BGE-base is a strong open-source retrieval model. Embeddings are L2-normalized so cosine distance is well-behaved. |
| **Vector database** | [Qdrant](https://qdrant.tech/) (`qdrant-client>=1.18.0`, server in Docker) | Stores `(id, vector, payload)` tuples. The `payload` keeps the original chunk text and `source_id` so retrieval returns both the matching text and where it came from. Cosine distance is used to match the normalized embeddings. |
| **LLM** | [OpenRouter](https://openrouter.ai/) (called via Inngest's `ai.openai.Adapter`, OpenAI-compatible API) | Lets you swap models (Gemma, Llama, GPT, Claude, etc.) by just changing `OPENROUTER_MODEL` — no code changes. The OpenAI-compatible interface keeps the integration simple. |
| **Validation** | [Pydantic](https://docs.pydantic.dev/) (transitive via FastAPI/Inngest) | All step inputs/outputs are typed via `pydantic.BaseModel` (see [custom_types.py](custom_types.py)). Inngest serializes Pydantic models between steps via `inngest.PydanticSerializer`. |
| **Config** | [python-dotenv](https://pypi.org/project/python-dotenv/) `>=1.2.2` | Loads secrets from `.env` (OpenRouter key, model name, Inngest API base). |
| **Package management** | [uv](https://docs.astral.sh/uv/) (`uv.lock`, `pyproject.toml`) | Fast, reproducible Python env management. Project pins `requires-python = ">=3.14"`. |

---

## Project structure

```
RAG_Project/
├── main.py                # FastAPI app + Inngest functions (ingest, query)
├── streamlit_app.py       # Streamlit UI (upload + ask) -> Inngest events
├── data_loader.py         # PDF loading, chunking, embedding helpers
├── vector_db.py           # Qdrant client wrapper (upsert / search)
├── custom_types.py        # Pydantic models passed between Inngest steps
├── pyproject.toml         # Project metadata + dependencies (uv)
├── uv.lock                # Locked dependency tree
├── .env                   # OPENROUTER_API_KEY etc. (not committed)
├── uploads/               # PDFs saved by the Streamlit uploader (created at runtime)
├── qdrant_storage/        # Persistent volume mounted into Qdrant container
└── README.md
```

---

## Prerequisites

You need all of the following installed on your machine:

- **Python 3.14+** (matches `pyproject.toml`'s `requires-python = ">=3.14"`).
- **[uv](https://docs.astral.sh/uv/getting-started/installation/)** — project + dependency manager.
- **[Docker Desktop](https://www.docker.com/products/docker-desktop/)** — runs Qdrant locally.
- **[Node.js + npm](https://nodejs.org/)** — only needed because the Inngest dev server is run via `npx inngest-cli@latest`.
- **An [OpenRouter](https://openrouter.ai/) API key** (free tier works for the Gemma free model).

> First-run note: `sentence-transformers` will download the `BAAI/bge-base-en-v1.5` model (~440 MB) into your Hugging Face cache the first time `embed_text` is called. This is a one-time cost.

---

## Setup

### 1. Clone and enter the project

```bash
git clone <your-repo-url> RAG_Project
cd RAG_Project
```

### 2. Install Python dependencies with uv

```bash
uv sync
```

This creates `.venv/` and installs everything from `uv.lock` reproducibly.

### 3. Create your `.env`

Create a file named `.env` in the project root:

```bash
# Required: get one at https://openrouter.ai/keys
OPENROUTER_API_KEY=sk-or-v1-...

# Recommended: pick a model that exists on OpenRouter.
# The hardcoded default in main.py ("google/gemma-4-31b-it:free") does NOT exist;
# always set this explicitly. Good free options:
OPENROUTER_MODEL=google/gemma-3-27b-it:free
# Or paid models, e.g. openai/gpt-4o-mini, anthropic/claude-3.5-sonnet

# Optional: where Streamlit polls Inngest for run output.
# Default matches the local dev server below.
INNGEST_API_BASE=http://127.0.0.1:8288/v1
```

### 4. Start Qdrant in Docker

First time only (creates the container with a persistent volume):

```bash
docker run -d --name qdrantRagDb \
  -p 6333:6333 \
  -p 6334:6334 \
  -v "$(pwd)/qdrant_storage:/qdrant/storage" \
  qdrant/qdrant
```

On every subsequent boot just start the existing container:

```bash
docker start qdrantRagDb
```

Verify Qdrant is up: <http://localhost:6333/dashboard>.

---

## Running the app

You need **four** processes running simultaneously, in **four separate terminals**, in roughly this order:

### Terminal 1 — Qdrant (one-time per session)

```bash
docker start qdrantRagDb
```

### Terminal 2 — FastAPI backend

```bash
uv run uvicorn main:app --reload --port 8000
```

This serves the Inngest endpoint at `http://127.0.0.1:8000/api/inngest`. While it's idle, it just heart-beats with the dev server every 5 seconds — that's normal.

### Terminal 3 — Inngest dev server

```bash
npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest --no-discovery
```

- `dev` boots a local-only Inngest server on **:8288** with a UI you can open in a browser.
- `-u` registers your FastAPI app's Inngest endpoint.
- `--no-discovery` stops it from probing other ports for stray Inngest apps.

Open the Inngest UI: <http://127.0.0.1:8288>.

### Terminal 4 — Streamlit UI

```bash
uv run streamlit run streamlit_app.py
```

Open the printed URL (default <http://localhost:8501>) and start uploading PDFs / asking questions.

---

## Environment variables

| Variable | Required | Default (in code) | Notes |
|---|---|---|---|
| `OPENROUTER_API_KEY` | yes | — | Read in [main.py](main.py) line 74. Get one at <https://openrouter.ai/keys>. |
| `OPENROUTER_MODEL` | recommended | `google/gemma-4-31b-it:free` (broken default; override it) | Read in [main.py](main.py) line 76. Any OpenRouter model id works. |
| `INNGEST_API_BASE` | no | `http://127.0.0.1:8288/v1` | Read in [streamlit_app.py](streamlit_app.py) line 77. Where Streamlit polls the dev server's REST API for run output. |

---

## Code walkthrough

### [main.py](main.py) — FastAPI + Inngest functions

- **Inngest client** is created with a Pydantic serializer so step inputs/outputs are validated typed payloads:

```16:21:main.py
inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer(),
)
```

- **`rag_ingest_pdf`** runs in two checkpointed steps:
  - `load_and_chunk` — reads the PDF off disk, chunks it (returns `RAGChunkAndSrc`).
  - `embed_and_upsert` — embeds chunks, generates deterministic UUIDs (`uuid5` over `source_id:i` — so re-ingesting the same PDF *replaces* its chunks rather than duplicating them), and writes to Qdrant.
  - Throttled to 2 invocations per minute via `inngest.Throttle(limit=2, period=...)`.

- **`rag_query_pdf_ai`** also runs in steps:
  - `embed_and_search` — embeds the question and fetches the top-k chunks from Qdrant.
  - `llm-answer` — Inngest's `ctx.step.ai.infer` calls the LLM through the OpenAI-compatible adapter, pointed at OpenRouter. Because it's a tracked step, the call is observable in the Inngest UI and retried on transient failures.

- **FastAPI mount** at the bottom registers both functions on `/api/inngest`:

```97:100:main.py
app = FastAPI()


inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf, rag_query_pdf_ai])
```

### [streamlit_app.py](streamlit_app.py) — UI + event sender + run poller

Three responsibilities, in order:

1. **Save uploaded PDF + send `rag/ingest_pdf` event.** The PDF is written under `./uploads/`, then an Inngest event is sent fire-and-forget. The user just sees a success toast.
2. **Send `rag/query_pdf_ai` event** with the question and `top_k`. `client.send(...)` returns the new event id.
3. **Poll Inngest's REST API** at `GET /v1/events/{event_id}/runs` until the function run hits `Completed` (or any of the success aliases), then render the `answer` and `sources` from the run output.

Why polling instead of websockets? The Inngest dev server doesn't push a result back to the sender — the function output lives behind the run-status REST API. Polling every 500ms with a 120s timeout is plenty for local dev.

### [data_loader.py](data_loader.py) — chunking + embedding

- **PDF parsing** uses llama-index's `PDFReader`, which returns one document per page.
- **Chunking** uses `SentenceSplitter(chunk_size=1000, chunk_overlap=200)`. Sentence-aware so chunks don't get cut mid-thought, and the 200-char overlap helps if a question spans a chunk boundary.
- **Embedding** uses `BAAI/bge-base-en-v1.5` via `sentence-transformers`, lazily loaded on first call so module import stays fast. Embeddings are normalized so Qdrant's cosine distance is reduced to a dot product on unit vectors.

### [vector_db.py](vector_db.py) — Qdrant wrapper

- `__init__` creates the `docs` collection on first run with `dim=768` and `Distance.COSINE`. Idempotent — `collection_exists` guards against recreation.
- `upsert` packs `(id, vector, payload={"source", "text"})` into `PointStruct`s and writes them in one call.
- `search` runs `query_points` and unpacks each match's payload back into `{context: [text...], sources: [unique source ids...]}`. The `set` for sources removes duplicates when multiple chunks come from the same PDF.

### [custom_types.py](custom_types.py) — Pydantic step payloads

Defines four typed models exchanged between Inngest steps:

- `RAGChunkAndSrc` — `(chunks, source_id)` passed from `load_and_chunk` to `embed_and_upsert`.
- `RAGUpsertResult` — `(ingested: int)` returned by the ingest function.
- `RAGSearchResult` — `(context, sources)` passed from search to LLM step.
- `RAGQueryResult` — full final response (currently constructed inline rather than via this model).

---

## Tuning knobs

| Knob | Where | Effect |
|---|---|---|
| `top_k` | UI (per query) — see [streamlit_app.py](streamlit_app.py) line 124 | Number of chunks retrieved as context. Higher = more recall but more noise/cost. Default 5. |
| `chunk_size` / `chunk_overlap` | [data_loader.py](data_loader.py) line 8 | Granularity of chunks. Smaller chunks = more precise retrieval, more chunks per PDF. Larger = more context per chunk, fewer points. |
| `EMBED_MODEL` / `EMBED_DIM` | [data_loader.py](data_loader.py) lines 5-6 | Embedding model. If you swap models, also update `dim` in [vector_db.py](vector_db.py) and *delete the old Qdrant collection* (different model = incompatible vector space). |
| `Throttle(limit, period)` | [main.py](main.py) lines 26-28 | Max ingest invocations per window. Currently 2/minute. |
| `model` | [main.py](main.py) line 76 / `OPENROUTER_MODEL` env | Which LLM answers your questions. |
| `max_tokens` / `temperature` | [main.py](main.py) lines 83-84 | LLM generation params. `temperature=0.2` keeps answers grounded; raise for more creative summaries. |

---

## Troubleshooting

**`docker: failed to connect to the docker API`**
Docker Desktop isn't running. `open -a Docker` and wait ~15 seconds for the whale icon to settle.

**`Conflict. The container name "/qdrantRagDb" is already in use`**
You ran `docker run` twice. After the first run, always use `docker start qdrantRagDb`. To start over: `docker stop qdrantRagDb && docker rm qdrantRagDb`, then `docker run …`.

**`inngest._internal.errors.FunctionConfigInvalidError: limit: Field required`**
The Python Inngest SDK's `Throttle` field is `limit`, not `count`. Already fixed in this repo, but watch for it if you copy-paste old snippets.

**Streamlit hangs on "Sending event and generating answer..."**
Check that all four processes are up:
1. Qdrant: `docker ps` — should show `qdrantRagDb`.
2. FastAPI: `curl http://127.0.0.1:8000/api/inngest` — should return some JSON.
3. Inngest dev: open <http://127.0.0.1:8288> — should load.
4. Streamlit: should be running on :8501.

You can also watch the Inngest UI to see if the function actually started; if it did and is stuck on the LLM step, your `OPENROUTER_API_KEY` or `OPENROUTER_MODEL` is probably wrong.

**Streamlit error: `File does not exist: .streamlit_app.py`**
You used a Windows-style path separator on macOS/Linux. Use `streamlit run streamlit_app.py` or `streamlit run ./streamlit_app.py` (forward slash, not backslash).

**Embeddings model takes forever the first time**
Expected. `BAAI/bge-base-en-v1.5` is ~440 MB and is downloaded once into your Hugging Face cache (`~/.cache/huggingface/`). Subsequent loads are seconds.

**LLM answer is "I don't know" / clearly missing info**
Increase `top_k` in the UI, or shrink `chunk_size` in [data_loader.py](data_loader.py) so each chunk is more focused (and re-ingest the PDF).

---

## Future improvements

- Multi-PDF management UI (list / delete / re-ingest specific sources).
- Streaming answers token-by-token instead of waiting for the full LLM response.
- Reranker step (e.g. `bge-reranker`) between Qdrant retrieval and the LLM for better precision at low `top_k`.
- Hybrid search (BM25 + dense vectors) via Qdrant's full-text index.
- Per-source `top_k` filtering so you can scope a question to one PDF.
- Replace the polling loop with an Inngest webhook callback once the dev server gains a push API.
- Dockerfile + `docker-compose.yml` to bring up Qdrant + FastAPI + Streamlit + Inngest with one command.
