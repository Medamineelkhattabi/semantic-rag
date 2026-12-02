# RAG Intelligence Lab

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![React 18](https://img.shields.io/badge/react-18-61dafb.svg)](https://react.dev/)
[![Semantica 0.6.5](https://img.shields.io/badge/semantica-0.6.5-8b5cf6.svg)](https://github.com/semantica-agi/semantica)
[![CI](https://github.com/Medamineelkhattabi/semantic-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Medamineelkhattabi/semantic-rag/actions/workflows/ci.yml)

An interactive lab that runs **Basic RAG** and **Semantic (graph) RAG** side by side
on the same corpus, with the same embedding model, answer model and instructions.

It is a demonstration on a small synthetic corpus, not a benchmark result. The two
sides differ in how they retrieve, and also in how much context they send: the graph
side usually sends about twice as much. See [Comparison limits](#comparison-limits).

> **Basic RAG asks:** "Which text is most similar to my question?"
> **Semantic RAG asks:** "Which entities, facts and relationships are relevant to my question?"

The graph side calls [**Semantica**](https://github.com/semantica-agi/semantica)
(v0.6.5) for its provider layer and some graph functions. See
[How Semantica is used](#how-semantica-is-used).

---

**[Quick start](#quick-start-on-windows)** ·
**[Docker](#run-with-docker)** ·
**[Using it](#using-the-application)** ·
**[Results](#results)** ·
**[Reproduce](#reproduce-the-evaluation)** ·
**[Architecture](#architecture)** ·
**[Metrics](#metrics)** ·
**[API](#api)** ·
**[Configuration](#configuration)** ·
**[Limitations](#limitations)**

---

## Quick start on Windows

You need **Python 3.12**, **Node.js 22 or later** (tested with 24) and an
OpenAI-compatible chat endpoint for extraction and answers, for example Ollama,
LM Studio, vLLM or a hosted provider (check its current terms and prices). To try the
application with no model at all, see
[Try it without a model](#try-it-without-a-model).

All commands are for PowerShell, run from the repository folder. They call the virtual
environment's Python directly, so nothing has to be activated.

### 1. Install

```powershell
py -3.12 -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt -c backend\constraints.txt
```

This installs about 1.9 GB, mostly PyTorch and other dependencies of Semantica. It
took about 13 minutes on the machine used for testing.

```powershell
npm.cmd --prefix frontend ci
```

### 2. Configure

```powershell
Copy-Item .env.example .env
```

Edit `.env`: set `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` and
`LLM_EXTRACTION_MODEL`. If your endpoint serves no embeddings, set
`EMBEDDING_PROVIDER=local`: a small embedding model is then downloaded once (about
70 MB) into `backend\cache\models` and runs on your machine.

### 3. Start the backend

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --port 8000
```

### 4. Start the interface, in a second terminal

```powershell
npm.cmd --prefix frontend run dev
```

Open **http://127.0.0.1:5173**.

**If port 8000 is taken** (`error while attempting to bind`), start the backend with
`--port 8765`, and in the interface's terminal set this before `npm.cmd`:

```powershell
$env:VITE_API_TARGET = 'http://127.0.0.1:8765'
```

### macOS and Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
# Linux: install the tested CPU build of PyTorch first, to avoid several GB of GPU
# libraries.
pip install "$(grep '^torch==' backend/constraints.txt)" --no-deps \
  --index-url https://download.pytorch.org/whl/cpu
pip install -r backend/requirements.txt -c backend/constraints.txt
cp .env.example .env                       # then edit it
uvicorn app.main:app --app-dir backend --port 8000
```

```bash
cd frontend && npm ci && npm run dev
```

### Try it without a model

`scripts/fixture_model_server.py` stands in for a model server so every screen and
route can be exercised. **It is not a language model**: extraction comes from a
hand-written graph, "answers" repeat the start of the retrieved context, and the
application labels everything `TEST FIXTURE`. Its numbers say nothing about either
method.

Terminal 1:

```powershell
.\.venv\Scripts\python.exe scripts\fixture_model_server.py --port 8766
```

Terminal 2 (environment variables override `.env`):

```powershell
$env:LLM_BASE_URL = 'http://127.0.0.1:8766/v1'; $env:LLM_MODEL = 'test-fixture-model'; $env:LLM_EXTRACTION_MODEL = 'test-fixture-model'; $env:EMBEDDING_PROVIDER = 'local'
```

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --port 8000
```

Then start the interface as above. With `EMBEDDING_MODEL=test-fixture-embedding` and
`EMBEDDING_PROVIDER=api` instead, nothing is downloaded at all.

---

## Run with Docker

```bash
docker compose up --build
```

Open **http://localhost:5173**. A `.env` file is read if there is one.

- Inside Docker, `localhost` is the container. For a model server on your own machine
  use `LLM_BASE_URL=http://host.docker.internal:11434/v1`.
- The ports are published on `127.0.0.1` only, because the API has no authentication.
  Change them with `BACKEND_PORT` and `FRONTEND_PORT`, for example in PowerShell:
  `$env:BACKEND_PORT = '8765'; docker compose up --build`.
- The cache volume `rag-cache` keeps extractions, embeddings and the downloaded
  embedding model. `docker compose down -v` deletes it.

---

## Using the application

| Tab | What you can do |
|---|---|
| **Compare** | Ask one question. Both answers, retrieved chunks, graph facts, a candidate graph path and the exact context sent are shown. If one side fails, the other is still shown. |
| **Knowledge Graph** | Browse the extracted entities and relationships. |
| **Benchmark** | Run all 15 questions or a selection. Progress is shown and the run can be cancelled. Failed runs can be retried without repeating the successful ones. Results download as JSON. |
| **Dataset** | Read the documents both pipelines ingest, and rebuild after editing them. |

### First start, outages and recovery

The first start asks the model to extract each document (one call per document) and
caches successful results under `backend/cache/`. Later starts reuse them.

Settings, including `.env`, are read when the backend starts: **restart it** after
changing them. The rebuild and retry buttons are for problems outside the
configuration, such as a model server that was down.

| Situation | What happens | What to do |
|---|---|---|
| Extraction fails for some documents on the first build | A regex extractor fills in, the interface shows a warning with the first error, and benchmark results carry it | Fix the model, then **Rebuild pipelines** |
| The first build fails (for example no embeddings) | State `error`, with the reason | Fix the cause, then **Retry build** |
| A rebuild fails, or would produce a worse graph (more fallback documents, or empty) | The previous pipelines keep answering, with the reason shown | Fix the cause and rebuild |
| A model call fails or returns nothing | Shown as a failure, never as a score of zero | Retry |
| 6 benchmark runs fail in a row | The benchmark stops and says so | Fix the model, then **Retry failed runs** |

Fallback extractions are never cached. With `ALLOW_EXTRACTION_FALLBACK=false` the
build fails instead of using the regex extractor.

After editing the documents, press **Rebuild from documents** in the Dataset tab. To
use another folder of UTF-8 Markdown files, set `DOCUMENTS_DIR` and restart the
backend. The ontology, prompts and benchmark questions are written for the bundled
corpus; questions whose documents are absent are reported as not run.

---

## Screenshots

These show an **earlier version** of the interface, from one run with
`openai/gpt-oss-20b`. Several labels in them have since been corrected, and they are
not evidence of performance.

![Side by side comparison](images/01-compare-answers.png)

![Graph chain panel](images/02-why-semantic-rag.png)

![Knowledge graph with a highlighted path](images/03-knowledge-graph-path.png)

![Context inspector](images/04-context-inspector.png)

---

## Results

All results use 12 synthetic documents (about 36,800 characters) and 15 questions
written for them. One question moves an average by up to 0.067. Nothing here shows
how either method performs on other data.

### Reproducible: retrieval only, no language model

Produced by `python scripts/retrieval_eval.py` with `BAAI/bge-small-en-v1.5`
embeddings (measured 2026-12-01 with Python 3.12; Linux and Windows gave the same
table).

The graph rows use a **hand-written reference graph** of the relations the corpus
states (`scripts/reference_graph.py`), not a graph extracted by a model. They are a
best case for graph retrieval.

| Retriever | Precision | Recall | F1 | MRR | Coverage | Context characters | Documents |
|---|--:|--:|--:|--:|--:|--:|--:|
| Basic, `top_k=3` | 0.622 | 0.603 | 0.555 | 0.822 | 0.628 | 2,027 | 2.1 |
| Basic, `top_k=5` (default) | 0.534 | 0.730 | 0.558 | 0.822 | 0.806 | 3,387 | 3.0 |
| Basic, `top_k=10` | 0.376 | 0.809 | 0.489 | 0.822 | 0.861 | 6,816 | 4.9 |
| Basic, `top_k=15` | 0.303 | 0.869 | 0.427 | 0.822 | 0.861 | 10,264 | 6.7 |
| Reference graph, 1 hop | 0.453 | 0.803 | 0.543 | 0.867 | 0.700 | 3,998 | 3.9 |
| Reference graph, 3 hops | 0.381 | 0.947 | 0.506 | 0.867 | 0.850 | 5,924 | 6.2 |
| Reference graph, 5 hops (default) | 0.370 | 1.000 | 0.506 | 0.817 | 0.956 | 7,585 | 7.1 |
| Whole corpus, no retrieval | 0.217 | 1.000 | 0.339 | 0.697 | 1.000 | 36,763 | 12.0 |

What this does and does not show:

- At the default settings the graph side gets about 2.2 times as much context, so the
  two default rows are not like for like. There the graph leads on recall and
  coverage; Basic RAG leads on precision, F1 and MRR.
- At closer budgets the result is mixed. The 3-hop graph (5,924 characters) against
  `top_k=10` (6,816) has higher recall (0.947 against 0.809) and MRR, but lower
  coverage (0.850 against 0.861).
- The 1-hop graph (3,998 characters) against `top_k=5` (3,387) has higher recall
  (0.803 against 0.730) and MRR, but lower precision, F1 and coverage (0.700 against
  0.806), despite its slightly larger context.
- The whole corpus fits in the context window of many current models, so this corpus
  cannot show that retrieval is needed at all.
- Extraction quality, answer quality, latency and cost are not measured here.

### One run with a language model (2026-12-02)

A single run of the backend as committed in `da28c20` (the response charset header
described below was added afterwards) on 15 questions, with Groq's OpenAI-compatible
endpoint: answers by
`openai/gpt-oss-20b`, extraction by `openai/gpt-oss-120b`, embeddings
`local:BAAI/bge-small-en-v1.5`, `TOP_K=5`, `GRAPH_MAX_HOPS=5`, temperature 0.
Extraction used the model for all 12 documents (no fallback) and produced 40
entities and 48 relationships. All 48 relations of the reference graph were
recovered; 8 of them use a shorter supplier name ("Cygnus Aerospace" rather than
"Cygnus Aerospace Ltd"), as the extraction prompt asks. No run failed, so all 15
questions are compared. The output is
[`benchmarks/2026-12-02-groq-gpt-oss.json`](benchmarks/2026-12-02-groq-gpt-oss.json).
Its answer texts were repaired after capture: Windows PowerShell 5.1 had read the
reply as ISO-8859-1 and garbled non-breaking hyphens. The backend scored the answers
before that, and scoring the repaired texts again reproduces every stored score and
missed point. The backend now declares UTF-8, so the saved copy no longer needs this.

| Metric | Basic RAG | Semantic RAG |
|---|---|---|
| Answer correctness | 0.639 | 0.889 |
| Recall | 0.730 | 1.000 |
| Context coverage | 0.806 | 0.956 |
| Precision | 0.534 | 0.324 |
| MRR | 0.822 | 0.817 |
| F1 | 0.558 | 0.460 |
| Mean context size (characters) | 3,387 | 7,666 |
| Mean latency | 9.8 s | 19.5 s |

| Hops (as labelled) | Questions | Basic correctness | Semantic correctness |
|---|---|---|---|
| 1 | 5 | 1.00 | 1.00 |
| 2 | 3 | 0.67 | 1.00 |
| 3 | 2 | 0.54 | 1.00 |
| 4 | 4 | 0.21 | 0.67 |
| 5 | 1 | 0.67 | 0.67 |

Do not read this as a measured advantage:

- It is one run of one model through a shared gateway, and a reasoning model is not
  fully repeatable even at temperature 0. Latency depends on the gateway's limits.
- The graph side sent 2.3 times as much context.
- "Answer correctness" checks that expected strings appear. Wrong or extra content is
  not penalised: pasting the whole corpus as an answer scores 1.0 on every question.
- Questions Q06 and Q08 (labelled 2 hops) and Q11 (the only 5-hop question) can be
  answered from a single document.
- Groups of 1 to 5 questions are too small to compare, and one question moves an
  average by up to 0.067. On Q14 the graph side scored 0.00 against 0.33.

---

## Reproduce the evaluation

Run these from the repository root after installing (on macOS or Linux, use `python`
and `npm`).

**1. Tests.** No model, API key or network is needed.

```powershell
.\.venv\Scripts\python.exe -m pytest -c backend\pytest.ini backend
```

```powershell
npm.cmd --prefix frontend test
```

**2. Retrieval only.** No language model; the embedding model is downloaded once.

```powershell
.\.venv\Scripts\python.exe scripts\retrieval_eval.py
```

It should print the retrieval table above.

**3. Full comparison with a model.** Start the application, open **Benchmark**, run
it and press **Download JSON**. Or, from PowerShell with the backend running:

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/benchmark/run --max-time 3600 -o benchmark-run.json
```

This makes 30 answer calls, in addition to extraction. Before comparing numbers,
check in the file:

- `meta.warnings` is empty (no fallback graph, not the test fixture);
- `meta.excluded` is empty, or the averages cover fewer questions (see
  [Aggregation](#aggregation)); only compare runs with the same
  `meta.comparedQuestionIds`;
- `meta.run` records the models, settings, corpus checksum and extraction methods.
  Record the code commit with it.

Results depend on the model and provider.

---

## What it demonstrates

The corpus is a synthetic enterprise dataset for a fictional aerospace company.
It contains this multi-hop chain:

```
Project Phoenix ──uses──▶ C-17 ──supplied_by──▶ Alpha Precision Systems
                              ──governed_by──▶ C-2048 ──has_risk──▶ R-17
```

Each of those four relations is stated in a different register: the portfolio gives
`Phoenix → C-17` without naming the supplier, the component register gives
`C-17 → Alpha` without naming the project, and so on. A test
(`test_chain_is_split_across_documents`) checks this for those four documents. It
does not check the other eight, several of which mention the same names, and it covers
this one chain only.

The headline question (Q10):

> *"Which supplier is responsible for the inertial navigation component used by
> Project Phoenix, what contract governs that relationship, and what risk is
> associated with that supplier?"*

Chunk similarity search has no explicit step that follows a relationship from one
document to the next; graph traversal does.

---

## Architecture

```
                        ┌──────────────────────────────┐
                        │   12 markdown documents      │
                        └───────────┬──────────────────┘
                    ┌───────────────┴───────────────┐
                    ▼                               ▼
      ┌───────────────────────────┐   ┌─────────────────────────────────┐
      │  BASIC RAG                │   │  SEMANTIC RAG                   │
      │  paragraph chunking       │   │  model extraction (regex backup)│
      │  shared embedder          │   │  → ontology check + provenance  │
      │  FAISS inner product      │   │  → merged graph                 │
      │  top-K chunks             │   │  → entity linking               │
      │                           │   │  → neighbourhood + paths        │
      │                           │   │  → up to 10 source sections     │
      └────────────┬──────────────┘   └───────────────┬─────────────────┘
                   └──────────────┬──────────────────┘
                                  ▼
               same model, system prompt and instruction
                                  ▼
                     answer + metrics + graph path
```

Graph retrieval, step by step:

1. **Entity linking.** Identifiers and names in the question are matched as whole
   terms (`C-31` does not match `C-3120`). Embedding similarity is used only when the
   question names nothing.
2. **Target types.** Keyword hints decide which entity types the question asks about.
3. **Traversal.** A neighbourhood of up to `GRAPH_MAX_HOPS` is collected and candidate
   paths are ranked.
4. **Context.** The prompt holds up to four chains, up to 40 entities, **all** facts
   in the neighbourhood and up to 10 source sections.

The path highlighted in the interface is chosen **after** the answer, as the candidate
whose entities the answer names most. The ontology, identifier patterns, type hints
and prompts are written for this corpus.

### Layout

```
backend/
  app/
    main.py                   FastAPI routes and error responses
    service.py                builds, rebuilds, comparison, serialisation
    jobs.py                   background benchmark jobs
    prompting.py              the prompt both pipelines send
    config.py                 settings and their validation
    llm.py                    OpenAI-compatible chat client
    embeddings.py             API or local embeddings, cached on disk
    matching.py               whole-term matching for identifiers and names
    dataset/                  document loader, 15 questions with ground truth
    basic_rag/pipeline.py     chunk → embed → search → top-K → model
    semantic_rag/             Semantica provider, ontology, extraction, graph, retrieval
    evaluation/               metrics and the benchmark runner
  data/documents/             the corpus
  tests/                      offline tests
  constraints.txt             tested dependency versions
frontend/src/                 React + TypeScript + Tailwind + React Flow
scripts/
  retrieval_eval.py           retrieval-only evaluation
  reference_graph.py          hand-written graph of the corpus
  fixture_model_server.py     stand-in model server for testing
```

---

## How Semantica is used

| Concern | Semantica 0.6.5 API | Note |
|---|---|---|
| Model provider | `semantic_extract.OpenAIProvider`, `ProviderRegistry`, `create_provider` | Used for extraction |
| Extraction call | `provider.generate_structured(...)` | Used for extraction |
| Graph assembly | `kg.GraphBuilder(...).build({entities, relationships})` | Entity merging and conflict resolution are **switched off**; merging is done in `graph.py` |
| Graph type | `kg.KnowledgeGraph` | Constructed, but retrieval does not read it |
| Path search | `kg.PathFinder.find_shortest_path(...)` | NetworkX is the fallback |

Semantica brings a large dependency tree, including PyTorch. Its progress bars are
switched off; set `SEMANTICA_DISABLE_PROGRESS=0` to see them.

**One extension.** `OpenAIProvider` accepts a custom `base_url`, but its
`_init_client()` forwards only `api_key` and `base_url` to the OpenAI SDK, so it
cannot attach custom headers. `app/semantic_rag/provider.py` subclasses it, overrides
client construction to add `default_headers` (for Cloudflare Access), and registers
the subclass through `ProviderRegistry`.

### Chat and embeddings are configured separately

Some chat APIs serve no embedding model, so the embedding backend is configured on its
own:

```
EMBEDDING_PROVIDER=local     # fastembed, in-process, no API key
EMBEDDING_PROVIDER=api       # any OpenAI-compatible /v1/embeddings
EMBEDDING_BASE_URL=...       # optional: different provider than chat
```

Both sides use whichever embedder is configured.

### Two gateway problems worth knowing

**A blocked User-Agent.** Some gateways reject `User-Agent: OpenAI/Python x.y.z` with a
403. Extraction then falls back to the regex extractor, which the interface reports.
`LLM_USER_AGENT` overrides the header on every client.

**Bursts rejected.** Shared gateways can answer `429` or `503` to many calls in a row.
The chat and embedding clients retry according to `LLM_MAX_RETRIES` and
`LLM_RETRY_BASE_DELAY`. The extraction client uses the OpenAI SDK's own back-off and
reads only `LLM_MAX_RETRIES`.

---

## Comparison limits

Shared by both sides: the corpus, the embedder, the model client and model, the
temperature, the system prompt, the instruction after the question, and the scoring
functions. Five single-hop questions are included.

Not shared:

- **Context budget.** There is no common limit. The graph side sends every retrieved
  fact, so its context grows with the graph. The benchmark reports the mean context
  size of each side.
- **Tuning.** The graph side relies on an ontology, hints and path ranking written for
  this corpus.
- **Latency.** The two sides run one after the other against the same gateway, so
  load on the gateway affects the comparison.

---

## Metrics

Computed at run time from the ground truth in `dataset/benchmark.py`.

| Metric | Definition |
|---|---|
| **Precision** | `\|retrieved ∩ relevant\| / \|retrieved\|` over source documents |
| **Recall** | `\|retrieved ∩ relevant\| / \|relevant\|` |
| **F1** | harmonic mean of the two |
| **MRR** | `1 / rank` of the first relevant document in the ranked list |
| **Context coverage** | share of expected facts whose text appears in the context |
| **Answer correctness** | share of expected facts whose text appears in the answer |
| **Context size** | characters of retrieved context |
| **Latency** | measured per stage (retrieval / generation / total) |

Each expected fact has accepted spellings. Identifiers must match whole; other
spellings match as substrings. A missing fact lowers the score, but **wrong or extra
content does not**.

### Aggregation

Both pipelines are always averaged over the **same questions**.

1. A question is *compared* only if both pipelines produced a result for it. A run
   that raised an error, returned an empty answer, was cancelled or was not run has no
   result.
2. A question without a result on either side is left out of **both** sides' averages,
   including its retrieval and latency figures. It is not scored as zero.
3. Each metric is the unweighted mean over the compared questions, rounded to four
   decimals. F1 is the mean of the per-question F1 values. `byHops` and
   `byDifficulty` use the same compared questions, grouped.

| Field | Meaning |
|---|---|
| `summary.<side>.questions` | questions averaged; equal for both sides |
| `summary.<side>.errored` | questions this side has no result for |
| `summary.<side>.excluded` | questions left out of both averages |
| `meta.comparedQuestionIds` | the questions behind the averages |
| `meta.excluded` | each question left out, with the side or sides without a result |
| `meta.cancelled`, `meta.stopped` | the run ended early |
| `meta.reused` | results carried over by a retry; their latencies come from the earlier run |
| `questions[]` | every selected question, with each side's result or `error` |

**A metric without a result is `null`**, in a failed run and in a summary or group
with nothing to compare. An answer cut off at the model's token limit is scored and
marked `truncated`.

Excluding failed questions keeps the comparison paired, but the remaining questions
may be easier or harder than the full set, so report how many were excluded.

---

## API

Interactive documentation is served at `/docs` on the backend.

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/api/health` | service version, and whether the model gateway answers and lists the model |
| `GET` | `/api/status` | build state, stage, warnings and statistics |
| `POST` | `/api/build` | build if needed; `{"force": true}` rebuilds a ready engine |
| `GET` | `/api/config` | the settings in use (no credentials) |
| `GET` | `/api/dataset`, `/api/dataset/{id}` | documents |
| `GET` | `/api/benchmark/questions` | questions and ground truth |
| `POST` | `/api/compare` | `{"question": "..."}`, 3 to 1,000 characters |
| `GET` | `/api/graph` | the knowledge graph |
| `POST` | `/api/benchmark/run` | run a benchmark and answer when it ends |
| `POST` | `/api/benchmark/jobs` | start a benchmark in the background (`202`) |
| `GET` | `/api/benchmark/jobs`, `/api/benchmark/jobs/{id}` | progress, and the result when finished |
| `POST` | `/api/benchmark/jobs/{id}/cancel` | stop after the current model call |
| `POST` | `/api/benchmark/jobs/{id}/retry` | run only the failed runs again (`202`) |

In `/api/compare`, a side that failed is `null` and `errors.basic` or
`errors.semantic` says why.

| Status | Meaning |
|---|---|
| `404` | unknown document or job |
| `409` | a benchmark is already running, or there is nothing to retry, or the engine changed since the run being retried |
| `422` | invalid input; nothing ran |
| `503` | the engine is not ready, or both pipelines failed |

One benchmark runs at a time. Jobs are kept in memory (the last 20) and are lost when
the backend stops.

### Selecting benchmark questions

Applies to `/api/benchmark/run` and `/api/benchmark/jobs`.

| Request | Result |
|---|---|
| empty body, `null`, `{}` or `{"questionIds": null}` | the whole benchmark |
| `{"questionIds": ["Q10", "Q01"]}` | those questions, each once, in benchmark order |
| `{"questionIds": []}` | `422`, nothing runs |
| any unknown ID (IDs are case-sensitive) | `422` naming it, nothing runs |
| an unknown field, invalid JSON, a list, number or string, or a body declared as another content type | `422`, nothing runs |
| any query parameter in the URL | `422`, nothing runs |

`question_ids` is accepted as a spelling of `questionIds`. Send
`Content-Type: application/json`: without that header, FastAPI 0.165.0 refuses a
non-empty body, while 0.115.0 reads it as JSON and applies the rules above.

There is **no authentication**, CORS allows any origin by default, and error responses
include exception messages (configured credentials are redacted from them).
`/api/compare` and the benchmark routes spend model calls. Do not expose the API to
untrusted networks.

---

## Configuration

Set in `.env` or the environment. Invalid values stop the backend at start-up with
the name of the setting.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible base URL |
| `LLM_API_KEY` | placeholder | key sent to that endpoint |
| `LLM_MODEL` | `qwen3-coder:30b` | answer model, used by both pipelines |
| `LLM_EXTRACTION_MODEL` | `qwen3-coder:30b` | extraction model (ingest only) |
| `LLM_MAX_TOKENS` | `2000` | answer length limit |
| `LLM_TIMEOUT` | `180` | seconds per model call |
| `LLM_MAX_RETRIES` | `5` | retries on 408, 409, 425, 429, 500, 502, 503, 504 and connection errors |
| `EMBEDDING_PROVIDER` | `api` | `api` or `local` |
| `EMBEDDING_MODEL` | `bge-m3:latest` | embedding model when the provider is `api` |
| `LOCAL_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | embedding model when the provider is `local` |
| `FASTEMBED_CACHE_DIR` | `<CACHE_DIR>/models` | where the local model is stored |
| `CF_ACCESS_CLIENT_ID` / `_SECRET` | none | Cloudflare Access service token |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `700` / `120` | Basic RAG chunking (characters) |
| `TOP_K` | `5` | chunks retrieved by Basic RAG |
| `GRAPH_MAX_HOPS` | `5` | graph expansion depth |
| `ENTITY_LINK_THRESHOLD` | `0.45` | cosine floor for embedding-based linking |
| `BENCHMARK_MAX_CONSECUTIVE_FAILURES` | `6` | stop a benchmark after this many failures in a row; `0` disables |
| `ALLOW_EXTRACTION_FALLBACK` | `true` | use the regex extractor when extraction fails |
| `DOCUMENTS_DIR` / `CACHE_DIR` | `backend/data/documents` / `backend/cache` | corpus and cache folders |
| `CORS_ORIGINS` | `*` | allowed browser origins, comma separated |

### Choosing a model

Hosted free tiers limit tokens per minute (8,000 for both Groq models in the run
above, with 1,000 requests a day). The chat client waits as long as a `Retry-After`
header asks, up to 90 seconds, so such limits slow a run down instead of failing it.

On a machine without a GPU, local answers can take minutes: raise `LLM_TIMEOUT`.
Check that the server's context window fits the prompts, which on the bundled corpus
reach about 10,000 characters of retrieved context; a server that silently truncates
long prompts will skew the comparison.

Prefer a model that returns clean JSON. Some reasoning-tuned models on some gateways
put the visible answer in a non-standard `reasoning` field and leave `content` empty;
`llm.py` falls back to that field unless the reply was cut off, but extraction works
best with a model that emits unfenced JSON.

---

## Tests

443 backend tests and 49 frontend tests passed on 2026-12-02, on Windows 11
(Python 3.12, Node 24) and on Linux (Python 3.12 with networking disabled; Node 22).
Backend line coverage was 96%. Inside the Docker image, which holds no `scripts/`,
the end-to-end module is skipped.

| Area | What it checks |
|---|---|
| `test_e2e_http` | the whole backend over real HTTP against the fixture server: build, compare, benchmark, outages, retry, rebuild |
| `test_engine_and_jobs` | builds and rebuilds, one benchmark at a time, cancel, retry, job routes |
| `test_failure_handling` | invalid settings, unusable model and embedding replies, corpus errors, shared prompt, redaction |
| `test_api` | routes, serialisation and some error cases |
| `test_benchmark_aggregation`, `test_benchmark_selection` | same questions on both sides; invalid selections run nothing |
| `test_basic_rag`, `test_chunk_overlap` | chunking, whole-word overlap, ranking |
| `test_semantic_rag`, `test_semantic_graph`, `test_path_ranking`, `test_identifier_matching` | linking, traversal, ranking, identifiers sharing a prefix |
| `test_extraction_validation`, `test_extraction_cache`, `test_rejected_facts` | ontology enforcement, cache rules, rejection counts |
| `test_metrics`, `test_fairness`, `test_dataset` | metric maths, shared components, corpus integrity |
| `test_llm_client`, `test_embeddings` | retries, headers, caching, backend selection |
| frontend `App`, `api`, `BenchmarkView` | engine states, failures, retry, question selection, progress, cancel, error messages |
| frontend `KnowledgeGraphView` | graph layout and path highlighting |

The frontend tests do not cover React Flow's drawing or the charts; those were checked
by hand in a browser.

---

## Limitations

- Extraction quality bounds graph quality. A missed relationship is a missing edge,
  and the retrieval path will not exist.
- A reply that has the right shape but is incomplete is cached as a model result.
  Entities without an id or with an unknown type are dropped without being counted;
  a reply with no usable entity at all is treated as a failure. To extract again,
  delete `backend/cache/extractions/` and rebuild (in Docker,
  `docker compose down -v`, which also deletes cached embeddings, then start again).
- **Entity linking treats embeddings as a fallback.** When a question names an entity,
  that match is used alone, because similar neighbours add chains that can outrank the
  real one.
- **Path ranking is heuristic.** It favours the requested entity types and distinct
  types, and penalises repeats, trailing detours and paths that pass *through* a
  person, since two contracts sharing a manager are not otherwise connected.
- **Extraction checks relation types.** A relationship between the wrong entity types
  (for example `Project --has_risk--> R-17`, where `has_risk` links a contract to a
  risk) is dropped and counted in `rejected_facts`; swapped endpoints are repaired.
  Unknown relation types and relationships with missing endpoints are dropped without
  being counted.
- The regex fallback recognises only this corpus's phrasing and finds part of the graph.
- Paragraphs longer than the chunk size are split after `.`, `!` or `?`, and carry
  whole words into the next chunk. A word longer than the overlap is not carried, so
  text written without spaces (such as Chinese or Japanese) gets no overlap there,
  and a chunk can exceed the chunk size. The bundled documents have no paragraph this
  long.
- Cancelling waits for the model call in progress, which can take up to
  `LLM_TIMEOUT` plus retries.
- Only one backend process is supported: jobs and the graph live in memory.
- This is an application, not an installable library, and has no tagged release.

---

## License

MIT, see [LICENSE](LICENSE).

The corpus is synthetic. Every organisation, person, contract, component,
incident and risk in `backend/data/documents/` is invented for this demo.

## Acknowledgements

The semantic pipeline uses
[Semantica](https://github.com/semantica-agi/semantica) (MIT): its provider layer,
`GraphBuilder`, `KnowledgeGraph` and `PathFinder`.
