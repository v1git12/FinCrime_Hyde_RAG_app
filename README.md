# FinCrime HyDE RAG

A local Retrieval-Augmented Generation app for Financial Crimes investigations (AML / KYC / sanctions / fraud),
using **HyDE** (Hypothetical Document Embeddings): Claude drafts the passage that *would* answer the analyst's question,
and that passage - not the short question - is embedded to search the corpus. The hypothetical text is only used to build a
query vector; it is never retrieved, cited or shown to the answer model as evidence.

All data is **synthetic** (fictional people, companies, accounts). This is a demo, not a production AML system.

## Screenshots

### Application overview
The interface combines an investigation query panel, stage-specific hyperparameters, presets, live KPIs, answer citations, trace data, history and model controls.

![FinCrime HyDE RAG application overview](docs/screenshots/app-overview.png)

### Query, answer and KPI view
A submitted question returns a cited investigative answer alongside latency, throughput, token, ingestion and word-error-rate metrics.

![FinCrime HyDE RAG query and answer result](docs/screenshots/app-query-results.png)

## What this application does

- Answers financial-crime investigation questions from a local synthetic corpus.
- Uses HyDE to generate a hypothetical evidence passage for embedding, while keeping that passage out of the retrieved evidence and final answer context.
- Searches text and image evidence using dense vectors, sparse BM25 retrieval and entity-aware graph expansion.
- Displays answer citations, retrieval traces, stage latency, session metrics and configurable retrieval settings.
- Supports query-time parameter overrides and re-ingestion with new index-time settings.
- Fails safely when no index is available or when a model provider has insufficient credits or credentials.

## Run it locally
```bash
# 1. put your key in .env  (OPENROUTER_API_KEY=...)   - .env is git-ignored
./run.sh                        # creates .venv, installs deps, generates data/raw on first run, serves http://127.0.0.1:8000
```
Open http://127.0.0.1:8000, click **Re-ingest** once (builds the indexes, ~10 s), then ask a question.
`HOST` / `PORT` env vars change the bind address. The server has **no authentication** - keep it on 127.0.0.1.

LLM backend (`llm_provider` hyperparameter): `auto` uses OpenRouter when `OPENROUTER_API_KEY` is set, else the Anthropic SDK
(`ANTHROPIC_API_KEY`). A non-empty value in `.env` overrides one exported in your shell. Without any key the app still runs:
HyDE is skipped and answers are extractive.

## The six stages
| # | Stage | Module | What it does |
|---|---|---|---|
| 1 | Data format & ingestion | `src/ingestion.py` | Loader registry: md/txt, pdf, csv (ledger -> per-account narratives), json (cases/parties), images + sidecars |
| 2 | Semantic & entity chunking | `src/chunking.py`, `src/entities.py` | Sentence-embedding breakpoints; never splits inside an entity span; chunks keep the same investigation thread together; entities attached to every chunk |
| 3 | Sub-word tokenization | `src/tokenization.py` | BGE WordPiece for exact token budgets; domain BPE (trained on the corpus) for the sparse index so `ACC-10417` splits into stable sub-words |
| 4 | Multi-modal embedding | `src/embedding.py` | BGE-small (text, 384-d) and CLIP ViT-B/32 (images, 512-d; text queries search charts) |
| 5 | Dual indexing | `src/indexing.py` | Chroma HNSW dense index + BM25 sparse index (BPE tokens + exact entity tokens), fused with RRF |
| 6 | Vector DB + graph engine | `src/graph.py`, `src/retrieval.py` | NetworkX entity/transaction graph: N-hop expansion, ownership/flow facts, structuring / round-tripping / fan-in detectors; graph-found chunks get reserved context slots |

Query path: `HyDE -> embed (blend with raw query) -> dense + sparse (+ images) -> RRF -> graph expansion -> rerank -> cited answer`.
Identifier-only lookups (e.g. "show me ACC-10417") skip HyDE because they are exact-match problems.

## Hyperparameters
44 parameters, defined once in `config.py` and shown on the UI grouped by stage. Each has a range, help text and a scope:
`instant` (per request) or `re-ingest` (baked into the index; the UI warns when the form differs from the live index).
`GET /config` returns the schema; `POST /query {"params": {...}}` overrides query-scope values; every response echoes `params_used`.
Presets: Default, Precision, Recall.
Note: `claude-sonnet-5-5` / `claude-haiku-5-5` reject non-default sampling parameters, so there is no temperature control;
`*_effort` is exposed instead.

## KPIs (UI panel, `kpis` in every `/query` response, `GET /metrics`)
- **Latency** - end-to-end ms, per-stage ms (HyDE, embed, dense, sparse, fusion, graph, rerank, answer), LLM share; session mean/p50/p95.
- **Throughput** - tokens/s (all tokens / wall time), queries/s, answer output tokens/s; session sustained q/s. Ingest: docs/s, chunks/s, tokens/s, embed chunks/s (model load excluded).
- **Tokens** - input/output split by HyDE vs answer, retrieved-context tokens, cost in USD (OpenRouter reports it).
- **Word error rate** - (substitutions + deletions + insertions) / reference words on normalised text (case, punctuation, `[citations]` and `9,400` formatting ignored). Needs a reference: paste one in the UI or send `reference_answer`.
  WER can exceed 100%. These answers run ~150-250 words, so against a one-sentence reference it is dominated by insertions
  (typically 600-1000%). It is a wording-sensitive regression signal for comparing runs against full-length references, not a correctness score.

## API
`GET /` UI · `GET /health` · `GET /config` · `POST /ingest` · `POST /query` · `GET /metrics` · `POST /metrics/reset` · `GET /stats` ·
`GET /entity/{id}?to=` (neighbours / shortest path) · `GET /asset/{path}` (images from `data/raw` only). Interactive docs at `/docs`.

## Tests and evaluation
```bash
./.venv/bin/python -m pytest -q          # 104 tests, ~40 s, fake embedder + fake LLM (no downloads, no API spend)
./.venv/bin/python eval/run_eval.py      # HyDE vs plain retrieval on data/gold.json (a few cents of HyDE calls); --answers adds WER
```
### Retrieval triage agent
`eval/retrieval_triage.py` audits the golden set and the hyperparameters, diagnoses every missed evidence item (never retrieved / ranked
too low / dropped by the rerank), sweeps parameters with cross-validation and bootstrap intervals, and writes a ranked report
(`eval/RETRIEVAL_TRIAGE_REPORT.md`). `eval/confirm_changes.py` tests candidate changes on a hold-out set. Golden sets are
`data/gold.json` (36 questions, 8 categories, chunk-level `evidence.phrases`) and `data/gold_holdout.json` (17 questions never used for tuning).
Latest result at the served depth (k=8): strict recall 0.94, MRR 0.67, nDCG 0.74. Two retrieval bugs the agent found were fixed
(graph rerank swamped the rank fusion; the image channel was ungated); no hyperparameter default was changed because none survived the hold-out.
**HyDE gave no measurable retrieval gain on this corpus** (-0.014 composite, 95% CI -0.053..+0.022; ~2.9 s and ~600 tokens extra per query) and the corpus
(110 chunks) is too small to say what happens at scale - see `eval/TRIAGE_SUMMARY.md` for the findings, what was changed and the residual issues.

## Storage and failure behaviour
Ingest builds a complete new index under `storage/versions/<id>/`, verifies that the manifest, `chunks.json`, BM25 and Chroma counts agree,
then atomically points `storage/CURRENT` at it. A failed ingest deletes its staging directory and leaves the live index untouched;
queries keep being served from the old index while a new one builds. The newest two versions are kept. Malformed input is contained per
file: a bad CSV row, a party without a valid type, or a corrupt image becomes a warning in the ingest manifest (shown in the UI), not a failed ingest.

## Local-use hardening
Only loopback `Host` headers are accepted (set `ALLOWED_HOSTS=a,b` to add names); `run.sh` refuses a non-loopback `HOST` unless `ALLOW_REMOTE=1`;
concurrent queries are capped (`MAX_CONCURRENT_QUERIES`, default 4 - each can make several paid LLM calls); unexpected errors return a generic 500
with details only in the server log; `.env` is read for a fixed list of keys only. There is still no authentication.

## Not production-ready
No auth, audit logging, rate limiting, PII controls or model-risk governance; the answer model's output is an investigative lead,
not a determination. Entity extraction is rule-based (English). Image captions come from sidecar JSON, not vision models.

## Project structure

```text
fincrime_hyde_rag/
├── src/                 # FastAPI app, ingestion, chunking, embeddings, indexing and retrieval
├── ui/                  # Single-page browser interface
├── data/                # Synthetic cases, policies, procedures, typologies and generated ledgers
├── eval/                # Golden-set evaluation and retrieval-triage reports
├── tests/               # Unit and regression tests
├── docs/screenshots/    # README application screenshots
├── storage/             # Local versioned indexes (generated and git-ignored)
├── config.py            # Hyperparameter schema and defaults
├── run.sh               # Local setup and server launcher
└── requirements.txt     # Python dependencies
```

## Configuration

Copy `.env.example` to `.env` and add only the providers you intend to use:

```bash
cp .env.example .env
```

| Variable | Purpose |
|---|---|
| `OPENROUTER_API_KEY` | Preferred LLM provider; enables OpenRouter-backed HyDE and answer generation. |
| `ANTHROPIC_API_KEY` | Direct Anthropic SDK fallback. |
| `ANTHROPIC_AUTH_TOKEN` | Alternative Anthropic authentication fallback. |
| `ANTHROPIC_BASE_URL` | Optional Anthropic-compatible API endpoint. |
| `ANTHROPIC_MODEL` | Optional Anthropic model override. |
| `HOST` | Server bind address; defaults to `127.0.0.1`. |
| `PORT` | Server port; defaults to `8000`. |
| `ALLOWED_HOSTS` | Additional trusted Host header values. |
| `ALLOW_REMOTE` | Set to `1` to permit a non-loopback bind; only use behind access controls. |
| `MAX_CONCURRENT_QUERIES` | Maximum concurrent query requests; defaults to `4`. |

The app can run without credentials in extractive mode. HyDE is skipped and the answer is assembled from retrieved evidence. Provider credentials and generation quality may affect the output, cost and latency.

## Query workflow

1. Start the server with `./run.sh`.
2. Open `http://127.0.0.1:8000`.
3. Click **Re-ingest** when starting with a new environment or after changing re-ingest parameters.
4. Select a preset or adjust instant/re-ingest hyperparameters.
5. Enter an AML, KYC, sanctions or fraud investigation question.
6. Optionally paste a reference answer to enable WER.
7. Run one query or use **Compare HyDE on / off** to compare behavior.

Example questions:

- “Which accounts layered funds through Cyprus shell companies linked to case FC-1042?”
- “How do mule networks collect funds from many small accounts?”
- “When must a suspicious activity report be filed after detection?”
- “Which chart shows the sudden spike in outgoing wires for ACC-10417?”

## Technology

- Python 3.14-compatible application code
- FastAPI and Uvicorn
- Sentence Transformers / BGE-small text embeddings
- CLIP image embeddings
- Chroma HNSW dense index
- BM25 sparse retrieval
- NetworkX entity and transaction graph
- OpenRouter or Anthropic for HyDE and answer generation
- Vanilla HTML, CSS and JavaScript UI

## API examples

Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.

### Health and index status

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/stats
curl http://127.0.0.1:8000/config
```

### Re-ingest

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -H 'Content-Type: application/json' \
  -d '{"params": {}}'
```

### Query

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{
    "question": "How do criminals structure transactions to evade reporting thresholds?",
    "include_images": true,
    "params": {}
  }'
```

## Troubleshooting

- **No index built:** use **Re-ingest** or call `POST /ingest`.
- **Missing API key:** the app starts in extractive mode; add an OpenRouter or Anthropic key to `.env` to enable model-based HyDE and generation.
- **Insufficient provider credits:** retrieved evidence and citations are still available, but generation may return a provider error.
- **Port already in use:** set `PORT=8001 ./run.sh` or stop the existing process.
- **Model downloads are slow:** first startup and ingestion may download embedding models or initialize a local cache.
- **Non-loopback host refused:** set `ALLOW_REMOTE=1` only in a controlled environment and configure `ALLOWED_HOSTS` as needed.
- **Stale settings:** orange or highlighted ingest differences mean that re-ingestion is required before those settings apply.

## Evaluation status

The repository includes golden and holdout sets, a retrieval-triage report, confirmation tests and a summary of bugs found and fixes applied.

```bash
./.venv/bin/python eval/run_eval.py
./.venv/bin/python eval/run_eval.py --answers
./.venv/bin/python eval/retrieval_triage.py
./.venv/bin/python eval/confirm_changes.py
```

Evaluation artifacts are under `eval/` and `eval/reports/`. They document strict recall, MRR, nDCG, missed evidence types, parameter sweeps and holdout confirmation.

## Development checks

```bash
./.venv/bin/python -m compileall -q src
./.venv/bin/python -m pytest -q
```

## Security, privacy and intended use

- All included people, parties, cases, accounts and documents are synthetic.
- The app has no authentication and should remain bound to loopback unless protected externally.
- It does not provide a final AML determination, SAR filing decision or legal advice.
- Review every cited fact and output as an investigative lead, not an authoritative conclusion.
- Do not enter real personal, financial or confidential data into this demo.
- Avoid exposing the server to untrusted networks without authentication, rate limiting, audit logging and data controls.
