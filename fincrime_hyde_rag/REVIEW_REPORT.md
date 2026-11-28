# Code review & triage report — FinCrime HyDE RAG

Scope: all of `fincrime_hyde_rag/` (src, config, ui, tests, eval, run.sh). Report only — **no code was changed**.
Method: three independent read-only reviewers (service/security · ingestion/graph logic · retrieval/KPIs/tests), then every
top finding re-checked by the lead with small scripts. Status key: **CONFIRMED** = I reproduced it; **REPORTED** = reviewer
reproduced it, I read the code but did not rerun; **NOT REPRODUCED** = my check did not show it.

Baseline: 44/44 tests pass. Reviewers found these areas **sound**: `wer()` (matches a brute-force search on 3,000 random inputs incl. S/D/I),
KPI token/cost/latency math, session percentile math, `/asset` path traversal (blocked), API-key handling (never in responses/logs),
no duplicate chunk ids in final context across 45 top-k/slot combinations, and every other UI interpolation is escaped.

## Resolution status (second pass)
Fixed with regression tests (`tests/test_regressions.py`, 84 tests pass; verified live on the real models and data):
**#1** atomic versioned ingest · **#2** staged per-file loading, BOM-safe validated CSV, party/case validation · **#3** round-trip detector
(time-ordered, similar value, ≥ `cycle_min_value`, ≤ 90 days; 4,441 findings → the 3 real ones) · **#4** reserved slots · **#5** NaN/inf/overflow/zero weights ·
**#6** gazetteer precedence + ORG regex · **#7** case-insensitive ids · **#8** legend escaping + party-type whitelist · **#9** bypass heuristic ·
**#10** locks around shared BM25/Chroma settings · **#11** HyDE usage kept on partial failure · **#12** full angle-bracket escaping · **#13** Host allowlist,
concurrency cap, `run.sh` refuses non-loopback · **#14** neighbour cap · **#15** stacked headers (merge-across-sections kept; docstring corrected) ·
**#16/#17** unique doc and transaction ids · **#18** per-currency detectors, self-transfers ignored · **#20** error mapping (only `ParamError` is a 422) ·
**#21** eval counts HyDE fallbacks, prints rows that differ, honours `--k` · **#22** tests added for all of the above · P3: null-byte `/asset`, state snapshots,
embedder init lock, `.venv` repair marker, `.env` allowlist, `[CLS]/[SEP]` margin, empty BM25, typology ids, country labels, co-mention strength.
**Not done:** #19 image weighting (not reproduced), sentence splitting on initials/acronyms, diacritic/hyphenated PERSON names, BM25 zero-idf drop on toy indexes,
hard-splitting a single over-long token, unenforced `step`, authentication, `pickle` for local index files (commented as trusted-local only).

## P1 — fix first (crashes, lost index, wrong results on normal paths)

| # | Finding | Where | Status |
|---|---|---|---|
| 1 | **Ingest is destructive and non-atomic.** `state=None` is set first, Chroma collections are deleted, then bm25/graph/chunks/manifest are overwritten one by one. A failure mid-way leaves the app with no index, and a restart `load()`s a *mixed* old/new store without noticing (181 vs 118 chunks observed). Queries in flight during ingest silently get empty dense hits. | pipeline.py `_ingest`/`load`, indexing.py `build` | REPORTED (2 reviewers) |
| 2 | **One bad input aborts the whole index.** A party without `type` is skipped but its orphan record stays in the result and later crashes `_ingest`; a CSV with a UTF-8 BOM passes ingestion then dies in `graph.build` (`KeyError 'tx_id'`); a short CSV row skips the whole file; a corrupt PNG aborts embedding. Contradicts the "one bad file must not abort the batch" comment. | ingestion.py `load_json`/`load_transactions_csv`, graph.py:82, pipeline.py image embed | CONFIRMED (BOM, orphan party, short row) |
| 3 | **Round-trip detector floods with noise.** Passing all accounts yields **4,441** "round-tripping" findings (planted loop = 1), no time ordering/amount similarity/minimum value. Findings are listed first and facts are capped at 18, so in a larger neighbourhood the real loop can be crowded out of the LLM context. `amt` is the minimum of all-time edge totals, not the amount looped. | graph.py `detect_patterns`, retrieval.py facts cap | CONFIRMED |
| 4 | **Reserved graph slots evict every fused hit.** `final_top_k=1, graph_reserved_slots=2` returns only a graph-only chunk; `final_top_k=2, slots=10` returns 0 fused chunks. | retrieval.py:142-143 | CONFIRMED |
| 5 | **Parameter validation holes → HTTP 500.** `NaN` passes range checks (`hyde_blend_alpha`, `bm25_*`, weights); `Infinity`/`1e400` raise `OverflowError` (not mapped to 422); `dense_weight=sparse_weight=0` divides by zero. Each also bumps the error counter. | config.py `_coerce`, retrieval.py `max_rrf` | CONFIRMED |
| 6 | **Junk ORG beats the gazetteer.** "…Filed By Meridian Holdings Ltd…" yields ORG `Report Filed By Meridian Holdings` (drops "Ltd"); overlap resolution keeps the longer wrong span, creating a bogus graph node and losing the real link. | entities.py `_ORG`, `_resolve_overlaps` | CONFIRMED |
| 7 | **Query entities are case-sensitive.** `acc-10417` / `fc-1042` produce no entities, so no graph seeds, no exact-match tokens — the typed query silently loses its strongest signal. | entities.py `_PATTERNS` | CONFIRMED |

## P2 — should fix

| # | Finding | Where | Status |
|---|---|---|---|
| 8 | **XSS via ingested party type.** `p["type"]` flows verbatim into the node id and then, unescaped, into the graph-legend HTML (`${t.toLowerCase()}`); numeric entities bypass `.upper()`. Only matters if untrusted `cases.json` is ingested. Fix: `esc()` and whitelist ORG/PERSON. | ui/index.html legend, graph.py:64 | CONFIRMED statically (not run in a browser) |
| 9 | **Identifier bypass heuristic is wrong.** "Explain ACC-10417", "Is ACC-10417 suspicious?", "ACC-10417 structuring" skip HyDE as if pure lookups; "ACC-10417 round-tripping" and lowercase IDs do not. | hyde.py `should_bypass` | CONFIRMED |
| 10 | **Per-request settings mutate shared objects.** `bm25.k1/b` and Chroma `ef_search` are written onto shared index objects; concurrent queries with different params can score with each other's values and `params_used` no longer matches what ran. | indexing.py:54-57, 90 | REPORTED (2 reviewers) |
| 11 | **HyDE usage lost on partial failure.** With `hyde_num_docs=3`, if one call fails the other two calls' tokens/cost are discarded → KPIs understate spend. | hyde.py `pool.map`, pipeline.py | REPORTED |
| 12 | **Prompt-injection delimiter escaping incomplete.** Only exact lowercase `</source>`/`</fact>` are neutralised; `</SOURCE >`, `</evidence>` or a forged `<fact id="graph:flow-1">` in a document can break out or fake "automated indicators". `source`/`chunk_id` attributes unescaped. | generation.py:25-34 | CONFIRMED by reading |
| 13 | **Unauthenticated, cost-amplifying endpoints.** No auth/Host check/rate limit; each query can make up to 4 paid calls; `HOST=0.0.0.0 ./run.sh` exposes it silently and spends the `.env` key; DNS rebinding possible; `/metrics/reset` is a bodiless POST. CSRF of JSON endpoints is blocked. | api.py, run.sh | REPORTED |
| 14 | **Neighbour cap applied before excluding visited/terminal nodes.** Chain A→B→C→D→E with `max_neighbors=2`, hops=4 reaches only A, B and COUNTRY — C onward never found. | graph.py:136-139 | CONFIRMED |
| 15 | **Consecutive markdown headers: earlier header dropped** (`# Title\n## Scope` → only `## Scope`); merge pass also merges across sections despite the docstring. | chunking.py:75, 189-207 | CONFIRMED (header drop) |
| 16 | **doc_id collisions.** `_slug` maps `a_b.md` and `a-b.md` (or `sub/x.md` / `sub_x.md`) to the same id → duplicate chunk ids; `cmap` silently overwrites. | ingestion.py `_slug` | REPORTED |
| 17 | **Duplicate/empty `tx_id` collapse transactions** (edge key = tx_id): 6 rows → 4 edges; structuring/flow/fan-in undercount. | graph.py:58, 82 | REPORTED (my repro was masked by a short-row skip) |
| 18 | **Detectors ignore currency** (EUR+USD summed and labelled USD; EUR compared to the USD threshold) and **fan-in counts self-transfers** as distinct senders. | graph.py:176-251 | REPORTED |
| 19 | **Images**: caption chunk is indexed in both the text and image collections, so it can get two dense ranks at `dense_weight`, and CLIP returns all images with no similarity floor. | retrieval.py:103-106 | NOT REPRODUCED (by code only; my fake-embedder check showed none) |
| 20 | **Ingest failure/state handling**: exception leaves no in-memory index; `/ingest` has no error handler (plain-text 500); `guard()` maps *any* `ValueError` inside the pipeline to 422 and leaks an absolute path. | api.py:41-47, pipeline.py | REPORTED |
| 21 | **Eval is weak evidence.** hit@k saturated at 1.0; only **4 of 15** rows differ between plain and HyDE (q03, q10, q14, q15); HyDE failures silently fall back to plain and are not counted; `--answers` ignores `--k`; WER ≈ 7.7 (770%) is not a usable signal at these answer/reference lengths; `--param x=` crashes. Conclusion "HyDE gave no measurable gain" stands, but so does "15 questions cannot tell". | eval/run_eval.py | CONFIRMED (row counts); rest REPORTED |
| 22 | **Test gaps / loose assertions.** No direct test of `HybridRetriever.retrieve` (slots, weights, duplicates), `blend()`, failed ingest, BusyError, query-during-ingest; validation tests lack NaN/inf/bool/overflow cases (which is why #5 slipped through); `wer < 0.5` assertion where true value is 0; token total fitted to FakeLLM constants; `TRANSFERRED_TO == 271` tied to the generator. | tests/ | REPORTED |

## P3 — minor / hardening (batched)
- Sentence splitter breaks on initials/acronyms (`J. Smith`, `U.S. Treasury`); chunk cap exceeded by a single over-long token; `max_chunk_tokens == max_seq_len` ignores `[CLS]/[SEP]` (truncation at 514).
- SWIFT regex matches any 8 capitals ("SWIFT TRANSFER"); PERSON patterns miss diacritics/apostrophes/hyphens; non-suffix orgs ("Bank of Cyprus") missed.
- Typology node ids bypass the synonym map (`mule account` vs `money mule`); country labels `.title()` → "Uae"/"Bvi"; party types other than ORG/PERSON create unmergeable nodes; CO_MENTIONED strength doubled (stored both directions).
- BM25: empty build divides by zero; terms in exactly half the documents score 0 and are dropped on tiny indexes.
- CSV: dates sorted as strings; amounts `nan`/`inf`/negative accepted; `9,500.00` dropped without a `skipped` entry; row-mode dedup drops distinct transactions with identical text; case-id regex misses `sar_FC-1042.md` (`\b` after `_`).
- `config.py`: `step` is declared but not enforced; ingest-scope params passed to `/query` are silently ignored; `graph_boost=0` still reserves slots.
- Embedder lazy model init is outside the lock; `/asset/a%00b.png` → 500; `encodeURI` leaves `#`/`?`; `/config`/`/metrics` read `pipe.state` more than once (TOCTOU).
- `run.sh` keeps a half-installed `.venv`; `load_dotenv` ignores `export ` prefixes/inline comments and exports every key it finds; `bm25.pkl`/`embed_cache` use `pickle` (local, git-ignored — only a risk if `storage/` is writable by others).

## Corrections to reviewer claims (found while verifying)
- Ingestion reviewer: "~60 round-tripping findings on real data" — measured **4,441**, which makes #3 worse than reported.
- Retrieval reviewer: "14 of 15 eval rows identical" — **11 identical, 4 differ**.
- Image double-weighting (#19) and duplicate-`tx_id` collapse (#17) were not reproduced by me.

## Suggested fix order
1 → 2 → 5 → 4 (cheap, high value) → 3 → 6/7 → 8 → 9–12, then add the missing tests (#22) alongside each fix.
