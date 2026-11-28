# Retrieval triage — what was found, what was changed, what was not

Agent: `eval/retrieval_triage.py` (deterministic, no LLM judges; hypothetical documents cached in `eval/hyde_cache.json`).
Confirmation: `eval/confirm_changes.py` (tests candidate changes on a hold-out set never used for tuning).
Reports in `eval/reports/`; the latest full report is `eval/RETRIEVAL_TRIAGE_REPORT.md`.

## Timeline

| Stage | Report | Golden set | What it showed |
|---|---|---|---|
| 1. Legacy | `reports/triage_legacy_gold.md` | 15 questions, 25/25 evidence items file-level | Golden set could not distinguish a right chunk from a wrong one; ±0.20 noise band; 4 of 6 misses were "dropped by rerank" |
| 2. Before fixes | `reports/triage_before_fixes.md` | 36 questions, chunk-level evidence (37/40 items) | Strict recall@5 0.78 (file-level would have said 0.93); 10 misses, 6 "dropped by rerank", including chunks ranked #1 by dense *and* sparse |
| 3. After fixes | `reports/triage_after_fixes.md` | same 36 | Composite +0.09 (HyDE) / +0.11 (plain); misses 10 → 6; "dropped by rerank" 6 → 2 |
| 4. Confirmation | `reports/confirmation.md` | 36 tuning + 17 hold-out | No hyperparameter change confirmed |
| 5. Final (served depth k=8) | `RETRIEVAL_TRIAGE_REPORT.md` | same 36 | Strict recall@8 **0.94**, MRR 0.67, nDCG 0.74; 3 misses, all "retrieved but ranked below k" |

## Findings and what was done

| # | Finding | Evidence | Action |
|---|---|---|---|
| 1 | **Graph rerank used an additive boost on RRF scores.** RRF scores of rank 1 and rank 6 differ by < 10%, so a +0.2 boost re-sorted the whole list and pushed rank-1 hits out of the context. | 6/10 misses were "dropped by rerank", incl. items at dense rank 1 / sparse rank 1 / fused rank 1 | **Fixed in code**: the graph is now a fourth channel in the same rank fusion (`graph_boost` = its weight, same scale as `dense_weight`/`sparse_weight`; default 0.3). Reserved slots are now appended after the text ranking. |
| 2 | **Image channel had no gate**: CLIP returned every image at full weight for every question. CLIP similarity cannot separate right from wrong images (correct 0.24–0.33, wrong up to 0.35), so a similarity floor would not work. | `image_weight=1.0` is significantly worse (−0.04, CI −0.07..−0.01) | **Fixed in code**: new `image_weight` (default 0.25) applies to questions without visual intent; questions mentioning chart/diagram/picture/image/… keep full weight. |
| 3 | **Golden set was too coarse and too small** (file-level relevance, 15 questions). | Audit: 25/25 items file-level, ±0.20 noise band | **Fixed**: 36 questions in 8 categories with chunk-level `evidence.phrases` (survive re-chunking), plus a 17-question hold-out. `audit_gold` runs in the tests, so stale or unsatisfiable evidence fails CI. |
| 4 | **The reserved-graph-slots "win" was a measurement artifact.** At k=5 the 2 reserved slots took 40% of the context (the app serves 8, so 25%). | ★ at k=5 (+0.065) vanished at the served depth (+0.007 tuning, +0.032 hold-out, both n.s.) | **Method fixed**: the agent now evaluates at the served `final_top_k`. No default changed. |
| 5 | **No hyperparameter change is supported by the evidence.** | 2-fold cross-validated tuning gain −0.000 (CI −0.048..+0.046); 0 of 14 candidates confirmed on the hold-out; 47 comparisons ⇒ ~2 ★ expected by chance | **Defaults kept** (apart from the two new parameters above). |
| 6 | **HyDE shows no measurable retrieval effect** on this corpus: −0.014 composite (CI −0.053..+0.022) at k=8; with live generation plain and HyDE are both recall 0.958 / MRR 0.69. It costs ~2.9 s and ~600 tokens per query. `hyde_num_docs=3` is "plausible" (+0.042 tuning, +0.012 hold-out n.s.) but triples HyDE tokens. | `confirmation.md` | **Not changed.** HyDE stays on because it is the app's core feature; this is a cost/latency decision for you, and the corpus is too small (110 chunks, retrieval depth = 18% of it) to say HyDE doesn't help at scale. |
| 7 | `overlap_tokens=0` is significantly worse (−0.05) | ★ in the sweep | Confirms the current default (32). |

## Residual issues (not fixed)
- 3 of 40 evidence items are still retrieved but ranked below the cut (multi-hop: "which accounts form the loop", "who is linked to the company…"; fact: "why did the bank flag Meridian"). A cross-encoder reranker or query decomposition would be the next lever; neither is justified by data this small.
- Categories `fact`, `identifier`, `image`, `multihop`, `numeric` have < 5 questions, so per-category numbers are indicative only.
- The before/after comparison of the code fixes uses the same questions that exposed the bug (the fix is a scoring-scale correction, not tuned on them) and has no paired confidence interval because the "before" run predates per-question score storage. The hold-out check is indirect: disabling the graph was significantly *better* before the fix, and is no longer (graph_boost 0.0 vs 0.3: +0.025 hold-out, n.s.).
- No negative / out-of-corpus questions, so false-positive retrieval is not measured.
- Everything is on a 110-chunk synthetic corpus: depth-related findings will not transfer to a corpus 100× larger.

## Reproduce
```bash
./.venv/bin/python eval/retrieval_triage.py                       # full triage (~4 min; --quick skips the re-ingest sweep)
./.venv/bin/python eval/retrieval_triage.py --compare eval/reports/triage_after_fixes.json --out eval/reports/new.md
./.venv/bin/python eval/confirm_changes.py --candidate '{"hyde_num_docs": 3}'
./.venv/bin/python data/generate_synthetic.py                     # regenerates data/gold.json and data/gold_holdout.json
```
