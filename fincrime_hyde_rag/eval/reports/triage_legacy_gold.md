# Retrieval triage report

Generated 2026-11-28 06:05 by `eval/retrieval_triage.py` · k = 5 · 15 golden questions · 110 chunks · index version `20261128T054936-6378` · run time 143s

Scores are item-level over evidence items: **recall@k** (fraction of required evidence found in the top-k), **MRR** (rank of the first relevant chunk), **nDCG@k**, and a **composite** = 0.4·recall + 0.3·MRR + 0.3·nDCG (the tuning objective). *Strict* requires the evidence phrase inside the retrieved chunk; *lenient* only requires the right file. Intervals are 95% bootstrap over questions.

## Executive summary

- Out-of-the-box (HyDE on): strict recall@5 **0.83**, MRR **0.79**, nDCG **0.77** (lenient file-level recall 0.83, hit@5 1.00).
- HyDE vs plain: +0.026 composite (95% CI -0.030..+0.084).
- Cross-validated tuning gain: -0.027 (95% CI -0.205..+0.115) on 15 held-out questions.
- Missed evidence items (default mode): 6; by cause: {'dropped_by_rerank': 4, 'candidate_ranked_below_k': 1, 'not_in_any_candidate_list': 1}.
- Golden-set findings: 2 high, 0 medium.

## Ranked recommendations

| # | Priority | Recommendation | Evidence | Action | Confidence |
|---|---|---|---|---|---|
| 1 | P1 | Make the golden set chunk-aware | 25/25 evidence items are file-level: ANY chunk of the right file counts, so recall and hit@k are inflated and cannot tell a right chunk from a wrong one. Add `phrases` to each item. Strict and file-level scores are identical only because no item has phrases yet. | Add `evidence: [{sources, phrases}]` to every question (phrases survive re-chunking). | high |
| 2 | P2 | Grow the golden set | 15 questions: a 95% interval on a score near 0.8 is about ±0.20, so differences smaller than ~0.40 between configurations are indistinguishable from noise. Grow the set before trusting fine-grained tuning. | Add questions per category (target ≥ 8 each, ≥ 60 total) incl. paraphrases, multi-hop, identifiers, images and negatives. | high |
| 3 | P2 | Keep default retrieval hyperparameters | Held-out gain from tuning is -0.027 (95% CI -0.205..+0.115, n=15): indistinguishable from noise. Any single-parameter 'winner' in the sensitivity tables is likely noise. | Do not change defaults on this evidence; grow the golden set first. | high |
| 4 | P2 | HyDE shows no measurable retrieval effect | HyDE vs plain: +0.026 composite (95% CI -0.030..+0.084) - not distinguishable from zero. It adds ~2.8s and ~588 tokens ($0.0002) per question. Hybrid BM25+entity retrieval already handles this small, lexically close corpus. | Decide on cost/latency grounds; re-test on a larger corpus before drawing conclusions. | medium |
| 5 | P2 | Images intrude on text questions | 31% of text questions have an image chunk in their top-5. CLIP similarity of the correct image: min 0.310; of wrong images: max 0.351. | Add a CLIP similarity floor and its own fusion weight. | medium |
| 6 | P2 | Hyperparameter audit: dense_top_k=20 / sparse_top_k=20 are 18% / 18% of the 110-chunk corpus… | dense_top_k=20 / sparse_top_k=20 are 18% / 18% of the 110-chunk corpus: candidate recall is nearly exhaustive here, so results will NOT transfer to a corpus 100x larger. Re-run the triage on a bigger corpus before trusting retrieval-depth tuning. | See message. | medium |
| 7 | P3 | Relevant chunk is dropped by the graph rerank / reserved slots (4 items) | Failure cause counted over all missed evidence items. | Lower graph_boost / graph_reserved_slots or raise final_top_k. | medium |
| 8 | P3 | Relevant chunk is retrieved but ranked below k (1 item) | Failure cause counted over all missed evidence items. | Tune fusion: weights (dense vs sparse), rrf_k, or add a reranker. | medium |
| 9 | P3 | Relevant chunk never enters any candidate list (1 item) | Failure cause counted over all missed evidence items. | Raise dense_top_k/sparse_top_k, or improve query/HyDE for these questions. | medium |

## 1. Golden-set audit

| Severity | Code | Finding | Questions |
|---|---|---|---|
| high | file_level_relevance | 25/25 evidence items are file-level: ANY chunk of the right file counts, so recall and hit@k are inflated and cannot tell a right chunk from a wrong one. Add `phrases` to each item. | q01, q02, q03, q04, q05, q06, q07, q08, q09, q10 |
| high | small_sample | 15 questions: a 95% interval on a score near 0.8 is about ±0.20, so differences smaller than ~0.40 between configurations are indistinguishable from noise. Grow the set before trusting fine-grained tuning. | - |
| low | lexical_leakage | 2 questions reuse almost every content word of their evidence, so BM25 solves them trivially and they say little about semantic / HyDE retrieval | q03, q09 |
| info | reference_answers | 5/15 questions have a reference answer (answer-quality KPIs such as WER need one) | - |
| info | no_negative_questions | no unanswerable / out-of-corpus questions, so false-positive retrieval and abstention cannot be measured | - |

Category mix: abstract (8), specific (7)

## 2. Hyperparameter audit (static checks of the current defaults)

| Severity | Finding |
|---|---|
| high | dense_top_k=20 / sparse_top_k=20 are 18% / 18% of the 110-chunk corpus: candidate recall is nearly exhaustive here, so results will NOT transfer to a corpus 100x larger. Re-run the triage on a bigger corpus before trusting retrieval-depth tuning. |
| info | median chunk = 132 WordPiece tokens, corpus = 110 chunks, 17 source files. |

## 3. Baseline

| Mode | Category | n | recall@5 | hit@5 | MRR | nDCG | composite [95% CI] | lenient recall |
|---|---|---|---|---|---|---|---|---|
| plain | all | 15 | 0.80 | 1.00 | 0.79 | 0.73 | 0.78 [0.65, 0.89] | 0.80 |
| plain | abstract | 8 | 0.81 | 1.00 | 0.88 | 0.77 | 0.82 [0.69, 0.95] | 0.81 |
| plain | specific | 7 | 0.79 | 1.00 | 0.69 | 0.68 | 0.73 [0.52, 0.91] | 0.79 |
| HyDE | all | 15 | 0.83 | 1.00 | 0.79 | 0.77 | 0.80 [0.67, 0.92] | 0.83 |
| HyDE | abstract | 8 | 0.88 | 1.00 | 0.81 | 0.80 | 0.83 [0.70, 0.94] | 0.88 |
| HyDE | specific | 7 | 0.79 | 1.00 | 0.76 | 0.74 | 0.76 [0.54, 0.94] | 0.79 |

HyDE bypassed (identifier lookups) on 0 of 15 questions.

## 4. Failure diagnosis (missed evidence items)

| Mode | Q | Category | Question | Evidence (sources · phrases) | Cause | Ranks (dense/sparse/image/fused) | Best channel |
|---|---|---|---|---|---|---|---|
| plain | q01 | abstract | How do criminals hide illicit money by passing it through se | sar_FC-1042.md ·  | candidate_ranked_below_k | 7/12/–/10 | dense |
| plain | q04 | abstract | How should an analyst handle a possible sanctions name match | procedure_sanctions_screening.md ·  | dropped_by_rerank | 1/1/–/1 | dense |
| plain | q06 | specific | Why did the bank flag Meridian Holdings Ltd? | case_notes_FC-1042.md ·  | dropped_by_rerank | 3/3/–/4 | dense |
| plain | q07 | specific | Which accounts form the loop that returned money to Meridian | case_notes_FC-1042.md ·  | candidate_ranked_below_k | 2/7/–/7 | dense |
| plain | q07 | specific | Which accounts form the loop that returned money to Meridian | transactions.csv ·  | not_in_any_candidate_list | –/–/–/– | – |
| plain | q08 | abstract | How do mule networks collect funds from many small accounts? | typology_mule_accounts.md ·  | dropped_by_rerank | 1/1/–/2 | dense |
| plain | q11 | specific | Show everything about case FC-1099 | case_notes_FC-1099.md ·  | dropped_by_rerank | 5/4/–/5 | sparse |
| hyde | q04 | abstract | How should an analyst handle a possible sanctions name match | procedure_sanctions_screening.md ·  | dropped_by_rerank | 1/1/–/1 | dense |
| hyde | q06 | specific | Why did the bank flag Meridian Holdings Ltd? | case_notes_FC-1042.md ·  | dropped_by_rerank | 2/3/–/4 | dense |
| hyde | q07 | specific | Which accounts form the loop that returned money to Meridian | case_notes_FC-1042.md ·  | candidate_ranked_below_k | 1/7/–/8 | dense |
| hyde | q07 | specific | Which accounts form the loop that returned money to Meridian | transactions.csv ·  | not_in_any_candidate_list | –/–/–/– | – |
| hyde | q08 | abstract | How do mule networks collect funds from many small accounts? | typology_mule_accounts.md ·  | dropped_by_rerank | 1/1/–/2 | dense |
| hyde | q11 | specific | Show everything about case FC-1099 | case_notes_FC-1099.md ·  | dropped_by_rerank | 15/4/–/4 | sparse |

Causes: `no_chunk_contains_evidence` = gold wrong or chunking split the phrase · `not_in_any_candidate_list` = never retrieved · `candidate_ranked_below_k` = retrieved but fused too low · `dropped_by_rerank` = pushed out by graph rerank.

## 5. Image channel

- Text questions with an image chunk in their top-5: **31%** (4/13).
- CLIP similarity of the **correct** image for image questions: 0.310, 0.330.
- CLIP similarity of **wrong** images returned: max 0.351, median 0.237, n=43.

## 6. One-at-a-time sensitivity (each parameter varied alone; others at default)

Δ is the paired composite difference versus the default value; ★ = 95% CI excludes zero. With a small golden set most rows are noise.

### HyDE off

| Parameter | Value | recall@5 | MRR | nDCG | composite | Δ vs default [95% CI] | sig. |
|---|---|---|---|---|---|---|---|
| dense_weight | 0.5 | 0.80 | 0.80 | 0.73 | 0.78 | +0.005 [+0.000, +0.015] |  |
| dense_weight | 0.75 | 0.80 | 0.80 | 0.73 | 0.78 | +0.005 [+0.000, +0.015] |  |
| dense_weight | **1.0** (default) | 0.80 | 0.79 | 0.73 | 0.78 | – |  |
| dense_weight | 1.5 | 0.77 | 0.72 | 0.67 | 0.72 | -0.051 [-0.137, +0.000] |  |
| dense_weight | 2.0 | 0.74 | 0.69 | 0.65 | 0.70 | -0.077 [-0.174, -0.006] | ★ |
| sparse_weight | 0.5 | 0.74 | 0.69 | 0.65 | 0.70 | -0.077 [-0.174, -0.006] | ★ |
| sparse_weight | 0.75 | 0.77 | 0.72 | 0.67 | 0.72 | -0.051 [-0.137, +0.000] |  |
| sparse_weight | **1.0** (default) | 0.80 | 0.79 | 0.73 | 0.78 | – |  |
| sparse_weight | 1.5 | 0.80 | 0.80 | 0.74 | 0.78 | +0.007 [+0.000, +0.018] |  |
| sparse_weight | 2.0 | 0.80 | 0.80 | 0.73 | 0.78 | +0.005 [+0.000, +0.015] |  |
| rrf_k | 10 | 0.87 | 0.78 | 0.77 | 0.81 | +0.035 [-0.012, +0.099] |  |
| rrf_k | 30 | 0.83 | 0.79 | 0.75 | 0.79 | +0.019 [+0.000, +0.058] |  |
| rrf_k | **60** (default) | 0.80 | 0.79 | 0.73 | 0.78 | – |  |
| rrf_k | 100 | 0.80 | 0.79 | 0.73 | 0.78 | +0.000 [+0.000, +0.000] |  |
| dense_top_k | 5 | 0.82 | 0.80 | 0.74 | 0.79 | +0.017 [-0.078, +0.104] |  |
| dense_top_k | 10 | 0.82 | 0.80 | 0.75 | 0.79 | +0.018 [+0.000, +0.049] |  |
| dense_top_k | **20** (default) | 0.80 | 0.79 | 0.73 | 0.78 | – |  |
| dense_top_k | 40 | 0.79 | 0.71 | 0.70 | 0.74 | -0.038 [-0.137, +0.024] |  |
| sparse_top_k | 5 | 0.80 | 0.77 | 0.73 | 0.77 | -0.006 [-0.137, +0.104] |  |
| sparse_top_k | 10 | 0.83 | 0.79 | 0.75 | 0.79 | +0.019 [+0.000, +0.058] |  |
| sparse_top_k | **20** (default) | 0.80 | 0.79 | 0.73 | 0.78 | – |  |
| sparse_top_k | 40 | 0.82 | 0.78 | 0.73 | 0.78 | +0.007 [-0.018, +0.038] |  |
| bm25_k1 | 0.9 | 0.80 | 0.77 | 0.72 | 0.77 | -0.009 [-0.027, +0.000] |  |
| bm25_k1 | 1.2 | 0.80 | 0.79 | 0.73 | 0.78 | +0.000 [+0.000, +0.000] |  |
| bm25_k1 | **1.5** (default) | 0.80 | 0.79 | 0.73 | 0.78 | – |  |
| bm25_k1 | 2.0 | 0.80 | 0.79 | 0.73 | 0.78 | +0.000 [+0.000, +0.000] |  |
| bm25_b | 0.4 | 0.80 | 0.77 | 0.72 | 0.77 | -0.009 [-0.027, +0.000] |  |
| bm25_b | 0.6 | 0.80 | 0.77 | 0.72 | 0.77 | -0.009 [-0.027, +0.000] |  |
| bm25_b | **0.75** (default) | 0.80 | 0.79 | 0.73 | 0.78 | – |  |
| bm25_b | 0.9 | 0.80 | 0.76 | 0.71 | 0.76 | -0.015 [-0.044, +0.000] |  |
| graph_hops | 0 | 0.92 | 0.79 | 0.80 | 0.84 | +0.069 [+0.018, +0.131] | ★ |
| graph_hops | 1 | 0.80 | 0.79 | 0.73 | 0.78 | +0.000 [+0.000, +0.000] |  |
| graph_hops | **2** (default) | 0.80 | 0.79 | 0.73 | 0.78 | – |  |
| graph_hops | 3 | 0.80 | 0.79 | 0.73 | 0.78 | +0.000 [+0.000, +0.000] |  |
| graph_boost | 0.0 | 0.92 | 0.79 | 0.80 | 0.84 | +0.069 [+0.018, +0.131] | ★ |
| graph_boost | 0.1 | 0.83 | 0.79 | 0.75 | 0.79 | +0.019 [+0.000, +0.058] |  |
| graph_boost | **0.2** (default) | 0.80 | 0.79 | 0.73 | 0.78 | – |  |
| graph_boost | 0.4 | 0.80 | 0.79 | 0.73 | 0.78 | +0.000 [+0.000, +0.000] |  |
| graph_reserved_slots | 0 | 0.92 | 0.79 | 0.79 | 0.84 | +0.068 [+0.018, +0.128] | ★ |
| graph_reserved_slots | 1 | 0.86 | 0.79 | 0.76 | 0.81 | +0.032 [+0.000, +0.076] |  |
| graph_reserved_slots | **2** (default) | 0.80 | 0.79 | 0.73 | 0.78 | – |  |
| graph_reserved_slots | 3 | 0.80 | 0.79 | 0.73 | 0.78 | +0.000 [+0.000, +0.000] |  |
| max_neighbors_per_node | 5 | 0.80 | 0.79 | 0.73 | 0.78 | +0.000 [+0.000, +0.000] |  |
| max_neighbors_per_node | 10 | 0.80 | 0.79 | 0.73 | 0.78 | +0.000 [+0.000, +0.000] |  |
| max_neighbors_per_node | **20** (default) | 0.80 | 0.79 | 0.73 | 0.78 | – |  |
| max_neighbors_per_node | 50 | 0.80 | 0.79 | 0.73 | 0.78 | +0.000 [+0.000, +0.000] |  |

### HyDE on (cached hypothetical docs)

| Parameter | Value | recall@5 | MRR | nDCG | composite | Δ vs default [95% CI] | sig. |
|---|---|---|---|---|---|---|---|
| hyde_blend_alpha | 0.0 | 0.80 | 0.79 | 0.73 | 0.78 | -0.026 [-0.084, +0.030] |  |
| hyde_blend_alpha | 0.3 | 0.80 | 0.82 | 0.75 | 0.79 | -0.008 [-0.057, +0.039] |  |
| hyde_blend_alpha | 0.5 | 0.80 | 0.82 | 0.75 | 0.79 | -0.008 [-0.057, +0.039] |  |
| hyde_blend_alpha | **0.7** (default) | 0.83 | 0.79 | 0.77 | 0.80 | – |  |
| hyde_blend_alpha | 0.85 | 0.83 | 0.80 | 0.77 | 0.81 | +0.006 [-0.027, +0.044] |  |
| hyde_blend_alpha | 1.0 | 0.79 | 0.74 | 0.72 | 0.75 | -0.047 [-0.143, +0.034] |  |
| hyde_num_docs | **1** (default) | 0.83 | 0.79 | 0.77 | 0.80 | – |  |
| hyde_num_docs | 2 | 0.80 | 0.86 | 0.78 | 0.81 | +0.010 [-0.015, +0.044] |  |
| hyde_num_docs | 3 | 0.80 | 0.84 | 0.77 | 0.81 | +0.005 [-0.020, +0.039] |  |

## 7. Cross-validated tuning

The tuner (coordinate ascent over the grids above, including `use_hyde`) was run on one half of the questions and scored on the other half, then swapped. This measures whether the *procedure* generalises, which is what matters before changing defaults.

| Fold | Train n | Test n | Test: default | Test: tuned | Parameters chosen on train |
|---|---|---|---|---|---|
| 1 | 7 | 8 | 0.92 | 0.80 | {"use_hyde": false, "dense_weight": 0.5, "sparse_weight": 2.0, "rrf_k": 10, "dense_top_k": 10, "bm25_k1": 0.9} |
| 2 | 8 | 7 | 0.67 | 0.74 | {"dense_top_k": 5, "sparse_top_k": 10} |

**Held-out gain: -0.027 composite (95% CI -0.205..+0.115; P(not better) = 0.60; n = 15).**

Parameters the tuner would choose on the *full* golden set (composite 0.801 → 0.908 in-sample, optimistic): `{"rrf_k": 10, "dense_top_k": 5, "sparse_top_k": 10, "bm25_b": 0.4}`

## 8. Chunking / ingest sweep (each row re-ingests the corpus)

| Parameter | Value | Chunks | recall@5 | MRR | nDCG | composite | Δ vs default [95% CI] | sig. |
|---|---|---|---|---|---|---|---|---|
| max_chunk_tokens | 128 | 174 | 0.77 | 0.76 | 0.70 | 0.74 | -0.058 [-0.128, +0.000] |  |
| max_chunk_tokens | 192 | 129 | 0.83 | 0.71 | 0.71 | 0.76 | -0.041 [-0.099, +0.000] |  |
| max_chunk_tokens | 384 | 98 | 0.83 | 0.79 | 0.77 | 0.80 | +0.000 [+0.000, +0.000] |  |
| semantic_breakpoint_percentile | 75 | 111 | 0.83 | 0.76 | 0.74 | 0.78 | -0.017 [-0.052, +0.000] |  |
| semantic_breakpoint_percentile | 85 | 111 | 0.83 | 0.76 | 0.74 | 0.78 | -0.017 [-0.052, +0.000] |  |
| semantic_breakpoint_percentile | 95 | 110 | 0.83 | 0.79 | 0.77 | 0.80 | +0.000 [+0.000, +0.000] |  |
| overlap_tokens | 0 | 110 | 0.88 | 0.71 | 0.74 | 0.79 | -0.014 [-0.074, +0.043] |  |
| overlap_tokens | 64 | 110 | 0.80 | 0.79 | 0.74 | 0.78 | -0.023 [-0.083, +0.029] |  |
| entity_aware | False | 128 | 0.83 | 0.76 | 0.74 | 0.78 | -0.017 [-0.052, +0.000] |  |
| min_chunk_tokens | 32 | 136 | 0.83 | 0.71 | 0.70 | 0.75 | -0.046 [-0.144, +0.050] |  |
| min_chunk_tokens | 96 | 102 | 0.90 | 0.79 | 0.81 | 0.84 | +0.038 [+0.000, +0.095] |  |

## 9. Per-question results (default mode)

| Q | Category | Question | recall@5 | RR | nDCG | lenient recall |
|---|---|---|---|---|---|---|
| q01 | abstract | How do criminals hide illicit money by passing it through several comp | 1.00 | 0.50 | 0.69 | 1.00 |
| q02 | abstract | What are the warning signs of breaking up cash into small amounts to a | 1.00 | 1.00 | 1.00 | 1.00 |
| q03 | abstract | When must a suspicious activity report be filed after detection? | 1.00 | 1.00 | 1.00 | 1.00 |
| q04 | abstract | How should an analyst handle a possible sanctions name match that turn | 0.50 | 1.00 | 0.61 | 0.50 |
| q05 | abstract | What enhanced checks apply to politically connected customers? | 1.00 | 1.00 | 1.00 | 1.00 |
| q06 | specific | Why did the bank flag Meridian Holdings Ltd? | 0.67 | 0.50 | 0.53 | 0.67 |
| q07 | specific | Which accounts form the loop that returned money to Meridian Holdings? | 0.33 | 0.33 | 0.23 | 0.33 |
| q08 | abstract | How do mule networks collect funds from many small accounts? | 0.50 | 0.50 | 0.39 | 0.50 |
| q09 | specific | Who is Elena Voss and what is she linked to? | 1.00 | 1.00 | 1.00 | 1.00 |
| q10 | abstract | How can inflated invoices be used to move value across borders? | 1.00 | 1.00 | 1.00 | 1.00 |
| q11 | specific | Show everything about case FC-1099 | 0.50 | 0.50 | 0.39 | 0.50 |
| q12 | specific | Which chart shows the sudden spike in outgoing wires for ACC-10417? | 1.00 | 1.00 | 1.00 | 1.00 |
| q13 | specific | Is there a diagram of who owns the accounts in the Cyprus case? | 1.00 | 1.00 | 1.00 | 1.00 |
| q14 | abstract | What happens when money leaves an account almost immediately after it  | 1.00 | 0.50 | 0.69 | 1.00 |
| q15 | specific | What did the analyst conclude about Silverline Textiles GmbH? | 1.00 | 1.00 | 1.00 | 1.00 |

## Limitations

- The corpus is small and synthetic; retrieval depth is a large fraction of it (see audit), so conclusions about top-k and fusion do not transfer to a large corpus.
- The golden set is small; the confidence intervals above are the honest measure of what can be concluded.
- Hypothetical documents are cached from one generation; HyDE variance across generations is not measured.
- Generation-quality parameters (answer model/effort/tokens) are out of scope: they do not change which chunks are retrieved.
