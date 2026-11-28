# Retrieval triage report

Generated 2026-11-28 06:23 by `eval/retrieval_triage.py` · k = 8 · 36 golden questions · 110 chunks · index version `20261128T054936-6378` · run time 213s

Scores are item-level over evidence items: **recall@k** (fraction of required evidence found in the top-k), **MRR** (rank of the first relevant chunk), **nDCG@k**, and a **composite** = 0.4·recall + 0.3·MRR + 0.3·nDCG (the tuning objective). *Strict* requires the evidence phrase inside the retrieved chunk; *lenient* only requires the right file. Intervals are 95% bootstrap over questions.

## Executive summary

- Out-of-the-box (HyDE on): strict recall@8 **0.94**, MRR **0.67**, nDCG **0.74** (lenient file-level recall 0.99, hit@8 1.00).
- HyDE vs plain: -0.014 composite (95% CI -0.053..+0.022).
- Cross-validated tuning gain: -0.000 (95% CI -0.048..+0.046) on 36 held-out questions.
- Missed evidence items (default mode): 3; by cause: {'candidate_ranked_below_k': 3}.
- Golden-set findings: 0 high, 3 medium.

## Ranked recommendations

| # | Priority | Recommendation | Evidence | Action | Confidence |
|---|---|---|---|---|---|
| 1 | P1 | Make the golden set chunk-aware | 3/40 evidence items are file-level: ANY chunk of the right file counts, so recall and hit@k are inflated and cannot tell a right chunk from a wrong one. Add `phrases` to each item. Strict scoring lowers mean recall@8 from 0.99 (file-level) to 0.94. | Add `evidence: [{sources, phrases}]` to every question (phrases survive re-chunking). | high |
| 2 | P2 | Grow the golden set | 36 questions: a 95% interval on a score near 0.8 is about ±0.13, so differences smaller than ~0.26 between configurations are indistinguishable from noise. Grow the set before trusting fine-grained tuning. | Add questions per category (target ≥ 8 each, ≥ 60 total) incl. paraphrases, multi-hop, identifiers, images and negatives. | high |
| 3 | P2 | Keep default retrieval hyperparameters | Held-out gain from tuning is -0.000 (95% CI -0.048..+0.046, n=36): indistinguishable from noise. Any single-parameter 'winner' in the sensitivity tables is likely noise. | Do not change defaults on this evidence; grow the golden set first. | high |
| 4 | P2 | HyDE shows no measurable retrieval effect | HyDE vs plain: -0.014 composite (95% CI -0.053..+0.022) - not distinguishable from zero. It adds ~2.9s and ~600 tokens ($0.0002) per question. Hybrid BM25+entity retrieval already handles this small, lexically close corpus. | Decide on cost/latency grounds; re-test on a larger corpus before drawing conclusions. | medium |
| 5 | P2 | Hyperparameter audit: dense_top_k=20 / sparse_top_k=20 are 18% / 18% of the 110-chunk corpus… | dense_top_k=20 / sparse_top_k=20 are 18% / 18% of the 110-chunk corpus: candidate recall is nearly exhaustive here, so results will NOT transfer to a corpus 100x larger. Re-run the triage on a bigger corpus before trusting retrieval-depth tuning. | See message. | medium |
| 6 | P3 | Relevant chunk is retrieved but ranked below k (3 items) | Failure cause counted over all missed evidence items. | Tune fusion: weights (dense vs sparse), rrf_k, or add a reranker. | medium |

## 1. Golden-set audit

| Severity | Code | Finding | Questions |
|---|---|---|---|
| medium | file_level_relevance | 3/40 evidence items are file-level: ANY chunk of the right file counts, so recall and hit@k are inflated and cannot tell a right chunk from a wrong one. Add `phrases` to each item. | q34, q35, q36 |
| medium | small_sample | 36 questions: a 95% interval on a score near 0.8 is about ±0.13, so differences smaller than ~0.26 between configurations are indistinguishable from noise. Grow the set before trusting fine-grained tuning. | - |
| medium | thin_categories | categories with < 5 questions give per-category numbers that mean little: fact (2), identifier (4), image (3), multihop (3), numeric (3) | - |
| low | lexical_leakage | 7 questions reuse almost every content word of their evidence, so BM25 solves them trivially and they say little about semantic / HyDE retrieval | q08, q16, q19, q20, q24, q25, q26 |
| info | reference_answers | 5/36 questions have a reference answer (answer-quality KPIs such as WER need one) | - |
| info | no_negative_questions | no unanswerable / out-of-corpus questions, so false-positive retrieval and abstention cannot be measured | - |

Category mix: concept (7), entity (5), fact (2), identifier (4), image (3), multihop (3), numeric (3), procedure (9)

## 2. Hyperparameter audit (static checks of the current defaults)

| Severity | Finding |
|---|---|
| high | dense_top_k=20 / sparse_top_k=20 are 18% / 18% of the 110-chunk corpus: candidate recall is nearly exhaustive here, so results will NOT transfer to a corpus 100x larger. Re-run the triage on a bigger corpus before trusting retrieval-depth tuning. |
| info | median chunk = 132 WordPiece tokens, corpus = 110 chunks, 17 source files. |

## 3. Baseline

| Mode | Category | n | recall@8 | hit@8 | MRR | nDCG | composite [95% CI] | lenient recall |
|---|---|---|---|---|---|---|---|---|
| plain | all | 36 | 0.96 | 0.97 | 0.69 | 0.75 | 0.82 [0.74, 0.88] | 1.00 |
| plain | concept | 7 | 1.00 | 1.00 | 0.81 | 0.86 | 0.90 [0.77, 1.00] | 1.00 |
| plain | entity | 5 | 1.00 | 1.00 | 0.75 | 0.81 | 0.87 [0.71, 1.00] | 1.00 |
| plain | fact | 2 | 0.50 | 0.50 | 0.12 | 0.22 | 0.30 [0.00, 0.60] | 1.00 |
| plain | identifier | 4 | 1.00 | 1.00 | 0.62 | 0.73 | 0.81 [0.74, 0.93] | 1.00 |
| plain | image | 3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 [1.00, 1.00] | 1.00 |
| plain | multihop | 3 | 0.83 | 1.00 | 0.39 | 0.48 | 0.59 [0.47, 0.66] | 1.00 |
| plain | numeric | 3 | 1.00 | 1.00 | 0.33 | 0.50 | 0.65 [0.56, 0.74] | 1.00 |
| plain | procedure | 9 | 1.00 | 1.00 | 0.81 | 0.86 | 0.90 [0.81, 0.97] | 1.00 |
| HyDE | all | 36 | 0.94 | 0.97 | 0.67 | 0.74 | 0.80 [0.72, 0.87] | 0.99 |
| HyDE | concept | 7 | 1.00 | 1.00 | 0.76 | 0.82 | 0.88 [0.76, 0.96] | 1.00 |
| HyDE | entity | 5 | 1.00 | 1.00 | 0.71 | 0.78 | 0.85 [0.68, 1.00] | 1.00 |
| HyDE | fact | 2 | 0.50 | 0.50 | 0.17 | 0.25 | 0.33 [0.00, 0.65] | 1.00 |
| HyDE | identifier | 4 | 1.00 | 1.00 | 0.62 | 0.73 | 0.81 [0.74, 0.93] | 1.00 |
| HyDE | image | 3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 [1.00, 1.00] | 1.00 |
| HyDE | multihop | 3 | 0.67 | 1.00 | 0.33 | 0.37 | 0.48 [0.39, 0.65] | 0.83 |
| HyDE | numeric | 3 | 1.00 | 1.00 | 0.56 | 0.66 | 0.77 [0.56, 1.00] | 1.00 |
| HyDE | procedure | 9 | 1.00 | 1.00 | 0.76 | 0.82 | 0.87 [0.78, 0.97] | 1.00 |

HyDE bypassed (identifier lookups) on 3 of 36 questions.

## 4. Failure diagnosis (missed evidence items)

| Mode | Q | Category | Question | Evidence (sources · phrases) | Cause | Ranks (dense/sparse/image/fused) | Best channel |
|---|---|---|---|---|---|---|---|
| plain | q17 | fact | Why did the bank flag Meridian Holdings Ltd? | sar_FC-1042.md · structuring / USD 10,000 | candidate_ranked_below_k | 10/–/–/15 | dense |
| plain | q31 | multihop | Which accounts form the loop that returned money to Meridian | case_notes_FC-1042.md · ACC-40722 | candidate_ranked_below_k | 2/18/–/9 | dense |
| hyde | q17 | fact | Why did the bank flag Meridian Holdings Ltd? | sar_FC-1042.md · structuring / USD 10,000 | candidate_ranked_below_k | 6/–/–/13 | dense |
| hyde | q31 | multihop | Which accounts form the loop that returned money to Meridian | case_notes_FC-1042.md · ACC-40722 | candidate_ranked_below_k | 1/18/–/10 | dense |
| hyde | q32 | multihop | Who is linked to the company that received the six sub-thres | case_notes_FC-1042.md,cases.json · Nadia Okafor | candidate_ranked_below_k | –/12/–/20 | sparse |

Causes: `no_chunk_contains_evidence` = gold wrong or chunking split the phrase · `not_in_any_candidate_list` = never retrieved · `candidate_ranked_below_k` = retrieved but fused too low · `dropped_by_rerank` = pushed out by graph rerank.

## 5. Image channel

- Text questions with an image chunk in their top-8: **33%** (11/33); of those, ones that also missed evidence: **6%**. (Image captions match text queries legitimately, so presence alone is not harm.)
- CLIP similarity of the **correct** image for image questions: 0.242, 0.310, 0.330.
- CLIP similarity of **wrong** images returned: max 0.351, median 0.236, n=105.

## 6. One-at-a-time sensitivity (each parameter varied alone; others at default)

Δ is the paired composite difference versus the default value; ★ = 95% CI excludes zero. **47 comparisons were made, so about 2 ★ rows are expected by chance alone**, and rows that vary the same underlying switch (e.g. graph_hops=0, graph_boost=0 and graph_reserved_slots=0 all disable the graph; sparse_weight=0.5 equals dense_weight=2.0) are one finding, not several. Treat a ★ as a lead to confirm, not a result.

### HyDE off

| Parameter | Value | recall@8 | MRR | nDCG | composite | Δ vs default [95% CI] | sig. |
|---|---|---|---|---|---|---|---|
| dense_weight | 0.5 | 0.96 | 0.66 | 0.73 | 0.80 | -0.013 [-0.046, +0.019] |  |
| dense_weight | 0.75 | 0.96 | 0.69 | 0.75 | 0.81 | -0.000 [-0.019, +0.016] |  |
| dense_weight | **1.0** (default) | 0.96 | 0.69 | 0.75 | 0.82 | – |  |
| dense_weight | 1.5 | 0.96 | 0.69 | 0.75 | 0.82 | +0.001 [-0.022, +0.029] |  |
| dense_weight | 2.0 | 0.97 | 0.72 | 0.78 | 0.84 | +0.024 [-0.009, +0.060] |  |
| sparse_weight | 0.5 | 0.97 | 0.67 | 0.75 | 0.81 | -0.002 [-0.038, +0.032] |  |
| sparse_weight | 0.75 | 0.96 | 0.67 | 0.74 | 0.81 | -0.007 [-0.039, +0.022] |  |
| sparse_weight | **1.0** (default) | 0.96 | 0.69 | 0.75 | 0.82 | – |  |
| sparse_weight | 1.5 | 0.96 | 0.68 | 0.75 | 0.81 | -0.005 [-0.030, +0.016] |  |
| sparse_weight | 2.0 | 0.96 | 0.69 | 0.75 | 0.82 | +0.002 [-0.036, +0.038] |  |
| rrf_k | 10 | 0.96 | 0.71 | 0.76 | 0.82 | +0.009 [-0.030, +0.047] |  |
| rrf_k | 30 | 0.96 | 0.70 | 0.76 | 0.82 | +0.006 [-0.014, +0.025] |  |
| rrf_k | **60** (default) | 0.96 | 0.69 | 0.75 | 0.82 | – |  |
| rrf_k | 100 | 0.96 | 0.67 | 0.74 | 0.81 | -0.007 [-0.022, +0.000] |  |
| dense_top_k | 5 | 0.93 | 0.66 | 0.72 | 0.78 | -0.030 [-0.099, +0.037] |  |
| dense_top_k | 10 | 0.97 | 0.67 | 0.74 | 0.81 | -0.001 [-0.043, +0.038] |  |
| dense_top_k | **20** (default) | 0.96 | 0.69 | 0.75 | 0.82 | – |  |
| dense_top_k | 40 | 0.93 | 0.67 | 0.74 | 0.79 | -0.021 [-0.056, +0.000] |  |
| sparse_top_k | 5 | 0.94 | 0.69 | 0.74 | 0.81 | -0.009 [-0.053, +0.035] |  |
| sparse_top_k | 10 | 0.94 | 0.68 | 0.74 | 0.80 | -0.012 [-0.038, +0.009] |  |
| sparse_top_k | **20** (default) | 0.96 | 0.69 | 0.75 | 0.82 | – |  |
| sparse_top_k | 40 | 0.96 | 0.66 | 0.73 | 0.80 | -0.014 [-0.038, +0.000] |  |
| bm25_k1 | 0.9 | 0.96 | 0.68 | 0.75 | 0.81 | -0.004 [-0.033, +0.025] |  |
| bm25_k1 | 1.2 | 0.96 | 0.70 | 0.77 | 0.82 | +0.010 [-0.000, +0.029] |  |
| bm25_k1 | **1.5** (default) | 0.96 | 0.69 | 0.75 | 0.82 | – |  |
| bm25_k1 | 2.0 | 0.96 | 0.69 | 0.76 | 0.82 | +0.004 [-0.000, +0.014] |  |
| bm25_b | 0.4 | 0.96 | 0.70 | 0.76 | 0.82 | +0.007 [-0.020, +0.038] |  |
| bm25_b | 0.6 | 0.96 | 0.69 | 0.75 | 0.82 | +0.001 [-0.023, +0.028] |  |
| bm25_b | **0.75** (default) | 0.96 | 0.69 | 0.75 | 0.82 | – |  |
| bm25_b | 0.9 | 0.96 | 0.68 | 0.75 | 0.81 | -0.003 [-0.022, +0.013] |  |
| graph_hops | 0 | 0.96 | 0.69 | 0.75 | 0.82 | +0.000 [-0.035, +0.034] |  |
| graph_hops | 1 | 0.96 | 0.67 | 0.74 | 0.81 | -0.009 [-0.034, +0.007] |  |
| graph_hops | **2** (default) | 0.96 | 0.69 | 0.75 | 0.82 | – |  |
| graph_hops | 3 | 0.96 | 0.69 | 0.75 | 0.82 | +0.000 [+0.000, +0.000] |  |
| graph_boost | 0.0 | 0.96 | 0.69 | 0.75 | 0.82 | +0.000 [-0.035, +0.034] |  |
| graph_boost | 0.15 | 0.96 | 0.69 | 0.76 | 0.82 | +0.005 [+0.000, +0.012] |  |
| graph_boost | **0.3** (default) | 0.96 | 0.69 | 0.75 | 0.82 | – |  |
| graph_boost | 0.6 | 0.96 | 0.66 | 0.73 | 0.80 | -0.014 [-0.036, +0.000] |  |
| graph_boost | 1.0 | 0.96 | 0.66 | 0.73 | 0.80 | -0.015 [-0.037, +0.000] |  |
| image_weight | 0.0 | 0.96 | 0.72 | 0.77 | 0.83 | +0.016 [-0.008, +0.044] |  |
| image_weight | 0.1 | 0.96 | 0.70 | 0.76 | 0.82 | +0.008 [-0.014, +0.031] |  |
| image_weight | **0.25** (default) | 0.96 | 0.69 | 0.75 | 0.82 | – |  |
| image_weight | 0.5 | 0.96 | 0.67 | 0.74 | 0.81 | -0.007 [-0.022, +0.000] |  |
| image_weight | 1.0 | 0.96 | 0.61 | 0.70 | 0.78 | -0.038 [-0.068, -0.012] | ★ |
| graph_reserved_slots | 0 | 0.97 | 0.69 | 0.76 | 0.82 | +0.007 [+0.000, +0.022] |  |
| graph_reserved_slots | 1 | 0.97 | 0.69 | 0.76 | 0.82 | +0.007 [+0.000, +0.022] |  |
| graph_reserved_slots | **2** (default) | 0.96 | 0.69 | 0.75 | 0.82 | – |  |
| graph_reserved_slots | 3 | 0.93 | 0.68 | 0.74 | 0.80 | -0.015 [-0.046, +0.000] |  |
| max_neighbors_per_node | 5 | 0.96 | 0.67 | 0.74 | 0.80 | -0.010 [-0.033, +0.002] |  |
| max_neighbors_per_node | 10 | 0.96 | 0.67 | 0.74 | 0.80 | -0.011 [-0.033, +0.000] |  |
| max_neighbors_per_node | **20** (default) | 0.96 | 0.69 | 0.75 | 0.82 | – |  |
| max_neighbors_per_node | 50 | 0.96 | 0.69 | 0.75 | 0.82 | +0.000 [+0.000, +0.000] |  |

### HyDE on (cached hypothetical docs)

| Parameter | Value | recall@8 | MRR | nDCG | composite | Δ vs default [95% CI] | sig. |
|---|---|---|---|---|---|---|---|
| hyde_blend_alpha | 0.0 | 0.96 | 0.69 | 0.75 | 0.82 | +0.014 [-0.022, +0.053] |  |
| hyde_blend_alpha | 0.3 | 0.96 | 0.67 | 0.74 | 0.81 | +0.006 [-0.019, +0.032] |  |
| hyde_blend_alpha | 0.5 | 0.96 | 0.68 | 0.75 | 0.81 | +0.010 [-0.015, +0.035] |  |
| hyde_blend_alpha | **0.7** (default) | 0.94 | 0.67 | 0.74 | 0.80 | – |  |
| hyde_blend_alpha | 0.85 | 0.93 | 0.67 | 0.73 | 0.79 | -0.006 [-0.035, +0.017] |  |
| hyde_blend_alpha | 1.0 | 0.96 | 0.68 | 0.74 | 0.81 | +0.008 [-0.027, +0.042] |  |
| hyde_num_docs | **1** (default) | 0.94 | 0.67 | 0.74 | 0.80 | – |  |
| hyde_num_docs | 2 | 0.94 | 0.70 | 0.76 | 0.82 | +0.017 [-0.013, +0.050] |  |
| hyde_num_docs | 3 | 0.94 | 0.75 | 0.80 | 0.84 | +0.042 [+0.011, +0.079] | ★ |

## 7. Cross-validated tuning

The tuner (coordinate ascent over the grids above, including `use_hyde`) was run on one half of the questions and scored on the other half, then swapped. This measures whether the *procedure* generalises, which is what matters before changing defaults.

| Fold | Train n | Test n | Test: default | Test: tuned | Parameters chosen on train |
|---|---|---|---|---|---|
| 1 | 18 | 18 | 0.79 | 0.78 | {"use_hyde": false, "dense_weight": 2.0, "rrf_k": 30, "bm25_k1": 0.9, "graph_hops": 0} |
| 2 | 18 | 18 | 0.81 | 0.82 | {"dense_weight": 0.75, "sparse_top_k": 10, "hyde_blend_alpha": 0.85} |

**Held-out gain: -0.000 composite (95% CI -0.048..+0.046; P(not better) = 0.50; n = 36).**

Parameters the tuner would choose on the *full* golden set (composite 0.801 → 0.886 in-sample, optimistic): `{"dense_weight": 1.5, "sparse_weight": 0.5, "graph_hops": 0, "image_weight": 0.0, "bm25_k1": 1.2}`

## 8. Chunking / ingest sweep (each row re-ingests the corpus)

| Parameter | Value | Chunks | recall@8 | MRR | nDCG | composite | Δ vs default [95% CI] | sig. |
|---|---|---|---|---|---|---|---|---|
| max_chunk_tokens | 128 | 174 | 0.92 | 0.64 | 0.70 | 0.77 | -0.032 [-0.104, +0.037] |  |
| max_chunk_tokens | 192 | 129 | 0.96 | 0.68 | 0.75 | 0.81 | +0.009 [-0.029, +0.050] |  |
| max_chunk_tokens | 384 | 98 | 0.94 | 0.69 | 0.75 | 0.81 | +0.010 [+0.000, +0.029] |  |
| semantic_breakpoint_percentile | 75 | 111 | 0.94 | 0.65 | 0.72 | 0.79 | -0.011 [-0.042, +0.019] |  |
| semantic_breakpoint_percentile | 85 | 111 | 0.94 | 0.65 | 0.72 | 0.79 | -0.011 [-0.042, +0.019] |  |
| semantic_breakpoint_percentile | 95 | 110 | 0.94 | 0.67 | 0.74 | 0.80 | +0.000 [+0.000, +0.000] |  |
| overlap_tokens | 0 | 110 | 0.92 | 0.60 | 0.68 | 0.75 | -0.049 [-0.103, -0.004] | ★ |
| overlap_tokens | 64 | 110 | 0.97 | 0.74 | 0.79 | 0.85 | +0.047 [-0.004, +0.109] |  |
| entity_aware | False | 128 | 0.96 | 0.70 | 0.76 | 0.82 | +0.019 [+0.000, +0.045] |  |
| min_chunk_tokens | 32 | 136 | 0.88 | 0.63 | 0.69 | 0.74 | -0.056 [-0.148, +0.028] |  |
| min_chunk_tokens | 96 | 102 | 0.99 | 0.68 | 0.75 | 0.82 | +0.023 [-0.029, +0.081] |  |

## 9. Per-question results (default mode)

| Q | Category | Question | recall@8 | RR | nDCG | lenient recall |
|---|---|---|---|---|---|---|
| q01 | concept | How do criminals hide illicit money by passing it through several comp | 1.00 | 1.00 | 1.00 | 1.00 |
| q02 | concept | What are the warning signs of breaking up cash into small amounts to a | 1.00 | 1.00 | 1.00 | 1.00 |
| q03 | concept | How can inflated invoices be used to move value across borders? | 1.00 | 1.00 | 1.00 | 1.00 |
| q04 | concept | What happens when money leaves an account almost immediately after it  | 1.00 | 0.50 | 0.63 | 1.00 |
| q05 | concept | Why would funds come back to where they started after passing through  | 1.00 | 1.00 | 1.00 | 1.00 |
| q06 | concept | How do fraudsters recruit ordinary people to move money for them? | 1.00 | 0.50 | 0.63 | 1.00 |
| q07 | concept | What makes a company look suspicious when nobody seems to actually run | 1.00 | 0.33 | 0.50 | 1.00 |
| q08 | procedure | When must a suspicious activity report be filed after detection? | 1.00 | 1.00 | 1.00 | 1.00 |
| q09 | procedure | How should an analyst handle a possible sanctions name match that turn | 1.00 | 1.00 | 1.00 | 1.00 |
| q10 | procedure | What enhanced checks apply to politically connected customers? | 1.00 | 0.50 | 0.63 | 1.00 |
| q11 | procedure | Who must review cases involving possible sanctions exposure or very la | 1.00 | 1.00 | 1.00 | 1.00 |
| q12 | procedure | How long must we keep AML records? | 1.00 | 0.50 | 0.63 | 1.00 |
| q13 | procedure | What are the steps when a payment really does match a sanctions list? | 1.00 | 1.00 | 1.00 | 1.00 |
| q14 | procedure | At what ownership percentage must beneficial owners be identified? | 1.00 | 1.00 | 1.00 | 1.00 |
| q15 | procedure | Is it allowed to tell a customer that we filed a report on them? | 1.00 | 0.33 | 0.50 | 1.00 |
| q16 | procedure | What is the deadline if no suspect can be identified? | 1.00 | 0.50 | 0.63 | 1.00 |
| q17 | fact | Why did the bank flag Meridian Holdings Ltd? | 0.00 | 0.00 | 0.00 | 1.00 |
| q18 | fact | What did the analyst conclude about Silverline Textiles GmbH? | 1.00 | 0.33 | 0.50 | 1.00 |
| q19 | entity | Who is the nominee director of Kestrel Imports Ltd? | 1.00 | 1.00 | 1.00 | 1.00 |
| q20 | entity | Who holds account ACC-50101? | 1.00 | 1.00 | 1.00 | 1.00 |
| q21 | entity | Which country is Aurora Trading LLC based in? | 1.00 | 1.00 | 1.00 | 1.00 |
| q22 | entity | Who directs Meridian Holdings Ltd? | 1.00 | 0.20 | 0.39 | 1.00 |
| q23 | entity | What typologies were identified for case FC-1077? | 1.00 | 0.33 | 0.50 | 1.00 |
| q24 | identifier | show me ACC-10417 | 1.00 | 0.50 | 0.63 | 1.00 |
| q25 | identifier | what is acc-20533? | 1.00 | 1.00 | 1.00 | 1.00 |
| q26 | identifier | FC-1077 | 1.00 | 0.50 | 0.63 | 1.00 |
| q27 | identifier | Show everything about case FC-1099 | 1.00 | 0.50 | 0.65 | 1.00 |
| q28 | numeric | Which transfer sent USD 49,800 back to the origin account? | 1.00 | 1.00 | 1.00 | 1.00 |
| q29 | numeric | How much did ACC-50101 forward to the crypto exchange? | 1.00 | 0.50 | 0.63 | 1.00 |
| q30 | numeric | How many accounts paid the collection account in the mule case? | 1.00 | 0.17 | 0.36 | 1.00 |
| q31 | multihop | Which accounts form the loop that returned money to Meridian Holdings? | 0.50 | 0.33 | 0.31 | 0.50 |
| q32 | multihop | Who is linked to the company that received the six sub-threshold wires | 0.50 | 0.33 | 0.31 | 1.00 |
| q33 | multihop | Which BVI company received money from the Cypriot importer, and what w | 1.00 | 0.33 | 0.50 | 1.00 |
| q34 | image | Which chart shows the sudden spike in outgoing wires for ACC-10417? | 1.00 | 1.00 | 1.00 | 1.00 |
| q35 | image | Is there a diagram of who owns the accounts in the Cyprus case? | 1.00 | 1.00 | 1.00 | 1.00 |
| q36 | image | Show the picture of accounts feeding the mule collection account | 1.00 | 1.00 | 1.00 | 1.00 |

## Limitations

- The corpus is small and synthetic; retrieval depth is a large fraction of it (see audit), so conclusions about top-k and fusion do not transfer to a large corpus.
- The golden set is small; the confidence intervals above are the honest measure of what can be concluded.
- Hypothetical documents are cached from one generation; HyDE variance across generations is not measured.
- Generation-quality parameters (answer model/effort/tokens) are out of scope: they do not change which chunks are retrieved.
