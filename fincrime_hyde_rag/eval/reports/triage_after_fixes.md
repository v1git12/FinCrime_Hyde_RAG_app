# Retrieval triage report

Generated 2026-11-28 06:16 by `eval/retrieval_triage.py` · k = 5 · 36 golden questions · 110 chunks · index version `20261128T054936-6378` · run time 242s

Scores are item-level over evidence items: **recall@k** (fraction of required evidence found in the top-k), **MRR** (rank of the first relevant chunk), **nDCG@k**, and a **composite** = 0.4·recall + 0.3·MRR + 0.3·nDCG (the tuning objective). *Strict* requires the evidence phrase inside the retrieved chunk; *lenient* only requires the right file. Intervals are 95% bootstrap over questions.

## Executive summary

- Out-of-the-box (HyDE on): strict recall@5 **0.88**, MRR **0.66**, nDCG **0.71** (lenient file-level recall 0.94, hit@5 0.97).
- HyDE vs plain: +0.027 composite (95% CI -0.030..+0.091).
- Cross-validated tuning gain: -0.002 (95% CI -0.098..+0.083) on 36 held-out questions.
- Missed evidence items (default mode): 6; by cause: {'candidate_ranked_below_k': 4, 'dropped_by_rerank': 2}.
- Golden-set findings: 0 high, 3 medium.

## Before / after (vs `triage_before_fixes.json`)

Previous run: 36 questions, 110 chunks, k=5. Same question set.

| Mode | Scoring | recall | MRR | nDCG | composite |
|---|---|---|---|---|---|
| plain | strict | 0.72 → 0.82 (+0.10) | 0.55 → 0.66 (+0.11) | 0.58 → 0.69 (+0.11) | 0.63 → 0.73 (+0.11) |
| plain | lenient | 0.90 → 0.94 (+0.04) | 0.68 → 0.78 (+0.10) | 0.73 → 0.81 (+0.09) | 0.78 → 0.86 (+0.07) |
| hyde | strict | 0.78 → 0.88 (+0.10) | 0.57 → 0.66 (+0.09) | 0.61 → 0.71 (+0.10) | 0.67 → 0.76 (+0.09) |
| hyde | lenient | 0.93 → 0.94 (+0.01) | 0.72 → 0.78 (+0.06) | 0.76 → 0.82 (+0.06) | 0.82 → 0.86 (+0.04) |

## Ranked recommendations

| # | Priority | Recommendation | Evidence | Action | Confidence |
|---|---|---|---|---|---|
| 1 | P1 | Make the golden set chunk-aware | 3/40 evidence items are file-level: ANY chunk of the right file counts, so recall and hit@k are inflated and cannot tell a right chunk from a wrong one. Add `phrases` to each item. Strict scoring lowers mean recall@5 from 0.94 (file-level) to 0.88. | Add `evidence: [{sources, phrases}]` to every question (phrases survive re-chunking). | high |
| 2 | P2 | Grow the golden set | 36 questions: a 95% interval on a score near 0.8 is about ±0.13, so differences smaller than ~0.26 between configurations are indistinguishable from noise. Grow the set before trusting fine-grained tuning. | Add questions per category (target ≥ 8 each, ≥ 60 total) incl. paraphrases, multi-hop, identifiers, images and negatives. | high |
| 3 | P2 | Keep default retrieval hyperparameters | Held-out gain from tuning is -0.002 (95% CI -0.098..+0.083, n=36): indistinguishable from noise. Any single-parameter 'winner' in the sensitivity tables is likely noise. | Do not change defaults on this evidence; grow the golden set first. | high |
| 4 | P2 | HyDE shows no measurable retrieval effect | HyDE vs plain: +0.027 composite (95% CI -0.030..+0.091) - not distinguishable from zero. It adds ~2.9s and ~600 tokens ($0.0002) per question. Hybrid BM25+entity retrieval already handles this small, lexically close corpus. | Decide on cost/latency grounds; re-test on a larger corpus before drawing conclusions. | medium |
| 5 | P2 | Images intrude on text questions | 30% of text questions have an image chunk in their top-5. CLIP similarity of the correct image: min 0.242; of wrong images: max 0.351. | Add a CLIP similarity floor and its own fusion weight. | medium |
| 6 | P2 | Hyperparameter audit: dense_top_k=20 / sparse_top_k=20 are 18% / 18% of the 110-chunk corpus… | dense_top_k=20 / sparse_top_k=20 are 18% / 18% of the 110-chunk corpus: candidate recall is nearly exhaustive here, so results will NOT transfer to a corpus 100x larger. Re-run the triage on a bigger corpus before trusting retrieval-depth tuning. | See message. | medium |
| 7 | P3 | Relevant chunk is retrieved but ranked below k (4 items) | Failure cause counted over all missed evidence items. | Tune fusion: weights (dense vs sparse), rrf_k, or add a reranker. | medium |
| 8 | P3 | Relevant chunk is dropped by the graph rerank / reserved slots (2 items) | Failure cause counted over all missed evidence items. | Lower graph_boost / graph_reserved_slots or raise final_top_k. | medium |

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

| Mode | Category | n | recall@5 | hit@5 | MRR | nDCG | composite [95% CI] | lenient recall |
|---|---|---|---|---|---|---|---|---|
| plain | all | 36 | 0.82 | 0.86 | 0.66 | 0.69 | 0.73 [0.62, 0.84] | 0.94 |
| plain | concept | 7 | 0.86 | 0.86 | 0.79 | 0.80 | 0.82 [0.53, 1.00] | 1.00 |
| plain | entity | 5 | 0.80 | 0.80 | 0.70 | 0.73 | 0.75 [0.40, 1.00] | 1.00 |
| plain | fact | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 1.00 |
| plain | identifier | 4 | 0.88 | 1.00 | 0.62 | 0.66 | 0.74 [0.53, 0.93] | 0.88 |
| plain | image | 3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 [1.00, 1.00] | 1.00 |
| plain | multihop | 3 | 0.67 | 1.00 | 0.39 | 0.40 | 0.50 [0.39, 0.65] | 0.83 |
| plain | numeric | 3 | 0.67 | 0.67 | 0.28 | 0.38 | 0.46 [0.00, 0.74] | 0.67 |
| plain | procedure | 9 | 1.00 | 1.00 | 0.81 | 0.86 | 0.90 [0.81, 0.97] | 1.00 |
| HyDE | all | 36 | 0.88 | 0.92 | 0.66 | 0.71 | 0.76 [0.66, 0.85] | 0.94 |
| HyDE | concept | 7 | 1.00 | 1.00 | 0.76 | 0.82 | 0.88 [0.76, 0.96] | 1.00 |
| HyDE | entity | 5 | 0.80 | 0.80 | 0.67 | 0.70 | 0.73 [0.40, 1.00] | 1.00 |
| HyDE | fact | 2 | 0.50 | 0.50 | 0.17 | 0.25 | 0.33 [0.00, 0.65] | 1.00 |
| HyDE | identifier | 4 | 0.88 | 1.00 | 0.62 | 0.66 | 0.74 [0.53, 0.93] | 0.88 |
| HyDE | image | 3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 [1.00, 1.00] | 1.00 |
| HyDE | multihop | 3 | 0.67 | 1.00 | 0.33 | 0.37 | 0.48 [0.39, 0.65] | 0.83 |
| HyDE | numeric | 3 | 0.67 | 0.67 | 0.50 | 0.54 | 0.58 [0.00, 1.00] | 0.67 |
| HyDE | procedure | 9 | 1.00 | 1.00 | 0.76 | 0.82 | 0.87 [0.78, 0.97] | 1.00 |

HyDE bypassed (identifier lookups) on 3 of 36 questions.

## 4. Failure diagnosis (missed evidence items)

| Mode | Q | Category | Question | Evidence (sources · phrases) | Cause | Ranks (dense/sparse/image/fused) | Best channel |
|---|---|---|---|---|---|---|---|
| plain | q07 | concept | What makes a company look suspicious when nobody seems to ac | procedure_kyc_edd.md,typology_layering_s · nominee directors | dropped_by_rerank | 2/4/–/2 | dense |
| plain | q17 | fact | Why did the bank flag Meridian Holdings Ltd? | sar_FC-1042.md · structuring / USD 10,000 | candidate_ranked_below_k | 10/–/–/15 | dense |
| plain | q18 | fact | What did the analyst conclude about Silverline Textiles GmbH | case_notes_FC-1099.md · false positive | dropped_by_rerank | 3/6/–/4 | dense |
| plain | q22 | entity | Who directs Meridian Holdings Ltd? | cases.json,sar_FC-1042.md · Marek Lindqvist | dropped_by_rerank | 3/3/–/4 | dense |
| plain | q27 | identifier | Show everything about case FC-1099 | case_notes_FC-1099.md · FC-1099 | dropped_by_rerank | 5/4/–/4 | sparse |
| plain | q30 | numeric | How many accounts paid the collection account in the mule ca | sar_FC-1077.md · 8 inbound transfers / eight un | candidate_ranked_below_k | 5/8/–/6 | dense |
| plain | q31 | multihop | Which accounts form the loop that returned money to Meridian | case_notes_FC-1042.md · ACC-40722 | candidate_ranked_below_k | 2/18/–/9 | dense |
| plain | q32 | multihop | Who is linked to the company that received the six sub-thres | case_notes_FC-1042.md,cases.json · Nadia Okafor | dropped_by_rerank | 9/12/–/5 | dense |
| hyde | q17 | fact | Why did the bank flag Meridian Holdings Ltd? | sar_FC-1042.md · structuring / USD 10,000 | candidate_ranked_below_k | 6/–/–/13 | dense |
| hyde | q22 | entity | Who directs Meridian Holdings Ltd? | cases.json,sar_FC-1042.md · Marek Lindqvist | dropped_by_rerank | 4/3/–/5 | sparse |
| hyde | q27 | identifier | Show everything about case FC-1099 | case_notes_FC-1099.md · FC-1099 | dropped_by_rerank | 15/4/–/4 | sparse |
| hyde | q30 | numeric | How many accounts paid the collection account in the mule ca | sar_FC-1077.md · 8 inbound transfers / eight un | candidate_ranked_below_k | 5/8/–/6 | dense |
| hyde | q31 | multihop | Which accounts form the loop that returned money to Meridian | case_notes_FC-1042.md · ACC-40722 | candidate_ranked_below_k | 1/18/–/10 | dense |
| hyde | q32 | multihop | Who is linked to the company that received the six sub-thres | case_notes_FC-1042.md,cases.json · Nadia Okafor | candidate_ranked_below_k | –/12/–/20 | sparse |

Causes: `no_chunk_contains_evidence` = gold wrong or chunking split the phrase · `not_in_any_candidate_list` = never retrieved · `candidate_ranked_below_k` = retrieved but fused too low · `dropped_by_rerank` = pushed out by graph rerank.

## 5. Image channel

- Text questions with an image chunk in their top-5: **30%** (10/33).
- CLIP similarity of the **correct** image for image questions: 0.242, 0.310, 0.330.
- CLIP similarity of **wrong** images returned: max 0.351, median 0.236, n=105.

## 6. One-at-a-time sensitivity (each parameter varied alone; others at default)

Δ is the paired composite difference versus the default value; ★ = 95% CI excludes zero. **47 comparisons were made, so about 2 ★ rows are expected by chance alone**, and rows that vary the same underlying switch (e.g. graph_hops=0, graph_boost=0 and graph_reserved_slots=0 all disable the graph; sparse_weight=0.5 equals dense_weight=2.0) are one finding, not several. Treat a ★ as a lead to confirm, not a result.

### HyDE off

| Parameter | Value | recall@5 | MRR | nDCG | composite | Δ vs default [95% CI] | sig. |
|---|---|---|---|---|---|---|---|
| dense_weight | 0.5 | 0.85 | 0.64 | 0.69 | 0.74 | +0.004 [-0.041, +0.060] |  |
| dense_weight | 0.75 | 0.85 | 0.67 | 0.71 | 0.75 | +0.016 [-0.017, +0.064] |  |
| dense_weight | **1.0** (default) | 0.82 | 0.66 | 0.69 | 0.73 | – |  |
| dense_weight | 1.5 | 0.79 | 0.66 | 0.68 | 0.72 | -0.016 [-0.062, +0.022] |  |
| dense_weight | 2.0 | 0.83 | 0.69 | 0.72 | 0.76 | +0.024 [-0.044, +0.087] |  |
| sparse_weight | 0.5 | 0.81 | 0.64 | 0.68 | 0.72 | -0.017 [-0.102, +0.054] |  |
| sparse_weight | 0.75 | 0.82 | 0.65 | 0.68 | 0.73 | -0.007 [-0.039, +0.022] |  |
| sparse_weight | **1.0** (default) | 0.82 | 0.66 | 0.69 | 0.73 | – |  |
| sparse_weight | 1.5 | 0.85 | 0.66 | 0.70 | 0.75 | +0.011 [-0.026, +0.062] |  |
| sparse_weight | 2.0 | 0.85 | 0.68 | 0.70 | 0.75 | +0.018 [-0.031, +0.076] |  |
| rrf_k | 10 | 0.83 | 0.68 | 0.71 | 0.75 | +0.016 [-0.049, +0.084] |  |
| rrf_k | 30 | 0.85 | 0.68 | 0.71 | 0.76 | +0.022 [-0.012, +0.066] |  |
| rrf_k | **60** (default) | 0.82 | 0.66 | 0.69 | 0.73 | – |  |
| rrf_k | 100 | 0.82 | 0.65 | 0.68 | 0.73 | -0.007 [-0.022, +0.000] |  |
| dense_top_k | 5 | 0.92 | 0.66 | 0.71 | 0.78 | +0.043 [-0.055, +0.141] |  |
| dense_top_k | 10 | 0.86 | 0.66 | 0.70 | 0.75 | +0.015 [-0.074, +0.099] |  |
| dense_top_k | **20** (default) | 0.82 | 0.66 | 0.69 | 0.73 | – |  |
| dense_top_k | 40 | 0.83 | 0.65 | 0.70 | 0.74 | +0.003 [-0.009, +0.021] |  |
| sparse_top_k | 5 | 0.81 | 0.66 | 0.69 | 0.73 | -0.009 [-0.092, +0.070] |  |
| sparse_top_k | 10 | 0.85 | 0.66 | 0.70 | 0.75 | +0.011 [-0.024, +0.062] |  |
| sparse_top_k | **20** (default) | 0.82 | 0.66 | 0.69 | 0.73 | – |  |
| sparse_top_k | 40 | 0.81 | 0.63 | 0.67 | 0.71 | -0.023 [-0.086, +0.018] |  |
| bm25_k1 | 0.9 | 0.82 | 0.66 | 0.69 | 0.73 | -0.004 [-0.033, +0.025] |  |
| bm25_k1 | 1.2 | 0.82 | 0.68 | 0.71 | 0.74 | +0.010 [+0.000, +0.029] |  |
| bm25_k1 | **1.5** (default) | 0.82 | 0.66 | 0.69 | 0.73 | – |  |
| bm25_k1 | 2.0 | 0.85 | 0.68 | 0.71 | 0.76 | +0.021 [+0.000, +0.062] |  |
| bm25_b | 0.4 | 0.85 | 0.68 | 0.72 | 0.76 | +0.024 [-0.015, +0.071] |  |
| bm25_b | 0.6 | 0.82 | 0.66 | 0.70 | 0.74 | +0.001 [-0.023, +0.028] |  |
| bm25_b | **0.75** (default) | 0.82 | 0.66 | 0.69 | 0.73 | – |  |
| bm25_b | 0.9 | 0.85 | 0.66 | 0.70 | 0.75 | +0.013 [-0.022, +0.062] |  |
| graph_hops | 0 | 0.93 | 0.68 | 0.74 | 0.80 | +0.065 [-0.001, +0.137] |  |
| graph_hops | 1 | 0.78 | 0.64 | 0.66 | 0.70 | -0.034 [-0.101, +0.005] |  |
| graph_hops | **2** (default) | 0.82 | 0.66 | 0.69 | 0.73 | – |  |
| graph_hops | 3 | 0.82 | 0.66 | 0.69 | 0.73 | +0.000 [+0.000, +0.000] |  |
| graph_boost | 0.0 | 0.93 | 0.68 | 0.74 | 0.80 | +0.065 [-0.001, +0.137] |  |
| graph_boost | 0.15 | 0.85 | 0.68 | 0.71 | 0.76 | +0.021 [+0.000, +0.059] |  |
| graph_boost | **0.3** (default) | 0.82 | 0.66 | 0.69 | 0.73 | – |  |
| graph_boost | 0.6 | 0.82 | 0.63 | 0.67 | 0.72 | -0.014 [-0.036, +0.000] |  |
| graph_boost | 1.0 | 0.82 | 0.63 | 0.67 | 0.72 | -0.015 [-0.037, +0.000] |  |
| image_weight | 0.0 | 0.86 | 0.70 | 0.73 | 0.78 | +0.041 [-0.002, +0.094] |  |
| image_weight | 0.1 | 0.83 | 0.68 | 0.71 | 0.75 | +0.015 [-0.014, +0.051] |  |
| image_weight | **0.25** (default) | 0.82 | 0.66 | 0.69 | 0.73 | – |  |
| image_weight | 0.5 | 0.82 | 0.65 | 0.68 | 0.73 | -0.007 [-0.022, +0.000] |  |
| image_weight | 1.0 | 0.78 | 0.58 | 0.62 | 0.67 | -0.064 [-0.137, -0.007] | ★ |
| graph_reserved_slots | 0 | 0.93 | 0.68 | 0.74 | 0.80 | +0.065 [+0.016, +0.122] | ★ |
| graph_reserved_slots | 1 | 0.89 | 0.68 | 0.73 | 0.78 | +0.041 [+0.000, +0.092] |  |
| graph_reserved_slots | **2** (default) | 0.82 | 0.66 | 0.69 | 0.73 | – |  |
| graph_reserved_slots | 3 | 0.82 | 0.66 | 0.69 | 0.73 | +0.000 [+0.000, +0.000] |  |
| max_neighbors_per_node | 5 | 0.79 | 0.63 | 0.67 | 0.71 | -0.028 [-0.083, +0.000] |  |
| max_neighbors_per_node | 10 | 0.79 | 0.63 | 0.67 | 0.71 | -0.028 [-0.083, +0.000] |  |
| max_neighbors_per_node | **20** (default) | 0.82 | 0.66 | 0.69 | 0.73 | – |  |
| max_neighbors_per_node | 50 | 0.82 | 0.66 | 0.69 | 0.73 | +0.000 [+0.000, +0.000] |  |

### HyDE on (cached hypothetical docs)

| Parameter | Value | recall@5 | MRR | nDCG | composite | Δ vs default [95% CI] | sig. |
|---|---|---|---|---|---|---|---|
| hyde_blend_alpha | 0.0 | 0.82 | 0.66 | 0.69 | 0.73 | -0.027 [-0.091, +0.030] |  |
| hyde_blend_alpha | 0.3 | 0.85 | 0.65 | 0.70 | 0.74 | -0.018 [-0.065, +0.017] |  |
| hyde_blend_alpha | 0.5 | 0.86 | 0.66 | 0.71 | 0.75 | -0.007 [-0.058, +0.031] |  |
| hyde_blend_alpha | **0.7** (default) | 0.88 | 0.66 | 0.71 | 0.76 | – |  |
| hyde_blend_alpha | 0.85 | 0.88 | 0.66 | 0.71 | 0.76 | +0.001 [-0.014, +0.019] |  |
| hyde_blend_alpha | 1.0 | 0.82 | 0.65 | 0.69 | 0.73 | -0.032 [-0.112, +0.024] |  |
| hyde_num_docs | **1** (default) | 0.88 | 0.66 | 0.71 | 0.76 | – |  |
| hyde_num_docs | 2 | 0.86 | 0.69 | 0.73 | 0.77 | +0.007 [-0.047, +0.056] |  |
| hyde_num_docs | 3 | 0.89 | 0.74 | 0.78 | 0.81 | +0.049 [+0.015, +0.088] | ★ |

## 7. Cross-validated tuning

The tuner (coordinate ascent over the grids above, including `use_hyde`) was run on one half of the questions and scored on the other half, then swapped. This measures whether the *procedure* generalises, which is what matters before changing defaults.

| Fold | Train n | Test n | Test: default | Test: tuned | Parameters chosen on train |
|---|---|---|---|---|---|
| 1 | 18 | 18 | 0.73 | 0.71 | {"dense_weight": 1.5, "sparse_weight": 2.0, "rrf_k": 10, "dense_top_k": 40, "bm25_b": 0.4, "hyde_blend_alpha": 0.3} |
| 2 | 18 | 18 | 0.79 | 0.80 | {"dense_weight": 1.5, "dense_top_k": 5, "sparse_top_k": 10, "bm25_b": 0.6, "graph_hops": 0, "image_weight": 0.0, "hyde_blend_alpha": 0.85, "sparse_weight": 0.5} |

**Held-out gain: -0.002 composite (95% CI -0.098..+0.083; P(not better) = 0.51; n = 36).**

Parameters the tuner would choose on the *full* golden set (composite 0.762 → 0.869 in-sample, optimistic): `{"sparse_weight": 2.0, "rrf_k": 30, "dense_top_k": 5, "hyde_blend_alpha": 0.85, "bm25_b": 0.6, "image_weight": 0.0}`

## 8. Chunking / ingest sweep (each row re-ingests the corpus)

| Parameter | Value | Chunks | recall@5 | MRR | nDCG | composite | Δ vs default [95% CI] | sig. |
|---|---|---|---|---|---|---|---|---|
| max_chunk_tokens | 128 | 174 | 0.85 | 0.62 | 0.67 | 0.73 | -0.033 [-0.093, +0.020] |  |
| max_chunk_tokens | 192 | 129 | 0.88 | 0.67 | 0.71 | 0.76 | +0.002 [-0.035, +0.038] |  |
| max_chunk_tokens | 384 | 98 | 0.88 | 0.68 | 0.72 | 0.77 | +0.010 [+0.000, +0.029] |  |
| semantic_breakpoint_percentile | 75 | 111 | 0.88 | 0.64 | 0.69 | 0.75 | -0.011 [-0.042, +0.019] |  |
| semantic_breakpoint_percentile | 85 | 111 | 0.88 | 0.64 | 0.69 | 0.75 | -0.011 [-0.042, +0.019] |  |
| semantic_breakpoint_percentile | 95 | 110 | 0.88 | 0.66 | 0.71 | 0.76 | +0.000 [+0.000, +0.000] |  |
| overlap_tokens | 0 | 110 | 0.82 | 0.58 | 0.64 | 0.69 | -0.068 [-0.144, -0.007] | ★ |
| overlap_tokens | 64 | 110 | 0.89 | 0.72 | 0.76 | 0.80 | +0.038 [-0.035, +0.108] |  |
| entity_aware | False | 128 | 0.88 | 0.69 | 0.73 | 0.77 | +0.012 [+0.000, +0.029] |  |
| min_chunk_tokens | 32 | 136 | 0.78 | 0.62 | 0.65 | 0.69 | -0.071 [-0.171, +0.018] |  |
| min_chunk_tokens | 96 | 102 | 0.83 | 0.65 | 0.69 | 0.73 | -0.027 [-0.122, +0.059] |  |

## 9. Per-question results (default mode)

| Q | Category | Question | recall@5 | RR | nDCG | lenient recall |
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
| q22 | entity | Who directs Meridian Holdings Ltd? | 0.00 | 0.00 | 0.00 | 1.00 |
| q23 | entity | What typologies were identified for case FC-1077? | 1.00 | 0.33 | 0.50 | 1.00 |
| q24 | identifier | show me ACC-10417 | 1.00 | 0.50 | 0.63 | 1.00 |
| q25 | identifier | what is acc-20533? | 1.00 | 1.00 | 1.00 | 1.00 |
| q26 | identifier | FC-1077 | 1.00 | 0.50 | 0.63 | 1.00 |
| q27 | identifier | Show everything about case FC-1099 | 0.50 | 0.50 | 0.39 | 0.50 |
| q28 | numeric | Which transfer sent USD 49,800 back to the origin account? | 1.00 | 1.00 | 1.00 | 1.00 |
| q29 | numeric | How much did ACC-50101 forward to the crypto exchange? | 1.00 | 0.50 | 0.63 | 1.00 |
| q30 | numeric | How many accounts paid the collection account in the mule case? | 0.00 | 0.00 | 0.00 | 0.00 |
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
