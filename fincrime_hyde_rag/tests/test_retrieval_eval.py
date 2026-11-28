"""Tests for the retrieval metrics, golden-set audit, diagnosis, statistics and the triage harness."""
import json
import sys
from pathlib import Path

import pytest

import config as cfg
from src.retrieval import VISUAL_INTENT, rrf_fuse
from src.retrieval_eval import (audit_gold, bootstrap_ci, composite, diagnose_item, normalise_gold, paired_bootstrap, rank_of,
                                satisfies, score_ranking, stratified_folds, summarise_causes)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

ITEM = {"sources": ["a.md"], "phrases": ["30 days"]}


# ------------------------------------------------------------------ relevance + metrics
def test_normalise_legacy_and_new_gold():
    legacy = normalise_gold([{"id": "q1", "question": "x", "relevant_sources": ["a.md", "b.md"], "abstract": True}])[0]
    assert legacy["evidence"] == [{"sources": ["a.md"], "phrases": []}, {"sources": ["b.md"], "phrases": []}] and legacy["category"] == "abstract"
    new = normalise_gold([{"id": "q2", "question": "x", "category": "fact", "evidence": [{"sources": ["a.md"], "phrases": ["p"]}]}])[0]
    assert new["category"] == "fact" and new["evidence"][0]["phrases"] == ["p"]


def test_satisfies_is_chunk_level_when_phrases_given():
    assert satisfies(ITEM, "a.md", "Within 30 days of detection")
    assert not satisfies(ITEM, "a.md", "an unrelated chunk of the right file")     # strict: wrong chunk
    assert not satisfies(ITEM, "b.md", "30 days")                                    # wrong file
    assert satisfies({"sources": ["a.md"], "phrases": []}, "a.md", "anything")       # file-level (lenient)
    assert satisfies({"sources": ["a.md", "b.md"], "phrases": ["x"]}, "b.md", "X")   # any listed source, case-insensitive


def test_score_ranking_values():
    ev = [ITEM, {"sources": ["b.md"], "phrases": ["fact"]}]
    ranked = [("c.md", "noise"), ("a.md", "30 days"), ("a.md", "other"), ("b.md", "a fact")]
    s = score_ranking(ranked, ev, k=4)
    assert s["recall"] == 1.0 and s["rr"] == 0.5 and s["first_rank"] == 2 and s["hit"]
    assert s["ndcg"] == pytest.approx((1 / 1.5849625 + 1 / 2.321928) / (1 + 1 / 1.5849625), rel=1e-3)   # gains at ranks 2 and 4
    assert score_ranking(ranked, ev, k=1) == {"recall": 0.0, "hit": False, "rr": 0.0, "ndcg": 0.0, "first_rank": None, "found": []}
    assert score_ranking(ranked, ev, k=2)["recall"] == 0.5
    perfect = score_ranking([("a.md", "30 days"), ("b.md", "fact")], ev, k=5)
    assert perfect["ndcg"] == pytest.approx(1.0) and composite(perfect) == pytest.approx(1.0)


def test_strict_is_never_above_lenient():
    ranked = [("a.md", "wrong chunk of the right file")]
    strict = score_ranking(ranked, [ITEM], 5)
    lenient = score_ranking(ranked, [{"sources": ["a.md"], "phrases": []}], 5)
    assert strict["recall"] == 0 and lenient["recall"] == 1


# ------------------------------------------------------------------ statistics
def test_bootstrap_ci_brackets_the_mean_and_is_deterministic():
    vals = [0.2, 0.4, 0.6, 0.8, 1.0, 0.5, 0.7]
    m, lo, hi = bootstrap_ci(vals)
    assert lo <= m <= hi and (m, lo, hi) == bootstrap_ci(vals)
    assert bootstrap_ci([])[0] == 0.0


def test_paired_bootstrap_detects_real_and_null_differences():
    a = [0.5] * 30
    real = paired_bootstrap(a, [0.6] * 30)
    assert real["diff"] == pytest.approx(0.1) and real["lo"] > 0 and real["p_not_better"] == 0
    noise = paired_bootstrap([0.5, 0.7, 0.4, 0.8, 0.6, 0.5], [0.6, 0.6, 0.5, 0.7, 0.5, 0.6])
    assert noise["lo"] < 0 < noise["hi"]


def test_stratified_folds_cover_everything_once_and_balance_categories():
    gold = [{"id": f"q{i:02d}", "category": "a" if i < 8 else "b"} for i in range(12)]
    f0, f1 = stratified_folds(gold, 2)
    assert sorted(f0 + f1) == sorted(g["id"] for g in gold) and not set(f0) & set(f1)
    assert abs(sum(1 for q in f0 if q < "q08") - sum(1 for q in f1 if q < "q08")) <= 1


# ------------------------------------------------------------------ audit
CORPUS = {"a.md": ["Report within 30 days of detection.", "second chunk"], "images/x.png": ["caption"]}


def _g(i, q, ev, cat="fact", **kw):
    return {"id": i, "question": q, "category": cat, "abstract": False, "evidence": ev, **kw}


def test_audit_flags_the_defects_that_matter():
    gold = normalise_gold([
        {"id": "q1", "question": "legacy question one", "relevant_sources": ["a.md"]},
        _g("q2", "stale phrase question", [{"sources": ["a.md"], "phrases": ["does not exist"]}]),
        _g("q3", "missing file question", [{"sources": ["gone.md"], "phrases": []}]),
        _g("q3", "duplicate id here", [{"sources": ["a.md"], "phrases": ["30 days"]}]),
    ])
    codes = {f["code"]: f for f in audit_gold(gold, CORPUS)}
    assert "q1" in codes["file_level_relevance"]["ids"]
    assert "q2" in codes["stale_evidence"]["ids"] and "q3" in codes["missing_source"]["ids"]
    assert "duplicate_id" in codes and codes["small_sample"]["severity"] == "high"


def test_audit_detects_phrase_split_across_chunks():
    corpus = {"a.md": ["first half of the sentence ends with the word", "next chunk starts here"]}
    gold = normalise_gold([_g("q1", "a question about it", [{"sources": ["a.md"], "phrases": ["word next chunk"]}])])
    assert "phrase_split_by_chunking" in {f["code"] for f in audit_gold(gold, corpus)}


def test_shipped_golden_sets_are_clean_against_the_shipped_corpus(raw_dir):
    from src.chunking import chunk_document
    from src.entities import EntityExtractor
    from src.ingestion import ingest_directory
    from src.tokenization import WordPieceCounter
    from conftest import FakeEmbedder
    ing = ingest_directory(raw_dir, cfg.defaults())
    corpus: dict[str, list[str]] = {}
    for doc in ing.documents:
        chunks, _ = chunk_document(doc, EntityExtractor(), FakeEmbedder(), WordPieceCounter("nonexistent/m"), cfg.defaults())
        corpus.setdefault(doc.source, []).extend(c.text for c in chunks)
    for name in ("gold.json", "gold_holdout.json"):
        gold = normalise_gold(json.loads((raw_dir.parent / name).read_text()))
        bad = [f for f in audit_gold(gold, corpus) if f["code"] in ("stale_evidence", "missing_source", "duplicate_id")]
        assert not bad, (name, bad)
        assert all(it["phrases"] or any(s.startswith("images/") for s in it["sources"]) for g in gold for it in g["evidence"])  # chunk-level except images


def test_holdout_questions_are_disjoint_from_the_tuning_set(raw_dir):
    tune = {g["question"].lower() for g in json.loads((raw_dir.parent / "gold.json").read_text())}
    hold = {g["question"].lower() for g in json.loads((raw_dir.parent / "gold_holdout.json").read_text())}
    assert not tune & hold


# ------------------------------------------------------------------ diagnosis
def _lists(**kw):
    base = {"dense": [], "sparse": [], "image": [], "fused": [], "final": []}
    base.update(kw)
    return base


HIT = ("a.md", "within 30 days")
MISS = ("z.md", "noise")


@pytest.mark.parametrize("lists,cause", [
    (_lists(), "not_in_any_candidate_list"),
    (_lists(dense=[HIT], fused=[HIT]), "dropped_by_rerank"),                       # fused rank 1 but absent from the final top-k
    (_lists(dense=[MISS] * 6 + [HIT], fused=[MISS] * 6 + [HIT]), "candidate_ranked_below_k"),
])
def test_diagnose_causes(lists, cause):
    d = diagnose_item(ITEM, {"a.md": ["within 30 days"]}, lists, k=5)
    assert d["status"] == "missed" and d["cause"] == cause


def test_diagnose_found_and_unsatisfiable():
    assert diagnose_item(ITEM, {"a.md": ["within 30 days"]}, _lists(final=[HIT]), k=5)["status"] == "found"
    d = diagnose_item(ITEM, {"a.md": ["a chunk without the phrase"]}, _lists(), k=5)
    assert d["cause"] == "no_chunk_contains_evidence"
    assert summarise_causes([d, {"status": "found"}]) == {"no_chunk_contains_evidence": 1}
    assert rank_of(ITEM, [MISS, HIT]) == 2


# ------------------------------------------------------------------ retrieval fixes this report drove
def test_rrf_scores_are_compressed_which_is_why_an_additive_boost_was_wrong():
    fused = rrf_fuse([("dense", [f"c{i}" for i in range(10)], 1.0), ("sparse", [f"c{i}" for i in range(10)], 1.0)], 60)
    spread = (fused[0]["score"] - fused[5]["score"]) / fused[0]["score"]
    assert spread < 0.1          # rank 1 vs rank 6 differ by < 10%: a +0.2 additive boost would reorder everything


def test_visual_intent_detection():
    for q in ("Show me a chart of daily wire volumes", "Is there a diagram of ownership?", "give me the picture", "any screenshot of the alert"):
        assert VISUAL_INTENT.search(q), q
    for q in ("When must a SAR be filed?", "Who is the nominee director?", "ACC-10417"):
        assert not VISUAL_INTENT.search(q), q


def test_rank_one_text_hit_survives_a_strong_graph_signal(make_pipe):
    """Regression for the additive-boost bug: even with a large graph weight, the best text hits stay in the context."""
    p = make_pipe()
    p.ingest()
    q = "Who is the nominee director of Kestrel Imports Ltd?"
    base = p.query(q, {"use_hyde": False, "graph_boost": 0, "final_top_k": 8})["trace"]["final_context"]
    boosted = p.query(q, {"use_hyde": False, "graph_boost": 1.0, "final_top_k": 8})["trace"]["final_context"]
    top3 = [h["chunk_id"] for h in base[:3]]
    assert all(c in [h["chunk_id"] for h in boosted] for c in top3)


def test_image_weight_gates_images_for_non_visual_questions(make_pipe):
    p = make_pipe()
    p.ingest()
    # with weight 0 an image can only enter through its caption (dense/sparse), never through the CLIP channel's score
    fused0 = p.state.retriever.retrieve("When must a SAR be filed?", cfg.validate_params({"image_weight": 0.0, "use_hyde": False}), [], True).fused
    fused1 = p.state.retriever.retrieve("When must a SAR be filed?", cfg.validate_params({"image_weight": 2.0, "use_hyde": False}), [], True).fused
    img0 = [h for h in fused0 if h["modality"] == "image"]
    img1 = [h for h in fused1 if h["modality"] == "image"]
    s0 = {h["chunk_id"]: h["score"] for h in img0}
    s1 = {h["chunk_id"]: h["score"] for h in img1}
    assert all(s1[c] > s0.get(c, 0) for c in s1)                                      # a higher image_weight raises image scores
    chart = p.state.retriever.retrieve("Show me a chart of daily wire volumes", cfg.validate_params({"image_weight": 0.0, "use_hyde": False}), [], True).fused
    assert any(h["ranks"].get("image") for h in chart if h["modality"] == "image")   # visual intent still uses the channel


# ------------------------------------------------------------------ the triage harness end to end (fake embedder, no network)
def test_triage_harness_runs_and_diagnoses(make_pipe, tmp_path):
    from retrieval_triage import GRIDS, Harness, HydeCache, agg, coordinate_ascent, hyperparameter_audit, oat_sweep, snapshot_store
    from src.retrieval_eval import load_gold
    p = make_pipe()
    p.ingest()
    gold = load_gold(Path(cfg.BASE_DIR / "data" / "gold.json"))[:8]
    h = Harness(p, gold, HydeCache(tmp_path / "hyde.json"), k=5)
    ids = [g["id"] for g in gold]
    plain = h.run({"use_hyde": False}, detail=True)
    assert set(plain) == set(ids) and all(0 <= r["strict"]["recall"] <= 1 for r in plain.values())
    assert all(r["strict"]["recall"] <= r["lenient"]["recall"] + 1e-9 for r in plain.values())
    assert all(len(r["diag"]) == len(h.by_id[i]["evidence"]) for i, r in plain.items())
    assert h.run({"use_hyde": False})[ids[0]]["comp"] == plain[ids[0]]["comp"]       # deterministic
    rows = oat_sweep(h, ids, {"use_hyde": False}, plain, {"rrf_k": [10, 60], "graph_hops": [0, 2]})
    assert {r["param"] for r in rows} == {"rrf_k", "graph_hops"} and sum(r["is_default"] for r in rows) == 2
    tuned, score = coordinate_ascent(h, ids, {"rrf_k": [10, 60, 100]}, {"use_hyde": False}, passes=1)
    assert score >= agg(plain, ids)["comp"] - 1e-9                                    # ascent never returns something worse than its start
    assert any(a["severity"] == "info" for a in hyperparameter_audit(p, cfg.defaults()))
    dst = tmp_path / "snap"
    dst.mkdir()
    snapshot_store(p.store, dst)
    assert (dst / "CURRENT").exists() and (dst / "versions").exists()
