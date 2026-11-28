"""Retrieval-quality metrics, golden-set normalisation/audit, failure diagnosis and bootstrap statistics.

Used by eval/retrieval_triage.py (the triage agent) and by eval/run_eval.py. Pure functions, no models or network.

Golden-set format (data/gold.json), one object per question:
  id, question, category, abstract (bool), reference_answer (optional),
  evidence: [ {"sources": ["file.md", ...],      # ANY of these files may supply the evidence
               "phrases": ["text", ...]} ]        # a chunk counts only if it contains ANY phrase (empty = file-level)
  relevant_sources: [...]                         # legacy form: each file becomes one file-level evidence item
Recall is measured over evidence items, so a question that needs two facts has two items.
"""
from __future__ import annotations

import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

STOP = set("the a an of to in on for and or is are was were be by with at as from that this it its what which who how why when "
           "do does did can could should would show me about all any there their they them into than then if not no".split())


# ------------------------------------------------------------------ golden set
def normalise_gold(raw: list[dict]) -> list[dict]:
    """Accept legacy (relevant_sources) and new (evidence) items; always return evidence items."""
    out = []
    for g in raw:
        ev = g.get("evidence")
        if not ev:
            ev = [{"sources": [s], "phrases": []} for s in g.get("relevant_sources", [])]
        ev = [{"sources": list(e["sources"] if "sources" in e else [e["source"]]), "phrases": list(e.get("phrases", []))} for e in ev]
        out.append({**g, "evidence": ev, "category": g.get("category") or ("abstract" if g.get("abstract") else "specific"),
                    "abstract": bool(g.get("abstract", False))})
    return out


def load_gold(path: Path) -> list[dict]:
    return normalise_gold(json.loads(Path(path).read_text()))


def satisfies(item: dict, source: str, text: str) -> bool:
    """Does a chunk from `source` with `text` provide this evidence item?"""
    if source not in item["sources"]:
        return False
    if not item["phrases"]:
        return True  # file-level relevance (lenient)
    low = text.lower()
    return any(p.lower() in low for p in item["phrases"])


# ---------------------------------------------------------------------- metrics
def score_ranking(ranked: Sequence[tuple[str, str]], evidence: list[dict], k: int) -> dict[str, Any]:
    """ranked: [(source, text)] best first. Item-level recall@k, hit@k, reciprocal rank, nDCG@k."""
    top = list(ranked)[:k]
    got: set[int] = set()
    dcg, first = 0.0, None
    for r, (src, text) in enumerate(top, start=1):
        new = [i for i, it in enumerate(evidence) if i not in got and satisfies(it, src, text)]
        if any(satisfies(it, src, text) for it in evidence) and first is None:
            first = r
        dcg += len(new) / math.log2(r + 1)
        got.update(new)
    n = len(evidence)
    ideal = sum(1 / math.log2(r + 1) for r in range(1, min(n, k) + 1))
    return {"recall": len(got) / n if n else 0.0, "hit": bool(got), "rr": 1 / first if first else 0.0,
            "ndcg": min(1.0, dcg / ideal) if ideal else 0.0, "first_rank": first, "found": sorted(got)}


def composite(s: dict[str, Any]) -> float:
    """Single objective used for tuning: recall matters most, then early placement."""
    return 0.4 * s["recall"] + 0.3 * s["rr"] + 0.3 * s["ndcg"]


def mean(xs: Iterable[float]) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def bootstrap_ci(values: Sequence[float], n: int = 2000, seed: int = 7, alpha: float = 0.05) -> tuple[float, float, float]:
    """(mean, lo, hi) percentile bootstrap over questions."""
    vals = list(values)
    if not vals:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(vals, k=len(vals))) for _ in range(n))
    return mean(vals), means[int(n * alpha / 2)], means[int(n * (1 - alpha / 2)) - 1]


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n: int = 4000, seed: int = 11) -> dict[str, float]:
    """Paired comparison of per-question scores (b minus a): mean diff, 95% CI, P(diff <= 0)."""
    d = [y - x for x, y in zip(a, b)]
    if not d:
        return {"diff": 0.0, "lo": 0.0, "hi": 0.0, "p_not_better": 1.0}
    rng = random.Random(seed)
    ms = sorted(mean(rng.choices(d, k=len(d))) for _ in range(n))
    return {"diff": mean(d), "lo": ms[int(n * 0.025)], "hi": ms[int(n * 0.975) - 1], "p_not_better": sum(m <= 0 for m in ms) / n}


# ------------------------------------------------------------------ golden audit
def _words(t: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9\-]+", t.lower()) if len(w) > 3 and w not in STOP}


def audit_gold(gold: list[dict], corpus: dict[str, list[str]]) -> list[dict[str, Any]]:
    """corpus: source file -> list of chunk texts. Returns findings: {severity, code, message, ids}."""
    f: list[dict[str, Any]] = []

    def add(sev: str, code: str, msg: str, ids: list[str] | None = None) -> None:
        f.append({"severity": sev, "code": code, "message": msg, "ids": ids or []})

    n = len(gold)
    ids = [g["id"] for g in gold]
    for dup, c in Counter(ids).items():
        if c > 1:
            add("high", "duplicate_id", f"id {dup} used {c} times", [dup])
    miss = [g["id"] for g in gold if any(not any(s in corpus for s in it["sources"]) for it in g["evidence"])]
    if miss:
        add("high", "missing_source", "evidence points at files that are not in the corpus", miss)
    stale, split = [], []
    for g in gold:
        for it in g["evidence"]:
            if not it["phrases"]:
                continue
            texts = [t for s in it["sources"] for t in corpus.get(s, [])]
            if texts and not any(p.lower() in t.lower() for t in texts for p in it["phrases"]):
                (split if any(p.lower() in " ".join(texts).lower() for p in it["phrases"]) else stale).append(g["id"])
    if stale:
        add("high", "stale_evidence", "evidence phrases do not occur anywhere in the cited files (gold is wrong or the text changed)", sorted(set(stale)))
    if split:
        add("medium", "phrase_split_by_chunking", "evidence phrase only appears when chunks are joined: the current chunking splits it", sorted(set(split)))
    n_items = sum(len(g["evidence"]) for g in gold)
    lenient = sum(1 for g in gold for it in g["evidence"] if not it["phrases"])
    if lenient:
        add("high" if lenient == n_items else "medium", "file_level_relevance",
            f"{lenient}/{n_items} evidence items are file-level: ANY chunk of the right file counts, so recall and hit@k are inflated "
            "and cannot tell a right chunk from a wrong one. Add `phrases` to each item.", [g["id"] for g in gold if any(not it["phrases"] for it in g["evidence"])])
    half = 1.96 * math.sqrt(0.8 * 0.2 / max(n, 1))
    add("high" if n < 30 else "medium" if n < 60 else "info", "small_sample",
        f"{n} questions: a 95% interval on a score near 0.8 is about ±{half:.2f}, so differences smaller than ~{2 * half:.2f} between "
        "configurations are indistinguishable from noise. Grow the set before trusting fine-grained tuning.")
    cats = Counter(g["category"] for g in gold)
    thin = sorted(c for c, k in cats.items() if k < 5)
    if thin:
        add("medium", "thin_categories", f"categories with < 5 questions give per-category numbers that mean little: {', '.join(f'{c} ({cats[c]})' for c in thin)}")
    top_src = Counter(s for g in gold for it in g["evidence"] for s in it["sources"]).most_common(1)
    if top_src and top_src[0][1] / max(n, 1) > 0.25:
        add("low", "source_dominance", f"{top_src[0][0]} is cited by {top_src[0][1]} of {n} questions")
    toks = [(g["id"], _words(g["question"])) for g in gold]
    near = [f"{a} ~ {b}" for i, (a, wa) in enumerate(toks) for b, wb in toks[i + 1:] if wa and wb and len(wa & wb) / len(wa | wb) >= 0.7]
    if near:
        add("low", "near_duplicate_questions", "near-duplicate questions inflate certain topics: " + "; ".join(near[:5]))
    leak = []
    for g in gold:
        q = _words(g["question"])
        ev_text = " ".join(t for it in g["evidence"] for s in it["sources"] for t in corpus.get(s, [])
                           if not it["phrases"] or any(p.lower() in t.lower() for p in it["phrases"]))
        if q and len(q & _words(ev_text)) / len(q) >= 0.85:
            leak.append(g["id"])
    if leak:
        add("low", "lexical_leakage", f"{len(leak)} questions reuse almost every content word of their evidence, so BM25 solves them trivially "
            "and they say little about semantic / HyDE retrieval", leak)
    no_ref = sum(1 for g in gold if not g.get("reference_answer"))
    add("info", "reference_answers", f"{n - no_ref}/{n} questions have a reference answer (answer-quality KPIs such as WER need one)")
    add("info", "no_negative_questions", "no unanswerable / out-of-corpus questions, so false-positive retrieval and abstention cannot be measured")
    return f


# ------------------------------------------------------------------ diagnosis
def rank_of(item: dict, ranked: Sequence[tuple[str, str]]) -> int | None:
    for r, (s, t) in enumerate(ranked, start=1):
        if satisfies(item, s, t):
            return r
    return None


def diagnose_item(item: dict, corpus: dict[str, list[str]], lists: dict[str, Sequence[tuple[str, str]]], k: int) -> dict[str, Any]:
    """Why was this evidence item not in the final top-k? `lists` maps channel -> ranked [(source, text)];
    required keys: dense, sparse, image, fused, final (image may be empty)."""
    ranks = {name: rank_of(item, lst) for name, lst in lists.items()}
    if ranks["final"] and ranks["final"] <= k:
        return {"status": "found", "ranks": ranks}
    texts = [(s, t) for s in item["sources"] for t in corpus.get(s, [])]
    if not any(satisfies(item, s, t) for s, t in texts):
        cause = "no_chunk_contains_evidence"           # gold wrong, or chunking split the phrase
    elif not any(ranks[c] for c in ("dense", "sparse", "image")):
        cause = "not_in_any_candidate_list"            # candidate depth or the embeddings/query miss it entirely
    elif ranks["fused"] is None or ranks["fused"] > k:
        cause = "candidate_ranked_below_k"             # retrieved by a channel but fusion ranked it too low
    else:
        cause = "dropped_by_rerank"                    # in fused top-k but the graph rerank / reserved slots pushed it out
    best = min((c for c in ("dense", "sparse", "image") if ranks[c]), key=lambda c: ranks[c], default=None)
    return {"status": "missed", "cause": cause, "ranks": ranks, "best_channel": best}


def summarise_causes(diagnoses: list[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(d["cause"] for d in diagnoses if d["status"] == "missed"))


# ------------------------------------------------------------------ folds
def stratified_folds(gold: list[dict], n_folds: int = 2) -> list[list[str]]:
    """Deterministic category-stratified split of question ids (for cross-validated tuning)."""
    by_cat: dict[str, list[str]] = defaultdict(list)
    for g in sorted(gold, key=lambda g: g["id"]):
        by_cat[g["category"]].append(g["id"])
    folds: list[list[str]] = [[] for _ in range(n_folds)]
    i = 0
    for cat in sorted(by_cat):
        for qid in by_cat[cat]:
            folds[i % n_folds].append(qid)
            i += 1
    return folds
