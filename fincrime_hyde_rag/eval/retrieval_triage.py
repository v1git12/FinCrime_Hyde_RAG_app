"""Retrieval triage agent: audits the golden set and hyperparameters, diagnoses every retrieval miss,
sweeps hyperparameters with cross-validation, and writes a ranked, evidence-backed report.

    python eval/retrieval_triage.py                          # full run (~5-8 min, a few cents of HyDE generation, cached)
    python eval/retrieval_triage.py --quick                  # skip the chunking/ingest sweep
    python eval/retrieval_triage.py --out eval/reports/x.md  # choose the report path
    python eval/retrieval_triage.py --refresh-hyde           # regenerate cached hypothetical documents

It is a deterministic, rule-based agent (no LLM judges), so a run is reproducible. The only LLM calls are the
hypothetical documents, generated once and cached in eval/hyde_cache.json. It works on a COPY of the stored index, so
it is safe to run while the app is serving. Stages:
  1 golden-set audit      2 hyperparameter audit      3 baseline (strict vs lenient, CIs)
  4 failure diagnosis     5 image-channel analysis    6 one-at-a-time sensitivity
  7 cross-validated tuning (does tuning generalise?)  8 chunking sweep (re-ingests)     9 recommendations
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import statistics as st
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config as cfg  # noqa: E402
from src.hyde import STYLES, SYSTEM as HYDE_SYSTEM, should_bypass  # noqa: E402
from src.pipeline import Pipeline  # noqa: E402
from src.retrieval_eval import (audit_gold, bootstrap_ci, composite, diagnose_item, load_gold, mean, paired_bootstrap,  # noqa: E402
                                score_ranking, stratified_folds, summarise_causes)

HYDE_CACHE = ROOT / "eval" / "hyde_cache.json"

# --- search space (query-time, retrieval only: generation params do not affect which chunks are retrieved)
GRIDS: dict[str, list] = {
    "dense_weight": [0.5, 0.75, 1.0, 1.5, 2.0],
    "sparse_weight": [0.5, 0.75, 1.0, 1.5, 2.0],
    "rrf_k": [10, 30, 60, 100],
    "dense_top_k": [5, 10, 20, 40],
    "sparse_top_k": [5, 10, 20, 40],
    "bm25_k1": [0.9, 1.2, 1.5, 2.0],
    "bm25_b": [0.4, 0.6, 0.75, 0.9],
    "graph_hops": [0, 1, 2, 3],
    "graph_boost": [0.0, 0.15, 0.3, 0.6, 1.0],
    "image_weight": [0.0, 0.1, 0.25, 0.5, 1.0],
    "graph_reserved_slots": [0, 1, 2, 3],
    "max_neighbors_per_node": [5, 10, 20, 50],
}
HYDE_GRIDS: dict[str, list] = {"hyde_blend_alpha": [0.0, 0.3, 0.5, 0.7, 0.85, 1.0], "hyde_num_docs": [1, 2, 3]}
INGEST_GRID: dict[str, list] = {
    "max_chunk_tokens": [128, 192, 256, 384], "semantic_breakpoint_percentile": [75, 85, 90, 95],
    "overlap_tokens": [0, 32, 64], "entity_aware": [True, False], "min_chunk_tokens": [32, 64, 96],
}
MIN_GAIN = 0.004  # a tuning step must beat the incumbent by this much, else the default is kept (regularisation)


# =============================================================================== HyDE cache
class HydeCache:
    """Hypothetical documents are generated once per (model, style, question) and reused, so sweeps are free
    and reproducible even though the LLM output is not deterministic."""

    def __init__(self, path: Path = HYDE_CACHE) -> None:
        self.path = path
        self.data: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}

    @staticmethod
    def key(model: str, style: str, question: str) -> str:
        return hashlib.sha1(f"{model}|{style}|{question}".encode()).hexdigest()

    def ensure(self, pipe: Pipeline, questions: list[str], model: str, refresh: bool = False) -> dict[str, Any]:
        llm = pipe.router.resolve("auto")
        todo = [(q, s) for q in questions for s in STYLES if refresh or self.key(model, s[0], q) not in self.data]
        stats = {"generated": 0, "failed": 0, "cached": len(questions) * len(STYLES) - len(todo)}
        if todo and llm is None:
            print("  note: no LLM credentials; HyDE rows will be unavailable for uncached questions")
            return stats

        def one(item: tuple[str, tuple[str, str]]):
            q, (name, instruction) = item
            try:
                r = llm.complete(model=model, system=HYDE_SYSTEM, user=f"{instruction}\n\nQuestion: {q}", max_tokens=1024, effort="low")
                return q, name, r
            except Exception as exc:  # noqa: BLE001
                return q, name, exc

        with ThreadPoolExecutor(max_workers=6) as pool:
            for q, name, r in pool.map(one, todo):
                if isinstance(r, Exception) or not r.text:
                    stats["failed"] += 1
                    continue
                self.data[self.key(model, name, q)] = {"text": r.text, "in": r.input_tokens, "out": r.output_tokens,
                                                       "ms": r.latency_ms, "cost": r.cost_usd}
                stats["generated"] += 1
        self.path.write_text(json.dumps(self.data))
        return stats

    def texts(self, model: str, question: str, n: int) -> list[str]:
        out = [self.data.get(self.key(model, s[0], question)) for s in STYLES[:n]]
        return [o["text"] for o in out if o]

    def cost_profile(self, model: str, questions: list[str]) -> dict[str, float]:
        rows = [self.data[k] for q in questions for s in STYLES[:1] if (k := self.key(model, s[0], q)) in self.data]
        if not rows:
            return {}
        return {"mean_ms": mean(r["ms"] for r in rows), "mean_tokens": mean(r["in"] + r["out"] for r in rows),
                "mean_cost": mean(r["cost"] or 0 for r in rows)}


# =============================================================================== harness
class Harness:
    """Runs the real retriever for every golden question under a parameter set and scores the result."""

    def __init__(self, pipe: Pipeline, gold: list[dict], hyde: HydeCache, k: int = 5) -> None:
        self.pipe, self.gold, self.hyde, self.k = pipe, gold, hyde, k
        self.by_id = {g["id"]: g for g in gold}
        self.state = pipe.state
        self.corpus: dict[str, list[str]] = defaultdict(list)
        for c in self.state.chunks.values():
            self.corpus[c.source].append(c.text)
        self._memoise_query_embeddings(pipe.embedder)
        self.calls = 0

    @staticmethod
    def _memoise_query_embeddings(emb) -> None:
        for name in ("embed_query", "embed_clip_text"):
            fn, cache = getattr(emb, name), {}
            if getattr(fn, "_memo", False):
                continue
            def wrapped(text, _fn=fn, _c=cache):
                if text not in _c:
                    _c[text] = _fn(text)
                return _c[text]
            wrapped._memo = True
            setattr(emb, name, wrapped)

    def params(self, overrides: dict[str, Any]) -> dict[str, Any]:
        o = {"final_top_k": self.k, **overrides}
        o["final_top_k"] = max(o["final_top_k"], 1)
        return cfg.validate_params(o)

    def pairs(self, hits: list[dict]) -> list[tuple[str, str]]:
        ch = self.state.chunks
        return [(ch[h["chunk_id"]].source, ch[h["chunk_id"]].text) for h in hits if h["chunk_id"] in ch]

    def run(self, overrides: dict[str, Any] | None = None, qids: list[str] | None = None, detail: bool = False) -> dict[str, dict]:
        params = self.params(overrides or {})
        hyde_model = params["hyde_model"]
        out: dict[str, dict] = {}
        for g in self.gold:
            if qids is not None and g["id"] not in qids:
                continue
            q = g["question"]
            texts: list[str] = []
            if params["use_hyde"] and not should_bypass(q, self.state.extractor):
                texts = self.hyde.texts(hyde_model, q, params["hyde_num_docs"])
            r = self.state.retriever.retrieve(q, params, texts, True)
            self.calls += 1
            final = self.pairs(r.final)
            res = {"strict": score_ranking(final, g["evidence"], self.k),
                   "lenient": score_ranking(final, [{"sources": e["sources"], "phrases": []} for e in g["evidence"]], self.k),
                   "hyde_used": bool(texts)}
            res["comp"] = composite(res["strict"])
            res["n_images"] = sum(1 for h in r.final[: self.k] if h["modality"] == "image")
            if detail:
                lists = {"dense": self.pairs(r.dense_hits), "sparse": self.pairs(r.sparse_hits), "image": self.pairs(r.image_hits),
                         "fused": self.pairs(r.fused), "final": final}
                res["diag"] = [diagnose_item(it, self.corpus, lists, self.k) for it in g["evidence"]]
                res["image_scores"] = [h["score"] for h in r.image_hits]
                res["image_hits"] = [(self.state.chunks[h["chunk_id"]].source, h["score"]) for h in r.image_hits if h["chunk_id"] in self.state.chunks]
            out[g["id"]] = res
        return out


def agg(res: dict[str, dict], ids: list[str] | None = None, key: str = "strict") -> dict[str, float]:
    rows = [res[i] for i in (ids or res)]
    return {"recall": mean(r[key]["recall"] for r in rows), "hit": mean(r[key]["hit"] for r in rows),
            "mrr": mean(r[key]["rr"] for r in rows), "ndcg": mean(r[key]["ndcg"] for r in rows), "comp": mean(composite(r[key]) for r in rows),
            "n": len(rows)}


def comps(res: dict[str, dict], ids: list[str]) -> list[float]:
    return [res[i]["comp"] for i in ids]


# =============================================================================== stage helpers
def snapshot_store(src: Path, dst: Path) -> None:
    """Copy the published index so the agent never touches the live Chroma files."""
    cur = src / "CURRENT"
    if cur.exists():
        v = cur.read_text().strip()
        (dst / "versions").mkdir(parents=True)
        shutil.copytree(src / "versions" / v, dst / "versions" / v)
        shutil.copy(cur, dst / "CURRENT")
    else:  # legacy flat layout
        for item in src.iterdir():
            if item.name != "embed_cache":
                (shutil.copytree if item.is_dir() else shutil.copy)(item, dst / item.name)


def hyperparameter_audit(pipe: Pipeline, params: dict) -> list[dict]:
    st_ = pipe.state
    n = len(st_.chunks)
    toks = [c.token_count for c in st_.chunks.values() if c.modality != "image"]
    f = []

    def add(sev: str, msg: str) -> None:
        f.append({"severity": sev, "message": msg})

    if params["dense_top_k"] >= 0.1 * n or params["sparse_top_k"] >= 0.1 * n:
        add("high", f"dense_top_k={params['dense_top_k']} / sparse_top_k={params['sparse_top_k']} are {params['dense_top_k'] / n:.0%} / "
            f"{params['sparse_top_k'] / n:.0%} of the {n}-chunk corpus: candidate recall is nearly exhaustive here, so results will NOT transfer "
            "to a corpus 100x larger. Re-run the triage on a bigger corpus before trusting retrieval-depth tuning.")
    if params["final_top_k"] > params["dense_top_k"]:
        add("medium", "final_top_k exceeds dense_top_k: the context can never be filled from dense hits alone.")
    if params["hnsw_ef_search"] < params["dense_top_k"]:
        add("medium", f"hnsw_ef_search ({params['hnsw_ef_search']}) < dense_top_k ({params['dense_top_k']}): HNSW cannot return that many reliable neighbours.")
    small = sum(t < params["min_chunk_tokens"] for t in toks)
    if toks and small / len(toks) > 0.2:
        add("medium", f"{small}/{len(toks)} chunks are below min_chunk_tokens={params['min_chunk_tokens']}: undersized chunks embed poorly.")
    big = sum(t >= params["max_chunk_tokens"] * 0.98 for t in toks)
    if toks and big / len(toks) > 0.25:
        add("medium", f"{big}/{len(toks)} chunks sit at the max_chunk_tokens cap ({params['max_chunk_tokens']}): the cap, not the semantic breaks, is deciding boundaries.")
    if params["graph_reserved_slots"] > params["final_top_k"] // 2:
        add("medium", "graph_reserved_slots exceeds half of final_top_k and is silently capped at runtime.")
    if params["graph_boost"] == 0 and params["graph_reserved_slots"] > 0:
        add("low", "graph_boost=0 disables reserved slots at runtime, so graph_reserved_slots has no effect.")
    if params["use_hyde"] and params["hyde_blend_alpha"] >= 0.95:
        add("low", "hyde_blend_alpha >= 0.95 ignores the raw question vector: a bad hypothetical document cannot be corrected by the query.")
    add("info", f"median chunk = {int(st.median(toks)) if toks else 0} WordPiece tokens, corpus = {n} chunks, "
        f"{len({c.source for c in st_.chunks.values()})} source files.")
    return f


def oat_sweep(h: Harness, ids: list[str], base_over: dict, base_res: dict, grids: dict[str, list], extra: dict | None = None) -> list[dict]:
    rows = []
    base_vals = comps(base_res, ids)
    for name, values in grids.items():
        default = h.params({**base_over, **(extra or {})})[name]
        for v in values:
            res = base_res if v == default else h.run({**base_over, **(extra or {}), name: v}, ids)
            pb = paired_bootstrap(base_vals, comps(res, ids))
            a = agg(res, ids)
            rows.append({"param": name, "value": v, "is_default": v == default, **a, "diff": pb["diff"], "lo": pb["lo"], "hi": pb["hi"],
                         "significant": pb["lo"] > 0 or pb["hi"] < 0})
    return rows


def coordinate_ascent(h: Harness, ids: list[str], grids: dict[str, list], start: dict | None = None, passes: int = 2) -> tuple[dict, float]:
    cur = dict(start or {})
    best = agg(h.run(cur, ids), ids)["comp"]
    for _ in range(passes):
        changed = False
        for name, values in grids.items():
            incumbent = h.params(cur)[name]
            top_v, top_s = None, best
            for v in values:
                if v == incumbent:
                    continue
                s = agg(h.run({**cur, name: v}, ids), ids)["comp"]
                if s > top_s + MIN_GAIN:
                    top_v, top_s = v, s
            if top_v is not None:
                cur[name], best, changed = top_v, top_s, True
        if not changed:
            break
    return cur, best


def cross_validate(h: Harness, grids: dict[str, list]) -> dict[str, Any]:
    """2-fold CV of the whole tuning PROCEDURE: tune on one half, score on the other. Reports whether tuning generalises."""
    folds = stratified_folds(h.gold, 2)
    held_default: dict[str, float] = {}
    held_tuned: dict[str, float] = {}
    per_fold = []
    for i in (0, 1):
        train, test = folds[1 - i], folds[i]
        tuned, train_score = coordinate_ascent(h, train, grids)
        d_res, t_res = h.run({}, test), h.run(tuned, test)
        for q in test:
            held_default[q], held_tuned[q] = d_res[q]["comp"], t_res[q]["comp"]
        per_fold.append({"train": len(train), "test": len(test), "tuned": tuned, "train_score": train_score,
                         "test_default": agg(d_res, test)["comp"], "test_tuned": agg(t_res, test)["comp"]})
    ids = sorted(held_default)
    pb = paired_bootstrap([held_default[q] for q in ids], [held_tuned[q] for q in ids])
    return {"folds": per_fold, "paired": pb, "n": len(ids)}


# =============================================================================== recommendations
def recommend(ctx: dict[str, Any]) -> list[dict]:
    recs: list[dict] = []

    def add(priority: int, title: str, why: str, action: str, confidence: str) -> None:
        recs.append({"priority": priority, "title": title, "why": why, "action": action, "confidence": confidence})

    for fnd in ctx["gold_audit"]:
        if fnd["code"] == "file_level_relevance":
            gap = ctx["lenient"]["recall"] - ctx["strict"]["recall"]
            note = (f" Strict scoring lowers mean recall@{ctx['k']} from {ctx['lenient']['recall']:.2f} (file-level) to {ctx['strict']['recall']:.2f}."
                    if abs(gap) > 1e-9 else " Strict and file-level scores are identical only because no item has phrases yet.")
            add(1, "Make the golden set chunk-aware", fnd["message"] + note,
                "Add `evidence: [{sources, phrases}]` to every question (phrases survive re-chunking).", "high")
        if fnd["code"] == "small_sample":
            add(2, "Grow the golden set", fnd["message"], "Add questions per category (target ≥ 8 each, ≥ 60 total) incl. paraphrases, multi-hop, "
                "identifiers, images and negatives.", "high")
        if fnd["code"] in ("stale_evidence", "missing_source", "phrase_split_by_chunking"):
            add(1, f"Fix golden-set defect: {fnd['code']}", fnd["message"] + " Questions: " + ", ".join(fnd["ids"][:8]),
                "Correct the evidence or the chunking.", "high")
    cv = ctx.get("cv")
    if cv:
        p = cv["paired"]
        if p["lo"] > 0:
            add(1, "Apply the cross-validated hyperparameters",
                f"Tuned on one half and scored on the other half, tuning improved the composite by {p['diff']:+.3f} (95% CI {p['lo']:+.3f}..{p['hi']:+.3f}, n={cv['n']}).",
                "Adopt the parameter set found on the full golden set (see 'Recommended parameters').", "medium")
        elif p["hi"] < 0:
            add(2, "Do NOT adopt tuned hyperparameters", f"Held-out score got worse ({p['diff']:+.3f}, CI {p['lo']:+.3f}..{p['hi']:+.3f}): tuning overfits this golden set.",
                "Keep defaults.", "high")
        else:
            add(2, "Keep default retrieval hyperparameters",
                f"Held-out gain from tuning is {p['diff']:+.3f} (95% CI {p['lo']:+.3f}..{p['hi']:+.3f}, n={cv['n']}): indistinguishable from noise. "
                "Any single-parameter 'winner' in the sensitivity tables is likely noise.", "Do not change defaults on this evidence; grow the golden set first.", "high")
    for cause, n in sorted(ctx["causes"].items(), key=lambda kv: -kv[1]):
        meaning = {
            "no_chunk_contains_evidence": ("Evidence cannot be satisfied by any chunk", "Either the golden evidence phrase is wrong or chunking splits it across chunks; inspect these questions."),
            "not_in_any_candidate_list": ("Relevant chunk never enters any candidate list", "Raise dense_top_k/sparse_top_k, or improve query/HyDE for these questions."),
            "candidate_ranked_below_k": ("Relevant chunk is retrieved but ranked below k", "Tune fusion: weights (dense vs sparse), rrf_k, or add a reranker."),
            "dropped_by_rerank": ("Relevant chunk is dropped by the graph rerank / reserved slots", "Lower graph_boost / graph_reserved_slots or raise final_top_k."),
        }.get(cause)
        if meaning:
            add(3, f"{meaning[0]} ({n} item{'s' if n != 1 else ''})", "Failure cause counted over all missed evidence items.", meaning[1], "medium")
    if ctx.get("hyde_verdict"):
        add(2, ctx["hyde_verdict"]["title"], ctx["hyde_verdict"]["why"], ctx["hyde_verdict"]["action"], ctx["hyde_verdict"]["confidence"])
    if ctx.get("image_note"):
        add(2, "Images intrude on text questions", ctx["image_note"]["why"], ctx["image_note"]["action"], "medium")
    for a in ctx["hp_audit"]:
        if a["severity"] in ("high", "medium"):
            add(3 if a["severity"] == "medium" else 2, "Hyperparameter audit: " + a["message"][:70] + "…", a["message"], "See message.", "medium")
    if ctx.get("chunk_best"):
        b = ctx["chunk_best"]
        if b["significant"] and b["diff"] > 0:
            add(1, f"Change chunking: {b['param']}={b['value']}", f"+{b['diff']:.3f} composite (95% CI {b['lo']:+.3f}..{b['hi']:+.3f}) versus the default chunking.",
                f"Set default {b['param']}={b['value']} and re-ingest.", "medium")
    return sorted(recs, key=lambda r: r["priority"])


# =============================================================================== report
def pct(x: float) -> str:
    return f"{x:.2f}"


def md_table(header: list[str], rows: list[list[Any]]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=cfg.defaults()["final_top_k"],
                    help="evaluation depth; defaults to the served final_top_k so metrics describe the context the answer model actually sees")
    ap.add_argument("--gold", default=str(ROOT / "data" / "gold.json"))
    ap.add_argument("--out", default=str(ROOT / "eval" / "RETRIEVAL_TRIAGE_REPORT.md"))
    ap.add_argument("--quick", action="store_true", help="skip the chunking sweep (which re-ingests)")
    ap.add_argument("--refresh-hyde", action="store_true")
    ap.add_argument("--compare", help="path to an earlier triage .json; adds a before/after section")
    args = ap.parse_args()
    t_start = time.time()

    # ---- load a COPY of the published index
    tmp = Path(tempfile.mkdtemp(prefix="triage-"))
    snapshot_store(cfg.STORE_DIR, tmp)
    pipe = Pipeline(store_dir=tmp)
    if not pipe.load():
        sys.exit("no usable index in storage/ - ingest first (POST /ingest or the UI's Re-ingest button)")
    gold = load_gold(Path(args.gold))
    hyde = HydeCache()
    k = args.k
    default_params = cfg.defaults()
    print(f"[1/9] golden set: {len(gold)} questions; index: {len(pipe.state.chunks)} chunks")
    h = Harness(pipe, gold, hyde, k)
    gold_audit = audit_gold(gold, dict(h.corpus))

    print("[2/9] hyperparameter audit")
    hp_audit = hyperparameter_audit(pipe, default_params)

    print("[3/9] HyDE cache + baseline")
    model = default_params["hyde_model"]
    hstats = hyde.ensure(pipe, [g["question"] for g in gold], model, args.refresh_hyde)
    print(f"      hypothetical docs: {hstats}")
    ids = [g["id"] for g in gold]
    base_plain = h.run({"use_hyde": False}, detail=True)
    base_hyde = h.run({"use_hyde": True}, detail=True)
    default_res = base_hyde if default_params["use_hyde"] else base_plain   # what the app does out of the box
    cats = sorted({g["category"] for g in gold})
    cat_ids = {c: [g["id"] for g in gold if g["category"] == c] for c in cats}

    print("[4/9] failure diagnosis")
    misses = []
    for mode, res in (("plain", base_plain), ("hyde", base_hyde)):
        for g in gold:
            for it, d in zip(g["evidence"], res[g["id"]]["diag"]):
                if d["status"] == "missed":
                    misses.append({"mode": mode, "id": g["id"], "category": g["category"], "question": g["question"], "item": it, **d})
    causes = summarise_causes([m for m in misses if m["mode"] == ("hyde" if default_params["use_hyde"] else "plain")])

    print("[5/9] image channel")
    img_q = [g["id"] for g in gold if any(s.startswith("images/") for it in g["evidence"] for s in it["sources"])]
    txt_q = [i for i in ids if i not in img_q]
    intrusion = mean(1.0 if base_plain[i]["n_images"] else 0.0 for i in txt_q) if txt_q else 0.0
    # an image in the context is only a problem if the question still missed evidence (images also match legitimately via their captions)
    harmful = mean(1.0 if base_plain[i]["n_images"] and base_plain[i]["strict"]["recall"] < 1 else 0.0 for i in txt_q) if txt_q else 0.0
    gold_sims, other_sims = [], []
    for g in gold:
        for src, sc in base_plain[g["id"]]["image_hits"]:
            wanted = any(src in it["sources"] for it in g["evidence"])
            (gold_sims if wanted else other_sims).append(sc)
    image_note = None
    if txt_q and harmful > 0.1:
        floor = (min(gold_sims) + max(other_sims)) / 2 if gold_sims and other_sims and min(gold_sims) > max(other_sims) else None
        image_note = {"why": f"{harmful:.0%} of text questions have an image chunk in their top-{k} AND still miss evidence. CLIP similarity of the correct image: "
                      f"{('min %.3f' % min(gold_sims)) if gold_sims else 'n/a'}; of wrong images: {('max %.3f' % max(other_sims)) if other_sims else 'n/a'}.",
                      "action": "Add a CLIP similarity floor" + (f" (≈{floor:.2f} separates the two groups on this set)" if floor else "") + " and its own fusion weight."}

    print("[6/9] one-at-a-time sensitivity")
    plain_over = {"use_hyde": False}
    oat_plain = oat_sweep(h, ids, plain_over, base_plain, GRIDS)
    oat_hyde = oat_sweep(h, ids, {"use_hyde": True}, base_hyde, HYDE_GRIDS)
    mode_cmp = paired_bootstrap(comps(base_plain, ids), comps(base_hyde, ids))

    print("[7/9] cross-validated tuning")
    all_grids = {"use_hyde": [False, True], **GRIDS, **HYDE_GRIDS}
    cv = cross_validate(h, all_grids)
    final_tuned, final_score = coordinate_ascent(h, ids, all_grids)
    tuned_res = h.run(final_tuned)
    changes = {kk: v for kk, v in final_tuned.items() if v != default_params.get(kk)}

    chunk_rows, chunk_best = [], None
    if not args.quick:
        print("[8/9] chunking sweep (re-ingests; slow)")
        base_chunk = agg(default_res, ids)["comp"]
        base_vals = comps(default_res, ids)
        for name, values in INGEST_GRID.items():
            for v in values:
                if v == default_params[name]:
                    continue
                d = Path(tempfile.mkdtemp(prefix="triage-ing-"))
                try:
                    p2 = Pipeline(store_dir=d, embedder=pipe.embedder)
                    m = p2.ingest({name: v})
                    h2 = Harness(p2, gold, hyde, k)
                    r2 = h2.run({})
                    pb = paired_bootstrap(base_vals, comps(r2, ids))
                    chunk_rows.append({"param": name, "value": v, "chunks": m["counts"]["chunks"], **agg(r2, ids), "diff": pb["diff"], "lo": pb["lo"],
                                       "hi": pb["hi"], "significant": pb["lo"] > 0 or pb["hi"] < 0})
                except Exception as exc:  # noqa: BLE001
                    chunk_rows.append({"param": name, "value": v, "error": f"{type(exc).__name__}: {exc}"})
                finally:
                    shutil.rmtree(d, ignore_errors=True)
        good = [r for r in chunk_rows if "error" not in r]
        chunk_best = max(good, key=lambda r: r["diff"]) if good else None
    else:
        print("[8/9] chunking sweep skipped (--quick)")

    # ---- HyDE verdict
    cost = hyde.cost_profile(model, [g["question"] for g in gold])
    hv = None
    covered = sum(1 for g in gold if hyde.texts(model, g["question"], 1))
    if covered == 0:
        print("      no hypothetical documents available: HyDE rows equal plain rows, verdict skipped")
    else:
        if covered < len(gold):
            print(f"      warning: hypothetical documents exist for only {covered}/{len(gold)} questions")
        d, lo, hi = mode_cmp["diff"], mode_cmp["lo"], mode_cmp["hi"]
        costtxt = f" It adds ~{cost['mean_ms'] / 1000:.1f}s and ~{cost['mean_tokens']:.0f} tokens (${cost['mean_cost']:.4f}) per question." if cost else ""
        if lo > 0:
            hv = {"title": "HyDE improves retrieval on this golden set", "why": f"HyDE vs plain: {d:+.3f} composite (95% CI {lo:+.3f}..{hi:+.3f}).{costtxt}",
                  "action": "Keep use_hyde on.", "confidence": "medium"}
        elif hi < 0:
            hv = {"title": "HyDE HURTS retrieval on this golden set", "why": f"HyDE vs plain: {d:+.3f} composite (95% CI {lo:+.3f}..{hi:+.3f}).{costtxt}",
                  "action": "Consider use_hyde=false by default, or lower hyde_blend_alpha; re-test on a larger/bigger corpus.", "confidence": "medium"}
        else:
            hv = {"title": "HyDE shows no measurable retrieval effect", "why": f"HyDE vs plain: {d:+.3f} composite (95% CI {lo:+.3f}..{hi:+.3f}) - not distinguishable "
                  f"from zero.{costtxt} Hybrid BM25+entity retrieval already handles this small, lexically close corpus.",
                  "action": "Decide on cost/latency grounds; re-test on a larger corpus before drawing conclusions.", "confidence": "medium"}

    ctx = {"k": k, "gold_audit": gold_audit, "hp_audit": hp_audit, "causes": causes, "cv": cv, "hyde_verdict": hv, "image_note": image_note,
           "chunk_best": chunk_best, "strict": agg(default_res, ids, "strict"), "lenient": agg(default_res, ids, "lenient")}
    recs = recommend(ctx)

    # ================================ write report
    L: list[str] = []
    w = L.append
    w(f"# Retrieval triage report\n")
    w(f"Generated {datetime.now():%Y-%m-%d %H:%M} by `eval/retrieval_triage.py` · k = {k} · {len(gold)} golden questions · "
      f"{len(pipe.state.chunks)} chunks · index version `{pipe.state.version}` · run time {time.time() - t_start:.0f}s\n")
    w("Scores are item-level over evidence items: **recall@k** (fraction of required evidence found in the top-k), **MRR** (rank of the first relevant chunk), "
      "**nDCG@k**, and a **composite** = 0.4·recall + 0.3·MRR + 0.3·nDCG (the tuning objective). *Strict* requires the evidence phrase inside the retrieved chunk; "
      "*lenient* only requires the right file. Intervals are 95% bootstrap over questions.\n")
    w("## Executive summary\n")
    s, ln = ctx["strict"], ctx["lenient"]
    w(f"- Out-of-the-box ({'HyDE on' if default_params['use_hyde'] else 'HyDE off'}): strict recall@{k} **{s['recall']:.2f}**, MRR **{s['mrr']:.2f}**, nDCG **{s['ndcg']:.2f}** "
      f"(lenient file-level recall {ln['recall']:.2f}, hit@{k} {ln['hit']:.2f}).")
    w(f"- HyDE vs plain: {mode_cmp['diff']:+.3f} composite (95% CI {mode_cmp['lo']:+.3f}..{mode_cmp['hi']:+.3f}).")
    w(f"- Cross-validated tuning gain: {cv['paired']['diff']:+.3f} (95% CI {cv['paired']['lo']:+.3f}..{cv['paired']['hi']:+.3f}) on {cv['n']} held-out questions.")
    w(f"- Missed evidence items (default mode): {sum(causes.values())}; by cause: {causes or 'none'}.")
    w(f"- Golden-set findings: {sum(1 for f in gold_audit if f['severity'] == 'high')} high, {sum(1 for f in gold_audit if f['severity'] == 'medium')} medium.\n")
    if args.compare and Path(args.compare).exists():
        prev = json.loads(Path(args.compare).read_text())
        w(f"## Before / after (vs `{Path(args.compare).name}`)\n")
        w(f"Previous run: {prev['n_questions']} questions, {prev['n_chunks']} chunks, k={prev['k']}. "
          + ("Question sets differ, so compare with care.\n" if prev["n_questions"] != len(gold) else "Same question set.\n"))
        rows_ = []
        for mode in ("plain", "hyde"):
            for scope in ("baseline_strict", "baseline_lenient"):
                a, b_ = prev[scope][mode], (agg(base_plain if mode == "plain" else base_hyde, ids, "strict" if scope.endswith("strict") else "lenient"))
                rows_.append([mode, scope.split("_")[1], *[f"{a[m]:.2f} → {b_[m]:.2f} ({b_[m] - a[m]:+.2f})" for m in ("recall", "mrr", "ndcg", "comp")]])
        w(md_table(["Mode", "Scoring", "recall", "MRR", "nDCG", "composite"], rows_) + "\n")
        pq = prev.get("per_question")
        if pq and set(pq["plain"]) == set(ids):
            for mode, res_ in (("plain", base_plain), ("hyde", base_hyde)):
                pb = paired_bootstrap([pq[mode][i] for i in ids], comps(res_, ids))
                w(f"- Paired strict composite change, {mode}: **{pb['diff']:+.3f}** (95% CI {pb['lo']:+.3f}..{pb['hi']:+.3f}).")
            w("")
        else:
            w("*(The earlier run stored no per-question scores, so no paired confidence interval is available for this comparison.)*\n")
    w("## Ranked recommendations\n")
    w(md_table(["#", "Priority", "Recommendation", "Evidence", "Action", "Confidence"],
               [[i + 1, f"P{r['priority']}", r["title"], r["why"], r["action"], r["confidence"]] for i, r in enumerate(recs)]) + "\n")

    w("## 1. Golden-set audit\n")
    w(md_table(["Severity", "Code", "Finding", "Questions"], [[f["severity"], f["code"], f["message"], ", ".join(f["ids"][:10]) or "-"] for f in gold_audit]) + "\n")
    w("Category mix: " + ", ".join(f"{c} ({len(v)})" for c, v in cat_ids.items()) + "\n")

    w("## 2. Hyperparameter audit (static checks of the current defaults)\n")
    w(md_table(["Severity", "Finding"], [[a["severity"], a["message"]] for a in hp_audit]) + "\n")

    w("## 3. Baseline\n")
    rows = []
    for label, res in (("plain", base_plain), ("HyDE", base_hyde)):
        for scope, sel in [("all", ids)] + list(cat_ids.items()):
            a = agg(res, sel)
            m, lo, hi = bootstrap_ci([res[i]["comp"] for i in sel])
            rows.append([label, scope, a["n"], pct(a["recall"]), pct(a["hit"]), pct(a["mrr"]), pct(a["ndcg"]),
                         f"{m:.2f} [{lo:.2f}, {hi:.2f}]", pct(agg(res, sel, "lenient")["recall"])])
    w(md_table(["Mode", "Category", "n", f"recall@{k}", f"hit@{k}", "MRR", "nDCG", "composite [95% CI]", "lenient recall"], rows) + "\n")
    w(f"HyDE bypassed (identifier lookups) on {sum(1 for i in ids if not base_hyde[i]['hyde_used'])} of {len(ids)} questions.\n")

    w("## 4. Failure diagnosis (missed evidence items)\n")
    if not misses:
        w("No evidence item was missed in either mode.\n")
    else:
        w(md_table(["Mode", "Q", "Category", "Question", "Evidence (sources · phrases)", "Cause", "Ranks (dense/sparse/image/fused)", "Best channel"],
                   [[m["mode"], m["id"], m["category"], m["question"][:60], f"{','.join(m['item']['sources'])[:40]} · {' / '.join(m['item']['phrases'])[:30]}", m["cause"],
                     "/".join(str(m["ranks"][c] or "–") for c in ("dense", "sparse", "image", "fused")), m["best_channel"] or "–"] for m in misses]) + "\n")
    w("Causes: `no_chunk_contains_evidence` = gold wrong or chunking split the phrase · `not_in_any_candidate_list` = never retrieved · "
      "`candidate_ranked_below_k` = retrieved but fused too low · `dropped_by_rerank` = pushed out by graph rerank.\n")

    w("## 5. Image channel\n")
    w(f"- Text questions with an image chunk in their top-{k}: **{intrusion:.0%}** ({sum(1 for i in txt_q if base_plain[i]['n_images'])}/{len(txt_q)}); "
      f"of those, ones that also missed evidence: **{harmful:.0%}**. (Image captions match text queries legitimately, so presence alone is not harm.)")
    if gold_sims or other_sims:
        w(f"- CLIP similarity of the **correct** image for image questions: {', '.join(f'{x:.3f}' for x in sorted(gold_sims)) or 'n/a'}.")
        w(f"- CLIP similarity of **wrong** images returned: max {max(other_sims):.3f}, median {st.median(other_sims):.3f}, n={len(other_sims)}." if other_sims else "- No wrong images returned.")
    w("")

    w("## 6. One-at-a-time sensitivity (each parameter varied alone; others at default)\n")
    n_tests = sum(1 for r in oat_plain + oat_hyde if not r["is_default"])
    w(f"Δ is the paired composite difference versus the default value; ★ = 95% CI excludes zero. **{n_tests} comparisons were made, so about "
      f"{0.05 * n_tests:.0f} ★ rows are expected by chance alone**, and rows that vary the same underlying switch (e.g. graph_hops=0, graph_boost=0 and "
      "graph_reserved_slots=0 all disable the graph; sparse_weight=0.5 equals dense_weight=2.0) are one finding, not several. Treat a ★ as a lead to confirm, not a result.\n")
    for title, rows_, scope_ in (("HyDE off", oat_plain, ""), ("HyDE on (cached hypothetical docs)", oat_hyde, "")):
        w(f"### {title}\n")
        w(md_table(["Parameter", "Value", f"recall@{k}", "MRR", "nDCG", "composite", "Δ vs default [95% CI]", "sig."],
                   [[r["param"], f"**{r['value']}** (default)" if r["is_default"] else r["value"], pct(r["recall"]), pct(r["mrr"]), pct(r["ndcg"]), pct(r["comp"]),
                     "–" if r["is_default"] else f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]", "★" if r["significant"] else ""] for r in rows_]) + "\n")

    w("## 7. Cross-validated tuning\n")
    w("The tuner (coordinate ascent over the grids above, including `use_hyde`) was run on one half of the questions and scored on the other half, then swapped. "
      "This measures whether the *procedure* generalises, which is what matters before changing defaults.\n")
    w(md_table(["Fold", "Train n", "Test n", "Test: default", "Test: tuned", "Parameters chosen on train"],
               [[i + 1, f["train"], f["test"], pct(f["test_default"]), pct(f["test_tuned"]), json.dumps(f["tuned"]) or "{}"] for i, f in enumerate(cv["folds"])]) + "\n")
    p = cv["paired"]
    w(f"**Held-out gain: {p['diff']:+.3f} composite (95% CI {p['lo']:+.3f}..{p['hi']:+.3f}; P(not better) = {p['p_not_better']:.2f}; n = {cv['n']}).**\n")
    w(f"Parameters the tuner would choose on the *full* golden set (composite {agg(h.run({}), ids)['comp']:.3f} → {final_score:.3f} in-sample, optimistic): `{json.dumps(changes) or 'no change'}`\n")

    if chunk_rows:
        w("## 8. Chunking / ingest sweep (each row re-ingests the corpus)\n")
        w(md_table(["Parameter", "Value", "Chunks", f"recall@{k}", "MRR", "nDCG", "composite", "Δ vs default [95% CI]", "sig."],
                   [[r["param"], r["value"], r.get("chunks", "–"), *([pct(r["recall"]), pct(r["mrr"]), pct(r["ndcg"]), pct(r["comp"]),
                     f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]", "★" if r["significant"] else ""] if "error" not in r else [r["error"], "", "", "", "", ""])]
                    for r in chunk_rows]) + "\n")

    w("## 9. Per-question results (default mode)\n")
    w(md_table(["Q", "Category", "Question", f"recall@{k}", "RR", "nDCG", "lenient recall"],
               [[g["id"], g["category"], g["question"][:70], pct(default_res[g["id"]]["strict"]["recall"]), pct(default_res[g["id"]]["strict"]["rr"]),
                 pct(default_res[g["id"]]["strict"]["ndcg"]), pct(default_res[g["id"]]["lenient"]["recall"])] for g in gold]) + "\n")
    w("## Limitations\n")
    w("- The corpus is small and synthetic; retrieval depth is a large fraction of it (see audit), so conclusions about top-k and fusion do not transfer to a large corpus.\n"
      "- The golden set is small; the confidence intervals above are the honest measure of what can be concluded.\n"
      "- Hypothetical documents are cached from one generation; HyDE variance across generations is not measured.\n"
      "- Generation-quality parameters (answer model/effort/tokens) are out of scope: they do not change which chunks are retrieved.\n")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L))
    out.with_suffix(".json").write_text(json.dumps({
        "k": k, "n_questions": len(gold), "n_chunks": len(pipe.state.chunks), "baseline_strict": {"plain": agg(base_plain, ids), "hyde": agg(base_hyde, ids)},
        "baseline_lenient": {"plain": agg(base_plain, ids, "lenient"), "hyde": agg(base_hyde, ids, "lenient")}, "hyde_vs_plain": mode_cmp,
        "cv": cv, "tuned_full": changes, "causes": causes, "gold_audit": gold_audit, "recommendations": recs,
        "chunk_sweep": chunk_rows,
        "per_question": {"plain": {i: base_plain[i]["comp"] for i in ids}, "hyde": {i: base_hyde[i]["comp"] for i in ids}}}, indent=1, default=str))
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"[9/9] wrote {out} (+ .json) in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
