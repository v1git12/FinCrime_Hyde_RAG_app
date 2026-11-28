"""HyDE vs plain-query retrieval on the synthetic gold set, with the KPIs.

    python eval/run_eval.py                 # retrieval only (HyDE calls = a few cents of LLM spend)
    python eval/run_eval.py --answers       # also generate answers and score WER on questions that have a reference
    python eval/run_eval.py --k 5 --param graph_hops=1 --param hyde_blend_alpha=0.8

Relevance is chunk-level: a retrieved chunk counts only if it contains an evidence phrase (data/gold.json). This is a sanity check on a ~125-chunk synthetic corpus,
not a benchmark. hit@k saturates on a corpus this small, so prefer recall@k / MRR, and treat differences of a few
points over 15 questions as noise. WER compares a ~200-word answer with a one-sentence reference, so it is dominated by
insertions (often >500%); it is only meaningful against full-length references.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as cfg  # noqa: E402
from src.hyde import generate_hypotheticals, should_bypass  # noqa: E402
from src.pipeline import Pipeline  # noqa: E402
from src.retrieval_eval import load_gold, score_ranking  # noqa: E402


def score(final: list[tuple[str, str]], evidence: list[dict], k: int) -> dict:
    """Strict, chunk-level scoring (a retrieved chunk must contain the evidence phrase, not just come from the right file)."""
    r = score_ranking(final, evidence, k)
    return {"recall": r["recall"], "hit": r["hit"], "rr": r["rr"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--answers", action="store_true")
    ap.add_argument("--param", action="append", default=[], help="name=value override (repeatable)")
    args = ap.parse_args()
    over = {}
    for kv in args.param:
        name, _, val = kv.partition("=")
        if not name or not val:
            sys.exit(f"--param expects name=value, got {kv!r}")
        try:
            over[name] = json.loads(val)
        except json.JSONDecodeError:
            over[name] = val  # bare strings such as claude-sonnet-5-5
    gold = load_gold(Path(__file__).resolve().parents[1] / "data" / "gold.json")

    pipe = Pipeline()
    if not pipe.load():
        sys.exit("no index - run the app and POST /ingest (or the UI's Re-ingest) first")
    llm = pipe.router.resolve("auto")
    if llm is None:
        print("note: no LLM credentials - HyDE rows will equal the plain-query rows")
    pipe.warmup()
    rows = {"plain": [], "hyde": []}
    hyde_fallbacks = 0
    for item in gold:
        for mode in ("plain", "hyde"):
            params = cfg.validate_params({**over, "use_hyde": mode == "hyde", "final_top_k": max(args.k, 1)})
            texts, hyde_ms, toks = [], 0.0, 0
            if mode == "hyde" and llm and not should_bypass(item["question"], pipe.state.extractor):
                t = time.perf_counter()
                docs, err, _ = generate_hypotheticals(item["question"], params, llm)
                hyde_ms = (time.perf_counter() - t) * 1000
                if not docs:  # this row silently equals the plain-query row, so count it and say so
                    hyde_fallbacks += 1
                    print(f"  warning: HyDE failed for {item['id']} ({err}); that row used the plain query")
                texts = [d["text"] for d in docs]
                toks = sum(d["_usage"]["input_tokens"] + d["_usage"]["output_tokens"] for d in docs)
            t = time.perf_counter()
            r = pipe.state.retriever.retrieve(item["question"], params, texts, True)
            ms = (time.perf_counter() - t) * 1000 + hyde_ms
            rows[mode].append({"id": item["id"], "abstract": item["abstract"], "ms": ms, "tokens": toks,
                               **score([(pipe.state.chunks[h["chunk_id"]].source, pipe.state.chunks[h["chunk_id"]].text) for h in r.final], item["evidence"], args.k)})

    def agg(rs):
        return {"recall@k": st.mean(r["recall"] for r in rs), "hit@k": st.mean(r["hit"] for r in rs),
                "MRR": st.mean(r["rr"] for r in rs), "mean_ms": st.mean(r["ms"] for r in rs), "mean_hyde_tokens": st.mean(r["tokens"] for r in rs)}

    print(f"\nk={args.k}  questions={len(gold)}  overrides={over or '{}'}  HyDE fallbacks={hyde_fallbacks}")
    differing = [a["id"] for a, b in zip(rows["plain"], rows["hyde"]) if (a["recall"], a["rr"]) != (b["recall"], b["rr"])]
    print(f"rows where HyDE changed the result: {len(differing)} of {len(gold)} ({', '.join(differing) or 'none'})\n")
    print(f"{'subset':<10}{'mode':<7}{'recall@k':>9}{'hit@k':>8}{'MRR':>7}{'mean ms':>10}{'HyDE tok':>10}")
    summary = {}
    for label, pick in (("all", lambda r: True), ("abstract", lambda r: r["abstract"]), ("specific", lambda r: not r["abstract"])):
        for mode in ("plain", "hyde"):
            sel = [r for r in rows[mode] if pick(r)]
            a = agg(sel)
            summary[f"{label}/{mode}"] = a
            print(f"{label:<10}{mode:<7}{a['recall@k']:>9.3f}{a['hit@k']:>8.3f}{a['MRR']:>7.3f}{a['mean_ms']:>10.0f}{a['mean_hyde_tokens']:>10.0f}")

    if args.answers:
        wers, lats, toks = [], [], []
        for item in gold:
            if item.get("reference_answer"):
                r = pipe.query(item["question"], {**over, "final_top_k": max(args.k, 8)}, True, item["reference_answer"])
                w = r["kpis"]["wer"]["wer"]
                wers.append(w); lats.append(r["kpis"]["latency"]["total_ms"]); toks.append(r["kpis"]["tokens"]["total"])
                print(f"  {item['id']}  WER {w:.2f}  latency {r['kpis']['latency']['total_ms']:.0f} ms  tokens {r['kpis']['tokens']['total']}")
        if wers:
            summary["answers"] = {"mean_wer": st.mean(wers), "mean_latency_ms": st.mean(lats), "mean_tokens": st.mean(toks), "n": len(wers)}
            print(f"\nanswers n={len(wers)}  mean WER {st.mean(wers):.2f}  mean latency {st.mean(lats):.0f} ms  mean tokens {st.mean(toks):.0f}")
    out = Path(__file__).with_name("results.json")
    out.write_text(json.dumps({"k": args.k, "overrides": over, "summary": summary, "rows": rows}, indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
