"""KPIs: latency, throughput, tokens and word error rate.

Per-query KPIs are returned with every /query response; `MetricsRegistry` keeps a rolling window
so the UI can show session-level p50/p95 latency, sustained throughput, token totals and mean WER.

Word error rate = (substitutions + deletions + insertions) / words in the reference, computed on
normalised words (lower-case, punctuation / markdown / [citations] removed). It needs a reference
text, so it is only reported when the caller supplies a `reference_answer`. For free-form answers it
is a blunt, wording-sensitive metric - treat it as a regression signal, not a correctness score.
"""
from __future__ import annotations

import re
import threading
import time
from collections import deque
from typing import Any

_CITATION = re.compile(r"\[[^\]]*\]")


def normalize_words(text: str) -> list[str]:
    text = _CITATION.sub(" ", text.lower())
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)  # 9,400 -> 9400
    text = re.sub(r"[^\w\s']", " ", text.replace("_", " "))
    return text.split()


def wer(reference: str, hypothesis: str) -> dict[str, Any]:
    """Word error rate with an S/D/I breakdown (Levenshtein over words)."""
    ref, hyp = normalize_words(reference), normalize_words(hypothesis)
    if not ref:
        return {"wer": None, "reference_words": 0, "hypothesis_words": len(hyp),
                "substitutions": 0, "deletions": 0, "insertions": len(hyp)}
    # dp[i][j] = (edits, S, D, I) turning ref[:i] into hyp[:j]
    prev = [(j, 0, 0, j) for j in range(len(hyp) + 1)]
    for i in range(1, len(ref) + 1):
        cur = [(i, 0, i, 0)]
        for j in range(1, len(hyp) + 1):
            if ref[i - 1] == hyp[j - 1]:
                cur.append(prev[j - 1])
                continue
            s, d, ins = prev[j - 1], prev[j], cur[j - 1]
            best = min((s[0], 0), (d[0], 1), (ins[0], 2))
            if best[1] == 0:
                cur.append((s[0] + 1, s[1] + 1, s[2], s[3]))
            elif best[1] == 1:
                cur.append((d[0] + 1, d[1], d[2] + 1, d[3]))
            else:
                cur.append((ins[0] + 1, ins[1], ins[2], ins[3] + 1))
        prev = cur
    edits, S, D, I = prev[-1]
    return {"wer": edits / len(ref), "reference_words": len(ref), "hypothesis_words": len(hyp),
            "substitutions": S, "deletions": D, "insertions": I}


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def build_query_kpis(*, total_ms: float, stages_ms: dict[str, float], llm_calls: list[dict[str, Any]],
                     context_tokens: int, answer_words: int, wer_result: dict[str, Any] | None) -> dict[str, Any]:
    """llm_calls: [{"role": "hyde"|"generate", "input_tokens", "output_tokens", "latency_ms", "cost_usd"}]"""
    by_role: dict[str, dict[str, float]] = {}
    for c in llm_calls:
        r = by_role.setdefault(c["role"], {"in": 0, "out": 0, "ms": 0.0, "cost": 0.0})
        r["in"] += c["input_tokens"]
        r["out"] += c["output_tokens"]
        r["ms"] = max(r["ms"], c["latency_ms"])  # hyde docs run in parallel: wall time is the slowest
        r["cost"] += c.get("cost_usd") or 0.0
    t_in = int(sum(r["in"] for r in by_role.values()))
    t_out = int(sum(r["out"] for r in by_role.values()))
    gen = by_role.get("generate")
    secs = max(total_ms, 1e-6) / 1000
    return {
        "latency": {"total_ms": round(total_ms, 1), "stages_ms": {k: round(v, 1) for k, v in stages_ms.items()},
                    "llm_ms": round(sum(r["ms"] for r in by_role.values()), 1)},
        "tokens": {
            "hyde_input": int(by_role.get("hyde", {}).get("in", 0)), "hyde_output": int(by_role.get("hyde", {}).get("out", 0)),
            "answer_input": int(gen["in"]) if gen else 0, "answer_output": int(gen["out"]) if gen else 0,
            "input_total": t_in, "output_total": t_out, "total": t_in + t_out,
            "retrieved_context_tokens": context_tokens, "answer_words": answer_words,
            "cost_usd": round(sum(r["cost"] for r in by_role.values()), 6) if any(c.get("cost_usd") is not None for c in llm_calls) else None,
        },
        "throughput": {
            "queries_per_sec": round(1 / secs, 3),
            "tokens_per_sec": round((t_in + t_out) / secs, 1),
            "answer_output_tokens_per_sec": round(gen["out"] / (gen["ms"] / 1000), 1) if gen and gen["ms"] > 0 else None,
            "context_tokens_per_sec": round(context_tokens / secs, 1),
        },
        "wer": wer_result,
    }


class MetricsRegistry:
    def __init__(self, window: int = 500) -> None:
        self._rows: deque[dict[str, Any]] = deque(maxlen=window)
        self._lock = threading.Lock()
        self.started = time.time()
        self.errors = 0

    def record(self, kpis: dict[str, Any]) -> None:
        with self._lock:
            self._rows.append({"ts": time.time(), **kpis})

    def record_error(self) -> None:
        with self._lock:
            self.errors += 1

    def reset(self) -> None:
        with self._lock:
            self._rows.clear()
            self.errors = 0
            self.started = time.time()

    def summary(self) -> dict[str, Any]:
        with self._lock:
            rows = list(self._rows)
            errors = self.errors
        n = len(rows)
        if n == 0:
            return {"queries": 0, "errors": errors}
        lat = [r["latency"]["total_ms"] for r in rows]
        wers = [r["wer"]["wer"] for r in rows if r.get("wer") and r["wer"].get("wer") is not None]
        tok_in = sum(r["tokens"]["input_total"] for r in rows)
        tok_out = sum(r["tokens"]["output_total"] for r in rows)
        busy_s = sum(lat) / 1000
        span = rows[-1]["ts"] - rows[0]["ts"]
        costs = [r["tokens"]["cost_usd"] for r in rows if r["tokens"].get("cost_usd") is not None]
        stage_names = sorted({s for r in rows for s in r["latency"]["stages_ms"]})
        return {
            "queries": n, "errors": errors,
            "latency_ms": {"mean": round(sum(lat) / n, 1), "p50": round(percentile(lat, 50), 1),
                           "p95": round(percentile(lat, 95), 1), "max": round(max(lat), 1)},
            "stage_mean_ms": {s: round(sum(r["latency"]["stages_ms"].get(s, 0.0) for r in rows) / n, 1) for s in stage_names},
            "throughput": {"sustained_qps": round(n / busy_s, 3) if busy_s else None,
                           "observed_qps": round((n - 1) / span, 3) if n > 1 and span > 0 else None,
                           "tokens_per_sec": round((tok_in + tok_out) / busy_s, 1) if busy_s else None},
            "tokens": {"input": tok_in, "output": tok_out, "total": tok_in + tok_out,
                       "mean_per_query": round((tok_in + tok_out) / n, 1),
                       "cost_usd": round(sum(costs), 6) if costs else None},
            "wer": {"mean": round(sum(wers) / len(wers), 4), "n": len(wers)} if wers else {"mean": None, "n": 0},
        }
