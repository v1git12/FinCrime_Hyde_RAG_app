"""HyDE - Hypothetical Document Embeddings.

Analyst questions are short and phrased unlike the documents that answer them. We ask Claude to
*write the kind of passage that would answer the question* (a SAR excerpt, a policy/typology
paragraph, a case note) and embed that instead. The hypothetical text is only ever used to build
a query vector: it is never retrieved, cited, or shown to the answer model as evidence.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .entities import ACCOUNT, CASE, EntityExtractor
from .llm import LLMError, LLMProtocol

SYSTEM = (
    "You write short hypothetical documents for a financial-crime retrieval system. Given an analyst's "
    "question, write the passage that WOULD appear in a real internal document answering it, in the "
    "requested style. Rules: at most 150 words; plain prose, no preamble, no markdown headings; use "
    "realistic professional vocabulary (typologies, red flags, jurisdictions, thresholds, filing steps); "
    "you may invent plausible placeholder details, but never claim real people or real institutions; "
    "output only the passage."
)

STYLES = [
    ("SAR narrative", "Style: the 'reason for suspicion' section of a Suspicious Activity Report narrative, "
                      "describing observed activity, red flags and the typology."),
    ("policy / typology guidance", "Style: a paragraph from an AML/KYC policy, procedure or typology guide that "
                                   "explains the concept, the red flags and the required action."),
    ("case note", "Style: an investigator's case note recording what was reviewed, the entities and "
                  "accounts involved, and the next step."),
]


_FILLER = {"show", "find", "get", "me", "the", "all", "for", "of", "about", "on", "case", "account", "details", "info",
           "information", "lookup", "what", "is", "tell", "a", "give", "pull", "up", "record", "records", "summary",
           "with", "us", "to", "and"}


def should_bypass(question: str, extractor: EntityExtractor) -> str | None:
    """Pure identifier lookups (an account or case ID and little else) are exact-match problems: skip HyDE."""
    ents = [e for e in extractor.extract(question) if e.type in (ACCOUNT, CASE)]
    if not ents:
        return None
    rest = question
    for e in sorted(ents, key=lambda e: -e.start):
        rest = rest[:e.start] + " " + rest[e.end:]
    words = [w for w in re.findall(r"[a-z]+", rest.lower()) if w not in _FILLER]
    # only when NOTHING but filler remains: "show me ACC-10417" is a lookup, "explain ACC-10417" or "ACC-10417 structuring" is not
    return "identifier lookup (exact-match); HyDE bypassed" if not words else None


def generate_hypotheticals(question: str, params: dict[str, Any], llm: LLMProtocol) -> tuple[list[dict], str | None, list[str]]:
    """Returns (docs, error, failures).

    docs: every document that was generated ([{style, text, _usage}]) - kept even if a sibling call failed, so token
    and cost KPIs stay accurate. error: set only when NO document was produced (retrieval then uses the raw query).
    failures: messages of calls that failed.
    """
    styles = STYLES[: int(params["hyde_num_docs"])]

    def one(style: tuple[str, str]) -> tuple[dict | None, str | None]:
        try:
            res = llm.complete(model=params["hyde_model"], system=SYSTEM,
                               user=f"{style[1]}\n\nQuestion: {question}", max_tokens=params["hyde_max_tokens"],
                               effort=params["hyde_effort"])
        except LLMError as exc:
            return None, str(exc)
        if res.stop_reason == "refusal":
            return None, "model declined to write the hypothetical document"
        if not res.text:
            return None, f"empty hypothetical document (stop_reason={res.stop_reason}); raise hyde_max_tokens"
        return {"style": style[0], "text": res.text,
                "_usage": {"input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
                           "latency_ms": res.latency_ms, "cost_usd": res.cost_usd}}, None

    with ThreadPoolExecutor(max_workers=len(styles)) as pool:
        results = list(pool.map(one, styles))
    docs = [d for d, _ in results if d]
    failures = [e for _, e in results if e]
    return docs, (failures[0] if failures and not docs else None), failures
