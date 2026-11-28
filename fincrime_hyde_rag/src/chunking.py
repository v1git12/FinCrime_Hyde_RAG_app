"""Step 2 - semantic & entity chunking.

Semantic: sentences are embedded; a new chunk starts where the distance between adjacent
sentences exceeds a percentile of all distances in the document.
Entity-aware:
  * sentence boundaries that fall inside an entity span (e.g. "S.A.", "Ltd.", "Mr.") are never used;
  * a semantic breakpoint between two sentences that share a strong entity (same account, case,
    organisation or person) is suppressed - the investigation thread stays in one chunk - unless
    the token cap forces a split;
  * every chunk carries its entities (feeds the graph, the sparse index and filtering).
Markdown headers start a new section: a semantic break is always placed there and the header stays attached to its
first sentence. Undersized chunks may still be merged with a neighbour (even across a section) so tiny sections
do not become tiny, low-quality chunks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Any

import numpy as np

from .entities import ACCOUNT, CASE, ORG, PERSON, Entity, EntityExtractor
from .ingestion import Document
from .tokenization import WordPieceCounter

STRONG_TYPES = {ACCOUNT, CASE, ORG, PERSON}
_ABBREV = {"mr", "mrs", "ms", "dr", "no", "vs", "approx", "inc", "ltd", "co", "corp", "e.g", "i.e", "etc", "st", "jr", "sr"}
_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(\"'])")
_HEADER = re.compile(r"^\s{0,3}#{1,6}\s+\S")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source: str
    modality: str
    text: str
    token_count: int
    index: int
    entities: list[dict] = field(default_factory=list)  # graph-level entities (deduped)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def entity_ids(self) -> list[str]:
        return [e["canonical"] for e in self.entities]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Sent:
    text: str
    start: int
    end: int
    section: int
    tokens: int = 0
    ents: set[str] = field(default_factory=set)


def split_sentences(text: str, spans: list[tuple[int, int]], entity_aware: bool) -> list[_Sent]:
    """Split into sentences with positions; headers start new sections and stay attached to the body."""
    sents: list[_Sent] = []
    section = 0
    pos = 0
    pending_header = ""
    pending_start = 0
    for line in text.split("\n"):
        line_start = pos
        pos += len(line) + 1
        if not line.strip():
            continue
        if _HEADER.match(line):
            section += 1
            if pending_header:  # consecutive headers ("# Title" then "## Scope"): keep both
                pending_header += "\n" + line.strip()
            else:
                pending_header, pending_start = line.strip(), line_start
            continue
        # split the line into sentences
        cuts = [0]
        for m in _SPLIT.finditer(line):
            cut_abs = line_start + m.start()
            prev_word = re.findall(r"[A-Za-z.]+$", line[:m.start()])
            if prev_word and prev_word[0].rstrip(".").lower() in _ABBREV:
                continue
            if entity_aware and any(s < cut_abs < e for s, e in spans):
                continue
            cuts.append(m.end())
        cuts.append(len(line) + 1)
        for a, b in zip(cuts, cuts[1:]):
            piece = line[a:b].strip()
            if not piece:
                continue
            start = line_start + a
            if pending_header:
                piece = pending_header + "\n" + piece
                start = pending_start
                pending_header = ""
            sents.append(_Sent(piece, start, line_start + min(b, len(line)), section))
    if pending_header:
        sents.append(_Sent(pending_header, pending_start, pending_start + len(pending_header), section))
    return sents


def _hard_split(sent: _Sent, max_tokens: int, counter: WordPieceCounter) -> list[_Sent]:
    """A single over-long sentence: split on whitespace into pieces under the cap."""
    words = sent.text.split()
    pieces, cur = [], []
    for w in words:
        cur.append(w)
        if counter.count(" ".join(cur)) > max_tokens and len(cur) > 1:
            cur.pop()
            pieces.append(" ".join(cur))
            cur = [w]
    if cur:
        pieces.append(" ".join(cur))
    return [_Sent(p, sent.start, sent.end, sent.section, counter.count(p), set(sent.ents)) for p in pieces]


def chunk_document(doc: Document, extractor: EntityExtractor, embedder, counter: WordPieceCounter,
                   params: dict[str, Any]) -> tuple[list[Chunk], dict[str, int]]:
    stats = {"sentences": 0, "semantic_breaks": 0, "suppressed_by_entity": 0, "hard_splits": 0, "merged_small": 0}
    base_meta = {"doc_type": doc.metadata.get("doc_type", ""), "case_id": doc.metadata.get("case_id", "")}
    if doc.modality == "image":
        meta = dict(doc.metadata)
        ents = [e.to_dict() for e in extractor.graph_entities(extractor.extract(doc.text))]
        if doc.metadata.get("case_id"):
            ents.append({"text": doc.metadata["case_id"], "type": CASE, "canonical": f"CASE:{doc.metadata['case_id']}", "start": 0, "end": 0})
        c = Chunk(f"{doc.doc_id}#c000", doc.doc_id, doc.source, "image", doc.text, counter.count(doc.text), 0,
                  _dedupe(ents), meta)
        return [c], stats

    max_t, min_t = params["max_chunk_tokens"], params["min_chunk_tokens"]
    entity_aware = params["entity_aware"]
    ents = extractor.extract(doc.text)
    spans = [(e.start, e.end) for e in ents]
    sents = split_sentences(doc.text, spans, entity_aware)
    if not sents:
        return [], stats
    stats["sentences"] = len(sents)
    toks = counter.count_many([s.text for s in sents])
    for s, t in zip(sents, toks):
        s.tokens = t
        s.ents = {e.canonical for e in ents if e.type in STRONG_TYPES and e.start < s.end and e.end > s.start}

    # ---- semantic breakpoints
    breaks: set[int] = set()  # index i => break between sentence i and i+1
    if len(sents) > 1:
        vecs = embedder.embed_documents([s.text for s in sents])
        dist = 1.0 - np.sum(vecs[:-1] * vecs[1:], axis=1)
        thr = float(np.percentile(dist, params["semantic_breakpoint_percentile"])) if len(dist) > 2 else 1.0
        group_ents: set[str] = set(sents[0].ents)  # strong entities seen since the last break
        for i, d in enumerate(dist):
            nxt = sents[i + 1]
            if sents[i].section != nxt.section:
                breaks.add(i)
                group_ents = set(nxt.ents)
                continue
            if d > thr:
                # same investigation thread: shares an entity with the chunk so far, or is a short
                # fragment with no entities of its own (e.g. "Reference: consulting services.")
                continues = bool(group_ents & nxt.ents) or (not nxt.ents and nxt.tokens <= 12)
                if entity_aware and continues:
                    stats["suppressed_by_entity"] += 1
                else:
                    breaks.add(i)
                    stats["semantic_breaks"] += 1
                    group_ents = set()
            group_ents |= nxt.ents

    # ---- group by breaks, then enforce the token cap
    groups: list[list[_Sent]] = []
    cur: list[_Sent] = []
    for i, s in enumerate(sents):
        if s.tokens > max_t:
            stats["hard_splits"] += 1
            parts = _hard_split(s, max_t, counter)
        else:
            parts = [s]
        for p in parts:
            if cur and sum(x.tokens for x in cur) + p.tokens > max_t:
                groups.append(cur)
                cur = []
            cur.append(p)
        if i in breaks and cur:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)

    # ---- merge undersized chunks into a neighbour when it fits
    def size(g: list[_Sent]) -> int:
        return sum(x.tokens for x in g)

    merged = True
    while merged and len(groups) > 1:
        merged = False
        for i, g in enumerate(groups):
            if size(g) >= min_t:
                continue
            if i + 1 < len(groups) and size(g) + size(groups[i + 1]) <= max_t:
                groups[i:i + 2] = [g + groups[i + 1]]
            elif i > 0 and size(g) + size(groups[i - 1]) <= max_t:
                groups[i - 1:i + 1] = [groups[i - 1] + g]
            else:
                continue
            stats["merged_small"] += 1
            merged = True
            break

    # ---- overlap + assemble
    chunks: list[Chunk] = []
    for gi, g in enumerate(groups):
        lead: list[_Sent] = []
        if gi > 0 and params["overlap_tokens"] > 0:
            budget = params["overlap_tokens"]
            for s in reversed(groups[gi - 1]):
                if s.tokens > budget or size(g) + sum(x.tokens for x in lead) + s.tokens > max_t:
                    break
                lead.insert(0, s)
                budget -= s.tokens
        body = lead + g
        text = "\n".join(s.text for s in body)
        c_ents = [e.to_dict() for e in extractor.graph_entities(extractor.extract(text))]
        meta = dict(base_meta)
        if "image_path" in doc.metadata:
            meta["image_path"] = doc.metadata["image_path"]
        chunks.append(Chunk(f"{doc.doc_id}#c{gi:03d}", doc.doc_id, doc.source, doc.modality, text,
                            counter.count(text), gi, _dedupe(c_ents), meta))
    return chunks, stats


def _dedupe(ents: list[dict]) -> list[dict]:
    seen: dict[str, dict] = {}
    for e in ents:
        seen.setdefault(e["canonical"], e)
    return list(seen.values())
