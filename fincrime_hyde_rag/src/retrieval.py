"""Step 6b - hybrid retrieval: dense (HyDE vector) + sparse (BM25) -> RRF -> graph expansion -> rerank."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .chunking import Chunk
from .embedding import Embedder, blend
from .entities import ACCOUNT, EntityExtractor, entity_tokens
from .graph import BRIDGE_TYPES, GraphStore, node_type
from .indexing import DenseIndex, SparseIndex
from .tokenization import DomainBPE


# Words that signal the analyst wants a picture; without them the CLIP channel is a weak, noisy signal.
VISUAL_INTENT = re.compile(r"\b(chart|charts|graph|diagram|diagrams|picture|pictures|image|images|screenshot|figure|plot|photo|"
                           r"visuali[sz]ation|illustration|drawing|map)\b", re.I)


def chunk_sparse_tokens(bpe: DomainBPE, chunk: Chunk) -> list[str]:
    return bpe.tokenize(chunk.text) + entity_tokens(chunk.entity_ids)


def query_sparse_tokens(bpe: DomainBPE, question: str, entity_ids: list[str]) -> list[str]:
    return bpe.tokenize(question) + entity_tokens(entity_ids)


def rrf_fuse(rankings: Sequence[tuple[str, list[str], float]], k: int) -> list[dict[str, Any]]:
    """Weighted Reciprocal Rank Fusion. rankings: [(name, ranked_ids, weight)]. Returns best-first."""
    score: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    for name, ids, weight in rankings:
        for r, cid in enumerate(ids, start=1):
            score[cid] = score.get(cid, 0.0) + weight / (k + r)
            ranks.setdefault(cid, {})[name] = r
    return [{"chunk_id": c, "score": s, "ranks": ranks[c]} for c, s in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))]


@dataclass
class Retrieval:
    query_entities: list[dict] = field(default_factory=list)
    dense_hits: list[dict] = field(default_factory=list)
    image_hits: list[dict] = field(default_factory=list)
    sparse_hits: list[dict] = field(default_factory=list)
    fused: list[dict] = field(default_factory=list)
    final: list[dict] = field(default_factory=list)  # ordered context chunks with provenance
    graph: dict[str, Any] = field(default_factory=dict)
    facts: list[dict] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    effective_query_vector: str = ""


class HybridRetriever:
    def __init__(self, chunks: dict[str, Chunk], dense: DenseIndex, sparse: SparseIndex, bpe: DomainBPE,
                 graph: GraphStore, embedder: Embedder, extractor: EntityExtractor) -> None:
        self.chunks, self.dense, self.sparse, self.bpe = chunks, dense, sparse, bpe
        self.graph, self.embedder, self.extractor = graph, embedder, extractor

    def _hit(self, cid: str, score: float, rank: int, **extra: Any) -> dict[str, Any]:
        c = self.chunks[cid]
        return {"chunk_id": cid, "source": c.source, "doc_type": c.metadata.get("doc_type", ""), "modality": c.modality,
                "score": round(float(score), 4), "rank": rank, "snippet": c.text[:220].replace("\n", " "), **extra}

    def retrieve(self, question: str, params: dict[str, Any], hyde_texts: list[str], include_images: bool) -> Retrieval:
        out = Retrieval()
        t = time.perf_counter()

        def lap(name: str) -> None:
            nonlocal t
            now = time.perf_counter()
            out.timings_ms[name] = (now - t) * 1000
            t = now

        q_ents = self.extractor.graph_entities(self.extractor.extract(question))
        out.query_entities = [e.to_dict() for e in q_ents]
        q_ids = [e.canonical for e in q_ents]
        lap("entities")

        # ---- embed: raw query, hypothetical docs, blend
        qvec = self.embedder.embed_query(question)
        hvecs = list(self.embedder.embed_documents(hyde_texts)) if hyde_texts else []
        alpha = params["hyde_blend_alpha"] if hvecs else 0.0
        dvec = blend(qvec, hvecs, alpha)
        out.effective_query_vector = (f"{alpha:.2f} x mean({len(hvecs)} hypothetical doc) + {1 - alpha:.2f} x query"
                                      if hvecs else "raw query (no HyDE)")
        clip_vec = self.embedder.embed_clip_text(question) if include_images else None
        lap("embed")

        # ---- dense (text + image)
        dense = self.dense.search_text(dvec, params["dense_top_k"], params["hnsw_ef_search"])
        out.dense_hits = [self._hit(c, s, i + 1) for i, (c, s) in enumerate(dense) if c in self.chunks]
        images: list[tuple[str, float]] = []
        if clip_vec is not None:
            images = self.dense.search_images(clip_vec, min(5, params["dense_top_k"]), params["hnsw_ef_search"])
        out.image_hits = [self._hit(c, s, i + 1) for i, (c, s) in enumerate(images) if c in self.chunks]
        lap("dense")

        # ---- sparse
        sp = self.sparse.search(query_sparse_tokens(self.bpe, question, q_ids), params["sparse_top_k"],
                                params["bm25_k1"], params["bm25_b"])
        out.sparse_hits = [self._hit(c, s, i + 1) for i, (c, s) in enumerate(sp) if c in self.chunks]
        lap("sparse")

        # ---- fusion of the text channels. Images get the full dense weight only when the question asks for a visual.
        visual = bool(VISUAL_INTENT.search(question))
        w_image = params["dense_weight"] if visual else params["image_weight"]
        rankings = [("dense", [h["chunk_id"] for h in out.dense_hits], params["dense_weight"]),
                    ("image", [h["chunk_id"] for h in out.image_hits], w_image),
                    ("sparse", [h["chunk_id"] for h in out.sparse_hits], params["sparse_weight"])]
        fused = rrf_fuse(rankings, params["rrf_k"])
        out.fused = [self._hit(f["chunk_id"], f["score"], i + 1, ranks=f["ranks"]) for i, f in enumerate(fused)]
        lap("fusion")

        # ---- graph expansion: seeds from the question's entities and the best fused chunks
        top = params["final_top_k"]
        gscore: dict[str, float] = {}
        prox: dict[str, float] = {}
        expanded: dict[str, dict[str, Any]] = {}
        if params["graph_hops"] > 0:
            seeds = [q for q in q_ids if q in self.graph.g]
            for f in fused[:3]:
                seeds += [e["canonical"] for e in self.chunks[f["chunk_id"]].entities
                          if e["type"] in BRIDGE_TYPES and e["canonical"] in self.graph.g]
            seeds = list(dict.fromkeys(seeds))
            expanded = self.graph.expand(seeds, params["graph_hops"], params["max_neighbors_per_node"])
            prox = {n: v["proximity"] for n, v in expanded.items()}
            gscore = self.graph.chunks_for(prox)
            accounts = {n for n in expanded if node_type(n) == ACCOUNT}
            facts = self.graph.transfer_facts(accounts)
            structure = self.graph.structure_facts(set(expanded))
            findings = self.graph.detect_patterns(accounts, params["structuring_threshold"],
                                                  params["structuring_window_days"], params["cycle_max_len"],
                                                  params["cycle_min_value"])
            out.facts = ([{"id": f"graph:finding-{i + 1}", "kind": "pattern", "text": s} for i, s in enumerate(findings)] +
                         [{"id": f"graph:structure-{i + 1}", "kind": "ownership", "text": s} for i, s in enumerate(structure)] +
                         [{"id": f"graph:flow-{i + 1}", "kind": "flow", "text": s} for i, s in enumerate(facts)])[:18]
            out.graph = {"seeds": [{"id": s, "label": self.graph.label(s)} for s in seeds],
                         "expanded_entities": len(expanded), **self.graph.subgraph_view(expanded)}
        lap("graph")

        # ---- the graph is a fourth channel in the SAME rank fusion (weight graph_boost, same scale as dense/sparse weight).
        # (An additive boost on a normalised RRF score was swamped by the tiny score gaps between ranks, so a mild
        # graph signal re-sorted the whole list and pushed rank-1 hits out of the context.)
        # Chunks are ordered by how close their entities are; ties fall back to the text ranking.
        fused_pos = {f["chunk_id"]: i for i, f in enumerate(fused)}
        graph_rank = (sorted((c for c in gscore if c in self.chunks), key=lambda c: (-gscore[c], fused_pos.get(c, 10**9), c))
                      [: params["dense_top_k"]] if params["graph_boost"] > 0 else [])
        combined = rrf_fuse(rankings + [("graph", graph_rank, params["graph_boost"])], params["rrf_k"]) if graph_rank else fused
        score_of = {f["chunk_id"]: f for f in combined}
        text_candidates = [f for f in combined if f["chunk_id"] in fused_pos]
        graph_only = [c for c in graph_rank if c not in fused_pos]
        # Graph-only chunks may take at most half of the context, so the best text hits are never evicted;
        # with graph_boost = 0 the graph contributes no signal, so nothing is reserved for it.
        reserved = min(params["graph_reserved_slots"], len(graph_only), top // 2) if params["graph_boost"] > 0 else 0
        final: list[dict[str, Any]] = []
        for f in text_candidates[:top - reserved]:
            final.append(self._hit(f["chunk_id"], f["score"], len(final) + 1, via=sorted(f["ranks"]),
                                   graph_score=round(gscore.get(f["chunk_id"], 0.0), 3)))
        for c in graph_only[:reserved]:
            final.append(self._hit(c, score_of[c]["score"], len(final) + 1, via=["graph"], graph_score=round(gscore[c], 3)))
        for f in text_candidates[top - reserved:]:      # reserved slots that could not be filled go back to the text ranking
            if len(final) >= top:
                break
            final.append(self._hit(f["chunk_id"], f["score"], len(final) + 1, via=sorted(f["ranks"]),
                                   graph_score=round(gscore.get(f["chunk_id"], 0.0), 3)))
        out.final = final
        lap("rerank")
        return out
