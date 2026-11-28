"""Orchestrates the six stages (ingest) and the HyDE hybrid query path, and records KPIs."""
from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np

import config as cfg
from .chunking import Chunk, chunk_document
from .embedding import Embedder
from .entities import EntityExtractor
from .generation import generate
from .graph import GraphStore
from .hyde import generate_hypotheticals, should_bypass
from .indexing import DenseIndex, SparseIndex
from .ingestion import ingest_directory
from .llm import LLMRouter
from .metrics import MetricsRegistry, build_query_kpis, wer
from .retrieval import HybridRetriever, chunk_sparse_tokens
from .tokenization import DomainBPE, WordPieceCounter


class NotReadyError(RuntimeError):
    """No index has been built yet (POST /ingest)."""


class BusyError(RuntimeError):
    """An ingest is already running."""


class IngestError(RuntimeError):
    """The data could not be turned into an index (message is safe to show to the caller)."""


log = logging.getLogger("fincrime.pipeline")


@dataclass
class IndexState:
    chunks: dict[str, Chunk]
    sparse: SparseIndex
    bpe: DomainBPE
    graph: GraphStore
    extractor: EntityExtractor
    manifest: dict[str, Any]
    retriever: HybridRetriever
    dense: DenseIndex
    version: str


class Pipeline:
    def __init__(self, router: LLMRouter | None = None, embedder: Embedder | None = None,
                 store_dir=None, data_dir=None) -> None:
        self.router = router or LLMRouter()
        self.embedder = embedder or Embedder()
        self.counter = WordPieceCounter()
        self.metrics = MetricsRegistry()
        self.store = store_dir or cfg.STORE_DIR
        self.data_dir = data_dir or cfg.DATA_RAW
        self.state: IndexState | None = None
        self._ingest_lock = threading.Lock()

    # ------------------------------------------------------------------ ingest
    def ingest(self, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        params = cfg.validate_params(overrides)
        if not self._ingest_lock.acquire(blocking=False):
            raise BusyError("an ingest is already running")
        try:
            return self._ingest(params)
        finally:
            self._ingest_lock.release()

    # ---- storage layout:  storage/CURRENT  (text file: active version id)
    #                       storage/versions/<id>/{chroma/, chunks.json, bm25.pkl, bpe_tokenizer.json, graph.json, gazetteer.json, manifest.json}
    # An ingest builds a complete new version off to the side, verifies it, then flips CURRENT atomically.
    # A failed ingest therefore never touches the live index, and queries keep being served while it runs.
    def _vdir(self, version: str):
        return self.store / "versions" / version

    def _ingest(self, params: dict[str, Any]) -> dict[str, Any]:
        version = time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:4]
        vdir = self._vdir(version)
        vdir.mkdir(parents=True)
        prev_seq = self.embedder.text_model.max_seq_length
        try:
            manifest, parts = self._build(params, vdir)
            tmp = self.store / f".CURRENT.{version}"
            tmp.write_text(version)
            os.replace(tmp, self.store / "CURRENT")  # the atomic publish step
        except BaseException:
            self.embedder.text_model.max_seq_length = prev_seq
            shutil.rmtree(vdir, ignore_errors=True)
            raise
        self._activate(*parts, manifest, version)
        self._prune_versions(keep={version, getattr(self, "_previous", None)})
        self._previous = version
        return manifest

    def _build(self, params: dict[str, Any], vdir) -> tuple[tuple, dict[str, Any]]:
        stages: dict[str, float] = {}
        self.embedder.batch_size = params["embed_batch_size"]
        self.embedder.text_model.max_seq_length = params["max_seq_len"]
        _ = self.embedder.clip_model  # load models before the clock starts so throughput KPIs exclude cold start
        t0 = t = time.perf_counter()

        def lap(name: str) -> None:
            nonlocal t
            now = time.perf_counter()
            stages[name] = (now - t) * 1000
            t = now

        # 1 - ingestion
        ing = ingest_directory(self.data_dir, params)
        lap("1_ingest")
        extractor = EntityExtractor()
        for p in ing.parties:
            extractor.add_gazetteer([p["name"]], p["type"].upper())
            extractor.add_gazetteer(p.get("director_of", []), "ORG")

        # 2 - chunking
        chunks: list[Chunk] = []
        cstats: dict[str, int] = {}
        for doc in ing.documents:
            cs, st = chunk_document(doc, extractor, self.embedder, self.counter, params)
            chunks.extend(cs)
            for k, v in st.items():
                cstats[k] = cstats.get(k, 0) + v
        lap("2_chunk")
        if not chunks:
            raise IngestError("no chunks were produced - the data directory is empty or every file was skipped "
                              f"({len(ing.skipped)} skipped; run data/generate_synthetic.py for the sample corpus)")
        if len({c.chunk_id for c in chunks}) != len(chunks):
            raise IngestError("duplicate chunk ids were produced")

        # 3 - sub-word tokenization (domain BPE for the sparse index)
        bpe = DomainBPE.train([c.text for c in chunks], params["bpe_vocab_size"], params["bpe_min_frequency"])
        bpe.save(vdir / "bpe_tokenizer.json")
        sparse_tokens = [chunk_sparse_tokens(bpe, c) for c in chunks]
        lap("3_tokenize")

        # 4 - multi-modal embedding (a corrupt image costs that image its vector, not the whole ingest)
        warnings = list(ing.warnings)
        text_vecs = self.embedder.embed_documents([c.text for c in chunks])
        img_chunks, img_list = [], []
        for c in (c for c in chunks if c.modality == "image"):
            try:
                img_list.append(self.embedder.embed_images([c.metadata["image_path"]])[0])
                img_chunks.append(c)
            except Exception as exc:
                warnings.append(f"{c.source}: image not embedded ({type(exc).__name__}: {str(exc)[:100]}); caption is still text-searchable")
        img_vecs = np.stack(img_list) if img_list else np.zeros((0, 512), "float32")
        self.embedder.save_cache()
        lap("4_embed")

        # 5 - dual index
        dense = DenseIndex(vdir / "chroma")
        metas = [{"doc_id": c.doc_id, "source": c.source, "modality": c.modality,
                  "doc_type": c.metadata.get("doc_type", ""), "case_id": c.metadata.get("case_id", "")} for c in chunks]
        dense.build([c.chunk_id for c in chunks], metas, text_vecs, [c.chunk_id for c in img_chunks], img_vecs, params)
        sparse = SparseIndex()
        sparse.build([c.chunk_id for c in chunks], sparse_tokens)
        sparse.save(vdir / "bm25.pkl")
        lap("5_index")

        # 6 - graph
        graph = GraphStore()
        graph.build(ing, chunks)
        graph.save(vdir / "graph.json")
        lap("6_graph")

        (vdir / "chunks.json").write_text(json.dumps([c.to_dict() for c in chunks]))
        (vdir / "gazetteer.json").write_text(json.dumps({k: list(v) for k, v in extractor.gazetteer.items()}))
        total_s = time.perf_counter() - t0
        tok = [c.token_count for c in chunks]
        manifest = {
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "ingest_params": cfg.ingest_params(params),
            "counts": {**ing.counts(), "chunks": len(chunks), "image_vectors": len(img_chunks),
                       "sparse_vocab": bpe.tokenizer.get_vocab_size(), "graph": graph.stats(), "dense": dense.counts()},
            "warnings": warnings[:50],
            "chunking": {"avg_tokens": round(float(np.mean(tok)), 1), "min_tokens": int(min(tok)),
                         "max_tokens": int(max(tok)), "wordpiece_exact": self.counter.exact, **cstats},
            "stages_ms": {k: round(v, 1) for k, v in stages.items()},
            "throughput": {"docs_per_sec": round(len(ing.documents) / total_s, 2),
                           "chunks_per_sec": round(len(chunks) / total_s, 2),
                           "tokens_per_sec": round(sum(tok) / total_s, 1),
                           "embed_chunks_per_sec": round(len(chunks) / max(stages["4_embed"] / 1000, 1e-6), 1)},
            "total_ms": round(total_s * 1000, 1),
        }
        problem = self._inconsistency(manifest, len(chunks), len(sparse.ids), dense.counts())
        if problem:
            raise IngestError(f"index failed its consistency check: {problem}")
        (vdir / "manifest.json").write_text(json.dumps(manifest, indent=1))  # written last: marks the version complete
        return manifest, (chunks, sparse, bpe, graph, extractor, dense)

    @staticmethod
    def _inconsistency(manifest: dict, n_chunks: int, n_sparse: int, dense_counts: dict) -> str | None:
        want = manifest["counts"]["chunks"]
        if not (n_chunks == n_sparse == dense_counts.get(cfg.TEXT_COLLECTION) == want):
            return f"manifest={want} chunks, chunks.json={n_chunks}, bm25={n_sparse}, chroma={dense_counts.get(cfg.TEXT_COLLECTION)}"
        if dense_counts.get(cfg.IMAGE_COLLECTION, 0) != manifest["counts"]["image_vectors"]:
            return "image vector count does not match the manifest"
        return None

    def _prune_versions(self, keep: set) -> None:
        """Keep the new and the previous version (in-flight queries may still be reading the previous one)."""
        root = self.store / "versions"
        for d in root.iterdir() if root.exists() else []:
            if d.name not in keep and d.is_dir():
                shutil.rmtree(d, ignore_errors=True)

    # -------------------------------------------------------------------- load
    def _activate(self, chunks, sparse, bpe, graph, extractor, dense, manifest, version) -> None:
        cmap = {c.chunk_id: c for c in chunks}
        retr = HybridRetriever(cmap, dense, sparse, bpe, graph, self.embedder, extractor)
        self.state = IndexState(cmap, sparse, bpe, graph, extractor, manifest, retr, dense, version)

    def _active_dir(self):
        """The directory of the published version (or the legacy flat layout used before versioning)."""
        cur = self.store / "CURRENT"
        if cur.exists():
            version = cur.read_text().strip()
            return version, self._vdir(version)
        if (self.store / "manifest.json").exists():
            return "legacy", self.store
        return None, None

    def load(self) -> bool:
        """Load the published index. Returns False (and logs why) if none exists or it fails its consistency check."""
        version, d = self._active_dir()
        if d is None:
            return False
        try:
            names = ("manifest.json", "chunks.json", "bm25.pkl", "bpe_tokenizer.json", "graph.json", "gazetteer.json")
            if not all((d / n).exists() for n in names):
                raise IngestError("index files are missing")
            manifest = json.loads((d / "manifest.json").read_text())
            chunks = [Chunk(**c) for c in json.loads((d / "chunks.json").read_text())]
            sparse = SparseIndex.load(d / "bm25.pkl")
            dense = DenseIndex(d / "chroma")
            problem = self._inconsistency(manifest, len(chunks), len(sparse.ids), dense.counts())
            if problem:
                raise IngestError(problem)
            extractor = EntityExtractor()
            extractor.load_gazetteer({k: tuple(v) for k, v in json.loads((d / "gazetteer.json").read_text()).items()})
            self._activate(chunks, sparse, DomainBPE.load(d / "bpe_tokenizer.json"), GraphStore.load(d / "graph.json"),
                           extractor, dense, manifest, version)
            self._previous = version
            return True
        except Exception as exc:
            log.error("stored index %s is unusable (%s: %s) - re-ingest to rebuild it", version, type(exc).__name__, exc)
            return False

    def warmup(self) -> None:
        """Load both embedding models so the first user query does not pay the cold-start cost."""
        self.embedder.embed_query("warmup")
        self.embedder.embed_clip_text("warmup")

    # ------------------------------------------------------------------- query
    def query(self, question: str, overrides: dict[str, Any] | None = None, include_images: bool = True,
              reference_answer: str | None = None) -> dict[str, Any]:
        state = self.state  # one consistent snapshot; an ingest publishing a new index mid-query does not affect this one
        if state is None:
            raise NotReadyError("the index is still being built" if self._ingest_lock.locked() else "no index; POST /ingest first")
        params = cfg.validate_params(overrides)
        t_start = time.perf_counter()
        stages: dict[str, float] = {}
        llm_calls: list[dict[str, Any]] = []
        warnings: list[str] = []
        llm = self.router.resolve(params["llm_provider"])
        if llm is None:
            warnings.append(f"llm_provider={params['llm_provider']} has no credentials; HyDE skipped and the answer is extractive")

        # ---- HyDE
        hyde: dict[str, Any] = {"requested": params["use_hyde"], "used": False, "docs": [], "reason": None,
                                "provider": llm.name if llm else None, "model": params["hyde_model"]}
        hyde_texts: list[str] = []
        if params["use_hyde"]:
            t = time.perf_counter()
            bypass = should_bypass(question, state.extractor)
            if bypass:
                hyde["reason"] = bypass
            elif llm is None:
                hyde["reason"] = "no LLM backend available"
            else:
                docs, err, failures = generate_hypotheticals(question, params, llm)
                for d in docs:  # token usage goes to the KPIs (even if sibling calls failed), not into the user-facing doc
                    llm_calls.append({"role": "hyde", **d.pop("_usage")})
                if docs:
                    hyde["docs"] = docs
                    hyde_texts = [d["text"] for d in docs]
                    hyde["used"] = True
                    if failures:
                        warnings.append(f"{len(failures)} of {len(docs) + len(failures)} HyDE calls failed; used the rest ({failures[0]})")
                else:
                    hyde["reason"] = f"HyDE failed, used raw query: {err}"
                    warnings.append(hyde["reason"])
            stages["hyde"] = (time.perf_counter() - t) * 1000
        hyde["note"] = "Hypothetical text is used only to build a query vector. It is not evidence and is never cited."

        # ---- retrieval (embed, dense, sparse, fusion, graph, rerank)
        r = state.retriever.retrieve(question, params, hyde_texts, include_images)
        stages.update({f"retrieval:{k}": v for k, v in r.timings_ms.items()})

        # ---- generation
        t = time.perf_counter()
        ctx = [{**h, "text": state.chunks[h["chunk_id"]].text} for h in r.final]
        gen = generate(question, ctx, r.facts, params, llm)
        stages["generate"] = (time.perf_counter() - t) * 1000
        if gen["error"]:
            warnings.append(gen["error"])
        res = gen["llm_result"]
        if res is not None:
            llm_calls.append({"role": "generate", "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
                              "latency_ms": res.latency_ms, "cost_usd": res.cost_usd})

        total_ms = (time.perf_counter() - t_start) * 1000
        answer = gen["answer"]
        w = wer(reference_answer, answer) if reference_answer and reference_answer.strip() else None
        ctx_tokens = self.counter.count("\n".join(c["text"] for c in ctx))
        kpis = build_query_kpis(total_ms=total_ms, stages_ms=stages, llm_calls=llm_calls, context_tokens=ctx_tokens,
                                answer_words=len(answer.split()), wer_result=w)
        self.metrics.record(kpis)
        cites = [{"id": cid, "source": state.chunks[cid].source if cid in state.chunks else "knowledge graph",
                  "kind": "chunk" if cid in state.chunks else "graph"} for cid in gen["citations"]]
        return {
            "question": question, "answer": answer, "citations": cites, "params_used": params, "warnings": warnings,
            "hyde": hyde, "kpis": kpis,
            "trace": {"query_entities": r.query_entities, "effective_query_vector": r.effective_query_vector,
                      "dense_hits": r.dense_hits, "image_hits": r.image_hits, "sparse_hits": r.sparse_hits,
                      "fused": r.fused[:20], "final_context": r.final, "graph_expansion": {**r.graph, "facts": r.facts},
                      "llm": {"provider": llm.name if llm else None, "calls": llm_calls}},
        }
