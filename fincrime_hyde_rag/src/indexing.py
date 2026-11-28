"""Step 5 - dual indexing.

  * DenseIndex  - Chroma (HNSW, cosine): `text_chunks` (BGE space) and `image_assets` (CLIP space)
  * SparseIndex - BM25 over the domain-BPE sub-words plus exact entity tokens

Both share chunk ids, so results from either index can be fused by id.
"""
from __future__ import annotations

import pickle
import threading
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from config import CHROMA_DIR, IMAGE_COLLECTION, TEXT_COLLECTION


class DenseIndex:
    def __init__(self, path: Path = CHROMA_DIR) -> None:
        import chromadb
        path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(path))
        self._ef_set: dict[str, int] = {}
        self._lock = threading.Lock()  # ef_search is a collection-level setting shared by concurrent queries

    def build(self, chunk_ids: Sequence[str], metadatas: Sequence[dict], text_vecs: np.ndarray,
              image_ids: Sequence[str], image_vecs: np.ndarray, params: dict[str, Any]) -> None:
        cfg = {"hnsw": {"space": "cosine", "ef_construction": params["hnsw_ef_construction"],
                        "max_neighbors": params["hnsw_M"], "ef_search": params["hnsw_ef_search"]}}
        for name in (TEXT_COLLECTION, IMAGE_COLLECTION):
            try:
                self.client.delete_collection(name)
            except Exception:
                pass
        self._ef_set.clear()
        text = self.client.create_collection(TEXT_COLLECTION, configuration=cfg)
        for i in range(0, len(chunk_ids), 500):
            sl = slice(i, i + 500)
            text.add(ids=list(chunk_ids[sl]), embeddings=text_vecs[sl], metadatas=list(metadatas[sl]))
        if len(image_ids):
            img = self.client.create_collection(IMAGE_COLLECTION, configuration=cfg)
            img.add(ids=list(image_ids), embeddings=image_vecs, metadatas=[{"modality": "image"}] * len(image_ids))

    def _col(self, name: str):
        try:
            return self.client.get_collection(name)
        except Exception:
            return None

    def _search(self, name: str, vec: np.ndarray, k: int, ef_search: int) -> list[tuple[str, float]]:
        col = self._col(name)
        if col is None or col.count() == 0:
            return []
        with self._lock:  # set-then-query must be atomic or two requests with different ef_search would race
            if self._ef_set.get(name) != ef_search:
                try:
                    col.modify(configuration={"hnsw": {"ef_search": ef_search}})
                    self._ef_set[name] = ef_search
                except Exception:
                    pass
            res = col.query(query_embeddings=[vec.tolist()], n_results=min(k, col.count()))
        return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]  # cosine similarity

    def search_text(self, vec: np.ndarray, k: int, ef_search: int) -> list[tuple[str, float]]:
        return self._search(TEXT_COLLECTION, vec, k, ef_search)

    def search_images(self, vec: np.ndarray, k: int, ef_search: int) -> list[tuple[str, float]]:
        return self._search(IMAGE_COLLECTION, vec, k, ef_search)

    def counts(self) -> dict[str, int]:
        out = {}
        for n in (TEXT_COLLECTION, IMAGE_COLLECTION):
            c = self._col(n)
            out[n] = c.count() if c else 0
        return out


class SparseIndex:
    def __init__(self) -> None:
        self.ids: list[str] = []
        self.bm25 = None
        self._lock = threading.Lock()  # k1/b live on the shared BM25 object

    def build(self, ids: Sequence[str], token_lists: Sequence[list[str]]) -> None:
        from rank_bm25 import BM25Okapi
        self.ids = list(ids)
        self.bm25 = BM25Okapi([t or ["[empty]"] for t in token_lists]) if self.ids else None

    def search(self, query_tokens: list[str], k: int, k1: float, b: float) -> list[tuple[str, float]]:
        if self.bm25 is None or not query_tokens:
            return []
        with self._lock:  # query-time tunables are set on the shared object, so set + score atomically
            self.bm25.k1, self.bm25.b = k1, b
            scores = self.bm25.get_scores(query_tokens)
        order = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in order if scores[i] > 0]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps({"ids": self.ids, "bm25": self.bm25}))  # local, self-written file; never load one from an untrusted source

    @classmethod
    def load(cls, path: Path) -> "SparseIndex":
        data = pickle.loads(path.read_bytes())
        idx = cls()
        idx.ids, idx.bm25 = data["ids"], data["bm25"]
        return idx
