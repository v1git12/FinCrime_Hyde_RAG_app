"""Step 4 - multi-modal embedding.

Two vector spaces behind one interface:
  * text space  - BAAI/bge-small-en-v1.5 (384-d) for chunks, queries and hypothetical documents
  * image space - CLIP ViT-B/32 (512-d); CLIP's text tower embeds queries so charts are
                  searchable with plain text
All vectors are L2-normalised. Document embeddings are cached on disk by content hash.
"""
from __future__ import annotations

import hashlib
import pickle
import threading
from pathlib import Path
from typing import Sequence

import numpy as np

from config import BGE_QUERY_INSTRUCTION, EMBED_CACHE_DIR, IMAGE_MODEL, TEXT_MODEL


def _norm(a: np.ndarray) -> np.ndarray:
    a = np.atleast_2d(a).astype("float32")
    n = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.clip(n, 1e-12, None)


class Embedder:
    def __init__(self, text_model: str = TEXT_MODEL, image_model: str = IMAGE_MODEL,
                 cache_dir: Path | None = EMBED_CACHE_DIR, batch_size: int = 32) -> None:
        self.text_model_name = text_model
        self.image_model_name = image_model
        self.batch_size = batch_size
        self._text = None
        self._clip = None
        self._cache_path = (cache_dir / "text.pkl") if cache_dir else None
        self._cache: dict[str, np.ndarray] = {}
        self._lock = threading.RLock()  # the API serves requests from a thread pool
        if self._cache_path and self._cache_path.exists():
            try:
                self._cache = pickle.loads(self._cache_path.read_bytes())
            except Exception:
                self._cache = {}

    # ------------------------------------------------------------------ models
    @property
    def text_model(self):
        with self._lock:
            if self._text is None:
                from sentence_transformers import SentenceTransformer
                self._text = SentenceTransformer(self.text_model_name, device="cpu")
        return self._text

    @property
    def clip_model(self):
        with self._lock:
            if self._clip is None:
                from sentence_transformers import SentenceTransformer
                self._clip = SentenceTransformer(self.image_model_name, device="cpu")
        return self._clip

    @property
    def text_dim(self) -> int:
        return int(self.text_model.get_sentence_embedding_dimension())

    # -------------------------------------------------------------------- text
    def _key(self, text: str) -> str:
        return hashlib.sha1(f"{self.text_model_name}|{text}".encode()).hexdigest()

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Embed passages (no query instruction). Cached by content hash."""
        with self._lock:
            return self._embed_documents(texts)

    def _embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        keys = [self._key(t) for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in self._cache]
        if missing:
            vecs = self.text_model.encode([texts[i] for i in missing], batch_size=self.batch_size,
                                          normalize_embeddings=True, show_progress_bar=False)
            for i, v in zip(missing, vecs):
                self._cache[keys[i]] = np.asarray(v, dtype="float32")
        if not texts:
            return np.zeros((0, self.text_dim), dtype="float32")
        return _norm(np.stack([self._cache[k] for k in keys]))

    def embed_query(self, text: str) -> np.ndarray:
        with self._lock:
            v = self.text_model.encode([BGE_QUERY_INSTRUCTION + text], normalize_embeddings=True, show_progress_bar=False)
        return _norm(v)[0]

    def save_cache(self) -> None:
        if self._cache_path:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._cache_path.write_bytes(pickle.dumps(self._cache))

    # ------------------------------------------------------------------- image
    def embed_images(self, paths: Sequence[str | Path]) -> np.ndarray:
        from PIL import Image
        imgs = []
        for p in paths:
            with Image.open(p) as im:
                imgs.append(im.convert("RGB").copy())
        if not imgs:
            return np.zeros((0, 512), dtype="float32")
        v = self.clip_model.encode(imgs, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False)
        return _norm(v)

    def embed_clip_text(self, text: str) -> np.ndarray:
        with self._lock:
            v = self.clip_model.encode([text], normalize_embeddings=True, show_progress_bar=False)
        return _norm(v)[0]


def blend(query_vec: np.ndarray, hyde_vecs: list[np.ndarray], alpha: float) -> np.ndarray:
    """HyDE query vector: alpha * mean(hypothetical docs) + (1 - alpha) * raw query, re-normalised."""
    if not hyde_vecs:
        return query_vec
    h = _norm(np.mean(np.stack(hyde_vecs), axis=0))[0]
    return _norm(alpha * h + (1 - alpha) * query_vec)[0]
