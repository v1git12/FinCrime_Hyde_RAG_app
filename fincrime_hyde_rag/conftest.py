"""Puts the project root on sys.path (so `import config` and `import src...` work) and shares fakes."""
import hashlib
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.llm import LLMResult  # noqa: E402


class FakeEmbedder:
    """Deterministic hashed bag-of-words embedder: no model download, no GPU, instant."""
    DIM = 96

    def __init__(self):
        self.batch_size = 32
        self.text_model = SimpleNamespace(max_seq_length=512)
        self.clip_model = object()

    def _vec(self, text):
        v = np.zeros(self.DIM, dtype="float32")
        for w in re.findall(r"[a-z0-9\-]+", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.DIM] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts):
        return np.stack([self._vec(t) for t in texts]) if len(texts) else np.zeros((0, self.DIM), "float32")

    def embed_query(self, text):
        return self._vec(text)

    def embed_clip_text(self, text):
        return self._vec(text)

    def embed_images(self, paths):
        from PIL import Image
        out = []
        for p in paths:
            with Image.open(p) as im:  # raises on a corrupt file, like the real CLIP path
                im.load()
            out.append(self._vec(Path(p).stem.replace("_", " ")))
        return np.stack(out)

    def save_cache(self):
        pass


class FakeLLM:
    name = "fake"
    available = True

    def __init__(self):
        self.calls = []

    def complete(self, *, model, system, user, max_tokens, effort):
        self.calls.append({"model": model, "system": system, "user": user, "effort": effort})
        if "hypothetical documents" in system:
            return LLMResult("Account activity shows structuring and layering through shell companies in Cyprus.",
                             "end_turn", 40, 20, 5.0, 0.0001, "fake", model)
        ids = re.findall(r'<source id="([^"]+)"', user)
        cite = f" [{ids[0]}]" if ids else ""
        return LLMResult(f"The accounts are ACC-10417 and ACC-20533.{cite}", "end_turn", 500, 30, 12.0, 0.001, "fake", model)


@pytest.fixture(scope="session")
def raw_dir():
    from config import DATA_RAW
    if not (DATA_RAW / "transactions.csv").exists():
        sys.path.insert(0, str(ROOT / "data"))
        import generate_synthetic
        generate_synthetic.main()
    return DATA_RAW


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def make_pipe(tmp_path, raw_dir, fake_embedder, fake_llm):
    """Factory: make_pipe(data_dir=..., store=...) -> Pipeline wired to fakes (no models, no network)."""
    from src.llm import LLMRouter
    from src.pipeline import Pipeline
    from src.tokenization import WordPieceCounter

    def make(data_dir=None, store=None, llm=None):
        p = Pipeline(router=LLMRouter(openrouter=llm or fake_llm, anthropic=_Off()), embedder=fake_embedder,
                     store_dir=store or tmp_path / "store", data_dir=data_dir or raw_dir)
        p.counter = WordPieceCounter("nonexistent/model-xyz")
        return p
    return make


class _Off:
    name, available = "off", False
