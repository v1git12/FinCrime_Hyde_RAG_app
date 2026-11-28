"""Step 3 - sub-word tokenization.

Two tokenizers, two jobs:
  * WordPieceCounter - the embedding model's own WordPiece tokenizer, used for exact
    token-budget accounting of chunks (so a chunk never exceeds the embedder's limit).
  * DomainBPE - a small BPE trained on the corpus, used by the sparse (BM25) index.
    Identifiers such as ACC-10417 split into stable sub-words, so partial IDs, typos and
    unseen account numbers still overlap lexically with indexed text.
"""
from __future__ import annotations

import re
from pathlib import Path

from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers

from config import TEXT_MODEL


class WordPieceCounter:
    """Counts tokens with the embedder's tokenizer; falls back to a word-based estimate offline."""

    def __init__(self, model_name: str = TEXT_MODEL) -> None:
        self.model_name = model_name
        self._tok: Tokenizer | None = None
        self._failed = False

    def _load(self) -> Tokenizer | None:
        if self._tok is None and not self._failed:
            try:
                self._tok = Tokenizer.from_pretrained(self.model_name)
                self._tok.no_truncation()
                self._tok.no_padding()
            except Exception:  # offline / hub unavailable
                self._failed = True
        return self._tok

    @property
    def exact(self) -> bool:
        return self._load() is not None

    def count(self, text: str) -> int:
        tok = self._load()
        if tok is None:
            return int(len(re.findall(r"\w+|[^\w\s]", text)) * 1.3) + 1
        return len(tok.encode(text, add_special_tokens=False).ids)

    def count_many(self, texts: list[str]) -> list[int]:
        tok = self._load()
        if tok is None:
            return [self.count(t) for t in texts]
        return [len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False)]


class DomainBPE:
    def __init__(self, tokenizer: Tokenizer | None = None) -> None:
        self.tokenizer = tokenizer

    @staticmethod
    def _blank(vocab_size: int, min_frequency: int) -> tuple[Tokenizer, trainers.BpeTrainer]:
        tok = Tokenizer(models.BPE(unk_token="[UNK]"))
        tok.normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.Lowercase()])
        # Whitespace splits "ACC-10417" into ACC / - / 10417; Digits separates letters from numbers.
        tok.pre_tokenizer = pre_tokenizers.Sequence(
            [pre_tokenizers.Whitespace(), pre_tokenizers.Digits(individual_digits=False)]
        )
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size, min_frequency=min_frequency, special_tokens=["[UNK]"],
            show_progress=False,
        )
        return tok, trainer

    @classmethod
    def train(cls, texts: list[str], vocab_size: int = 8000, min_frequency: int = 2) -> "DomainBPE":
        tok, trainer = cls._blank(vocab_size, min_frequency)
        tok.train_from_iterator(texts, trainer=trainer)
        return cls(tok)

    def tokenize(self, text: str) -> list[str]:
        assert self.tokenizer is not None, "DomainBPE not trained/loaded"
        return self.tokenizer.encode(text).tokens

    def save(self, path: Path) -> None:
        assert self.tokenizer is not None
        path.parent.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save(str(path))

    @classmethod
    def load(cls, path: Path) -> "DomainBPE":
        return cls(Tokenizer.from_file(str(path)))
