"""Central configuration and the hyperparameter schema.

`PARAMS` is the single source of truth for every tunable value. The API exposes it
(GET /config) and the UI renders it, so adding a ParamSpec here adds a control there.

scope:
  "ingest" - baked into the indexes at build time; changing it requires a re-ingest.
  "query"  - applied per request, instantly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
DATA_RAW = BASE_DIR / "data" / "raw"
STORE_DIR = BASE_DIR / "storage"
UI_DIR = BASE_DIR / "ui"

CHROMA_DIR = STORE_DIR / "chroma"
CHUNKS_PATH = STORE_DIR / "chunks.json"
BM25_PATH = STORE_DIR / "bm25.pkl"
BPE_PATH = STORE_DIR / "bpe_tokenizer.json"
GRAPH_PATH = STORE_DIR / "graph.json"
MANIFEST_PATH = STORE_DIR / "manifest.json"
GAZETTEER_PATH = STORE_DIR / "gazetteer.json"
EMBED_CACHE_DIR = STORE_DIR / "embed_cache"

TEXT_COLLECTION = "text_chunks"
IMAGE_COLLECTION = "image_assets"

# Fixed (non-tunable) model identifiers. Embedding models are read-only in the UI.
TEXT_MODEL = "BAAI/bge-small-en-v1.5"
IMAGE_MODEL = "clip-ViT-B-32"
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

CLAUDE_MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"]
EFFORTS = ["low", "medium", "high"]
# OpenRouter model slugs (verified against https://openrouter.ai/api/v1/models).
OPENROUTER_MODELS = {
    "claude-haiku-5-5": "anthropic/claude-haiku-5.5",
    "claude-sonnet-5-5": "anthropic/claude-sonnet-5.5",
    "claude-opus-5-5": "anthropic/claude-opus-5.5",
}
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


class ParamError(ValueError):
    """Invalid hyperparameter values. The API maps ONLY this to HTTP 422; any other ValueError is a server fault."""


@dataclass
class ParamSpec:
    name: str
    group: str
    kind: str  # int | float | bool | choice | text
    default: Any
    scope: str  # ingest | query
    help: str
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: list[str] | None = None
    readonly: bool = False


G1, G2, G3, G4 = "1 · Data ingestion", "2 · Semantic & entity chunking", "3 · Sub-word tokenization", "4 · Multi-modal embedding"
G5, G6 = "5 · Dual index & fusion", "6 · Graph engine"
GH, GG = "HyDE", "Generation"

PARAMS: list[ParamSpec] = [
    # ---- Step 1: ingestion
    ParamSpec("max_file_mb", G1, "int", 25, "ingest", "Skip files larger than this many MB.", 1, 200, 1),
    ParamSpec("csv_group_by", G1, "choice", "account", "ingest",
              "How transaction rows become documents: one narrative per source account, or one per row.",
              choices=["account", "row"]),
    ParamSpec("dedup", G1, "bool", True, "ingest", "Drop documents with identical content hashes."),
    # ---- Step 2: chunking
    ParamSpec("semantic_breakpoint_percentile", G2, "int", 90, "ingest",
              "Start a new chunk where adjacent-sentence distance is above this percentile. "
              "Higher = fewer, larger chunks.", 50, 99, 1),
    ParamSpec("min_chunk_tokens", G2, "int", 64, "ingest", "Merge chunks smaller than this (WordPiece tokens).", 8, 256, 8),
    ParamSpec("max_chunk_tokens", G2, "int", 256, "ingest", "Hard cap on chunk size (WordPiece tokens).", 64, 512, 16),
    ParamSpec("overlap_tokens", G2, "int", 32, "ingest", "Trailing sentences (up to this many tokens) repeated in the next chunk.", 0, 128, 8),
    ParamSpec("entity_aware", G2, "bool", True, "ingest", "Never split a sentence boundary that falls inside an entity span; attach entities to chunks."),
    # ---- Step 3: tokenization
    ParamSpec("bpe_vocab_size", G3, "int", 8000, "ingest", "Vocabulary size of the domain BPE used by the sparse index.", 500, 30000, 500),
    ParamSpec("bpe_min_frequency", G3, "int", 2, "ingest", "Minimum pair frequency for BPE merges.", 1, 20, 1),
    ParamSpec("max_seq_len", G3, "int", 512, "ingest", "Embedder token limit (upper bound for chunk size).", 128, 512, 32),
    # ---- Step 4: embedding
    ParamSpec("text_model", G4, "text", TEXT_MODEL, "ingest", "Text embedding model (fixed).", readonly=True),
    ParamSpec("image_model", G4, "text", IMAGE_MODEL, "ingest", "Image/CLIP embedding model (fixed).", readonly=True),
    ParamSpec("embed_batch_size", G4, "int", 32, "ingest", "Embedding batch size (throughput only).", 4, 128, 4),
    ParamSpec("hyde_blend_alpha", G4, "float", 0.7, "query",
              "Weight of the hypothetical-document vector vs. the raw query vector (1.0 = pure HyDE, 0 = plain query).", 0.0, 1.0, 0.05),
    # ---- Step 5: indexing + fusion
    ParamSpec("hnsw_M", G5, "int", 16, "ingest", "Chroma HNSW max neighbours per node.", 4, 64, 2),
    ParamSpec("hnsw_ef_construction", G5, "int", 200, "ingest", "Chroma HNSW build-time candidate list.", 20, 800, 20),
    ParamSpec("hnsw_ef_search", G5, "int", 64, "query", "HNSW query-time candidate list (recall vs. latency).", 8, 512, 8),
    ParamSpec("bm25_k1", G5, "float", 1.5, "query", "BM25 term-frequency saturation.", 0.2, 3.0, 0.1),
    ParamSpec("bm25_b", G5, "float", 0.75, "query", "BM25 length normalisation.", 0.0, 1.0, 0.05),
    ParamSpec("dense_top_k", G5, "int", 20, "query", "Candidates taken from the dense (vector) index.", 1, 100, 1),
    ParamSpec("sparse_top_k", G5, "int", 20, "query", "Candidates taken from the sparse (BM25) index.", 1, 100, 1),
    ParamSpec("rrf_k", G5, "int", 60, "query", "Reciprocal Rank Fusion smoothing constant.", 1, 200, 1),
    ParamSpec("image_weight", G5, "float", 0.25, "query",
              "Fusion weight of the CLIP image channel for questions WITHOUT visual intent (chart, diagram, picture...); visual questions use dense_weight.", 0.0, 2.0, 0.05),
    ParamSpec("dense_weight", G5, "float", 1.0, "query", "Fusion weight of the dense ranking.", 0.0, 3.0, 0.1),
    ParamSpec("sparse_weight", G5, "float", 1.0, "query", "Fusion weight of the sparse ranking.", 0.0, 3.0, 0.1),
    # ---- Step 6: graph
    ParamSpec("graph_hops", G6, "int", 2, "query", "Entity-graph expansion depth (0 disables graph expansion).", 0, 4, 1),
    ParamSpec("max_neighbors_per_node", G6, "int", 20, "query", "Cap on neighbours followed per node per hop (strongest edges first).", 1, 100, 1),
    ParamSpec("graph_boost", G6, "float", 0.3, "query",
              "Weight of the graph channel in rank fusion (same scale as dense_weight / sparse_weight). 0 disables graph reranking and reserved slots.", 0.0, 3.0, 0.05),
    ParamSpec("graph_reserved_slots", G6, "int", 2, "query",
              "Slots in the final context reserved for the best graph-only chunks (found via entity links, not text similarity).", 0, 10, 1),
    ParamSpec("structuring_threshold", G6, "int", 10000, "query", "Reporting threshold used by the structuring detector (USD).", 1000, 100000, 500),
    ParamSpec("structuring_window_days", G6, "int", 3, "query", "Window for grouping near-threshold transactions.", 1, 30, 1),
    ParamSpec("cycle_max_len", G6, "int", 5, "query", "Max length of account cycles flagged as round-tripping.", 2, 8, 1),
    ParamSpec("cycle_min_value", G6, "int", 5000, "query",
              "Minimum value (USD) every hop of a loop must carry to be flagged as round-tripping; filters out everyday noise.", 0, 1000000, 500),
    # ---- HyDE
    ParamSpec("use_hyde", GH, "bool", True, "query", "Embed a hypothetical document instead of just the raw question."),
    ParamSpec("hyde_model", GH, "choice", "claude-haiku-5-5", "query", "Model that drafts the hypothetical document.", choices=CLAUDE_MODELS),
    ParamSpec("hyde_effort", GH, "choice", "low", "query", "Reasoning effort for the hypothetical-document call.", choices=EFFORTS),
    ParamSpec("hyde_max_tokens", GH, "int", 1024, "query", "Output cap (includes any reasoning tokens). The document itself is prompted to <=150 words.", 256, 4096, 128),
    ParamSpec("hyde_num_docs", GH, "int", 1, "query",
              "Number of hypothetical documents (each in a different style: SAR narrative, policy/typology, case note); vectors are averaged.", 1, 3, 1),
    # ---- Generation
    ParamSpec("llm_provider", GG, "choice", "auto", "query",
              "Backend for the HyDE and answer calls: auto = OpenRouter if OPENROUTER_API_KEY is set, else the Anthropic SDK.",
              choices=["auto", "openrouter", "anthropic"]),
    ParamSpec("final_top_k", GG, "int", 8, "query", "Chunks passed to the answer model (graph facts/findings are added on top).", 1, 20, 1),
    ParamSpec("gen_model", GG, "choice", "claude-sonnet-5-5", "query", "Model that writes the cited answer.", choices=CLAUDE_MODELS),
    ParamSpec("gen_effort", GG, "choice", "medium", "query", "Reasoning effort for the answer call.", choices=EFFORTS),
    ParamSpec("gen_max_tokens", GG, "int", 2048, "query", "Output cap for the answer (includes any reasoning tokens).", 256, 8000, 128),
]

PARAM_BY_NAME: dict[str, ParamSpec] = {p.name: p for p in PARAMS}

PRESETS: dict[str, dict[str, Any]] = {
    "Default": {},
    "Precision": {"hyde_blend_alpha": 0.85, "dense_top_k": 10, "sparse_top_k": 10, "final_top_k": 5,
                  "graph_hops": 1, "graph_boost": 0.15},
    "Recall": {"hyde_blend_alpha": 0.6, "hyde_num_docs": 3, "dense_top_k": 50, "sparse_top_k": 50,
               "final_top_k": 12, "graph_hops": 3, "graph_boost": 0.6, "hnsw_ef_search": 256},
}


def defaults() -> dict[str, Any]:
    return {p.name: p.default for p in PARAMS}


def _coerce(spec: ParamSpec, value: Any) -> Any:
    if spec.kind == "bool":
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in ("true", "false"):
            return value.lower() == "true"
        raise ParamError(f"{spec.name}: expected a boolean")
    if spec.kind in ("int", "float"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ParamError(f"{spec.name}: expected a number")
        if isinstance(value, float) and not math.isfinite(value):
            raise ParamError(f"{spec.name}: must be a finite number")
        if spec.kind == "int":
            if isinstance(value, float) and not value.is_integer():
                raise ParamError(f"{spec.name}: expected an integer")
            v = int(value)  # Python ints are unbounded; compared with the range below, never converted to float
        else:
            try:
                v = float(value)
            except OverflowError:
                raise ParamError(f"{spec.name}: number is too large")
        if spec.min is not None and v < spec.min or spec.max is not None and v > spec.max:
            shown = v if abs(v) < 10**15 else "out-of-range number"
            raise ParamError(f"{spec.name}: {shown} is outside [{spec.min}, {spec.max}]")
        return v
    if spec.kind == "choice":
        if value not in (spec.choices or []):
            raise ParamError(f"{spec.name}: must be one of {spec.choices}")
        return value
    return str(value)


def validate_params(overrides: dict[str, Any] | None, base: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge `overrides` onto `base` (or the defaults); raise ParamError listing every problem."""
    out = dict(base) if base is not None else defaults()
    errors: list[str] = []
    for name, value in (overrides or {}).items():
        spec = PARAM_BY_NAME.get(name)
        if spec is None:
            errors.append(f"unknown parameter '{name}'")
            continue
        if spec.readonly:
            if value != spec.default:
                errors.append(f"{name} is read-only")
            continue
        try:
            out[name] = _coerce(spec, value)
        except ParamError as exc:
            errors.append(str(exc))
    if not errors:
        if out["min_chunk_tokens"] > out["max_chunk_tokens"]:
            errors.append("min_chunk_tokens must be <= max_chunk_tokens")
        if out["max_chunk_tokens"] > out["max_seq_len"] - 2:  # the embedder adds [CLS] and [SEP]
            errors.append("max_chunk_tokens must be <= max_seq_len - 2")
        if out["overlap_tokens"] >= out["max_chunk_tokens"]:
            errors.append("overlap_tokens must be < max_chunk_tokens")
        if out["dense_weight"] == 0 and out["sparse_weight"] == 0:
            errors.append("dense_weight and sparse_weight cannot both be 0")
    if errors:
        raise ParamError("; ".join(errors))
    return out


def ingest_params(params: dict[str, Any]) -> dict[str, Any]:
    return {p.name: params[p.name] for p in PARAMS if p.scope == "ingest"}


def schema() -> dict[str, Any]:
    groups: list[str] = []
    for p in PARAMS:
        if p.group not in groups:
            groups.append(p.group)
    return {
        "groups": groups,
        "params": [asdict(p) for p in PARAMS],
        "presets": PRESETS,
    }
