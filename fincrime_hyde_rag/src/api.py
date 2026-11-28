"""FastAPI service + the single-page UI.   Run:  uvicorn src.api:app --port 8000

Local-use hardening: only loopback Host headers are accepted (blocks DNS-rebinding from a web page), concurrent
queries are capped (each can make several paid LLM calls), and unexpected errors return a generic 500 without internals.
"""
from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import config as cfg
from .pipeline import BusyError, IngestError, NotReadyError, Pipeline

log = logging.getLogger("fincrime.api")
MAX_CONCURRENT_QUERIES = int(os.environ.get("MAX_CONCURRENT_QUERIES", "4"))
LOOPBACK_HOSTS = ["localhost", "127.0.0.1", "[::1]", "::1"]


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    params: dict[str, Any] | None = Field(default=None, description="Hyperparameter overrides (see GET /config)")
    include_images: bool = True
    reference_answer: str | None = Field(default=None, max_length=5000,
                                         description="Optional reference text; enables the word-error-rate KPI")


class IngestRequest(BaseModel):
    params: dict[str, Any] | None = None


def create_app(pipeline: Pipeline | None = None, load_index: bool = True, allowed_hosts: list[str] | None = None,
               max_concurrent_queries: int | None = None) -> FastAPI:
    pipe = pipeline or Pipeline()
    hosts = allowed_hosts or LOOPBACK_HOSTS + [h.strip() for h in os.environ.get("ALLOWED_HOSTS", "").split(",") if h.strip()]
    limit = MAX_CONCURRENT_QUERIES if max_concurrent_queries is None else max_concurrent_queries
    slots = threading.BoundedSemaphore(limit)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if load_index and pipe.load():
            threading.Thread(target=pipe.warmup, daemon=True).start()  # load models without delaying startup
        yield

    app = FastAPI(title="FinCrime HyDE RAG", version="1.1", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)
    app.state.pipeline = pipe

    def guard(fn: Callable[[], Any], *, count_errors: bool = False) -> Any:
        """Map domain errors to HTTP codes. Only ParamError is a client error; anything unexpected is a generic 500."""
        try:
            return fn()
        except cfg.ParamError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        except IngestError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        except (NotReadyError, BusyError) as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except HTTPException:
            raise
        except Exception:
            log.exception("unhandled error")
            if count_errors:
                pipe.metrics.record_error()
            raise HTTPException(status_code=500, detail="internal error; see the server log")

    @app.get("/", include_in_schema=False)
    def ui():
        return FileResponse(cfg.UI_DIR / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "index_ready": pipe.state is not None, "llm_backends": pipe.router.status()}

    @app.get("/config")
    def get_config():
        st = pipe.state  # single snapshot: an ingest may publish a new index at any moment
        live = st.manifest if st else None
        return {**cfg.schema(), "defaults": cfg.defaults(),
                "live": {"index_built": live is not None, "built_at": live and live["built_at"],
                         "ingest_params": live and live["ingest_params"], "warnings": (live or {}).get("warnings", [])},
                "llm_backends": pipe.router.status()}

    @app.post("/ingest")
    def ingest(req: IngestRequest):
        return guard(lambda: pipe.ingest(req.params))

    @app.post("/query")
    def query(req: QueryRequest):
        if not slots.acquire(blocking=False):
            raise HTTPException(status_code=429, detail=f"too many concurrent queries (limit {limit}); retry shortly")
        try:
            return guard(lambda: pipe.query(req.question, req.params, req.include_images, req.reference_answer), count_errors=True)
        finally:
            slots.release()

    @app.get("/metrics")
    def metrics():
        st = pipe.state
        return {"session": pipe.metrics.summary(),
                "ingest": ({**st.manifest["throughput"], "total_ms": st.manifest["total_ms"], "stages_ms": st.manifest["stages_ms"]}
                           if st else None)}

    @app.post("/metrics/reset")
    def reset_metrics():
        pipe.metrics.reset()
        return {"status": "reset"}

    @app.get("/stats")
    def stats():
        st = pipe.state
        if st is None:
            raise HTTPException(409, "no index; POST /ingest first")
        return st.manifest

    @app.get("/entity/{entity_id:path}")
    def entity(entity_id: str, to: str | None = Query(default=None, description="Optional target entity id for a path")):
        st = pipe.state
        if st is None:
            raise HTTPException(409, "no index; POST /ingest first")
        g = st.graph
        if entity_id not in g.g:
            raise HTTPException(404, f"unknown entity '{entity_id}'")
        out: dict[str, Any] = {"id": entity_id, "label": g.label(entity_id), "neighbors": g.neighbors(entity_id)}
        if to:
            path = g.shortest_path(entity_id, to)
            out["path"] = [{"id": n, "label": g.label(n)} for n in path] if path else None
        return out

    @app.get("/asset/{rel_path:path}", include_in_schema=False)
    def asset(rel_path: str):
        root = cfg.DATA_RAW.resolve()
        try:
            target = (root / rel_path).resolve()
        except (ValueError, OSError):  # e.g. a NUL byte in the path
            raise HTTPException(404, "not found")
        if root not in target.parents or target.suffix.lower() not in {".png", ".jpg", ".jpeg"} or not target.is_file():
            raise HTTPException(404, "not found")
        return FileResponse(target)

    return app


app = create_app()
