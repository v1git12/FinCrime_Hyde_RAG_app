"""End-to-end through FastAPI with a fake embedder and fake LLM (no model downloads, no API spend)."""
import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.llm import LLMRouter
from src.pipeline import Pipeline
from src.tokenization import WordPieceCounter


class NoLLM:
    name, available = "none", False
    def complete(self, **k):
        raise AssertionError("must not be called")


@pytest.fixture
def client(tmp_path, raw_dir, fake_embedder, fake_llm):
    pipe = Pipeline(router=LLMRouter(openrouter=fake_llm, anthropic=NoLLM()), embedder=fake_embedder,
                    store_dir=tmp_path / "store", data_dir=raw_dir)
    pipe.counter = WordPieceCounter("nonexistent/model-xyz")
    with TestClient(create_app(pipe, load_index=False), base_url="http://localhost") as c:
        c.pipe = pipe
        yield c


def test_query_before_ingest_is_409(client):
    assert client.post("/query", json={"question": "anything at all"}).status_code == 409
    assert client.get("/health").json()["index_ready"] is False


def test_config_schema(client):
    cfg = client.get("/config").json()
    names = {p["name"] for p in cfg["params"]}
    assert {"graph_hops", "hyde_blend_alpha", "use_hyde", "llm_provider"} <= names
    assert cfg["live"]["index_built"] is False and len(cfg["groups"]) == 8
    assert {"Default", "Precision", "Recall"} <= set(cfg["presets"])


def test_full_flow_with_kpis(client, fake_llm):
    m = client.post("/ingest", json={}).json()
    assert m["counts"]["chunks"] > 50 and m["throughput"]["chunks_per_sec"] > 0 and m["counts"]["image_vectors"] == 3
    assert client.get("/config").json()["live"]["index_built"] is True

    ref = "The accounts are ACC-10417 and ACC-20533."
    r = client.post("/query", json={"question": "Which accounts layered funds through Cyprus shell companies linked to case FC-1042?",
                                    "reference_answer": ref}).json()
    k = r["kpis"]
    assert r["hyde"]["used"] and r["hyde"]["docs"] and "_usage" not in r["hyde"]["docs"][0]
    assert k["tokens"]["hyde_input"] == 40 and k["tokens"]["answer_output"] == 30 and k["tokens"]["total"] == 590
    assert k["latency"]["total_ms"] > 0 and "retrieval:graph" in k["latency"]["stages_ms"] and "generate" in k["latency"]["stages_ms"]
    assert k["throughput"]["tokens_per_sec"] > 0 and k["wer"]["wer"] is not None and k["wer"]["wer"] < 0.5
    assert r["citations"] and r["params_used"]["use_hyde"] is True
    assert any(f["id"].startswith("graph:finding") for f in r["trace"]["graph_expansion"]["facts"])
    assert len(fake_llm.calls) == 2 and "Hypothetical" not in fake_llm.calls[1]["user"]  # HyDE text never reaches the answer prompt

    s = client.get("/metrics").json()
    assert s["session"]["queries"] == 1 and s["session"]["wer"]["n"] == 1 and s["ingest"]["docs_per_sec"] > 0
    client.post("/metrics/reset")
    assert client.get("/metrics").json()["session"]["queries"] == 0


def test_params_change_behaviour(client):
    client.post("/ingest", json={})
    q = {"question": "How do criminals hide money through companies in tax havens?"}
    on = client.post("/query", json={**q, "params": {"use_hyde": True}}).json()
    off = client.post("/query", json={**q, "params": {"use_hyde": False}}).json()
    assert on["hyde"]["used"] and not off["hyde"]["used"] and off["kpis"]["tokens"]["hyde_input"] == 0
    nog = client.post("/query", json={**q, "params": {"graph_hops": 0}}).json()
    assert nog["trace"]["graph_expansion"] == {"facts": []}
    small = client.post("/query", json={**q, "params": {"final_top_k": 2, "graph_reserved_slots": 0}}).json()
    assert len(small["trace"]["final_context"]) == 2


def test_identifier_lookup_skips_hyde(client):
    client.post("/ingest", json={})
    r = client.post("/query", json={"question": "show me ACC-10417"}).json()
    assert not r["hyde"]["used"] and "identifier" in r["hyde"]["reason"]
    assert any("ACC-10417" in c["snippet"] for c in r["trace"]["sparse_hits"][:3])  # exact-match channel finds it


def test_validation_errors(client):
    client.post("/ingest", json={})
    assert client.post("/query", json={"question": "valid question", "params": {"graph_hops": 99}}).status_code == 422
    assert client.post("/query", json={"question": "hi"}).status_code == 422
    assert client.post("/ingest", json={"params": {"max_chunk_tokens": 9999}}).status_code == 422
    assert client.get("/metrics").json()["session"].get("errors", 0) == 0     # client errors are not service errors


def test_no_llm_degrades_gracefully(client):
    client.pipe.router = LLMRouter(openrouter=NoLLM(), anthropic=NoLLM())
    client.post("/ingest", json={})
    r = client.post("/query", json={"question": "How does structuring work?"}).json()
    assert r["hyde"]["used"] is False and r["answer"].startswith("(No LLM answer") and r["kpis"]["tokens"]["total"] == 0
    assert r["warnings"]


def test_entity_and_assets(client):
    client.post("/ingest", json={})
    e = client.get("/entity/ACCOUNT:ACC-10417", params={"to": "ACCOUNT:ACC-40722"}).json()
    assert e["path"] and client.get("/entity/ACCOUNT:NOPE").status_code == 404
    assert client.get("/asset/images/ownership_FC-1042.png").status_code == 200
    assert client.get("/asset/..%2Fconfig.py").status_code == 404 and client.get("/asset/cases.json").status_code == 404
    assert client.get("/").status_code == 200
