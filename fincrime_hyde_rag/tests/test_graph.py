import config as cfg
from src.graph import GraphStore
from src.ingestion import ingest_directory


def _graph(raw_dir):
    g = GraphStore()
    g.build(ingest_directory(raw_dir, cfg.defaults()), [])
    return g


def test_graph_edges_and_neighbors(raw_dir):
    g = _graph(raw_dir)
    assert g.stats()["edge_types"]["TRANSFERRED_TO"] == 271
    ids = {n["id"] for n in g.neighbors("ACCOUNT:ACC-10417")}
    assert {"ACCOUNT:ACC-20533", "ACCOUNT:ACC-40722"} <= ids


def test_expand_respects_hops(raw_dir):
    g = _graph(raw_dir)
    one = g.expand(["ACCOUNT:ACC-10417"], 1, 50)
    two = g.expand(["ACCOUNT:ACC-10417"], 2, 50)
    assert "ACCOUNT:ACC-30611" not in one and "ACCOUNT:ACC-30611" in two
    assert g.expand(["ACCOUNT:ACC-10417"], 0, 50).keys() == {"ACCOUNT:ACC-10417"}


def test_patterns_find_planted_story(raw_dir):
    g = _graph(raw_dir)
    accts = {f"ACCOUNT:ACC-{n}" for n in (10417, 20533, 30611, 40722)}
    found = g.detect_patterns(accts, 10000, 5, 5)
    assert any("structuring" in f and "ACC-10417" in f for f in found)
    assert any("round-tripping" in f for f in found)
    assert not any("structuring" in f for f in g.detect_patterns(accts, 10000, 0, 5))  # same-day window: at most 2 wires per day


def test_fan_in_detected(raw_dir):
    g = _graph(raw_dir)
    mule = {"ACCOUNT:ACC-50101"} | {f"ACCOUNT:ACC-510{i:02d}" for i in range(1, 9)}
    assert any("fan-in" in f for f in g.detect_patterns(mule, 10000, 3, 5))


def test_structure_facts_and_paths(raw_dir):
    g = _graph(raw_dir)
    facts = g.structure_facts({"ORG:kestrel imports ltd", "ACCOUNT:ACC-20533", "PERSON:nadia okafor"})
    assert any("Kestrel Imports Ltd (Cyprus) holds account ACC-20533" in f for f in facts)
    assert any("Nadia Okafor" in f and "director of Kestrel" in f for f in facts)
    path = g.shortest_path("PERSON:marek lindqvist", "ACCOUNT:ACC-40722")
    assert path and path[0] == "PERSON:marek lindqvist" and path[-1] == "ACCOUNT:ACC-40722"


def test_graph_roundtrip_persistence(raw_dir, tmp_path):
    g = _graph(raw_dir)
    g.save(tmp_path / "g.json")
    assert GraphStore.load(tmp_path / "g.json").stats() == g.stats()
