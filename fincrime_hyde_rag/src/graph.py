"""Step 6a - entity / transaction graph (NetworkX).

Nodes are canonical entity ids ("ACCOUNT:ACC-10417", "ORG:meridian holdings ltd", ...) plus one
node per chunk ("CHUNK:<chunk_id>"). Edges:
  TRANSFERRED_TO (account -> account, one edge per transaction), OWNS, DIRECTOR_OF, SUBJECT_OF,
  INVESTIGATES (case -> account), HAS_TYPOLOGY, LOCATED_IN, MENTIONED_IN (entity -> chunk),
  CO_MENTIONED (entity <-> entity inside one chunk).

Expansion walks entity nodes only (never through chunk nodes). Country / typology nodes are
terminals: they can be reached and contribute chunks, but traversal does not continue through them
(otherwise "Cyprus" would connect everything to everything).
"""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import date, timedelta
from itertools import combinations
from pathlib import Path
from typing import Any

import networkx as nx

from .chunking import Chunk
from .entities import ACCOUNT, CASE, COUNTRY, ORG, PERSON, TYPOLOGIES, TYPOLOGY, make_id
from .ingestion import IngestResult

CHUNK = "CHUNK"
BRIDGE_TYPES = {ACCOUNT, ORG, PERSON, CASE}
CO_MENTION_TYPES = BRIDGE_TYPES
MAX_CO_MENTION_ENTITIES = 12


def node_type(node_id: str) -> str:
    return node_id.split(":", 1)[0]


MAX_FINDINGS_PER_TYPE = 5      # keep the LLM evidence readable even on a dense graph
LOOP_MAX_DAYS = 90             # a loop must close within this long to count as round-tripping
LOOP_MIN_SIMILARITY = 0.5      # smallest hop / largest hop value ratio around a loop


def _country_label(c: str) -> str:
    return c.upper() if len(c) <= 3 else c.title()   # "UAE" / "BVI", not "Uae" / "Bvi"


def _d(s: str) -> date | None:
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


class GraphStore:
    def __init__(self, g: nx.MultiDiGraph | None = None) -> None:
        self.g: nx.MultiDiGraph = g or nx.MultiDiGraph()

    # ------------------------------------------------------------------ build
    def _node(self, nid: str, label: str | None = None, **attrs: Any) -> str:
        if nid not in self.g:
            self.g.add_node(nid, type=node_type(nid), label=label or nid.split(":", 1)[-1], **attrs)
        else:
            self.g.nodes[nid].update({k: v for k, v in attrs.items() if v})
        return nid

    def _edge(self, a: str, b: str, etype: str, **attrs: Any) -> None:
        self.g.add_edge(a, b, key=attrs.pop("key", None) or f"{etype}:{a}>{b}", etype=etype, **attrs)

    def build(self, ing: IngestResult, chunks: list[Chunk]) -> None:
        g = self.g
        g.clear()
        for p in ing.parties:
            pid = self._node(make_id(p["type"].upper(), p["name"]), p["name"], country=p.get("country", ""))
            if p.get("country"):
                self._edge(pid, self._node(make_id(COUNTRY, p["country"]), _country_label(p["country"])), "LOCATED_IN")
            for org in p.get("director_of", []):
                self._edge(pid, self._node(make_id(ORG, org), org), "DIRECTOR_OF")
            for acc in p.get("owns_accounts", []):
                self._edge(pid, self._node(make_id(ACCOUNT, acc), acc), "OWNS")
            for case in p.get("subject_of", []):
                self._edge(pid, self._node(make_id(CASE, case), case), "SUBJECT_OF")
        for c in ing.cases:
            cid = self._node(make_id(CASE, c["case_id"]), c["case_id"], title=c.get("title", ""))
            for acc in c.get("accounts", []):
                self._edge(cid, self._node(make_id(ACCOUNT, acc), acc), "INVESTIGATES")
            for t in c.get("typologies", []):
                self._edge(cid, self._node(f"{TYPOLOGY}:{TYPOLOGIES.get(t.lower(), t.lower())}", t), "HAS_TYPOLOGY")
        for t in ing.transactions:
            a = self._node(make_id(ACCOUNT, t["from_account"]), t["from_account"])
            b = self._node(make_id(ACCOUNT, t["to_account"]), t["to_account"])
            self._edge(a, b, "TRANSFERRED_TO", key=t["tx_id"], amount=float(t["amount"]), date=t["date"],
                       currency=t["currency"], channel=t.get("channel", ""), country=t.get("country", ""),
                       description=t.get("description", ""))
            if t.get("country"):
                self._edge(b, self._node(make_id(COUNTRY, t["country"]), _country_label(t["country"])), "LOCATED_IN")
            if t.get("case_id"):
                self._edge(self._node(make_id(CASE, t["case_id"]), t["case_id"]), a, "INVESTIGATES")
        for ch in chunks:
            cn = self._node(f"{CHUNK}:{ch.chunk_id}", ch.chunk_id, source=ch.source)
            strong = []
            for e in ch.entities:
                en = self._node(e["canonical"], e["text"])
                self._edge(en, cn, "MENTIONED_IN")
                if e["type"] in CO_MENTION_TYPES:
                    strong.append(en)
            if len(strong) <= MAX_CO_MENTION_ENTITIES:
                for a, b in combinations(sorted(set(strong)), 2):
                    for u, v in ((a, b), (b, a)):
                        key = f"CO:{u}>{v}"
                        if g.has_edge(u, v, key):
                            g[u][v][key]["weight"] += 1
                        else:
                            g.add_edge(u, v, key=key, etype="CO_MENTIONED", weight=1)

    # --------------------------------------------------------------- persistence
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(nx.node_link_data(self.g, edges="edges")))

    @classmethod
    def load(cls, path: Path) -> "GraphStore":
        return cls(nx.node_link_graph(json.loads(path.read_text()), edges="edges", multigraph=True, directed=True))

    # ---------------------------------------------------------------- traversal
    def _neighbor_weights(self, n: str) -> dict[str, float]:
        """Undirected, entity-only neighbours with a strength score (transfers count more than co-mentions)."""
        w: dict[str, float] = defaultdict(float)
        for u, v, d in list(self.g.out_edges(n, data=True)) + list(self.g.in_edges(n, data=True)):
            other = v if u == n else u
            if other == n or node_type(other) == CHUNK or d["etype"] == "MENTIONED_IN":
                continue
            et = d["etype"]
            w[other] += 1.0 if et == "TRANSFERRED_TO" else (0.125 * d.get("weight", 1) if et == "CO_MENTIONED" else 2.0)
        return w

    def expand(self, seeds: list[str], hops: int, max_neighbors: int) -> dict[str, dict[str, Any]]:
        """BFS from the seeds. Returns node -> {hop, via, proximity}. Proximity = 1 / (1 + hop)."""
        found: dict[str, dict[str, Any]] = {s: {"hop": 0, "via": None, "proximity": 1.0} for s in seeds if s in self.g}
        frontier = list(found)
        for hop in range(1, hops + 1):
            nxt: list[str] = []
            for n in frontier:
                if hop > 1 and node_type(n) not in BRIDGE_TYPES:
                    continue  # terminals reached by traversal do not expand further
                # drop already-reached nodes BEFORE applying the cap, and prefer bridge entities over terminals
                # (countries / typologies), so a small cap cannot be spent on back-edges and hubs
                cands = [(m, w) for m, w in self._neighbor_weights(n).items() if m not in found]
                cands.sort(key=lambda kv: (node_type(kv[0]) not in BRIDGE_TYPES, -kv[1], kv[0]))
                for m, _ in cands[:max_neighbors]:
                    found[m] = {"hop": hop, "via": n, "proximity": 1.0 / (1 + hop)}
                    nxt.append(m)
            frontier = nxt
        return found

    def chunks_for(self, proximity: dict[str, float]) -> dict[str, float]:
        """chunk_id -> graph score in [0, 1] from the proximity of the entities it mentions."""
        score: dict[str, float] = {}
        count: dict[str, int] = defaultdict(int)
        for ent, prox in proximity.items():
            if ent not in self.g:
                continue
            for _, ch, d in self.g.out_edges(ent, data=True):
                if d["etype"] == "MENTIONED_IN":
                    cid = ch.split(":", 1)[1]
                    score[cid] = max(score.get(cid, 0.0), prox)
                    count[cid] += 1
        return {c: min(1.0, s + 0.05 * (count[c] - 1)) for c, s in score.items()}

    def subgraph_view(self, nodes: dict[str, dict[str, Any]], limit: int = 40) -> dict[str, Any]:
        keep = sorted(nodes, key=lambda n: (nodes[n]["hop"], n))[:limit]
        ks = set(keep)
        agg: dict[tuple[str, str, str], dict[str, float]] = defaultdict(lambda: {"count": 0, "amount": 0.0})
        for u, v, d in self.g.edges(data=True):
            if u in ks and v in ks and d["etype"] != "MENTIONED_IN":
                a = agg[(u, v, d["etype"])]
                a["count"] += 1
                a["amount"] += d.get("amount", 0.0)
        return {
            "nodes": [{"id": n, "label": self.g.nodes[n].get("label", n), "type": node_type(n), "hop": nodes[n]["hop"]}
                      for n in keep],
            "edges": [{"source": u, "target": v, "type": t, "count": int(a["count"]), "amount": round(a["amount"], 2)}
                      for (u, v, t), a in agg.items() if t != "CO_MENTIONED" or a["count"] > 0],
        }

    # ----------------------------------------------------------------- evidence
    def _account_graph(self, accounts: set[str], currency: str) -> nx.DiGraph:
        """Aggregate transfers per (sender, receiver) in ONE currency. Self-transfers are ignored."""
        h = nx.DiGraph()
        for u, v, d in self.g.edges(data=True):
            if d["etype"] == "TRANSFERRED_TO" and u != v and u in accounts and v in accounts and d["currency"] == currency:
                if h.has_edge(u, v):
                    h[u][v]["amount"] += d["amount"]
                    h[u][v]["count"] += 1
                    h[u][v]["dates"].append(d["date"])
                else:
                    h.add_edge(u, v, amount=d["amount"], count=1, dates=[d["date"]], currency=currency)
        return h

    def _currencies(self, accounts: set[str]) -> list[str]:
        return sorted({d["currency"] for u, v, d in self.g.edges(data=True)
                       if d["etype"] == "TRANSFERRED_TO" and u in accounts and v in accounts})

    def transfer_facts(self, accounts: set[str], limit: int = 8) -> list[str]:
        flows = []
        for cur in self._currencies(accounts):
            flows += list(self._account_graph(accounts, cur).edges(data=True))
        out = []
        for u, v, d in sorted(flows, key=lambda e: -e[2]["amount"])[:limit]:
            ds = sorted(d["dates"])
            out.append(f"{self.label(u)} transferred to {self.label(v)}: {d['count']} transfer(s) totalling "
                       f"{d['currency']} {d['amount']:,.2f} between {ds[0]} and {ds[-1]}.")
        return out

    def _country(self, n: str) -> str:
        for _, c, d in self.g.out_edges(n, data=True):
            if d["etype"] == "LOCATED_IN":
                return self.label(c)
        return ""

    def structure_facts(self, nodes: set[str], limit: int = 10) -> list[str]:
        """Ownership / directorship links between entities inside the expanded neighbourhood."""
        out: list[str] = []
        for u, v, d in sorted(self.g.edges(data=True), key=lambda e: (e[0], e[1])):
            if d["etype"] in ("OWNS", "DIRECTOR_OF") and u in nodes and v in nodes:
                cu, cv = self._country(u), self._country(v)
                verb = "holds account" if d["etype"] == "OWNS" else "is a director of"
                out.append(f"{self.label(u)}{f' ({cu})' if cu else ''} {verb} {self.label(v)}{f' ({cv})' if cv else ''}.")
        return out[:limit]

    def detect_patterns(self, accounts: set[str], threshold: int, window_days: int, cycle_max_len: int,
                        cycle_min_value: float = 5000) -> list[str]:
        """Rule-based indicators over the given accounts. Each type is capped (strongest first) so a dense graph
        cannot flood the evidence passed to the LLM."""
        structuring: list[tuple[int, str]] = []
        loops: list[tuple[float, str]] = []
        fan_in: list[tuple[int, str]] = []

        # structuring: repeated USD transfers just under the reporting threshold inside a short window
        lo = 0.85 * threshold
        by_src: dict[str, list[tuple[date, float, str]]] = defaultdict(list)
        for u, v, d in self.g.edges(data=True):
            if (d["etype"] == "TRANSFERRED_TO" and u != v and u in accounts and d["currency"] == "USD"
                    and lo <= d["amount"] < threshold and _d(d["date"])):
                by_src[u].append((_d(d["date"]), d["amount"], v))
        for src, txs in by_src.items():
            txs.sort()
            best: list[tuple[date, float, str]] = []
            for i, (d0, _, _) in enumerate(txs):
                win = [t for t in txs[i:] if t[0] - d0 <= timedelta(days=window_days)]
                if len(win) > len(best):
                    best = win
            if len(best) >= 3:
                structuring.append((len(best), (
                    f"Possible structuring: {self.label(src)} made {len(best)} transfers of USD {min(t[1] for t in best):,.0f}-"
                    f"{max(t[1] for t in best):,.0f}, each just under the USD {threshold:,} threshold, between "
                    f"{best[0][0]} and {best[-1][0]} (window {window_days} days).")))

        # round-tripping: value returns to its origin through <= cycle_max_len accounts. A loop must be time-ordered
        # (each hop starts no earlier than the previous one), close within LOOP_MAX_DAYS, and carry similar value on
        # every hop - otherwise any two accounts that ever paid each other would count as a "loop".
        for cur in self._currencies(accounts):
            h = self._account_graph(accounts, cur)
            h.remove_edges_from([(u, v) for u, v, d in list(h.edges(data=True)) if d["amount"] < cycle_min_value])
            for cyc in nx.simple_cycles(h, length_bound=cycle_max_len):
                k = len(cyc)
                if k < 2:
                    continue
                edges = [h[cyc[i]][cyc[(i + 1) % k]] for i in range(k)]
                amts = [e["amount"] for e in edges]
                if min(amts) / max(amts) < LOOP_MIN_SIMILARITY:
                    continue
                span = None
                for r in range(k):  # try each account as the starting point
                    rot = edges[r:] + edges[:r]
                    first = [_d(min(e["dates"])) for e in rot]
                    last = [_d(max(e["dates"])) for e in rot]
                    if None in first or None in last:
                        continue
                    if all(first[i] <= first[i + 1] for i in range(k - 1)):
                        days = (last[-1] - first[0]).days
                        if days <= LOOP_MAX_DAYS:
                            span = days if span is None else min(span, days)
                if span is None:
                    continue
                i = cyc.index(min(cyc))
                cyc = cyc[i:] + cyc[:i]
                loops.append((min(amts), "Possible round-tripping: funds cycle " + " -> ".join(self.label(a) for a in cyc + cyc[:1]) +
                              f" (every hop carried at least {cur} {min(amts):,.0f}; loop closed within {span} days)."))

        # fan-in: many distinct senders into one account within a week (self-transfers excluded)
        inc: dict[str, list[tuple[date, str]]] = defaultdict(list)
        for u, v, d in self.g.edges(data=True):
            if d["etype"] == "TRANSFERRED_TO" and u != v and v in accounts and _d(d["date"]):
                inc[v].append((_d(d["date"]), u))
        for dst, rows in inc.items():
            rows.sort()
            for i, (d0, _) in enumerate(rows):
                senders = {s for dd, s in rows[i:] if dd - d0 <= timedelta(days=7)}
                if len(senders) >= 5:
                    fan_in.append((len(senders), f"Possible fan-in / mule collection: {len(senders)} distinct accounts paid "
                                                 f"{self.label(dst)} within 7 days starting {d0}."))
                    break

        def top(items: list, key=lambda x: x[0]) -> list[str]:
            return [t for _, t in sorted(items, key=lambda x: (-key(x), x[1]))[:MAX_FINDINGS_PER_TYPE]]
        return top(structuring) + top(loops) + top(fan_in)

    # -------------------------------------------------------------------- misc
    def label(self, n: str) -> str:
        return self.g.nodes[n].get("label", n) if n in self.g else n

    def gazetteer(self) -> dict[str, tuple[str, str]]:
        out = {}
        for n, d in self.g.nodes(data=True):
            if d["type"] in (ORG, PERSON):
                out[d["label"].lower()] = (d["type"], n)
        return out

    def neighbors(self, node: str, limit: int = 30) -> list[dict[str, Any]]:
        nb = sorted(self._neighbor_weights(node).items(), key=lambda kv: -kv[1])[:limit]
        return [{"id": n, "label": self.label(n), "type": node_type(n), "strength": round(w, 2)} for n, w in nb]

    def shortest_path(self, a: str, b: str) -> list[str] | None:
        if a not in self.g or b not in self.g:
            return None
        ug = nx.Graph()
        for n in self.g.nodes:
            if node_type(n) in BRIDGE_TYPES:
                for m in self._neighbor_weights(n):
                    ug.add_edge(n, m)
        try:
            return nx.shortest_path(ug, a, b)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    def stats(self) -> dict[str, Any]:
        types: dict[str, int] = defaultdict(int)
        for _, d in self.g.nodes(data=True):
            types[d["type"]] += 1
        etypes: dict[str, int] = defaultdict(int)
        for _, _, d in self.g.edges(data=True):
            etypes[d["etype"]] += 1
        return {"nodes": self.g.number_of_nodes(), "edges": self.g.number_of_edges(), "node_types": dict(types),
                "edge_types": dict(etypes)}
