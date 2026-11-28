"""Step 1 - data format & ingestion.

A loader registry keyed by file extension normalises heterogeneous FinCrime sources into
`Document` objects. Structured sources keep their raw records on the side
(`IngestResult.transactions`, `.cases`, `.parties`) so the graph engine can use them directly.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from datetime import date
from pathlib import Path
from typing import Any, Callable

TEXT_EXT = {".txt", ".md"}
IMAGE_EXT = {".png", ".jpg", ".jpeg"}


@dataclass
class Document:
    doc_id: str
    source: str  # path relative to the data root
    modality: str  # text | table | structured | image
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def content_hash(self) -> str:
        return hashlib.sha1(self.text.encode()).hexdigest()

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class IngestResult:
    documents: list[Document] = field(default_factory=list)
    transactions: list[dict[str, Any]] = field(default_factory=list)
    cases: list[dict[str, Any]] = field(default_factory=list)
    parties: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    duplicates: int = 0

    def merge(self, other: "IngestResult") -> None:
        """Commit one file's records. Called only after that file's loader succeeded completely."""
        self.documents += other.documents
        self.transactions += other.transactions
        self.cases += other.cases
        self.parties += other.parties
        self.warnings += other.warnings

    def counts(self) -> dict[str, Any]:
        by_mod: dict[str, int] = defaultdict(int)
        for d in self.documents:
            by_mod[d.modality] += 1
        return {"documents": len(self.documents), "by_modality": dict(by_mod), "transactions": len(self.transactions),
                "cases": len(self.cases), "parties": len(self.parties), "skipped": self.skipped,
                "warnings": self.warnings[:50], "duplicates_dropped": self.duplicates}


_CASE_RE = re.compile(r"(?<![A-Za-z0-9])FC-\d{4}\b")


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def _doc_type(name: str) -> str:
    n = name.lower()
    for prefix, t in (("sar", "sar"), ("policy", "policy"), ("procedure", "policy"), ("typology", "typology"),
                      ("case_notes", "case_note"), ("alert", "alert")):
        if n.startswith(prefix):
            return t
    return "other"


def _meta(rel: str, text: str, **extra: Any) -> dict[str, Any]:
    m = _CASE_RE.search(rel) or _CASE_RE.search(text[:2000])
    meta = {"doc_type": _doc_type(Path(rel).name), "case_id": m.group(0) if m else ""}
    meta.update(extra)
    return meta


# ------------------------------------------------------------------------ loaders
def load_text(path: Path, rel: str, params: dict, res: IngestResult) -> list[Document]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    return [Document(f"doc-{_slug(rel)}", rel, "text", text, _meta(rel, text))] if text else []


def load_pdf(path: Path, rel: str, params: dict, res: IngestResult) -> list[Document]:
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    pages = [(i + 1, (p.extract_text() or "").strip()) for i, p in enumerate(reader.pages)]
    text = "\n\n".join(t for _, t in pages if t)
    return [Document(f"doc-{_slug(rel)}", rel, "text", text, _meta(rel, text, pages=len(pages)))] if text else []


def _fmt_amount(amount: float, currency: str) -> str:
    return f"{currency} {amount:,.2f}"


def _tx_sentence(t: dict) -> str:
    desc = f" Reference: {t['description']}." if t.get("description") else ""
    return (f"On {t['date']} {t['from_account']} sent {_fmt_amount(t['amount'], t['currency'])} to "
            f"{t['to_account']} ({t['country']}) via {t['channel']}.{desc}")


REQUIRED_TX_COLUMNS = ("tx_id", "date", "from_account", "to_account", "amount")


def _parse_amount(raw: Any) -> float | None:
    try:
        v = float(str(raw).replace(",", "").strip())
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None


def load_transactions_csv(path: Path, rel: str, params: dict, res: IngestResult) -> list[Document]:
    rows: list[dict[str, Any]] = []
    bad = 0
    seen_ids: set[str] = set()
    with path.open(newline="", encoding="utf-8-sig") as fh:  # utf-8-sig: tolerate a BOM on the first header
        reader = csv.DictReader(fh)
        missing = [c for c in REQUIRED_TX_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"missing required column(s): {', '.join(missing)}")
        for n, r in enumerate(reader, start=2):
            amount = _parse_amount(r.get("amount"))
            frm, to = (r.get("from_account") or "").strip(), (r.get("to_account") or "").strip()
            day = (r.get("date") or "").strip()[:10]
            try:
                date.fromisoformat(day)
            except ValueError:
                day = ""
            if amount is None or not frm or not to or not day:
                bad += 1
                continue
            tx_id = (r.get("tx_id") or "").strip()
            if not tx_id or tx_id in seen_ids:  # duplicate / blank ids would silently merge graph edges
                tx_id = f"{tx_id or 'TX'}~row{n}"
            seen_ids.add(tx_id)
            rows.append({"tx_id": tx_id, "date": day, "from_account": frm, "to_account": to, "amount": amount,
                         "currency": (r.get("currency") or "USD").strip().upper(), "country": (r.get("country") or "").strip(),
                         "channel": (r.get("channel") or "transfer").strip(), "description": (r.get("description") or "").strip(),
                         "case_id": (r.get("case_id") or "").strip()})
    if bad:
        res.warnings.append(f"{rel}: {bad} invalid row(s) skipped (missing account/date or non-positive/non-numeric amount)")
    res.transactions.extend(rows)
    docs: list[Document] = []
    if params.get("csv_group_by", "account") == "row":
        for r in rows:
            docs.append(Document(f"doc-{_slug(rel)}-{_slug(r['tx_id'])}", rel, "table", f"Transaction {r['tx_id']}: " + _tx_sentence(r),
                                 {"doc_type": "transactions", "case_id": r.get("case_id", ""), "tx_id": r["tx_id"]}))
        return docs
    by_acc: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_acc[r["from_account"]].append(r)
    for acc, txs in sorted(by_acc.items()):
        txs.sort(key=lambda t: t["date"])
        by_cur: dict[str, float] = defaultdict(float)
        for t in txs:
            by_cur[t["currency"]] += t["amount"]
        totals = " and ".join(_fmt_amount(v, c) for c, v in sorted(by_cur.items()))
        cases = sorted({t.get("case_id", "") for t in txs if t.get("case_id")})
        head = (f"Outgoing transaction ledger for account {acc}: {len(txs)} transfers totalling "
                f"{totals} between {txs[0]['date']} and {txs[-1]['date']}.")
        if cases:
            head += f" Linked case: {', '.join(cases)}."
        docs.append(Document(f"doc-{_slug(rel)}-{_slug(acc)}", rel, "table",
                             head + "\n" + "\n".join(_tx_sentence(t) for t in txs),
                             {"doc_type": "transactions", "case_id": cases[0] if cases else "", "account": acc,
                              "tx_count": len(txs)}))
    return docs


_PARTY_TYPES = {"ORG": "ORG", "ORGANIZATION": "ORG", "ORGANISATION": "ORG", "COMPANY": "ORG", "CORPORATION": "ORG",
                "BUSINESS": "ORG", "ENTITY": "ORG", "PERSON": "PERSON", "INDIVIDUAL": "PERSON", "NATURAL PERSON": "PERSON"}


def _strs(v: Any) -> list[str]:
    return [str(x) for x in v] if isinstance(v, list) else []


def load_json(path: Path, rel: str, params: dict, res: IngestResult) -> list[Document]:
    if any(path.with_suffix(ext).exists() for ext in IMAGE_EXT):
        return []  # image sidecar, consumed by the image loader
    data = json.loads(path.read_text(encoding="utf-8"))
    docs: list[Document] = []
    if isinstance(data, dict) and ("cases" in data or "parties" in data):
        for c in data.get("cases") or []:
            if not isinstance(c, dict) or not str(c.get("case_id", "")).strip():
                res.warnings.append(f"{rel}: case without a case_id skipped")
                continue
            c = {**c, "case_id": str(c["case_id"]).strip(), "title": str(c.get("title", "")), "accounts": _strs(c.get("accounts")),
                 "typologies": _strs(c.get("typologies")), "subjects": [x for x in c.get("subjects") or [] if isinstance(x, dict) and x.get("name")]}
            res.cases.append(c)
            subj = "; ".join(f"{s['name']} ({str(s.get('type', 'party')).lower()}, {s.get('country', 'n/a')}, {s.get('role', 'subject')})"
                             for s in c["subjects"])
            text = (f"Case {c['case_id']}: {c['title']}. Status: {c.get('status', 'open')}. Opened {c.get('opened', 'n/a')}. "
                    f"Typologies: {', '.join(c['typologies']) or 'n/a'}.\nSubjects: {subj}.\n"
                    f"Linked accounts: {', '.join(c['accounts'])}.\nSummary: {c.get('summary', '')}")
            docs.append(Document(f"doc-case-{_slug(c['case_id'])}", rel, "structured", text,
                                 {"doc_type": "case", "case_id": c["case_id"]}))
        for p in data.get("parties") or []:
            ptype = _PARTY_TYPES.get(str(p.get("type", "")).strip().upper()) if isinstance(p, dict) else None
            if not isinstance(p, dict) or not str(p.get("name", "")).strip() or ptype is None:
                # the type whitelist also keeps arbitrary text out of graph node ids
                res.warnings.append(f"{rel}: party skipped (needs a name and a type of ORG or PERSON): {str(p)[:80]}")
                continue
            p = {**p, "name": str(p["name"]).strip(), "type": ptype, "country": str(p.get("country", "")),
                 "director_of": _strs(p.get("director_of")), "owns_accounts": _strs(p.get("owns_accounts")),
                 "subject_of": _strs(p.get("subject_of"))}
            res.parties.append(p)
            bits = [f"{p['name']} is a {ptype.lower()} based in {p['country'] or 'n/a'}."]
            if p["director_of"]:
                bits.append(f"{p['name']} is a director of {', '.join(p['director_of'])}.")
            if p["owns_accounts"]:
                bits.append(f"{p['name']} holds or controls accounts {', '.join(p['owns_accounts'])}.")
            if p["subject_of"]:
                bits.append(f"Subject of case {', '.join(p['subject_of'])}.")
            if p.get("notes"):
                bits.append(str(p["notes"]))
            docs.append(Document(f"doc-party-{_slug(p['name'])}", rel, "structured", " ".join(bits),
                                 {"doc_type": "party", "case_id": (p["subject_of"] or [""])[0]}))
    else:
        text = json.dumps(data, indent=2)[:20000]
        docs.append(Document(f"doc-{_slug(rel)}", rel, "structured", text, _meta(rel, text)))
    return docs


def load_image(path: Path, rel: str, params: dict, res: IngestResult) -> list[Document]:
    side = path.with_suffix(".json")
    info = json.loads(side.read_text(encoding="utf-8")) if side.exists() else {}
    title = info.get("title", path.stem.replace("_", " "))
    text = f"{title}. {info.get('description', '')}".strip()
    return [Document(f"img-{_slug(rel)}", rel, "image", text,
                     {"doc_type": "image", "case_id": info.get("case_id", ""), "image_path": str(path),
                      "title": title, "date": info.get("date", "")})]


LOADERS: dict[str, Callable[..., list[Document]]] = {
    ".txt": load_text, ".md": load_text, ".pdf": load_pdf, ".csv": load_transactions_csv,
    ".json": load_json, ".png": load_image, ".jpg": load_image, ".jpeg": load_image,
}


def ingest_directory(root: Path, params: dict[str, Any]) -> IngestResult:
    res = IngestResult()
    max_bytes = int(params.get("max_file_mb", 25)) * 1024 * 1024
    seen: set[str] = set()
    used_ids: set[str] = set()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = str(path.relative_to(root))
        loader = LOADERS.get(path.suffix.lower())
        if loader is None:
            res.skipped.append({"file": rel, "reason": "unsupported format"})
            continue
        if path.stat().st_size > max_bytes:
            res.skipped.append({"file": rel, "reason": f"larger than {params.get('max_file_mb')} MB"})
            continue
        staged = IngestResult()  # a file's records are committed only if its loader finishes cleanly
        try:
            docs = loader(path, rel, params, staged)
        except Exception as exc:  # one bad file must not abort the batch, nor leave half its records behind
            res.skipped.append({"file": rel, "reason": f"{type(exc).__name__}: {exc}"})
            continue
        staged.documents = []
        res.merge(staged)
        for d in docs:
            if params.get("dedup", True):
                h = d.content_hash()
                if h in seen:
                    res.duplicates += 1
                    continue
                seen.add(h)
            base, n = d.doc_id, 2
            while d.doc_id in used_ids:  # distinct paths can slug to the same id (a_b.md vs a-b.md)
                d.doc_id, n = f"{base}-{n}", n + 1
            used_ids.add(d.doc_id)
            res.documents.append(d)
    return res
