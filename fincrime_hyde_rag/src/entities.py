"""Rule-based FinCrime entity extractor.

Deliberately dependency-free (no spaCy) so it is fast, deterministic and testable.
Structured sources (cases.json, the transaction ledger) feed a gazetteer so that names
found in structured data are also recognised in free text.

Each entity carries a *canonical id* (e.g. "ACCOUNT:ACC-10417", "ORG:meridian holdings ltd")
which is also the node id in the graph.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

ACCOUNT, CASE, IBAN, SWIFT, AMOUNT, DATE = "ACCOUNT", "CASE", "IBAN", "SWIFT", "AMOUNT", "DATE"
ORG, PERSON, COUNTRY, TYPOLOGY, REGULATION = "ORG", "PERSON", "COUNTRY", "TYPOLOGY", "REGULATION"

# Entity types that become graph nodes (amounts/dates are attributes, not nodes).
NODE_TYPES = {ACCOUNT, CASE, ORG, PERSON, COUNTRY, TYPOLOGY, IBAN, SWIFT, REGULATION}

COUNTRIES = {
    "cyprus", "british virgin islands", "bvi", "united arab emirates", "uae", "latvia", "germany", "united kingdom",
    "united states", "switzerland", "panama", "seychelles", "malta", "luxembourg", "singapore", "hong kong",
    "turkey", "russia", "iran", "north korea", "syria", "myanmar", "cayman islands", "liechtenstein", "estonia",
    "lithuania", "poland", "netherlands", "ireland", "mauritius", "nigeria", "ghana", "mexico", "colombia",
    "spain", "france", "italy", "china", "india", "pakistan", "lebanon", "belize",
}
COUNTRY_CANON = {"bvi": "british virgin islands", "uae": "united arab emirates"}

TYPOLOGIES = {
    "structuring": "structuring", "smurfing": "structuring", "layering": "layering", "round-tripping": "round-tripping",
    "round tripping": "round-tripping", "trade-based money laundering": "trade-based money laundering",
    "trade based money laundering": "trade-based money laundering", "mule account": "money mule",
    "money mule": "money mule", "shell company": "shell company", "shell companies": "shell company",
    "nominee director": "nominee arrangement", "nominee directors": "nominee arrangement",
    "rapid movement of funds": "rapid movement of funds", "pass-through": "rapid movement of funds",
    "sanctions evasion": "sanctions evasion", "over-invoicing": "invoice manipulation",
    "under-invoicing": "invoice manipulation", "invoice manipulation": "invoice manipulation",
    "cash-intensive": "cash-intensive business", "hawala": "informal value transfer", "crypto mixer": "crypto mixing",
    "politically exposed person": "pep", "politically exposed persons": "pep", "pep": "pep",
    "beneficial owner": "beneficial ownership", "beneficial ownership": "beneficial ownership",
    "fan-in": "fan-in", "fan-out": "fan-out", "high-risk jurisdiction": "high-risk jurisdiction",
    "false positive": "false positive", "terrorist financing": "terrorist financing",
}
REGULATIONS = {
    "fatf": "FATF", "fincen": "FinCEN", "ofac": "OFAC", "sdn list": "OFAC SDN", "bank secrecy act": "BSA", "bsa": "BSA",
    "ctr": "CTR", "sar": "SAR", "str": "STR", "4amld": "4AMLD", "5amld": "5AMLD", "6amld": "6AMLD",
    "eu consolidated list": "EU consolidated list", "un security council": "UN Security Council",
}

ORG_SUFFIXES = (
    "Ltd", "Limited", "LLC", "Inc", "GmbH", "S.A.", "SA", "Holdings", "Trading", "Group", "Corp", "Bank", "Capital",
    "Partners", "Ventures", "Imports", "Exports", "Logistics", "Consulting", "Textiles", "Industries", "Enterprises",
)
_LEADING_STOP = {
    "the", "a", "an", "by", "from", "to", "at", "of", "in", "on", "through", "via", "with", "and", "for", "funds",
    "wire", "wires", "transfer", "transfers", "payment", "payments", "customer", "subject", "company", "account",
    "following", "between", "into", "then", "also", "after", "before", "as", "that", "this", "its", "their", "linked",
    "owned", "controlled", "incorporated", "registered", "named", "called", "entity", "entities", "counterparty",
    "beneficiary", "originator", "sent", "received", "using", "via:", "see", "per", "case", "sar",
    "filed", "report", "reported", "reviewed", "activity", "suspicious", "alert", "analyst", "name", "name:",
}

_PATTERNS: list[tuple[str, re.Pattern]] = [
    (ACCOUNT, re.compile(r"(?<![A-Za-z0-9])ACC[-\u2013\u2014 ]?\d{5}(?!\d)", re.I)),
    (CASE, re.compile(r"(?<![A-Za-z0-9])FC[-\u2013\u2014 ]?\d{4}(?!\d)", re.I)),
    (IBAN, re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}(?:\s?[A-Z0-9]{1,3})?\b")),
    (AMOUNT, re.compile(r"(?:USD|EUR|GBP|CHF|AED|\$|€|£)\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:million|billion|k)\b)?", re.I)),
    (DATE, re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}\s(?:January|February|March|April|May|June|July|August|"
                      r"September|October|November|December)\s\d{4}\b")),
]
_SWIFT = re.compile(r"\b(?:SWIFT|BIC)(?:/BIC)?(?:\s+code\s*[:#]?|\s*[:#])\s*([A-Z]{6}[A-Z0-9]{2}(?:[A-Z0-9]{3})?)\b", re.I)
_LEGAL = ("Ltd", "Limited", "LLC", "Inc", "GmbH", "S.A.", "SA", "Corp", "PLC")
_ORG = re.compile(
    r"\b((?:(?:[A-Z][A-Za-z&'\-]*|&)[ \t]){1,4}(?:" + "|".join(re.escape(x) for x in ORG_SUFFIXES) +
    r")\.?(?:[ \t](?:" + "|".join(re.escape(x) for x in _LEGAL) + r")\.?)?)(?=\W|$)"
)
_PERSON_TITLE = re.compile(r"\b(?:Mr|Ms|Mrs|Dr|Mx)\.?\s([A-Z][a-z]+(?:\s[A-Z][a-z]+){1,2})\b")
_PERSON_TRIGGER = re.compile(
    r"\b(?:subject|director|owner|customer|nominee|signatory|named|analyst|officer|holder|UBO|applicant|"
    r"beneficiary|sender|recipient)(?:\s+is|\s+was)?[:,]?\s+([A-Z][a-z]+\s[A-Z][a-z]+)\b"
)


@dataclass
class Entity:
    text: str
    type: str
    canonical: str  # graph node id, e.g. "ORG:meridian holdings ltd"
    start: int
    end: int

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_name(name: str) -> str:
    n = re.sub(r"[^\w\s&.\-]", "", name.lower()).strip()
    n = re.sub(r"\s+", " ", n).rstrip(".")
    return n


_ACC_ID = re.compile(r"^ACC[-\u2013\u2014\s]?(\d{5})$", re.I)
_CASE_ID = re.compile(r"^FC[-\u2013\u2014\s]?(\d{4})$", re.I)


def make_id(etype: str, text: str) -> str:
    if etype in (ACCOUNT, CASE):
        m = (_ACC_ID if etype == ACCOUNT else _CASE_ID).match(text.strip())
        if m:
            return f"{etype}:{'ACC' if etype == ACCOUNT else 'FC'}-{m.group(1)}"
        return f"{etype}:{text.strip().upper()}"
    if etype in (IBAN, SWIFT):
        return f"{etype}:{re.sub(r'\s', '', text).upper()}"
    if etype == COUNTRY:
        n = normalize_name(text)
        return f"COUNTRY:{COUNTRY_CANON.get(n, n)}"
    return f"{etype}:{normalize_name(text)}"


class EntityExtractor:
    def __init__(self) -> None:
        self.gazetteer: dict[str, tuple[str, str]] = {}  # lowercase surface -> (type, canonical id)
        self._gaz_re: re.Pattern | None = None
        self._kw_re = self._build_keyword_re()

    # ---------------------------------------------------------------- gazetteer
    def add_gazetteer(self, names: list[str] | set[str], etype: str) -> None:
        for n in names:
            if n and len(n) > 2:
                self.gazetteer[n.lower()] = (etype, make_id(etype, n))
        self._gaz_re = None

    def load_gazetteer(self, entries: dict[str, tuple[str, str]]) -> None:
        self.gazetteer.update(entries)
        self._gaz_re = None

    def _gazetteer_re(self) -> re.Pattern | None:
        if self._gaz_re is None and self.gazetteer:
            alts = sorted(self.gazetteer, key=len, reverse=True)
            self._gaz_re = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(a) for a in alts) + r")(?!\w)", re.I)
        return self._gaz_re

    @staticmethod
    def _build_keyword_re() -> re.Pattern:
        kws = [(k, TYPOLOGY) for k in TYPOLOGIES] + [(k, COUNTRY) for k in COUNTRIES] + [(k, REGULATION) for k in REGULATIONS]
        alts = sorted({k for k, _ in kws}, key=len, reverse=True)
        return re.compile(r"(?<![\w-])(?:" + "|".join(re.escape(a) for a in alts) + r")(?![\w-])", re.I)

    # --------------------------------------------------------------- extraction
    def extract(self, text: str) -> list[Entity]:
        found: list[Entity] = []

        def add(etype: str, s: int, e: int, canonical: str | None = None) -> None:
            surface = text[s:e]
            found.append(Entity(surface, etype, canonical or make_id(etype, surface), s, e))

        for etype, pat in _PATTERNS:
            for m in pat.finditer(text):
                add(etype, m.start(), m.end())
        for m in _SWIFT.finditer(text):
            add(SWIFT, m.start(1), m.end(1))
        for m in _ORG.finditer(text):
            s, e = m.start(1), m.end(1)
            words = text[s:e].split()
            # keep only the words after the LAST stop-word ("...Filed By Meridian Holdings Ltd" -> "Meridian Holdings Ltd")
            cut = max((i for i, w in enumerate(words[:-1]) if w.lower() in _LEADING_STOP), default=-1)
            for w in words[:cut + 1]:
                s = text.index(w, s) + len(w)
                while s < e and text[s] in " \t":
                    s += 1
            words = words[cut + 1:]
            surface = text[s:e].rstrip(".")
            if len(words) >= 2:
                add(ORG, s, s + len(surface))
        for pat in (_PERSON_TITLE, _PERSON_TRIGGER):
            for m in pat.finditer(text):
                add(PERSON, m.start(1), m.end(1))
        for m in self._kw_re.finditer(text):
            key = m.group(0).lower()
            if key in TYPOLOGIES:
                add(TYPOLOGY, m.start(), m.end(), f"TYPOLOGY:{TYPOLOGIES[key]}")
            elif key in COUNTRIES:
                add(COUNTRY, m.start(), m.end())
            elif key in REGULATIONS:
                add(REGULATION, m.start(), m.end(), f"REGULATION:{REGULATIONS[key].lower()}")
        # Known entities (structured data) outrank anything the patterns guessed over the same characters.
        gz = self._gazetteer_re()
        if gz:
            known: list[Entity] = []
            for m in gz.finditer(text):
                etype, canonical = self.gazetteer[m.group(0).lower()]
                known.append(Entity(m.group(0), etype, canonical, m.start(), m.end()))
            found = [e for e in found if not any(e.start < k.end and k.start < e.end for k in known)] + known
        return self._resolve_overlaps(found)

    @staticmethod
    def _resolve_overlaps(ents: list[Entity]) -> list[Entity]:
        """Keep the longest span when two entities overlap; gazetteer/structured beats pattern on ties."""
        ents.sort(key=lambda e: (e.start, -(e.end - e.start)))
        out: list[Entity] = []
        for e in ents:
            if out and e.start < out[-1].end:
                prev = out[-1]
                if (e.end - e.start) > (prev.end - prev.start):
                    out[-1] = e
                continue
            out.append(e)
        return out

    @staticmethod
    def graph_entities(ents: list[Entity]) -> list[Entity]:
        seen: dict[str, Entity] = {}
        for e in ents:
            if e.type in NODE_TYPES and e.canonical not in seen:
                seen[e.canonical] = e
        return list(seen.values())


def entity_tokens(canonical_ids: list[str]) -> list[str]:
    """Exact-match tokens appended to the sparse index so identifiers match as whole units."""
    return ["ent::" + c.lower().replace(" ", "_") for c in canonical_ids]
