"""The relations the bundled corpus states, written by hand.

Used where a graph is needed without a language model: the retrieval-only
evaluation and the test fixture model server. It is not model output.

Import it after the application settings are in place: it needs ``backend`` on
``sys.path``.
"""

from __future__ import annotations

import re

from app.matching import contains_term
from app.semantic_rag.extraction import (
    DocumentExtraction,
    ExtractedEntity,
    ExtractedRelationship,
)

ALPHA = "Alpha Precision Systems"
BOREALIS = "Borealis Components GmbH"
CYGNUS = "Cygnus Aerospace Ltd"
DELTA = "Delta Microwave Inc"
PHOENIX, AURORA, TITAN, VEGA, NIMBUS = (
    f"Project {name}" for name in ("Phoenix", "Aurora", "Titan", "Vega", "Nimbus")
)

#: relation -> (document number prefixes that state it, (source, target) pairs)
REFERENCE_GRAPH = {
    "uses": (["01"], [
        (PHOENIX, "C-17"), (PHOENIX, "C-22"), (PHOENIX, "C-63"), (AURORA, "C-45"),
        (AURORA, "C-77"), (TITAN, "C-31"), (TITAN, "C-58"), (TITAN, "C-22"), (VEGA, "C-63"),
    ]),
    "supplied_by": (["02"], [
        ("C-17", ALPHA), ("C-22", BOREALIS), ("C-31", CYGNUS), ("C-45", DELTA),
        ("C-58", CYGNUS), ("C-63", ALPHA), ("C-77", DELTA),
    ]),
    "governed_by": (["03"], [
        (ALPHA, "C-2048"), (BOREALIS, "C-3120"), (CYGNUS, "C-4501"), (DELTA, "C-5077"),
    ]),
    "has_risk": (["04"], [
        ("C-2048", "R-17"), ("C-3120", "R-24"), ("C-4501", "R-31"), ("C-4501", "R-08"),
        ("C-5077", "R-42"),
    ]),
    "affects": (["06"], [
        ("INC-1042", "C-17"), ("INC-1077", "C-58"), ("INC-1103", "C-45"),
        ("INC-1150", "C-22"), ("INC-1168", "C-77"),
    ]),
    "directs": (["01", "07"], [
        ("Elena Vasquez", PHOENIX), ("Marcus Chen", AURORA), ("Priya Raghunathan", TITAN),
        ("Sofia Lindqvist", VEGA), ("Sofia Lindqvist", NIMBUS),
    ]),
    "manages_contract": (["03", "07"], [
        ("Samuel Okonkwo", "C-2048"), ("Anna Kowalski", "C-4501"), ("Anna Kowalski", "C-5077"),
    ]),
    "owns_risk": (["05", "07"], [
        ("Yuki Tanaka", "R-17"), ("Yuki Tanaka", "R-24"), ("Yuki Tanaka", "R-08"),
        ("Priya Raghunathan", "R-31"), ("Anna Kowalski", "R-42"),
    ]),
    "investigates": (["06", "07"], [
        ("Tomás Herrera", "INC-1042"), ("Tomás Herrera", "INC-1077"),
        ("Nadia Farouk", "INC-1103"), ("Nadia Farouk", "INC-1150"),
        ("Nadia Farouk", "INC-1168"),
    ]),
}

#: Shorter spellings used by some documents.
SHORT_NAMES = {BOREALIS: "Borealis Components", CYGNUS: "Cygnus Aerospace", DELTA: "Delta Microwave"}

ENTITIES = sorted({name for _, pairs in REFERENCE_GRAPH.values() for pair in pairs for name in pair})


def entity_type(name: str) -> str:
    if name.startswith("Project "):
        return "Project"
    if name in (ALPHA, BOREALIS, CYGNUS, DELTA):
        return "Supplier"
    if name.startswith("INC-"):
        return "Incident"
    if name.startswith("R-"):
        return "Risk"
    if re.fullmatch(r"C-\d{4}", name):
        return "Contract"
    if name.startswith("C-"):
        return "Component"
    return "Employee"


def extraction_for(doc) -> DocumentExtraction:
    """The reference entities and relations that one document states."""
    text = doc.text.lower()

    def mentioned(name: str) -> bool:
        return contains_term(text, SHORT_NAMES.get(name, name).lower())

    names = {name for name in ENTITIES if mentioned(name)}
    relationships = []
    for relation, (prefixes, pairs) in REFERENCE_GRAPH.items():
        if doc.doc_id[:2] not in prefixes:
            continue
        for source, target in pairs:
            # A document states a relation only if it mentions one of its ends.
            if source in names or target in names:
                relationships.append(
                    ExtractedRelationship(source=source, target=target, type=relation, doc_id=doc.doc_id)
                )
    names.update(n for r in relationships for n in (r.source, r.target))
    entities = [
        ExtractedEntity(id=n, name=n, type=entity_type(n), doc_id=doc.doc_id) for n in sorted(names)
    ]
    return DocumentExtraction(doc.doc_id, entities, relationships, "reference", 0.0)


class ReferenceExtractor:
    """Serves the reference graph through the extractor interface."""

    model = "reference-graph"

    def __init__(self, documents) -> None:
        self._by_doc = {doc.doc_id: extraction_for(doc) for doc in documents}
        stated = {
            (r.source, r.type, r.target)
            for extraction in self._by_doc.values()
            for r in extraction.relationships
        }
        expected = {(s, rel, t) for rel, (_, pairs) in REFERENCE_GRAPH.items() for s, t in pairs}
        if stated != expected:
            raise SystemExit(f"Reference graph does not match the corpus: {sorted(expected - stated)}")

    def extract(self, doc, **_) -> DocumentExtraction:
        return self._by_doc[doc.doc_id]
