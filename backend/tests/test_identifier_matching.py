"""Identifiers that share a prefix are different things: C-31 is not C-3120.

The bundled corpus holds two such pairs (C-31 / C-3120 and C-45 / C-4501), so a
plain substring test selects the wrong entity, passage or keypoint.
"""

from __future__ import annotations

import pytest

from app.dataset.corpus import Document, load_corpus
from app.evaluation.metrics import keypoint_hits
from app.semantic_rag.extraction import DocumentExtraction, ExtractedEntity, ExtractedRelationship
from app.semantic_rag.graph import PathStep
from app.semantic_rag.pipeline import SemanticRagPipeline
from tests.test_semantic_rag import StubExtractor

PAIRS = [("C-31", "C-3120"), ("C-45", "C-4501")]


def _extraction(doc_id, component=None, contract=None):
    """One supplier linked to either a component or a contract."""
    supplier = f"Supplier {doc_id}"
    other = component or contract
    relation = (component, "supplied_by", supplier) if component else (supplier, "governed_by", contract)
    return DocumentExtraction(
        doc_id=doc_id,
        entities=[
            ExtractedEntity(id=supplier, name=supplier, type="Supplier", doc_id=doc_id),
            ExtractedEntity(
                id=other, name=other, type="Component" if component else "Contract", doc_id=doc_id
            ),
        ],
        relationships=[
            ExtractedRelationship(source=relation[0], type=relation[1], target=relation[2], doc_id=doc_id)
        ],
        method="fixture",
        latency_ms=0.0,
    )


@pytest.fixture
def pipeline(fake_embedder, fake_llm):
    documents, extractions = [], []
    for short, long in PAIRS:
        for doc_id, entity, kind in ((f"part-{short}", short, "component"), (f"deal-{long}", long, "contract")):
            documents.append(
                Document(doc_id=doc_id, title=doc_id, path=f"{doc_id}.md",
                         text=f"# {doc_id}\n\n## Entry\n\nThis entry concerns {entity} only.\n")
            )
            extractions.append(_extraction(doc_id, **{kind: entity}))
    pipe = SemanticRagPipeline(embedder=fake_embedder, llm=fake_llm, extractor=StubExtractor(extractions))
    pipe.build(documents)
    return pipe


def _ids(seeds):
    return {seed.id for seed in seeds}


# ----------------------------------------------------------------------
# Entity linking
# ----------------------------------------------------------------------
@pytest.mark.parametrize("short, long", PAIRS)
def test_longer_identifier_does_not_select_the_shorter_one(pipeline, short, long):
    assert _ids(pipeline.link_entities(f"What is the value of contract {long}?")) == {long}


@pytest.mark.parametrize("short, long", PAIRS)
def test_shorter_identifier_does_not_select_the_longer_one(pipeline, short, long):
    assert _ids(pipeline.link_entities(f"Who supplies {short}?")) == {short}


@pytest.mark.parametrize(
    "question",
    ["Status of C-31?", "Status of (C-31)?", "What is C-31's lead time?", "status of c-31.",
     "Is the C-31-based valve late?", "C-31, C-45: which is later?"],
)
def test_identifier_is_found_next_to_punctuation(pipeline, question):
    assert "C-31" in _ids(pipeline.link_entities(question))


def test_plural_identifier_is_still_linked_and_scored(pipeline):
    assert _ids(pipeline.link_entities("Are the C-31s late?")) == {"C-31"}
    assert keypoint_hits("Two C-31s failed.", [["C-31"]]) == [True]
    assert keypoint_hits("Two C-3120s apply.", [["C-31"]]) == [False]
    assert keypoint_hits("The C-31st item.", [["C-31"]]) == [False]


def test_both_identifiers_are_selected_when_both_are_named(pipeline):
    assert _ids(pipeline.link_entities("Compare C-31 with C-3120.")) == {"C-31", "C-3120"}


def test_project_is_still_found_by_its_bare_name(fake_embedder, fake_llm, sample_documents, sample_extractions):
    pipe = SemanticRagPipeline(
        embedder=fake_embedder, llm=fake_llm, extractor=StubExtractor(sample_extractions)
    )
    pipe.build(sample_documents)

    assert "Project Phoenix" in _ids(pipe.link_entities("What slows Phoenix's schedule?"))


def test_bundled_corpus_collision_is_resolved(fake_embedder, fake_llm):
    """The reported case, on the real corpus documents."""
    documents = load_corpus()
    extractions = [DocumentExtraction(d.doc_id, [], [], "fixture", 0.0) for d in documents]
    extractions[1] = _extraction(documents[1].doc_id, component="C-31")
    extractions[2] = _extraction(documents[2].doc_id, contract="C-3120")
    pipe = SemanticRagPipeline(embedder=fake_embedder, llm=fake_llm, extractor=StubExtractor(extractions))
    pipe.build(documents)

    assert _ids(pipe.link_entities("When does contract C-3120 expire?")) == {"C-3120"}


# ----------------------------------------------------------------------
# Passage expansion, path preference, scoring
# ----------------------------------------------------------------------
@pytest.mark.parametrize("short, long", PAIRS)
def test_passages_of_the_longer_identifier_are_not_pulled_in(pipeline, short, long):
    passages = pipeline.collect_passages({short}, {f"part-{short}", f"deal-{long}"})

    assert {p.doc_id for p in passages} == {f"part-{short}"}


def test_path_cited_by_the_answer_is_preferred():
    short = [PathStep("Supplier A", "supplied_by", "C-31", "reverse", ["a"])]
    long = [PathStep("Supplier B", "governed_by", "C-3120", "forward", ["b"])]

    ranked = SemanticRagPipeline._prefer_path_matching_answer(
        [short, long], "The governing contract is C-3120."
    )

    assert ranked[0] == long


@pytest.mark.parametrize("short, long", PAIRS)
def test_keypoint_is_not_satisfied_by_a_longer_identifier(short, long):
    assert keypoint_hits(f"The answer is {long}.", [[short]]) == [False]
    assert keypoint_hits(f"The answer is {short}.", [[short]]) == [True]
    assert keypoint_hits(f"See [{short}], then stop.", [[short]]) == [True]


def test_other_keypoints_keep_plain_substring_matching():
    """Only identifiers changed: figures and names score as before."""
    assert keypoint_hits("Exposure is EUR 14.8M.", [["14.8"]]) == [True]
    assert keypoint_hits("Mitigation is overdue-critical.", [["overdue"]]) == [True]
