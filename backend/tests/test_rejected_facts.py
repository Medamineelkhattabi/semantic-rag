"""The rejected-fact count belongs to the extraction that produced it.

A fallback extraction used to report whatever the previous model extraction had
rejected, inflating ``rejected_facts`` in the build status.
"""

from __future__ import annotations

import pytest

from app.dataset.corpus import Document
from app.semantic_rag.extraction import SemanticExtractor
from app.semantic_rag.graph import SemanticGraph

PHOENIX = {"id": "Project Phoenix", "name": "Project Phoenix", "type": "Project"}
R17 = {"id": "R-17", "name": "R-17", "type": "Risk"}
R24 = {"id": "R-24", "name": "R-24", "type": "Risk"}


def shortcut(risk: str) -> dict:
    """Project --has_risk--> Risk is not in the ontology and is rejected."""
    return {"source": "Project Phoenix", "target": risk, "type": "has_risk"}


def payload(*relationships) -> dict:
    return {"entities": [PHOENIX, R17, R24], "relationships": list(relationships)}


class ScriptedProvider:
    def __init__(self, *responses) -> None:
        self.responses = list(responses)

    def generate_structured(self, prompt, **_):
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def document(number: int) -> Document:
    return Document(
        doc_id=f"d{number}",
        title="T",
        path=f"d{number}.md",
        text="Component C-17 is supplied by Alpha Precision Systems.",
    )


@pytest.fixture
def extract(tmp_path):
    """Run one extractor over successive documents, one per scripted response."""

    def run(*responses):
        extractor = SemanticExtractor(
            provider=ScriptedProvider(*responses), model="test-model"
        )
        extractor._cache_dir = tmp_path
        return [extractor.extract(document(n)) for n in range(len(responses))]

    return run


# ----------------------------------------------------------------------
def test_each_model_extraction_counts_only_its_own_rejections(extract):
    results = extract(
        payload(shortcut("R-17")),
        payload(),
        payload(shortcut("R-17"), shortcut("R-24")),
    )

    assert [r.method for r in results] == ["llm"] * 3
    assert [len(r.rejected) for r in results] == [1, 0, 2]


def test_fallback_reports_no_rejections_from_an_earlier_document(extract):
    results = extract(payload(shortcut("R-17")), ConnectionError("down"))

    assert results[1].method.startswith("fallback")
    assert results[1].rejected == []


def test_fallback_on_the_first_document_reports_none(extract):
    (result,) = extract(ConnectionError("down"))

    assert result.rejected == []


def test_fallback_after_a_half_processed_response_reports_none(extract):
    class BreaksPartWay(list):
        def __iter__(self):
            yield shortcut("R-17")
            raise RuntimeError("response could not be read further")

    broken = {"entities": [PHOENIX, R17], "relationships": BreaksPartWay([None])}

    (result,) = extract(broken)

    assert result.method.startswith("fallback")
    assert result.rejected == []


def test_cached_model_result_keeps_its_count(tmp_path):
    extractor = SemanticExtractor(
        provider=ScriptedProvider(payload(shortcut("R-17")), payload()),
        model="test-model",
    )
    extractor._cache_dir = tmp_path
    extractor.extract(document(0))
    extractor.extract(document(1))

    cached = extractor.extract(document(0))

    assert cached.method == "llm+cache"
    assert len(cached.rejected) == 1


def test_build_status_totals_only_real_rejections(extract):
    results = extract(
        payload(shortcut("R-17")), ConnectionError("down"), ConnectionError("down")
    )

    stats = SemanticGraph().build(results)

    assert stats["rejected_facts"] == 1
    assert len(stats["rejected_examples"]) == 1
